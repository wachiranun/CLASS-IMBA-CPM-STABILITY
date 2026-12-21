"""Paired-bootstrap internal-validation engine (v6).

Protocol per cell (family, pathway, size, subsample_id):
1. Tune once on the development sample using 10-fold CV (prior-corrected Brier
   score); freeze hyperparameters for all bootstrap replicates of that sample.
2. For replicate r = 1..B (B=200 below full cohort, B=500 at full cohort):
   - Seed RNG solely from (MASTER_SEED, size, subsample_id, replicate) so all
     families and pathways share identical resamples within a sample.
   - Refit scaler -> sampler -> model on the bootstrap draw ONLY; OOB rows are
     never touched before prediction.
   - Record replicate-level OOB/apparent/test/optimism AUROC and OOB confusion
     counts (TP, FP, TN, FN) at thresholds 0.05, 0.10, and 0.15.
   - Retain OOB predictions in memory to compute pooled OOB calibration (O/E,
     slope, ICI via 5-knot RCS on logit) and prior-corrected sensitivity
     calibration (for data-level pathways and class_weight).
   - Store per-individual probabilities as float32 ONLY at landmark sizes
     (500, 2000, 12000, 40830), with columns prob_original, prob_1 .. prob_B.
"""

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

from . import config, io
from .data import get_development_sample
from .metrics import (
    auroc_safe,
    calibration_metrics,
    check_prediction_failure,
    cii_per_individual,
    classification_from_counts,
    confusion_counts_at_thresholds,
    mape_per_individual,
    prior_correct,
    prior_correct_by_weight,
    smd,
    thr_tag,
)
from .models import extract_effective_weight
from .tuning import tune_cell


def bootstrap_seed(
    size: int,
    subsample_id: int,
    replicate: int,
    master_seed: int = config.MASTER_SEED,
) -> int:
    """Deterministic seed depending ONLY on (master_seed, size, subsample_id,
    replicate) — never on family or pathway — guaranteeing paired draws."""
    seq = np.random.SeedSequence([master_seed, size, subsample_id, replicate])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def draw_bootstrap_indices(
    n: int,
    size: int,
    subsample_id: int,
    replicate: int,
    master_seed: int = config.MASTER_SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (draw_idx, in_bag_pos, oob_pos) for one paired bootstrap draw."""
    seed = bootstrap_seed(size, subsample_id, replicate, master_seed=master_seed)
    rng = np.random.default_rng(seed)
    draw_idx = rng.integers(0, n, size=n)
    in_bag_pos = np.unique(draw_idx)
    oob_pos = np.setdiff1d(np.arange(n), in_bag_pos, assume_unique=True)
    return draw_idx, in_bag_pos, oob_pos


def _refit_on(pipeline, X_boot, y_boot):
    """Refit cloned pipeline steps on a bootstrap sample, exposing the
    intermediate scaled/resampled frames."""
    scaler = clone(pipeline.named_steps["scaler"])
    X_scaled = scaler.fit_transform(X_boot)

    sampler = pipeline.named_steps.get("sampler")
    if sampler is not None:
        sampler = clone(sampler)
        X_res, y_res = sampler.fit_resample(X_scaled, y_boot)
    else:
        X_res, y_res = X_scaled, y_boot

    model = clone(pipeline.named_steps["model"])
    model.fit(X_res, y_res)
    return scaler, model, X_scaled, X_res, y_res


def _apply_prior_correction_oob(
    p_oob: np.ndarray,
    pathway: str,
    pi_resampled: float,
    pi_boot: float,
    effective_weight: float,
) -> np.ndarray | None:
    """Apply prior-probability correction for OOB sensitivity (§8.7).

    Applied only to the four data-level resampling pathways (SMOTE-NC, ADASYN,
    SMOTE-ENN, SMOTE-Tomek). Returns None for original, class_weight, and focal.
    """
    if pathway in config.PRIOR_CORRECTION_PATHWAYS and pathway in config.DATA_LEVEL_PATHWAYS:
        return prior_correct(p_oob, pi_resampled, pi_boot)
    return None


def _one_bootstrap(
    replicate: int,
    X: pd.DataFrame,
    y: pd.Series,
    best_pipeline,
    best_params: dict,
    family: str,
    pathway: str,
    size: int,
    subsample_id: int,
    is_data_level: bool,
    compute_rep_cal: bool,
):
    """One paired bootstrap replicate (1-based). Pure function of its inputs."""
    n = len(X)
    y_arr = np.asarray(y, dtype=np.int8)
    draw_idx, in_bag_pos, oob_pos = draw_bootstrap_indices(
        n, size, subsample_id, replicate
    )

    X_boot = X.iloc[draw_idx].reset_index(drop=True)
    y_boot = y.iloc[draw_idx].reset_index(drop=True)
    y_oob = y_arr[oob_pos]
    pi_boot = float(np.mean(y_boot))
    failures: list[dict] = []

    try:
        scaler, model, X_boot_scaled, X_res, y_res = _refit_on(
            best_pipeline, X_boot, y_boot
        )
        p_apparent = model.predict_proba(X_boot_scaled)[:, 1]
        p_test = model.predict_proba(scaler.transform(X))[:, 1]
    except Exception as exc:
        failures.append(
            {
                "family": family,
                "pathway": pathway,
                "size": int(size),
                "subsample_id": int(subsample_id),
                "replicate": int(replicate),
                "stage": "bootstrap",
                "reason": f"exception:{type(exc).__name__}: {exc}",
            }
        )
        nan_counts = confusion_counts_at_thresholds(y_oob, np.full(len(oob_pos), np.nan))
        metric_row = {
            "replicate": int(replicate),
            "oob_auroc": float("nan"),
            "apparent_auroc": float("nan"),
            "test_auroc": float("nan"),
            "optimism_auroc": float("nan"),
            **nan_counts,
            "in_bag_fraction": len(in_bag_pos) / n,
            "n_oob": int(len(oob_pos)),
            "pi_boot": pi_boot,
            "pi_resampled": float("nan"),
            "effective_weight": float("nan"),
            "failed": True,
        }
        if compute_rep_cal:
            for key in (
                "oob_oe_ratio",
                "oob_cal_slope",
                "oob_ici",
                "oob_oe_ratio_pc",
                "oob_cal_slope_pc",
                "oob_ici_pc",
            ):
                metric_row[key] = float("nan")
        return (
            metric_row,
            np.full(n, np.nan, dtype=np.float32),
            y_oob,
            np.full(len(oob_pos), np.nan, dtype=np.float32),
            None,
            None,
            failures,
        )

    fail_reason = check_prediction_failure(p_test)
    if fail_reason is not None:
        failures.append(
            {
                "family": family,
                "pathway": pathway,
                "size": int(size),
                "subsample_id": int(subsample_id),
                "replicate": int(replicate),
                "stage": "bootstrap",
                "reason": fail_reason,
            }
        )

    p_oob = p_test[oob_pos]
    apparent_auroc = auroc_safe(y_boot, p_apparent)
    test_auroc = auroc_safe(y_arr, p_test)
    optimism_auroc = (
        float(apparent_auroc - test_auroc)
        if np.isfinite(apparent_auroc) and np.isfinite(test_auroc)
        else float("nan")
    )
    oob_auroc = auroc_safe(y_oob, p_oob)

    counts = confusion_counts_at_thresholds(y_oob, p_oob)
    pi_resampled = float(np.mean(y_res))
    eff_weight = extract_effective_weight(family, pathway, best_params, y_boot)
    p_oob_pc = _apply_prior_correction_oob(
        p_oob, pathway, pi_resampled, pi_boot, eff_weight
    )

    metric_row = {
        "replicate": int(replicate),
        "oob_auroc": oob_auroc,
        "apparent_auroc": apparent_auroc,
        "test_auroc": test_auroc,
        "optimism_auroc": optimism_auroc,
        **counts,
        "in_bag_fraction": len(in_bag_pos) / n,
        "n_oob": int(len(oob_pos)),
        "pi_boot": pi_boot,
        "pi_resampled": pi_resampled,
        "effective_weight": eff_weight,
        "failed": fail_reason is not None,
    }

    if compute_rep_cal:
        raw_cal = calibration_metrics(y_oob, p_oob)
        metric_row["oob_oe_ratio"] = raw_cal["oe_ratio"]
        metric_row["oob_cal_slope"] = raw_cal["cal_slope"]
        metric_row["oob_ici"] = raw_cal["ici"]
        if p_oob_pc is not None:
            pc_cal = calibration_metrics(y_oob, p_oob_pc)
            metric_row["oob_oe_ratio_pc"] = pc_cal["oe_ratio"]
            metric_row["oob_cal_slope_pc"] = pc_cal["cal_slope"]
            metric_row["oob_ici_pc"] = pc_cal["ici"]
        else:
            metric_row["oob_oe_ratio_pc"] = float("nan")
            metric_row["oob_cal_slope_pc"] = float("nan")
            metric_row["oob_ici_pc"] = float("nan")

    smd_row = (
        {"replicate": int(replicate), **smd(X_boot_scaled, X_res[config.PREDICTORS])}
        if is_data_level
        else None
    )

    return (
        metric_row,
        p_test.astype(np.float32),
        y_oob.astype(np.int8),
        p_oob.astype(np.float32),
        p_oob_pc.astype(np.float32) if p_oob_pc is not None else None,
        smd_row,
        failures,
    )


def _summarize_window(
    k: int,
    boot_df: pd.DataFrame,
    apparent_dev_auroc: float,
    prob_dev: np.ndarray,
    prob_boot_mat: np.ndarray,
    y_oob_list: list[np.ndarray],
    p_oob_list: list[np.ndarray],
    p_oob_pc_list: list[np.ndarray | None],
    pathway: str,
    include_rep_sds: bool = False,
) -> dict:
    """Compute sample-level summary over the first k bootstrap replicates."""
    sub = boot_df.iloc[:k]
    oob_auroc = float(np.nanmean(sub["oob_auroc"]))
    mean_optimism = float(np.nanmean(sub["optimism_auroc"]))
    optcorr_auroc = (
        float(apparent_dev_auroc - mean_optimism)
        if np.isfinite(apparent_dev_auroc) and np.isfinite(mean_optimism)
        else float("nan")
    )

    # Pooled OOB calibration across valid replicates in 1..k
    y_pool_parts = []
    p_pool_parts = []
    p_pc_pool_parts = []
    has_pc = pathway in config.PRIOR_CORRECTION_PATHWAYS
    for idx in range(k):
        p_part = p_oob_list[idx]
        if p_part is None or not np.all(np.isfinite(p_part)):
            continue
        y_pool_parts.append(y_oob_list[idx])
        p_pool_parts.append(p_part)
        if has_pc and p_oob_pc_list[idx] is not None:
            p_pc_pool_parts.append(p_oob_pc_list[idx])

    if y_pool_parts:
        y_pool = np.concatenate(y_pool_parts)
        p_pool = np.concatenate(p_pool_parts)
        raw_cal = calibration_metrics(y_pool, p_pool)
        if has_pc and len(p_pc_pool_parts) == len(y_pool_parts):
            p_pc_pool = np.concatenate(p_pc_pool_parts)
            pc_cal = calibration_metrics(y_pool, p_pc_pool)
        else:
            pc_cal = {"oe_ratio": float("nan"), "cal_slope": float("nan"), "ici": float("nan")}
    else:
        raw_cal = {"oe_ratio": float("nan"), "cal_slope": float("nan"), "ici": float("nan")}
        pc_cal = {"oe_ratio": float("nan"), "cal_slope": float("nan"), "ici": float("nan")}

    # Pooled confusion-matrix classification metrics at each threshold
    cls_metrics: dict[str, float] = {}
    for thr in config.THRESHOLDS:
        tag = thr_tag(thr)
        tp = float(np.nansum(sub[f"tp_{tag}"]))
        fp = float(np.nansum(sub[f"fp_{tag}"]))
        tn = float(np.nansum(sub[f"tn_{tag}"]))
        fn = float(np.nansum(sub[f"fn_{tag}"]))
        c = classification_from_counts(tp, fp, tn, fn)
        cls_metrics[f"sens_{tag}"] = c["sensitivity"]
        cls_metrics[f"spec_{tag}"] = c["specificity"]
        cls_metrics[f"ppv_{tag}"] = c["ppv"]
        cls_metrics[f"npv_{tag}"] = c["npv"]
        cls_metrics[f"high_risk_oob_{tag}"] = c["high_risk_prop"]

    # Individual-level stability summaries (on development sample, first k reps)
    p_mat_k = prob_boot_mat[:, :k]
    mape = mape_per_individual(prob_dev, p_mat_k)
    stability: dict[str, float] = {"mape_mean": float(np.nanmean(mape))}
    for thr in config.THRESHOLDS:
        tag = thr_tag(thr)
        cii = cii_per_individual(prob_dev, p_mat_k, threshold=thr)
        stability[f"cii_{tag}_mean"] = float(np.nanmean(cii))
        stability[f"high_risk_orig_{tag}"] = float(np.mean(prob_dev >= thr))

    summary = {
        "n_replicates_used": int(k),
        "n_valid_replicates": int(np.sum(np.isfinite(sub["oob_auroc"]))),
        "apparent_dev_auroc": apparent_dev_auroc,
        "oob_auroc": oob_auroc,
        "optcorr_auroc": optcorr_auroc,
        "oe_ratio": raw_cal["oe_ratio"],
        "cal_slope": raw_cal["cal_slope"],
        "ici": raw_cal["ici"],
        "oe_ratio_pc": pc_cal["oe_ratio"],
        "cal_slope_pc": pc_cal["cal_slope"],
        "ici_pc": pc_cal["ici"],
        **cls_metrics,
        **stability,
    }

    if include_rep_sds:
        def _nanstd(arr):
            vals = np.asarray(arr, dtype=float)
            vals = vals[np.isfinite(vals)]
            return float(np.std(vals, ddof=1)) if len(vals) >= 2 else float("nan")

        summary["oob_auroc_boot_sd"] = _nanstd(sub["oob_auroc"])
        summary["optimism_auroc_boot_sd"] = _nanstd(sub["optimism_auroc"])
        for col in (
            "oob_oe_ratio",
            "oob_cal_slope",
            "oob_ici",
            "oob_oe_ratio_pc",
            "oob_cal_slope_pc",
            "oob_ici_pc",
        ):
            if col in sub.columns:
                summary[f"{col}_boot_sd"] = _nanstd(sub[col])

    return summary


def run_cell(
    family: str,
    pathway: str,
    size: int,
    subsample_id: int,
    n_bootstrap: int | None = None,
    verbose: bool = True,
    bootstrap_jobs: int = 1,
    tune_jobs: int = -1,
) -> None:
    """Tune, bootstrap, and persist one (family, pathway, size, subsample_id) cell."""
    t0 = time.time()
    n_boot = n_bootstrap if n_bootstrap is not None else config.n_bootstrap_for_size(size)
    n_reported = min(config.N_BOOTSTRAP_REPORTED, n_boot)
    is_full = size == config.FULL_SIZE
    is_landmark = size in config.LANDMARK_SIZES
    is_data_level = pathway in config.DATA_LEVEL_PATHWAYS

    X, y = get_development_sample(size, subsample_id)
    training_failures: list[dict] = []

    t_tune0 = time.time()
    best_pipeline, cv_results, best_params, diagnostics = tune_cell(
        family, pathway, X, y, n_jobs=tune_jobs
    )
    tuning_seconds = time.time() - t_tune0

    if verbose:
        print(
            f"  tuned ({tuning_seconds:.1f}s): {best_params} | "
            f"pi_res={diagnostics['pi_resampled']:.4f} "
            f"auc_sac={diagnostics['auc_sacrificed']:.4f}"
        )

    prob_dev = np.asarray(best_pipeline.predict_proba(X)[:, 1], dtype=np.float32)
    dev_fail = check_prediction_failure(prob_dev)
    if dev_fail is not None:
        training_failures.append(
            {
                "family": family,
                "pathway": pathway,
                "size": int(size),
                "subsample_id": int(subsample_id),
                "replicate": 0,
                "stage": "developed_model",
                "reason": dev_fail,
            }
        )
    apparent_dev_auroc = auroc_safe(y, prob_dev)

    t_boot0 = time.time()
    results = Parallel(n_jobs=bootstrap_jobs, verbose=0)(
        delayed(_one_bootstrap)(
            rep,
            X,
            y,
            best_pipeline,
            best_params,
            family,
            pathway,
            size,
            subsample_id,
            is_data_level,
            is_full,
        )
        for rep in range(1, n_boot + 1)
    )
    bootstrap_seconds = time.time() - t_boot0

    # Ensure strictly sorted by replicate 1..n_boot
    results.sort(key=lambda item: item[0]["replicate"])

    metric_rows = []
    prob_boot_cols = {}
    prob_boot_list = []
    y_oob_list = []
    p_oob_list = []
    p_oob_pc_list = []
    smd_rows = []

    for metric_row, p_test, y_oob, p_oob, p_oob_pc, smd_row, rep_fails in results:
        rep = metric_row["replicate"]
        metric_rows.append(metric_row)
        prob_boot_list.append(p_test)
        if is_landmark:
            prob_boot_cols[f"prob_{rep}"] = p_test
        y_oob_list.append(y_oob)
        p_oob_list.append(p_oob)
        p_oob_pc_list.append(p_oob_pc)
        if smd_row is not None:
            smd_rows.append(smd_row)
        if rep_fails:
            training_failures.extend(rep_fails)

    bootstrap_metrics = pd.DataFrame(metric_rows)
    prob_boot_mat = np.column_stack(prob_boot_list)  # (n, n_boot), float32

    cell_summary = _summarize_window(
        n_reported,
        bootstrap_metrics,
        apparent_dev_auroc,
        prob_dev,
        prob_boot_mat,
        y_oob_list,
        p_oob_list,
        p_oob_pc_list,
        pathway,
        include_rep_sds=is_full,
    )
    cell_summary_500 = None
    if is_full and n_boot > n_reported:
        cell_summary_500 = _summarize_window(
            n_boot,
            bootstrap_metrics,
            apparent_dev_auroc,
            prob_dev,
            prob_boot_mat,
            y_oob_list,
            p_oob_list,
            p_oob_pc_list,
            pathway,
            include_rep_sds=True,
        )

    probabilities = None
    if is_landmark:
        probabilities = pd.concat(
            [
                pd.DataFrame({"prob_original": prob_dev.astype(np.float32)}),
                pd.DataFrame(prob_boot_cols),
            ],
            axis=1,
        ).reset_index(drop=True)

    mean_in_bag = float(bootstrap_metrics["in_bag_fraction"].mean())
    io.save_cell(
        family,
        pathway,
        size,
        subsample_id,
        tuning_cv=cv_results,
        best_params=best_params,
        bootstrap_metrics=bootstrap_metrics,
        cell_summary=cell_summary,
        cell_summary_500=cell_summary_500,
        probabilities=probabilities,
        smd_bootstrap=pd.DataFrame(smd_rows) if smd_rows else None,
        training_failures=training_failures,
        runtime_seconds=time.time() - t0,
        tuning_seconds=tuning_seconds,
        bootstrap_seconds=bootstrap_seconds,
        diagnostics={
            **diagnostics,
            "apparent_roc_auc": (
                round(float(apparent_dev_auroc), 6)
                if np.isfinite(apparent_dev_auroc)
                else None
            ),
            "mean_in_bag_fraction": round(mean_in_bag, 6),
        },
    )
