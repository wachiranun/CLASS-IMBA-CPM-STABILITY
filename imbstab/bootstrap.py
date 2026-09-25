"""The paired-bootstrap internal-validation engine (one cell at a time).

Protocol per cell (family, pathway, size):

1. Tune once on the development sample (tuning.py); hyperparameters are then
   FROZEN for the 500 bootstraps (the re-tuning sensitivity analysis lives in
   scripts/run_sensitivity.py).
2. For bootstrap i (seeded RANDOM_STATE + i, identical draws in every cell):
   draw a resample of the development sample, refit scaler -> sampler -> model
   on it, then record:
   - apparent metrics: bootstrap model evaluated on its own (raw, imbalanced)
     bootstrap sample;
   - test metrics: bootstrap model evaluated on the development sample;
   - out-of-bag metrics: bootstrap model evaluated on the ~36.8% of the
     development sample the draw never selected;
   - the test probability vector (for stability/MAPE/CII/calibration);
   - the prevalence of the resampled training data, which is what makes the
     prior correction reconstructible offline;
   - SMD between the resampled data and its source bootstrap sample
     (data-level pathways only, computed in scaled space — affine-invariant).

Bootstrap row -1 holds the developed model itself (apparent == test by
construction: the developed model evaluated on the development sample); it has
no out-of-bag set, so its oob_* fields are NaN.
"""

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone

from . import config, io
from .data import get_development_sample
from .metrics import (
    discrimination_metrics,
    smd,
    undefined_discrimination_metrics,
)
from .tuning import tune_cell


def _refit_on(pipeline, X_boot, y_boot):
    """Refit cloned pipeline steps on a bootstrap sample, exposing the
    intermediate resampled data (needed for SMD and for the resampled
    prevalence)."""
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


def _one_bootstrap(i, data, X, y, best_pipeline, is_data_level):
    """One paired bootstrap iteration (seeded RANDOM_STATE + i). Pure function
    of its inputs, so iterations can run in parallel workers."""
    drawn = data.sample(
        n=len(data), replace=True, random_state=config.RANDOM_STATE + i
    )
    # `data` carries a 0..n-1 RangeIndex (reset in run_cell), so the draw's
    # index values ARE the row positions this replicate trained on — no label
    # lookup, and no uniqueness assumption about the GUSTO row labels the
    # development sample would otherwise carry.
    #
    # Resetting the index does NOT change which rows are drawn: pandas'
    # NDFrame.sample picks positions with rs.choice(len(obj), ...) and then
    # takes them, so index labels play no part. That matters, because the
    # paired design rests on data.sample(..., random_state=RANDOM_STATE + i)
    # delegating to RandomState(1234 + i).choice(...). Swapping in a
    # default_rng would silently change the draws and break pairing across
    # cells.
    in_bag_pos = np.unique(drawn.index.to_numpy())
    oob_pos = np.setdiff1d(np.arange(len(data)), in_bag_pos)

    sample = drawn.reset_index(drop=True)
    X_boot = sample[config.PREDICTORS]
    y_boot = sample[config.OUTCOME]

    scaler, model, X_boot_scaled, X_res, y_res = _refit_on(
        best_pipeline, X_boot, y_boot
    )

    p_apparent = model.predict_proba(X_boot_scaled)[:, 1]
    p_test = model.predict_proba(scaler.transform(X))[:, 1]

    # An interpolating model scores ~1.0 on the rows it memorised; the test
    # metric pools those with the rest, so optimism (apparent - test) cannot
    # see the memorisation. The out-of-bag rows can.
    y_oob = np.asarray(y)[oob_pos]
    oob_metrics = (
        discrimination_metrics(y_oob, p_test[oob_pos])
        if len(oob_pos) > 0 and 0 < y_oob.sum() < len(y_oob)
        else undefined_discrimination_metrics()
    )

    metric_row = {
        "bootstrap_id": i,
        **{
            f"apparent_{k}": v
            for k, v in discrimination_metrics(y_boot, p_apparent).items()
        },
        **{
            f"test_{k}": v
            for k, v in discrimination_metrics(y, p_test).items()
        },
        **{f"oob_{k}": v for k, v in oob_metrics.items()},
        # Expect ~0.632 in every cell; a free per-replicate self-check that
        # the index reconstruction above is right.
        "in_bag_fraction": len(in_bag_pos) / len(data),
        "n_oob": int(len(oob_pos)),
        # Prevalence of the data this replicate's model was actually fit on.
        # Stored probabilities stay raw, so this is what makes the
        # prior-corrected view reconstructible offline without refitting
        # anything and without doubling probabilities.parquet.
        "pi_resampled": float(np.mean(y_res)),
    }
    smd_row = (
        {"bootstrap_id": i, **smd(X_boot_scaled, X_res[config.PREDICTORS])}
        if is_data_level
        else None
    )
    return metric_row, p_test, smd_row


def run_cell(
    family: str,
    pathway: str,
    size: int,
    n_bootstrap: int = config.N_BOOTSTRAP,
    verbose: bool = True,
    bootstrap_jobs: int = 1,
) -> None:
    """Tune, bootstrap, and persist one cell.

    bootstrap_jobs > 1 runs the (independent, deterministically seeded)
    bootstrap iterations in parallel workers — results are identical to the
    serial run. Keep it at 1 unless the node has cores to spare beyond the
    grid search (which always uses all cores).
    """
    t0 = time.time()
    X, y = get_development_sample(size)
    # Positional index, so a bootstrap draw's index values are directly the
    # row positions it trained on (see _one_bootstrap). X and y keep their
    # original labels — probabilities.parquet is still written against those.
    data = pd.concat([X, y], axis=1).reset_index(drop=True)

    best_pipeline, cv_results, best_params, diagnostics = tune_cell(
        family, pathway, X, y
    )
    if verbose:
        print(f"  tuned: {best_params}")
        print(
            f"  pi_resampled={diagnostics['pi_resampled']:.4f} "
            f"auc_sacrificed={diagnostics['auc_sacrificed']:.4f}"
        )

    prob_dev = best_pipeline.predict_proba(X)[:, 1]
    dev_metrics = discrimination_metrics(y, prob_dev)
    metric_rows = [
        {
            "bootstrap_id": -1,
            **{f"apparent_{k}": v for k, v in dev_metrics.items()},
            **{f"test_{k}": v for k, v in dev_metrics.items()},
            # The developed model has no out-of-bag set: it saw every row.
            **{
                f"oob_{k}": v
                for k, v in undefined_discrimination_metrics().items()
            },
            "in_bag_fraction": 1.0,
            "n_oob": 0,
            "pi_resampled": diagnostics["pi_resampled"],
        }
    ]
    is_data_level = pathway in config.DATA_LEVEL_PATHWAYS

    results = Parallel(n_jobs=bootstrap_jobs, verbose=5 if verbose else 0)(
        delayed(_one_bootstrap)(i, data, X, y, best_pipeline, is_data_level)
        for i in range(n_bootstrap)
    )

    boot_probs = {}
    smd_rows = []
    for metric_row, p_test, smd_row in results:
        metric_rows.append(metric_row)
        boot_probs[f"prob_{metric_row['bootstrap_id']}"] = p_test
        if smd_row is not None:
            smd_rows.append(smd_row)

    probabilities = pd.concat(
        [
            pd.DataFrame({"prob_original": prob_dev}, index=X.index),
            pd.DataFrame(boot_probs, index=X.index),
        ],
        axis=1,
    )
    bootstrap_metrics = pd.DataFrame(metric_rows)
    io.save_cell(
        family,
        pathway,
        size,
        tuning_cv=cv_results,
        best_params=best_params,
        bootstrap_metrics=bootstrap_metrics,
        probabilities=probabilities,
        smd_bootstrap=pd.DataFrame(smd_rows) if smd_rows else None,
        runtime_seconds=time.time() - t0,
        diagnostics={
            **diagnostics,
            # Apparent AUROC of the developed model. 1.000 means an
            # interpolating fit, for which optimism correction is not valid;
            # scripts/check_manifests.py flags it.
            "apparent_roc_auc": round(float(dev_metrics["roc_auc"]), 6),
            "mean_in_bag_fraction": round(
                float(bootstrap_metrics["in_bag_fraction"].iloc[1:].mean()), 6
            ),
        },
    )
