"""Build analysis exports from stored cell results (no recomputation, v6).

Produces all files required by analysis/make_figures.R (§9.9), hyperparameter
selection/stability tables (§6), training failures (§7), and the full-cohort
200-vs-500 comparison (§3, §10). Contains NO AUPRC metrics.

Outputs (EXPORTS_DIR, default exports/):
- replicate_long.csv
- sample_level.csv
- overlap_summary.csv
- subsample_manifest.csv
- stability_individual.parquet   (landmark sizes only)
- smd_long.csv                   (data-level pathways only)
- hyperparameter_selection.csv
- hyperparameter_stability.csv
- training_failures.csv
- full_cohort_200_vs_500.csv     (if n=40830 has >200 replicates stored)
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imbstab import config, io  # noqa: E402
from imbstab.metrics import cii_per_individual, mape_per_individual, thr_tag  # noqa: E402


def _boot_cols(df: pd.DataFrame, max_boot: int | None = None) -> list[str]:
    cols = [c for c in df.columns if c.startswith("prob_") and c != "prob_original"]
    cols.sort(key=lambda c: int(c.split("_", 1)[1]))
    if max_boot is not None:
        cols = cols[:max_boot]
    return cols


def export_replicate_long(cells: list[tuple]) -> pd.DataFrame:
    frames = []
    wanted_base = [
        "replicate",
        "oob_auroc",
        "apparent_auroc",
        "test_auroc",
        "optimism_auroc",
    ]
    thr_cols = [
        f"{p}_{thr_tag(thr)}"
        for thr in config.THRESHOLDS
        for p in ("tp", "fp", "tn", "fn")
    ]
    for family, pathway, size, sid in cells:
        df = io.load_bootstrap_metrics(family, pathway, size, sid)
        cols = [c for c in wanted_base + thr_cols if c in df.columns]
        part = df[cols].copy()
        part.insert(0, "family", family)
        part.insert(1, "pathway", pathway)
        part.insert(2, "size", int(size))
        part.insert(3, "subsample_id", int(sid))
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def export_sample_level(cells: list[tuple]) -> pd.DataFrame:
    rows = []
    for family, pathway, size, sid in cells:
        s = io.load_cell_summary(family, pathway, size, sid)
        row = {
            "family": family,
            "pathway": pathway,
            "size": int(size),
            "subsample_id": int(sid),
            "n_replicates_used": s.get("n_replicates_used"),
            "n_valid_replicates": s.get("n_valid_replicates"),
            "apparent_dev_auroc": s.get("apparent_dev_auroc"),
            "oob_auroc": s.get("oob_auroc"),
            "optcorr_auroc": s.get("optcorr_auroc"),
            "oe_ratio": s.get("oe_ratio"),
            "cal_slope": s.get("cal_slope"),
            "ici": s.get("ici"),
            "oe_ratio_pc": s.get("oe_ratio_pc"),
            "cal_slope_pc": s.get("cal_slope_pc"),
            "ici_pc": s.get("ici_pc"),
            "mape_mean": s.get("mape_mean"),
            "cii_005_mean": s.get("cii_005_mean"),
            "cii_010_mean": s.get("cii_010_mean"),
            "cii_015_mean": s.get("cii_015_mean"),
            "high_risk_orig_005": s.get("high_risk_orig_005"),
            "high_risk_orig_010": s.get("high_risk_orig_010"),
            "high_risk_orig_015": s.get("high_risk_orig_015"),
            "high_risk_oob_005": s.get("high_risk_oob_005"),
            "high_risk_oob_010": s.get("high_risk_oob_010"),
            "high_risk_oob_015": s.get("high_risk_oob_015"),
        }
        for key in (
            "oob_auroc_boot_sd",
            "optimism_auroc_boot_sd",
            "oob_oe_ratio_boot_sd",
            "oob_cal_slope_boot_sd",
            "oob_ici_boot_sd",
            "oob_oe_ratio_pc_boot_sd",
            "oob_cal_slope_pc_boot_sd",
            "oob_ici_pc_boot_sd",
        ):
            if key in s:
                row[key] = s[key]
        rows.append(row)
    return pd.DataFrame(rows)


def export_stability_individual(cells: list[tuple]) -> pd.DataFrame | None:
    frames = []
    for family, pathway, size, sid in cells:
        if size not in config.LANDMARK_SIZES:
            continue
        prob_path = io.cell_dir(family, pathway, size, sid) / "probabilities.parquet"
        if not prob_path.exists():
            continue
        probs = io.load_probabilities(family, pathway, size, sid)
        bcols = _boot_cols(probs, max_boot=config.N_BOOTSTRAP_REPORTED)
        p_orig = probs["prob_original"].to_numpy(dtype=np.float32)
        p_mat = probs[bcols].to_numpy(dtype=np.float32)
        frame = pd.DataFrame(
            {
                "family": family,
                "pathway": pathway,
                "size": np.int32(size),
                "subsample_id": np.int16(sid),
                "prob_original": p_orig,
                "mape": mape_per_individual(p_orig, p_mat).astype(np.float32),
                "cii_005": cii_per_individual(p_orig, p_mat, 0.05).astype(np.float32),
                "cii_010": cii_per_individual(p_orig, p_mat, 0.10).astype(np.float32),
                "cii_015": cii_per_individual(p_orig, p_mat, 0.15).astype(np.float32),
            }
        )
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else None


def export_smd_long(cells: list[tuple]) -> pd.DataFrame | None:
    frames = []
    for family, pathway, size, sid in cells:
        if pathway not in config.DATA_LEVEL_PATHWAYS:
            continue
        smd_path = io.cell_dir(family, pathway, size, sid) / "smd_bootstrap.parquet"
        if not smd_path.exists():
            continue
        df = io.load_smd(family, pathway, size, sid)
        long = df.melt(id_vars="replicate", var_name="predictor", value_name="smd")
        long.insert(0, "family", family)
        long.insert(1, "pathway", pathway)
        long.insert(2, "size", int(size))
        long.insert(3, "subsample_id", int(sid))
        frames.append(long)
    return pd.concat(frames, ignore_index=True) if frames else None


def _is_numeric_str(val: str) -> float | None:
    try:
        v = float(val)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def export_hyperparameters(cells: list[tuple]) -> tuple[pd.DataFrame, pd.DataFrame]:
    sel_rows = []
    for family, pathway, size, sid in cells:
        params = io.load_best_params(family, pathway, size, sid)
        manifest = io.load_manifest(family, pathway, size, sid)
        cv_score = manifest.get("best_cv_score")
        for k, v in sorted(params.items()):
            hp_name = k.split("__", 1)[1] if "__" in k else k
            sel_rows.append(
                {
                    "size": int(size),
                    "n": int(size),
                    "subsample_id": int(sid),
                    "family": family,
                    "pathway": pathway,
                    "hyperparameter": hp_name,
                    "selected_value": str(v),
                    "cv_score": cv_score,
                }
            )
    sel_df = pd.DataFrame(sel_rows)

    stab_rows = []
    if not sel_df.empty:
        grp_cols = ["size", "family", "pathway", "hyperparameter"]
        for (size, family, pathway, hp), g in sel_df.groupby(grp_cols, sort=True):
            vc = g["selected_value"].value_counts()
            modal_val = str(vc.index[0])
            modal_cnt = int(vc.iloc[0])
            nums = [
                x
                for x in (_is_numeric_str(v) for v in g["selected_value"].tolist())
                if x is not None
            ]
            # Only report numeric min/max if all values are numeric
            if len(nums) == len(g):
                min_v, max_v = float(min(nums)), float(max(nums))
            else:
                min_v, max_v = float("nan"), float("nan")
            stab_rows.append(
                {
                    "size": int(size),
                    "family": family,
                    "pathway": pathway,
                    "hyperparameter": hp,
                    "modal_value": modal_val,
                    "modal_count": modal_cnt,
                    "n_samples": int(len(g)),
                    "n_unique": int(g["selected_value"].nunique()),
                    "min_value": min_v,
                    "max_value": max_v,
                }
            )
    stab_df = pd.DataFrame(stab_rows)
    return sel_df, stab_df


def export_training_failures(cells: list[tuple]) -> pd.DataFrame:
    cols = ["family", "pathway", "size", "subsample_id", "replicate", "stage", "reason"]
    rows = []
    for family, pathway, size, sid in cells:
        rows.extend(io.load_training_failures(family, pathway, size, sid))
    return pd.DataFrame(rows, columns=cols)


def export_full_cohort_comparison(cells: list[tuple]) -> pd.DataFrame | None:
    metrics = [
        "oob_auroc",
        "optcorr_auroc",
        "oe_ratio",
        "cal_slope",
        "ici",
        "oe_ratio_pc",
        "cal_slope_pc",
        "ici_pc",
        "sens_005",
        "sens_010",
        "sens_015",
        "spec_005",
        "spec_010",
        "spec_015",
        "ppv_005",
        "ppv_010",
        "ppv_015",
        "npv_005",
        "npv_010",
        "npv_015",
        "high_risk_oob_005",
        "high_risk_oob_010",
        "high_risk_oob_015",
        "mape_mean",
        "cii_005_mean",
        "cii_010_mean",
        "cii_015_mean",
    ]
    rows = []
    for family, pathway, size, sid in cells:
        if size != config.FULL_SIZE:
            continue
        s500 = io.load_cell_summary_500(family, pathway, size, sid)
        if s500 is None:
            continue
        s200 = io.load_cell_summary(family, pathway, size, sid)
        for m in metrics:
            v200 = s200.get(m, float("nan"))
            v500 = s500.get(m, float("nan"))
            diff = (
                abs(float(v200) - float(v500))
                if v200 is not None
                and v500 is not None
                and np.isfinite(v200)
                and np.isfinite(v500)
                else float("nan")
            )
            rows.append(
                {
                    "family": family,
                    "pathway": pathway,
                    "metric": m,
                    "value_200": v200,
                    "value_500": v500,
                    "abs_diff": diff,
                }
            )
    return pd.DataFrame(rows) if rows else None


def main() -> int:
    config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cells = list(io.completed_cells())
    if not cells:
        print(f"No completed cells found under {config.RESULTS_DIR}.")
        return 1
    print(f"Exporting from {len(cells)} completed cells in {config.RESULTS_DIR}...")

    rep_df = export_replicate_long(cells)
    rep_df.to_csv(config.EXPORTS_DIR / "replicate_long.csv", index=False)
    print(f"  wrote replicate_long.csv ({len(rep_df):,} rows)")

    samp_df = export_sample_level(cells)
    samp_df.to_csv(config.EXPORTS_DIR / "sample_level.csv", index=False)
    print(f"  wrote sample_level.csv ({len(samp_df):,} rows)")

    for fname in ("overlap_summary.csv", "subsample_manifest.csv"):
        src = config.RESULTS_DIR / fname
        if src.exists():
            shutil.copy2(src, config.EXPORTS_DIR / fname)
            print(f"  copied {fname}")

    ind_df = export_stability_individual(cells)
    if ind_df is not None:
        ind_df.to_parquet(
            config.EXPORTS_DIR / "stability_individual.parquet", index=False
        )
        print(f"  wrote stability_individual.parquet ({len(ind_df):,} rows)")

    smd_df = export_smd_long(cells)
    if smd_df is not None:
        smd_df.to_csv(config.EXPORTS_DIR / "smd_long.csv", index=False)
        print(f"  wrote smd_long.csv ({len(smd_df):,} rows)")

    sel_df, stab_df = export_hyperparameters(cells)
    sel_df.to_csv(config.EXPORTS_DIR / "hyperparameter_selection.csv", index=False)
    stab_df.to_csv(config.EXPORTS_DIR / "hyperparameter_stability.csv", index=False)
    print(
        f"  wrote hyperparameter_selection.csv ({len(sel_df):,} rows) "
        f"and hyperparameter_stability.csv ({len(stab_df):,} rows)"
    )

    fail_df = export_training_failures(cells)
    fail_df.to_csv(config.EXPORTS_DIR / "training_failures.csv", index=False)
    print(f"  wrote training_failures.csv ({len(fail_df):,} rows)")

    cmp_df = export_full_cohort_comparison(cells)
    if cmp_df is not None:
        cmp_df.to_csv(config.EXPORTS_DIR / "full_cohort_200_vs_500.csv", index=False)
        print(f"  wrote full_cohort_200_vs_500.csv ({len(cmp_df):,} rows)")

    print(f"Done - exports written to {config.EXPORTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
