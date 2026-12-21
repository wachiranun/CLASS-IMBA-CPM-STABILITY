"""Generate Supplementary Tables for Prior-Probability Correction sensitivity analysis.

Reads exports/sample_level_pc.csv, exports/replicate_pc_long.csv,
exports/overlap_summary.csv (and exports/sample_level.csv for the optional
paired PC-minus-Original stability comparison), and writes:
  - TABLES_DIR/prior_corrected/*.csv
  - TABLES_DIR/manuscript_tables_v3_prior_corrected.xlsx

Never modifies the primary workbook tables/manuscript_tables_v3.xlsx.

Pathways shown: ONLY the four data-level resampling pathways (SMOTE-NC,
ADASYN, SMOTE-ENN, SMOTE-Tomek). No correction (original), Class weighting,
and Focal loss are excluded.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imbstab import config  # noqa: E402
from imbstab.metrics import thr_tag  # noqa: E402
from scripts.make_tables import (  # noqa: E402
    ICI_NOTE,
    MODEL_ORDER,
    OVERLAP_NOTE,
    _build_metric_shell,
    _compute_classification_per_sample,
    _first_n_replicates,
    _load_overlap,
)

PC_DISPLAY_PATHWAYS = list(config.DATA_LEVEL_PATHWAYS)
PC_ROW_PAIRS = [
    (pw, fam)
    for pw in PC_DISPLAY_PATHWAYS
    for fam in MODEL_ORDER
    if (fam, pw) not in config.NA_CELLS
]

PC_NOTE = (
    "Prior-probability correction note (§8.7): Predicted probabilities for the "
    "four data-level resampling pathways (SMOTE-NC, ADASYN, SMOTE-ENN, "
    "SMOTE-Tomek) were recalibrated on the logit scale back to the source "
    "prevalence: logit(p') = logit(p) - logit(pi_resampled) + logit(pi_boot). "
    "No correction (original), Class weighting, and Focal loss are excluded."
)


def _paired_vs_original(
    pc_df: pd.DataFrame, orig_df: pd.DataFrame, col: str
) -> pd.DataFrame:
    """Compute paired (pathway_PC - Original) within (family, size, subsample_id)."""
    orig = orig_df[orig_df["pathway"] == "original"][
        ["family", "size", "subsample_id", col]
    ].rename(columns={col: "orig_val"})
    merged = pc_df.merge(
        orig, on=["family", "size", "subsample_id"], how="inner"
    )
    merged["delta"] = merged[col] - merged["orig_val"]
    return merged[["family", "pathway", "size", "subsample_id", "delta"]]


def main() -> int:
    samp_path = config.EXPORTS_DIR / "sample_level_pc.csv"
    rep_path = config.EXPORTS_DIR / "replicate_pc_long.csv"
    main_samp_path = config.EXPORTS_DIR / "sample_level.csv"
    if not samp_path.exists():
        print(
            f"Missing {samp_path} — run `python scripts/make_exports_pc.py` first."
        )
        return 1

    out_dir = config.TABLES_DIR / "prior_corrected"
    out_dir.mkdir(parents=True, exist_ok=True)
    overlap = _load_overlap()

    samp_df = pd.read_csv(samp_path)
    samp_df = samp_df[samp_df["pathway"].isin(PC_DISPLAY_PATHWAYS)].copy()
    present_sizes = sorted(int(s) for s in samp_df["size"].unique())
    landmark = [s for s in config.LANDMARK_SIZES if s in present_sizes]
    supp_sizes = [s for s in present_sizes if s not in config.LANDMARK_SIZES]

    sheets: dict[str, pd.DataFrame] = {}

    # 1. Calibration after prior correction — landmark sizes (4 data-level pathways)
    cal_lm_parts = []
    for metric, label, is_log, dig in [
        ("oe_ratio", "O/E ratio", True, 2),
        ("cal_slope", "Calibration slope", False, 2),
        ("ici", "ICI", False, 3),
    ]:
        t = _build_metric_shell(
            samp_df,
            metric,
            landmark,
            overlap,
            digits=dig,
            sd_digits=dig,
            log_scale=is_log,
            pairs=PC_ROW_PAIRS,
        )
        t.insert(0, "Metric", label)
        cal_lm_parts.append(t)
    sheets["TableS_PC_Cal_Landmark"] = pd.concat(cal_lm_parts, ignore_index=True)

    # 2. Calibration after prior correction — supplementary sizes (1000, 6000)
    if supp_sizes:
        cal_supp_parts = []
        for metric, label, is_log, dig in [
            ("oe_ratio", "O/E ratio", True, 2),
            ("cal_slope", "Calibration slope", False, 2),
            ("ici", "ICI", False, 3),
        ]:
            t = _build_metric_shell(
                samp_df,
                metric,
                supp_sizes,
                overlap,
                digits=dig,
                sd_digits=dig,
                log_scale=is_log,
                pairs=PC_ROW_PAIRS,
            )
            t.insert(0, "Metric", label)
            cal_supp_parts.append(t)
        sheets["TableS_PC_Cal_SuppSizes"] = pd.concat(
            cal_supp_parts, ignore_index=True
        )

    # 3. Paired Calibration Raw vs Prior-Corrected (PC - Raw)
    raw_vs_pc_parts = []
    diff_df = samp_df.copy()
    diff_df["d_oe_ratio"] = diff_df["oe_ratio"] - diff_df["oe_ratio_raw"]
    diff_df["d_cal_slope"] = diff_df["cal_slope"] - diff_df["cal_slope_raw"]
    diff_df["d_ici"] = diff_df["ici"] - diff_df["ici_raw"]
    for col, label, dig in [
        ("d_oe_ratio", "Δ O/E ratio (PC − Raw)", 2),
        ("d_cal_slope", "Δ Calibration slope (PC − Raw)", 3),
        ("d_ici", "Δ ICI (PC − Raw)", 3),
    ]:
        t = _build_metric_shell(
            diff_df,
            col,
            landmark,
            overlap,
            digits=dig,
            sd_digits=dig,
            pairs=PC_ROW_PAIRS,
            signed=True,
        )
        t.insert(0, "Metric", label)
        raw_vs_pc_parts.append(t)
    sheets["TableS_PC_Cal_Raw_vs_PC"] = pd.concat(
        raw_vs_pc_parts, ignore_index=True
    )

    # 4. OOB Classification after prior correction (landmark sizes, S5-S9 format)
    if rep_path.exists():
        rep_df = _first_n_replicates(
            pd.read_csv(rep_path), config.N_BOOTSTRAP_REPORTED
        )
        rep_df = rep_df[rep_df["pathway"].isin(PC_DISPLAY_PATHWAYS)].copy()
        cls_ps = _compute_classification_per_sample(rep_df)
        cls_specs = [
            ("TableS_PC_Sens", "sens"),
            ("TableS_PC_Spec", "spec"),
            ("TableS_PC_PPV", "ppv"),
            ("TableS_PC_NPV", "npv"),
            ("TableS_PC_HighRisk", "high"),
        ]
        for prefix, col_key in cls_specs:
            for thr in config.THRESHOLDS:
                tag = thr_tag(thr)
                sheets[f"{prefix}_{tag}"] = _build_metric_shell(
                    cls_ps,
                    f"{col_key}_{tag}",
                    landmark,
                    overlap,
                    mcse_col=f"{col_key}_{tag}_mcse",
                    digits=1,
                    sd_digits=1,
                    scale=100.0,
                    bounds=(0.0, 100.0),
                    pairs=PC_ROW_PAIRS,
                )

    # 5. Stability after prior correction (MAPE, CII at 0.05/0.10/0.15)
    if "mape_mean" in samp_df.columns:
        stab_parts = []
        for metric, label, dig in [
            ("mape_mean", "MAPE (prior-corrected)", 4),
            ("cii_005_mean", "CII 0.05 (prior-corrected)", 3),
            ("cii_010_mean", "CII 0.10 (prior-corrected)", 3),
            ("cii_015_mean", "CII 0.15 (prior-corrected)", 3),
        ]:
            t = _build_metric_shell(
                samp_df,
                metric,
                landmark,
                overlap,
                digits=dig,
                sd_digits=dig,
                pairs=PC_ROW_PAIRS,
            )
            t.insert(0, "Metric", label)
            stab_parts.append(t)
        sheets["TableS_PC_Stability"] = pd.concat(stab_parts, ignore_index=True)

        # 6a. Paired Stability change: PC − Raw (within each data-level pathway)
        if "mape_mean_raw" in samp_df.columns:
            stab_raw_parts = []
            sdiff = samp_df.copy()
            for metric, label, dig in [
                ("mape_mean", "Δ MAPE (PC − Raw)", 4),
                ("cii_005_mean", "Δ CII 0.05 (PC − Raw)", 3),
                ("cii_010_mean", "Δ CII 0.10 (PC − Raw)", 3),
                ("cii_015_mean", "Δ CII 0.15 (PC − Raw)", 3),
            ]:
                sdiff[f"d_{metric}"] = sdiff[metric] - sdiff[f"{metric}_raw"]
                t = _build_metric_shell(
                    sdiff,
                    f"d_{metric}",
                    landmark,
                    overlap,
                    digits=dig,
                    sd_digits=dig,
                    pairs=PC_ROW_PAIRS,
                    signed=True,
                )
                t.insert(0, "Metric", label)
                stab_raw_parts.append(t)
            sheets["TableS_PC_Stability_Raw_vs_PC"] = pd.concat(
                stab_raw_parts, ignore_index=True
            )

        # 6b. Paired Stability comparison: PC − Original (reads Original quietly from sample_level.csv)
        if main_samp_path.exists():
            orig_df = pd.read_csv(main_samp_path)
            if (orig_df["pathway"] == "original").any() and "mape_mean" in orig_df.columns:
                vs_orig_parts = []
                for metric, label, dig in [
                    ("mape_mean", "Δ MAPE (PC − Original)", 4),
                    ("cii_005_mean", "Δ CII 0.05 (PC − Original)", 3),
                    ("cii_010_mean", "Δ CII 0.10 (PC − Original)", 3),
                    ("cii_015_mean", "Δ CII 0.15 (PC − Original)", 3),
                ]:
                    d = _paired_vs_original(samp_df, orig_df, metric)
                    t = _build_metric_shell(
                        d,
                        "delta",
                        landmark,
                        overlap,
                        digits=dig,
                        sd_digits=dig,
                        pairs=PC_ROW_PAIRS,
                        signed=True,
                    )
                    t.insert(0, "Metric", label)
                    vs_orig_parts.append(t)
                sheets["TableS_PC_Stability_vs_Orig"] = pd.concat(
                    vs_orig_parts, ignore_index=True
                )

    # Write individual CSVs into tables/prior_corrected/
    for name, df in sheets.items():
        df.to_csv(out_dir / f"{name}.csv", index=False)

    # Write separate Excel workbook tables/manuscript_tables_v3_prior_corrected.xlsx
    xlsx_path = config.TABLES_DIR / "manuscript_tables_v3_prior_corrected.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            sheet_name = name[:31]
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            ws = writer.sheets[sheet_name]
            note_row = len(df) + 3
            ws.cell(row=note_row, column=1, value=PC_NOTE)
            ws.cell(row=note_row + 1, column=1, value=OVERLAP_NOTE)
            ws.cell(row=note_row + 2, column=1, value=ICI_NOTE)

    print(f"Wrote {len(sheets)} PC CSV tables in {out_dir} and {xlsx_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
