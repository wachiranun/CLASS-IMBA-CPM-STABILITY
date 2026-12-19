"""Generate publication tables matching Dummy Tables v3 and §10 post-run analysis.

Reads from EXPORTS_DIR (default: exports/) and writes:
- TABLES_DIR/*.csv
- TABLES_DIR/manuscript_tables_v3.xlsx (formatted multi-sheet workbook)

Implements §10 statistics exactly:
- Overlap-adjusted SD_adj = SD_obs / sqrt(1 - rho_bar) and
  SE = SD_adj * sqrt((1 + (S - 1) * rho_bar) / S)
- t-distribution intervals with df = S - 1 (19 when S = 20)
- Geometric mean & log-scale CI for O/E ratio
- Paired differences (pathway - original) within (size, subsample_id, replicate, family)
- Equivalence classification vs ±0.01 for OOB AUROC (E, W, B, inconclusive, †)
- Full cohort: bootstrap mean ± 1.96 * MCSE (B = 200 reported)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imbstab import config  # noqa: E402
from imbstab.metrics import classification_from_counts, thr_tag  # noqa: E402

PATHWAY_LABELS = {
    "original": "No correction (original)",
    "class_weight": "Class weighting",
    "focal": "Focal loss",
    "smotenc": "SMOTE-NC",
    "adasyn": "ADASYN",
    "smoteenn": "SMOTE-ENN",
    "smotetomek": "SMOTE-Tomek",
}
FAMILY_LABELS = {
    "lr": "LR",
    "rf": "RF",
    "xgb": "XGB",
    "mlp": "MLP",
}
MODEL_ORDER = ["lr", "rf", "xgb", "mlp"]
ROW_PAIRS = [
    (pw, fam)
    for pw in config.PATHWAYS
    for fam in MODEL_ORDER
    if (fam, pw) not in config.NA_CELLS
]
DELTA_PAIRS = [(pw, fam) for pw, fam in ROW_PAIRS if pw != "original"]

OVERLAP_NOTE = (
    "Overlap adjustment note (§10): SD_adj = SD_obs / sqrt(1 - rho_bar) and "
    "SE = SD_adj * sqrt((1 + (S - 1)*rho_bar)/S) are approximate formulas "
    "derived for mean-like statistics assuming pairwise correlation equals "
    "sample overlap and is constant across pairs; not validated directly for AUROC."
)
ICI_NOTE = (
    f"Calibration smoothing method (§8.3): {config.ICI_METHOD} "
    "(unpenalized logistic regression with 5-knot restricted cubic spline on "
    "logit(clip(p, 1e-6, 1-1e-6)))."
)


def _load_overlap() -> dict[int, float]:
    f = config.EXPORTS_DIR / "overlap_summary.csv"
    if not f.exists():
        return {}
    df = pd.read_csv(f)
    return {int(r["size"]): float(r["rho_bar"]) for _, r in df.iterrows()}


def _first_n_replicates(rep_df: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    return rep_df[rep_df["replicate"] <= n_boot].copy()


def _summarise_samples(
    vals: np.ndarray,
    rho: float = 0.0,
    log_scale: bool = False,
    bounds: tuple[float, float] | None = None,
    adjust_overlap: bool = True,
) -> dict[str, float]:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if log_scale:
        v = v[v > 0]
        v = np.log(v)
    s = len(v)
    if s == 0:
        return {
            "mean": np.nan, "sd_obs": np.nan, "sd_adj": np.nan,
            "lo95": np.nan, "hi95": np.nan, "lo90": np.nan, "hi90": np.nan,
            "n_samples": 0,
        }
    if s == 1:
        est = float(np.exp(v[0])) if log_scale else float(v[0])
        return {
            "mean": est, "sd_obs": np.nan, "sd_adj": np.nan,
            "lo95": np.nan, "hi95": np.nan, "lo90": np.nan, "hi90": np.nan,
            "n_samples": 1,
        }
    m = float(np.mean(v))
    sd_obs = float(np.std(v, ddof=1))
    r = rho if adjust_overlap else 0.0
    sd_adj = float(sd_obs / np.sqrt(1.0 - r)) if r < 1.0 else np.nan
    se = float(sd_adj * np.sqrt((1.0 + (s - 1) * r) / s))
    t95 = float(t_dist.ppf(0.975, df=s - 1))
    t90 = float(t_dist.ppf(0.95, df=s - 1))
    lo95, hi95 = m - t95 * se, m + t95 * se
    lo90, hi90 = m - t90 * se, m + t90 * se
    if log_scale:
        m = float(np.exp(m))
        lo95, hi95 = float(np.exp(lo95)), float(np.exp(hi95))
        lo90, hi90 = float(np.exp(lo90)), float(np.exp(hi90))
    if bounds is not None:
        lo95, hi95 = max(lo95, bounds[0]), min(hi95, bounds[1])
        lo90, hi90 = max(lo90, bounds[0]), min(hi90, bounds[1])
    return {
        "mean": m, "sd_obs": sd_obs, "sd_adj": sd_adj,
        "lo95": lo95, "hi95": hi95, "lo90": lo90, "hi90": hi90,
        "n_samples": s,
    }


def _mcse(vals: np.ndarray) -> float:
    v = np.asarray(vals, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return float("nan")
    return float(np.std(v, ddof=1) / np.sqrt(len(v)))


def _fmt_mean_ci(m, lo, hi, digits=3, signed=False, suffix="") -> str:
    if not np.isfinite(m):
        return "—"
    fmt = f"+.{digits}f" if signed else f".{digits}f"
    ms = f"{m:{fmt}}{suffix}"
    if np.isfinite(lo) and np.isfinite(hi):
        return f"{ms} ({lo:{fmt}}–{hi:{fmt}})"
    return ms


def _fmt_sd(sd, digits=3) -> str:
    return f"{sd:.{digits}f}" if np.isfinite(sd) else "—"


def _equiv_flag(lo90, hi90, lo95, hi95, margin=config.EQUIVALENCE_MARGIN) -> str:
    if not all(np.isfinite(x) for x in (lo90, hi90, lo95, hi95)):
        return ""
    if lo90 >= -margin and hi90 <= margin:
        return "E"
    if hi95 < -margin:
        return "W"
    if lo95 > margin:
        return "B"
    return ""


def _build_metric_shell(
    per_sample_df: pd.DataFrame,
    value_col: str,
    sizes: list[int],
    overlap: dict[int, float],
    *,
    mcse_col: str | None = None,
    digits: int = 3,
    sd_digits: int = 3,
    scale: float = 1.0,
    log_scale: bool = False,
    bounds: tuple[float, float] | None = None,
    adjust_overlap: bool = True,
    pairs: list[tuple[str, str]] = ROW_PAIRS,
    signed: bool = False,
    equiv_on_delta: bool = False,
) -> pd.DataFrame:
    rows = []
    for pw, fam in pairs:
        row: dict[str, object] = {
            "Pathway": PATHWAY_LABELS[pw],
            "Model": FAMILY_LABELS[fam],
        }
        for sz in sizes:
            sub = per_sample_df[
                (per_sample_df["pathway"] == pw)
                & (per_sample_df["family"] == fam)
                & (per_sample_df["size"] == sz)
            ]
            col_prefix = f"n={sz} (EPP {config.EPP[sz]:.1f})"
            if sz == config.FULL_SIZE:
                if len(sub) == 0:
                    row[f"{col_prefix} Mean (95% MCI)"] = "—"
                    continue
                val = float(sub[value_col].iloc[0]) * scale
                se = float(sub[mcse_col].iloc[0]) * scale if mcse_col and mcse_col in sub.columns else np.nan
                if np.isfinite(se):
                    lo, hi = val - 1.96 * se, val + 1.96 * se
                    if bounds is not None:
                        lo, hi = max(lo, bounds[0]), min(hi, bounds[1])
                else:
                    lo, hi = np.nan, np.nan
                suf = "†" if equiv_on_delta else ""
                row[f"{col_prefix} Mean (95% MCI)"] = _fmt_mean_ci(
                    val, lo, hi, digits=digits, signed=signed, suffix=suf
                )
            else:
                vals = sub[value_col].to_numpy(dtype=float) * scale
                rho = overlap.get(sz, 0.0)
                st = _summarise_samples(
                    vals, rho=rho, log_scale=log_scale,
                    bounds=bounds, adjust_overlap=adjust_overlap,
                )
                suf = (
                    _equiv_flag(st["lo90"], st["hi90"], st["lo95"], st["hi95"])
                    if equiv_on_delta
                    else ""
                )
                row[f"{col_prefix} Mean (95% CI)"] = _fmt_mean_ci(
                    st["mean"], st["lo95"], st["hi95"],
                    digits=digits, signed=signed, suffix=suf,
                )
                row[f"{col_prefix} SD"] = _fmt_sd(st["sd_adj"], digits=sd_digits)
        rows.append(row)
    return pd.DataFrame(rows)


def _compute_classification_per_sample(rep_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (fam, pw, sz, sid), g in rep_df.groupby(
        ["family", "pathway", "size", "subsample_id"], sort=False
    ):
        rec: dict[str, object] = {
            "family": fam, "pathway": pw, "size": int(sz), "subsample_id": int(sid)
        }
        for thr in config.THRESHOLDS:
            tag = thr_tag(thr)
            tp = g[f"tp_{tag}"].to_numpy(dtype=float)
            fp = g[f"fp_{tag}"].to_numpy(dtype=float)
            tn = g[f"tn_{tag}"].to_numpy(dtype=float)
            fn = g[f"fn_{tag}"].to_numpy(dtype=float)
            pooled = classification_from_counts(
                float(np.nansum(tp)), float(np.nansum(fp)),
                float(np.nansum(tn)), float(np.nansum(fn)),
            )
            rec[f"sens_{tag}"] = pooled["sensitivity"]
            rec[f"spec_{tag}"] = pooled["specificity"]
            rec[f"ppv_{tag}"] = pooled["ppv"]
            rec[f"npv_{tag}"] = pooled["npv"]
            rec[f"high_{tag}"] = pooled["high_risk_prop"]

            # Replicate-level MCSE (for full cohort 95% MCI)
            with np.errstate(divide="ignore", invalid="ignore"):
                rec[f"sens_{tag}_mcse"] = _mcse(tp / (tp + fn))
                rec[f"spec_{tag}_mcse"] = _mcse(tn / (tn + fp))
                rec[f"ppv_{tag}_mcse"] = _mcse(tp / (tp + fp))
                rec[f"npv_{tag}_mcse"] = _mcse(tn / (tn + fn))
                rec[f"high_{tag}_mcse"] = _mcse((tp + fp) / (tp + fp + tn + fn))
        rows.append(rec)
    return pd.DataFrame(rows)


def _compute_paired_deltas(rep_df: pd.DataFrame, col: str = "oob_auroc") -> tuple[pd.DataFrame, pd.DataFrame]:
    orig = rep_df[rep_df["pathway"] == "original"][
        ["family", "size", "subsample_id", "replicate", col]
    ].rename(columns={col: "orig_val"})
    merged = rep_df[rep_df["pathway"] != "original"].merge(
        orig, on=["family", "size", "subsample_id", "replicate"], how="inner"
    )
    merged["delta"] = merged[col] - merged["orig_val"]

    by_model = (
        merged.groupby(["family", "pathway", "size", "subsample_id"], as_index=False)
        .agg(delta=("delta", "mean"), mcse=("delta", lambda x: _mcse(x.to_numpy())))
    )
    # Equal-weight average across applicable model families within each (pathway, size, subsample_id)
    avg_rep = (
        merged.groupby(["pathway", "size", "subsample_id", "replicate"], as_index=False)
        .agg(delta=("delta", "mean"))
    )
    avg_fam = (
        avg_rep.groupby(["pathway", "size", "subsample_id"], as_index=False)
        .agg(delta=("delta", "mean"), mcse=("delta", lambda x: _mcse(x.to_numpy())))
    )
    return by_model, avg_fam


def _build_family_avg_table(
    avg_df: pd.DataFrame, sizes: list[int], overlap: dict[int, float]
) -> pd.DataFrame:
    rows = []
    for pw in config.PATHWAYS:
        if pw == "original":
            continue
        row: dict[str, object] = {"Pathway": PATHWAY_LABELS[pw]}
        for sz in sizes:
            sub = avg_df[(avg_df["pathway"] == pw) & (avg_df["size"] == sz)]
            col_prefix = f"n={sz} (EPP {config.EPP[sz]:.1f})"
            if sz == config.FULL_SIZE:
                if len(sub) == 0:
                    row[f"{col_prefix} Delta (95% MCI)"] = "—"
                    continue
                val = float(sub["delta"].iloc[0])
                se = float(sub["mcse"].iloc[0])
                lo = val - 1.96 * se if np.isfinite(se) else np.nan
                hi = val + 1.96 * se if np.isfinite(se) else np.nan
                row[f"{col_prefix} Delta (95% MCI)"] = _fmt_mean_ci(
                    val, lo, hi, digits=3, signed=True, suffix="†"
                )
            else:
                st = _summarise_samples(
                    sub["delta"].to_numpy(dtype=float), rho=overlap.get(sz, 0.0)
                )
                suf = _equiv_flag(st["lo90"], st["hi90"], st["lo95"], st["hi95"])
                row[f"{col_prefix} Delta (95% CI)"] = _fmt_mean_ci(
                    st["mean"], st["lo95"], st["hi95"],
                    digits=3, signed=True, suffix=suf,
                )
                row[f"{col_prefix} SD"] = _fmt_sd(st["sd_adj"], digits=4)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    rep_path = config.EXPORTS_DIR / "replicate_long.csv"
    samp_path = config.EXPORTS_DIR / "sample_level.csv"
    if not rep_path.exists() or not samp_path.exists():
        print("Missing exports/replicate_long.csv or exports/sample_level.csv — run make_exports.py first.")
        return 1

    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    overlap = _load_overlap()
    rep_df = _first_n_replicates(pd.read_csv(rep_path), config.N_BOOTSTRAP_REPORTED)
    samp_df = pd.read_csv(samp_path)

    present_sizes = sorted(int(s) for s in samp_df["size"].unique())
    landmark = [s for s in config.LANDMARK_SIZES if s in present_sizes]
    supp_sizes = [s for s in present_sizes if s not in config.LANDMARK_SIZES]

    # Per-sample OOB AUROC + MCSE
    oob_ps = (
        rep_df.groupby(["family", "pathway", "size", "subsample_id"], as_index=False)
        .agg(
            oob_auroc=("oob_auroc", "mean"),
            oob_mcse=("oob_auroc", lambda x: _mcse(x.to_numpy())),
            opt_mcse=("optimism_auroc", lambda x: _mcse(x.to_numpy())),
        )
    )
    opt_ps = samp_df[["family", "pathway", "size", "subsample_id", "optcorr_auroc"]].merge(
        oob_ps[["family", "pathway", "size", "subsample_id", "opt_mcse"]],
        on=["family", "pathway", "size", "subsample_id"],
        how="left",
    )

    cls_ps = _compute_classification_per_sample(rep_df)
    delta_model, delta_avg = _compute_paired_deltas(rep_df, "oob_auroc")

    sheets: dict[str, pd.DataFrame] = {}

    # Table 3: Out-of-bag AUROC (landmark sizes)
    sheets["Table3_OOB_AUROC"] = _build_metric_shell(
        oob_ps, "oob_auroc", landmark, overlap,
        mcse_col="oob_mcse", digits=3, sd_digits=3, bounds=(0.0, 1.0),
    )

    # Supplementary Table 3 (non-landmark sizes + unadjusted overlapping sizes)
    if supp_sizes:
        sheets["Table3_Supp_Sizes"] = _build_metric_shell(
            oob_ps, "oob_auroc", supp_sizes, overlap,
            mcse_col="oob_mcse", digits=3, sd_digits=3, bounds=(0.0, 1.0),
        )
    ov_sizes = [s for s in (6000, 12000) if s in present_sizes]
    if ov_sizes:
        sheets["Table3_Unadj_Overlap"] = _build_metric_shell(
            oob_ps, "oob_auroc", ov_sizes, overlap,
            digits=3, sd_digits=3, bounds=(0.0, 1.0), adjust_overlap=False,
        )

    # Table 4: Difference in OOB AUROC vs no correction
    sheets["Table4_Delta_OOB_AUROC"] = _build_metric_shell(
        delta_model, "delta", landmark, overlap,
        mcse_col="mcse", digits=3, sd_digits=4,
        pairs=DELTA_PAIRS, signed=True, equiv_on_delta=True,
    )
    sheets["Table4_Family_Averaged"] = _build_family_avg_table(
        delta_avg, present_sizes, overlap
    )

    # Optimism-corrected AUROC
    sheets["TableS_OptCorr_AUROC"] = _build_metric_shell(
        opt_ps, "optcorr_auroc", present_sizes, overlap,
        mcse_col="opt_mcse", digits=3, sd_digits=3, bounds=(0.0, 1.0),
    )

    # Supplementary Tables S5a-c .. S9a-c (classification metrics at 0.05, 0.10, 0.15)
    cls_specs = [
        ("TableS5", "sens", "Sensitivity"),
        ("TableS6", "spec", "Specificity"),
        ("TableS7", "ppv", "PPV"),
        ("TableS8", "npv", "NPV"),
        ("TableS9", "high", "HighRisk"),
    ]
    letters = ["a", "b", "c"]
    for prefix, col_key, label in cls_specs:
        for thr, letter in zip(config.THRESHOLDS, letters):
            tag = thr_tag(thr)
            sheets[f"{prefix}{letter}_{label}_{tag}"] = _build_metric_shell(
                cls_ps, f"{col_key}_{tag}", landmark, overlap,
                mcse_col=f"{col_key}_{tag}_mcse",
                digits=1, sd_digits=1, scale=100.0, bounds=(0.0, 100.0),
            )

    # Calibration tables (raw and prior-corrected sensitivity)
    cal_raw_parts = []
    cal_pc_parts = []
    for metric, label, is_log, dig in [
        ("oe_ratio", "O/E ratio", True, 2),
        ("cal_slope", "Calibration slope", False, 2),
        ("ici", "ICI", False, 3),
    ]:
        t_raw = _build_metric_shell(
            samp_df, metric, landmark, overlap,
            digits=dig, sd_digits=dig, log_scale=is_log,
        )
        t_raw.insert(0, "Metric", label)
        cal_raw_parts.append(t_raw)

        t_pc = _build_metric_shell(
            samp_df, f"{metric}_pc", landmark, overlap,
            digits=dig, sd_digits=dig, log_scale=is_log,
            pairs=[(pw, fam) for pw, fam in ROW_PAIRS if pw in config.PRIOR_CORRECTION_PATHWAYS],
        )
        t_pc.insert(0, "Metric", f"{label} (prior-corrected)")
        cal_pc_parts.append(t_pc)

    sheets["TableS_Calibration_Raw"] = pd.concat(cal_raw_parts, ignore_index=True)
    sheets["TableS_Calibration_PC"] = pd.concat(cal_pc_parts, ignore_index=True)

    # Stability summary table (MAPE, CII at 0.05/0.10/0.15)
    stab_parts = []
    for metric, label, dig in [
        ("mape_mean", "MAPE", 4),
        ("cii_005_mean", "CII (0.05)", 3),
        ("cii_010_mean", "CII (0.10)", 3),
        ("cii_015_mean", "CII (0.15)", 3),
    ]:
        t_st = _build_metric_shell(
            samp_df, metric, landmark, overlap, digits=dig, sd_digits=dig
        )
        t_st.insert(0, "Metric", label)
        stab_parts.append(t_st)
    sheets["TableS_Stability"] = pd.concat(stab_parts, ignore_index=True)

    # MCSE table (mean and max MCSE across samples)
    mcse_rows = (
        oob_ps.groupby(["size", "family", "pathway"], as_index=False)
        .agg(
            mean_oob_mcse=("oob_mcse", "mean"),
            max_oob_mcse=("oob_mcse", "max"),
        )
    )
    sheets["TableS_MCSE"] = mcse_rows

    # Hyperparameter stability
    hp_path = config.EXPORTS_DIR / "hyperparameter_stability.csv"
    if hp_path.exists():
        sheets["TableS_Hyperparam_Stability"] = pd.read_csv(hp_path)

    # Full-cohort 200 vs 500 comparison
    cmp_path = config.EXPORTS_DIR / "full_cohort_200_vs_500.csv"
    if cmp_path.exists():
        sheets["TableS_FullCohort_200vs500"] = pd.read_csv(cmp_path)

    # Write individual CSVs
    for name, df in sheets.items():
        df.to_csv(config.TABLES_DIR / f"{name}.csv", index=False)

    # Write multi-sheet Excel workbook
    xlsx_path = config.TABLES_DIR / "manuscript_tables_v3.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            sheet_name = name[:31]
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            ws = writer.sheets[sheet_name]
            note_row = len(df) + 3
            ws.cell(row=note_row, column=1, value=OVERLAP_NOTE)
            ws.cell(row=note_row + 1, column=1, value=ICI_NOTE)

    print(f"Wrote {len(sheets)} CSV tables and {xlsx_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
