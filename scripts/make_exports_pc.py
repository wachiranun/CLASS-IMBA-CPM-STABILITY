"""Offline prior-probability correction exports from stored results_v6/ (zero retraining).

Reconstructs prior-corrected probabilities, OOB threshold confusion counts, and
individual stability (MAPE, CII at 0.05/0.10/0.15) directly from stored
probabilities.parquet, bootstrap_metrics.parquet, manifest.json, and
best_params.json.

Included pathways (PC_DISPLAY_PATHWAYS):
  - original      (reference; unchanged, logit shift = 0)
  - class_weight  (logit shift = ln(effective_weight))
  - smotenc, adasyn, smoteenn, smotetomek (logit shift = logit(pi_res) - logit(pi_orig))
Focal loss (XGB only) is excluded because pure gamma-focal loss has no
prevalence-shift definition on the logit scale.

Outputs (EXPORTS_DIR, default exports/):
  - replicate_pc_long.csv          (landmark sizes; OOB TP/FP/TN/FN after PC)
  - sample_level_pc.csv            (all 6 sizes for calibration; landmark sizes for classification & stability)
  - stability_individual_pc.parquet (landmark sizes; prob_original, mape, cii_005, cii_010, cii_015 after PC)
  - pc_shifts.parquet              (landmark sizes; exact logit shifts for replicate 0..B, used by make_figures.R)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit, logit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imbstab import config, io  # noqa: E402
from imbstab.bootstrap import draw_bootstrap_indices  # noqa: E402
from imbstab.data import get_development_sample  # noqa: E402
from imbstab.metrics import (  # noqa: E402
    cii_per_individual,
    classification_from_counts,
    confusion_counts_at_thresholds,
    mape_per_individual,
    thr_tag,
)
from imbstab.models import extract_effective_weight  # noqa: E402

PC_DISPLAY_PATHWAYS = [
    "original",
    "class_weight",
    "smotenc",
    "adasyn",
    "smoteenn",
    "smotetomek",
]


def _compute_shift(
    pathway: str,
    pi_resampled: float,
    pi_base: float,
    effective_weight: float,
    eps: float = config.PRIOR_CORRECTION_EPS,
) -> float:
    """Return the logit shift subtracted from logit(p): logit(p') = logit(p) - shift."""
    if pathway == "original":
        return 0.0
    if pathway in config.DATA_LEVEL_PATHWAYS:
        if not (np.isfinite(pi_resampled) and np.isfinite(pi_base)):
            return float("nan")
        if pi_resampled == pi_base:
            return 0.0
        return float(
            logit(np.clip(pi_resampled, eps, 1.0 - eps))
            - logit(np.clip(pi_base, eps, 1.0 - eps))
        )
    if pathway == "class_weight":
        if not np.isfinite(effective_weight) or effective_weight <= 0.0:
            return float("nan")
        if effective_weight == 1.0:
            return 0.0
        return float(np.log(effective_weight))
    return float("nan")


def _apply_shift(
    p: np.ndarray, shift: float, eps: float = config.PRIOR_CORRECTION_EPS
) -> np.ndarray:
    p_arr = np.asarray(p, dtype=np.float64)
    if shift == 0.0:
        return p_arr
    if not np.isfinite(shift):
        return np.full_like(p_arr, np.nan)
    return expit(logit(np.clip(p_arr, eps, 1.0 - eps)) - shift)


def _boot_cols(df: pd.DataFrame, max_boot: int | None = None) -> list[str]:
    cols = [c for c in df.columns if c.startswith("prob_") and c != "prob_original"]
    cols.sort(key=lambda c: int(c.split("_", 1)[1]))
    if max_boot is not None:
        cols = cols[:max_boot]
    return cols


def _process_cell(family: str, pathway: str, size: int, sid: int):
    """Compute offline PC summaries, shifts, OOB counts, and individual stability for one cell."""
    s = io.load_cell_summary(family, pathway, size, sid)
    is_orig = pathway == "original"

    sample_row: dict[str, object] = {
        "family": family,
        "pathway": pathway,
        "size": int(size),
        "subsample_id": int(sid),
        "n_replicates_used": s.get("n_replicates_used"),
        # Prior-corrected OOB calibration (equals raw for original reference)
        "oe_ratio": s.get("oe_ratio") if is_orig else s.get("oe_ratio_pc"),
        "cal_slope": s.get("cal_slope") if is_orig else s.get("cal_slope_pc"),
        "ici": s.get("ici") if is_orig else s.get("ici_pc"),
        # Raw OOB calibration retained alongside for Raw-vs-PC comparison tables
        "oe_ratio_raw": s.get("oe_ratio"),
        "cal_slope_raw": s.get("cal_slope"),
        "ici_raw": s.get("ici"),
    }
    if size == config.FULL_SIZE:
        for base_k, pc_k in [
            ("oob_oe_ratio_boot_sd", "oob_oe_ratio_pc_boot_sd"),
            ("oob_cal_slope_boot_sd", "oob_cal_slope_pc_boot_sd"),
            ("oob_ici_boot_sd", "oob_ici_pc_boot_sd"),
        ]:
            sample_row[base_k] = s.get(base_k) if is_orig else s.get(pc_k)

    # Only landmark sizes store probabilities.parquet
    prob_path = io.cell_dir(family, pathway, size, sid) / "probabilities.parquet"
    if size not in config.LANDMARK_SIZES or not prob_path.exists():
        return sample_row, None, None, None

    _, y_series = get_development_sample(size, sid)
    y_arr = y_series.to_numpy(dtype=np.int8)
    n = len(y_arr)

    probs = io.load_probabilities(family, pathway, size, sid)
    boot_df = io.load_bootstrap_metrics(family, pathway, size, sid).sort_values("replicate")
    manifest = io.load_manifest(family, pathway, size, sid)
    best_params = io.load_best_params(family, pathway, size, sid)

    bcols = _boot_cols(probs, max_boot=config.N_BOOTSTRAP_REPORTED)
    n_rep = len(bcols)
    boot_sub = boot_df.iloc[:n_rep].reset_index(drop=True)

    # Developed-model shift (replicate 0)
    pi_orig_dev = float(manifest.get("pi_original", float(np.mean(y_arr))))
    pi_res_dev = float(manifest.get("pi_resampled", pi_orig_dev))
    w_dev = extract_effective_weight(family, pathway, best_params, y_series)
    dev_shift = _compute_shift(pathway, pi_res_dev, pi_orig_dev, w_dev)

    p_orig_raw = probs["prob_original"].to_numpy(dtype=np.float64)
    p_orig_pc = _apply_shift(p_orig_raw, dev_shift)

    shift_rows = [
        {
            "family": family,
            "pathway": pathway,
            "size": int(size),
            "subsample_id": int(sid),
            "replicate": 0,
            "shift": float(dev_shift),
        }
    ]

    rep_rows = []
    p_mat_pc = np.empty((n, n_rep), dtype=np.float32)

    for idx, col in enumerate(bcols):
        rep_id = int(col.split("_", 1)[1])
        brow = boot_sub.iloc[idx]
        pi_boot = float(brow["pi_boot"])
        pi_res = float(brow["pi_resampled"])
        eff_w = float(brow["effective_weight"])
        r_shift = _compute_shift(pathway, pi_res, pi_boot, eff_w)
        shift_rows.append(
            {
                "family": family,
                "pathway": pathway,
                "size": int(size),
                "subsample_id": int(sid),
                "replicate": rep_id,
                "shift": float(r_shift),
            }
        )

        p_raw = probs[col].to_numpy(dtype=np.float64)
        p_pc = _apply_shift(p_raw, r_shift)
        p_mat_pc[:, idx] = p_pc.astype(np.float32)

        # Deterministic OOB index reconstruction (identical to bootstrap.py)
        _, _, oob_pos = draw_bootstrap_indices(n, size, sid, rep_id)
        counts = confusion_counts_at_thresholds(y_arr[oob_pos], p_pc[oob_pos])
        rep_rows.append(
            {
                "family": family,
                "pathway": pathway,
                "size": int(size),
                "subsample_id": int(sid),
                "replicate": rep_id,
                **counts,
            }
        )

    rep_df = pd.DataFrame(rep_rows)

    # Pooled OOB classification metrics after PC
    for thr in config.THRESHOLDS:
        tag = thr_tag(thr)
        c = classification_from_counts(
            float(np.nansum(rep_df[f"tp_{tag}"])),
            float(np.nansum(rep_df[f"fp_{tag}"])),
            float(np.nansum(rep_df[f"tn_{tag}"])),
            float(np.nansum(rep_df[f"fn_{tag}"])),
        )
        sample_row[f"sens_{tag}"] = c["sensitivity"]
        sample_row[f"spec_{tag}"] = c["specificity"]
        sample_row[f"ppv_{tag}"] = c["ppv"]
        sample_row[f"npv_{tag}"] = c["npv"]
        sample_row[f"high_risk_oob_{tag}"] = c["high_risk_prop"]

    # Individual stability after PC
    mape = mape_per_individual(p_orig_pc, p_mat_pc)
    cii_005 = cii_per_individual(p_orig_pc, p_mat_pc, 0.05)
    cii_010 = cii_per_individual(p_orig_pc, p_mat_pc, 0.10)
    cii_015 = cii_per_individual(p_orig_pc, p_mat_pc, 0.15)

    sample_row["mape_mean"] = float(np.nanmean(mape))
    sample_row["cii_005_mean"] = float(np.nanmean(cii_005))
    sample_row["cii_010_mean"] = float(np.nanmean(cii_010))
    sample_row["cii_015_mean"] = float(np.nanmean(cii_015))
    sample_row["high_risk_orig_005"] = float(np.mean(p_orig_pc >= 0.05))
    sample_row["high_risk_orig_010"] = float(np.mean(p_orig_pc >= 0.10))
    sample_row["high_risk_orig_015"] = float(np.mean(p_orig_pc >= 0.15))

    ind_df = pd.DataFrame(
        {
            "family": family,
            "pathway": pathway,
            "size": np.int32(size),
            "subsample_id": np.int16(sid),
            "prob_original": p_orig_pc.astype(np.float32),
            "mape": mape.astype(np.float32),
            "cii_005": cii_005.astype(np.float32),
            "cii_010": cii_010.astype(np.float32),
            "cii_015": cii_015.astype(np.float32),
        }
    )

    return sample_row, rep_df, ind_df, pd.DataFrame(shift_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-jobs", type=int, default=4, help="parallel workers")
    args = parser.parse_args()

    config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cells = list(io.completed_cells(pathways=PC_DISPLAY_PATHWAYS))
    if not cells:
        print(f"No completed cells found under {config.RESULTS_DIR}.")
        return 1

    print(
        f"Computing offline prior-probability correction exports for "
        f"{len(cells)} cells (n_jobs={args.n_jobs})..."
    )
    results = Parallel(n_jobs=args.n_jobs, prefer="threads", verbose=0)(
        delayed(_process_cell)(fam, pw, sz, sid) for fam, pw, sz, sid in cells
    )

    sample_rows = []
    rep_frames = []
    ind_frames = []
    shift_frames = []
    for s_row, r_df, i_df, sh_df in results:
        sample_rows.append(s_row)
        if r_df is not None:
            rep_frames.append(r_df)
        if i_df is not None:
            ind_frames.append(i_df)
        if sh_df is not None:
            shift_frames.append(sh_df)

    samp_df = pd.DataFrame(sample_rows)
    samp_df.to_csv(config.EXPORTS_DIR / "sample_level_pc.csv", index=False)
    print(f"  wrote sample_level_pc.csv ({len(samp_df):,} rows)")

    if rep_frames:
        rep_df = pd.concat(rep_frames, ignore_index=True)
        rep_df.to_csv(config.EXPORTS_DIR / "replicate_pc_long.csv", index=False)
        print(f"  wrote replicate_pc_long.csv ({len(rep_df):,} rows)")

    if ind_frames:
        ind_df = pd.concat(ind_frames, ignore_index=True)
        ind_df.to_parquet(
            config.EXPORTS_DIR / "stability_individual_pc.parquet", index=False
        )
        print(f"  wrote stability_individual_pc.parquet ({len(ind_df):,} rows)")

    if shift_frames:
        shift_df = pd.concat(shift_frames, ignore_index=True)
        shift_df["size"] = shift_df["size"].astype(np.int32)
        shift_df["subsample_id"] = shift_df["subsample_id"].astype(np.int16)
        shift_df["replicate"] = shift_df["replicate"].astype(np.int16)
        shift_df["shift"] = shift_df["shift"].astype(np.float32)
        shift_df.to_parquet(config.EXPORTS_DIR / "pc_shifts.parquet", index=False)
        print(f"  wrote pc_shifts.parquet ({len(shift_df):,} rows)")

    print(f"Done - prior-corrected exports written to {config.EXPORTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
