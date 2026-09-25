"""Build analysis exports from stored cell results (no recomputation).

Outputs (exports/):
- discrimination_long.csv  : one row per (family, pathway, size, bootstrap);
  apparent/test/optimism/out-of-bag for every metric. Long format for
  mixed-model analysis (family, pathway, size as factors; bootstrap_id for
  pairing).
- estimator_comparison.csv : one row per cell; the optimism-corrected
  estimate next to the honest out-of-bag one, with the pre-specified
  divergence flag.
- stability_individual.csv : per-individual MAPE and CII per cell.
- stability_summary.csv    : per-cell summaries of MAPE/CII distributions.
- smd_long.csv             : per-bootstrap SMD per predictor (data-level cells).

Run any time; exports cover whichever cells are complete.
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imbstab import config, io  # noqa: E402
from imbstab.metrics import cii_per_individual, mape_per_individual  # noqa: E402

METRICS = ["roc_auc", "auprc", "f1", "precision", "recall", "specificity", "npv"]


def discrimination_long() -> pd.DataFrame:
    frames = []
    for family, pathway, size in io.completed_cells():
        df = io.load_bootstrap_metrics(family, pathway, size).copy()
        for m in METRICS:
            df[f"optimism_{m}"] = df[f"apparent_{m}"] - df[f"test_{m}"]
        df.insert(0, "family", family)
        df.insert(1, "pathway", pathway)
        df.insert(2, "size", size)
        df.insert(3, "epp", config.EPP[size])
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def estimator_comparison() -> pd.DataFrame:
    """Primary (optimism-corrected) against honest out-of-bag, per cell.

    Pre-specified reporting rule: the optimism-corrected estimate is primary
    and the out-of-bag estimate is a validity check. Where they diverge by
    more than config.OOB_DIVERGENCE_DELTA the divergence is a result, not a
    nuisance, and both estimates are reported for that stratum.

    corrected = apparent(developed model) - mean bootstrap optimism, the
    standard bootstrap optimism correction. Row -1 holds the developed
    model, so it is excluded from the bootstrap means.
    """
    rows = []
    for family, pathway, size in io.completed_cells():
        df = io.load_bootstrap_metrics(family, pathway, size)
        dev = df[df["bootstrap_id"] == -1].iloc[0]
        boot = df[df["bootstrap_id"] >= 0]

        manifest = json.loads(
            (io.cell_dir(family, pathway, size) / "manifest.json").read_text()
        )
        row = {
            "family": family,
            "pathway": pathway,
            "size": size,
            "epp": config.EPP[size],
            "apparent_roc_auc": dev["apparent_roc_auc"],
            "mean_in_bag_fraction": boot["in_bag_fraction"].mean(),
            "pi_original": manifest.get("pi_original"),
            "pi_resampled": manifest.get("pi_resampled"),
            "auc_sacrificed": manifest.get("auc_sacrificed"),
        }
        for m in METRICS:
            optimism = (boot[f"apparent_{m}"] - boot[f"test_{m}"]).mean()
            corrected = dev[f"apparent_{m}"] - optimism
            oob = boot[f"oob_{m}"].mean()
            row[f"corrected_{m}"] = corrected
            row[f"oob_{m}"] = oob
            row[f"divergence_{m}"] = corrected - oob
        row["diverges"] = bool(
            abs(row["divergence_roc_auc"]) > config.OOB_DIVERGENCE_DELTA
        )
        rows.append(row)
    return pd.DataFrame(rows)


def stability_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    individual_frames, summary_rows = [], []
    for family, pathway, size in io.completed_cells():
        probs = io.load_probabilities(family, pathway, size)
        n_boot = len([c for c in probs.columns if c.startswith("prob_") and c != "prob_original"])
        mape = mape_per_individual(probs, n_boot)
        cii = cii_per_individual(probs, n_boot)
        ind = pd.DataFrame(
            {
                "family": family,
                "pathway": pathway,
                "size": size,
                "epp": config.EPP[size],
                "prob_original": probs["prob_original"],
                "mape": mape,
                "cii": cii,
            }
        )
        individual_frames.append(ind)
        summary_rows.append(
            {
                "family": family,
                "pathway": pathway,
                "size": size,
                "epp": config.EPP[size],
                "mape_mean": mape.mean(),
                "mape_std": mape.std(),
                "mape_median": mape.median(),
                "mape_max": mape.max(),
                "cii_mean": cii.mean(),
                "cii_median": cii.median(),
                "cii_p95": cii.quantile(0.95),
                "cii_max": cii.max(),
            }
        )
    return (
        pd.concat(individual_frames, ignore_index=True),
        pd.DataFrame(summary_rows),
    )


def smd_long() -> pd.DataFrame:
    frames = []
    for family, pathway, size in io.completed_cells(pathways=config.DATA_LEVEL_PATHWAYS):
        df = io.load_smd(family, pathway, size)
        long = df.melt(id_vars="bootstrap_id", var_name="predictor", value_name="smd")
        long.insert(0, "family", family)
        long.insert(1, "pathway", pathway)
        long.insert(2, "size", size)
        long.insert(3, "epp", config.EPP[size])
        frames.append(long)
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    config.EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    n_cells = len(list(io.completed_cells()))
    if n_cells == 0:
        print("No completed cells found — run experiments first.")
        return 1
    print(f"Exporting from {n_cells} completed cells...")

    discrimination_long().to_csv(
        config.EXPORTS_DIR / "discrimination_long.csv", index=False
    )

    comparison = estimator_comparison()
    comparison.to_csv(config.EXPORTS_DIR / "estimator_comparison.csv", index=False)
    n_div = int(comparison["diverges"].sum())
    print(
        f"  estimator divergence (> {config.OOB_DIVERGENCE_DELTA} AUROC): "
        f"{n_div} of {len(comparison)} cells"
    )
    if n_div:
        worst = comparison.reindex(
            comparison["divergence_roc_auc"].abs().sort_values(ascending=False).index
        ).head(10)
        for _, r in worst.iterrows():
            print(
                f"    {r['family']}/{r['pathway']}/n{r['size']}: "
                f"corrected={r['corrected_roc_auc']:.3f} "
                f"oob={r['oob_roc_auc']:.3f} "
                f"diff={r['divergence_roc_auc']:+.3f}"
            )

    individual, summary = stability_tables()
    individual.to_csv(config.EXPORTS_DIR / "stability_individual.csv", index=False)
    summary.to_csv(config.EXPORTS_DIR / "stability_summary.csv", index=False)

    smd_cells = list(io.completed_cells(pathways=config.DATA_LEVEL_PATHWAYS))
    if smd_cells:
        smd_long().to_csv(config.EXPORTS_DIR / "smd_long.csv", index=False)

    print(f"Wrote exports to {config.EXPORTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
