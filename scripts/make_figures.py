"""Build manuscript figures from stored cell results (no recomputation).

Figures (figures/):
- discrimination_trends.png : rows = model families, cols = apparent/test/
  optimism x AUROC/AUPRC; mean with 95% CI band vs sample size,
  colored by pathway (extended Figure 3).
- calibration_{family}.png  : calibration stability grids, rows = pathway
  contrast, cols = landmark sizes (extended Figure 4, one file per family).
  The XGB grids carry a 5th row, focal loss, which is N/A for other families.
- stability_{family}.png    : prediction stability scatter grids
  (extended Figure 5, one file per family).
- mape_{family}.png / cii_{family}.png : MAPE and CII grids (appendix).
- smd_comparisons.png       : mean SMD with 95% CI per predictor across sizes
  and data-level pathways (extended Figure 2; family-independent, taken from
  the 'lr' cells since resampling is identical across families).

Usage: python scripts/make_figures.py [--which all|discrimination|calibration|
       stability|mape|cii|smd] [--families lr rf mlp xgb]
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imbstab import config, io  # noqa: E402
from imbstab.metrics import cii_per_individual, mape_per_individual  # noqa: E402

sns.set_theme(style="whitegrid")

PATHWAY_LABELS = {
    "original": "Original (no correction)",
    "class_weight": "Class weight",
    "focal": "Focal loss",
    "smotenc": "SMOTENC",
    "adasyn": "ADASYN",
    "smoteenn": "SMOTEENN",
    "smotetomek": "SMOTETomek",
}
PATHWAY_COLORS = {
    "original": "#4C4C4C",
    "class_weight": "#2E7D32",
    "focal": "#7B1FA2",
    "smotenc": "#BBE0EF",
    "adasyn": "#161E54",
    "smoteenn": "#F16D34",
    "smotetomek": "#FF986A",
}
FAMILY_LABELS = {
    "lr": "Penalized LR",
    "rf": "Random Forest",
    "mlp": "MLP",
    "xgb": "XGBoost",
}
PREDICTOR_LABELS = {
    "age": "Age", "ste": "ST elevation on ECG", "htn": "Hypertension",
    "sex": "Sex", "hyp": "Hypotension", "hrt": "Tachycardia",
    "pmi": "Previous MI", "sysbp": "Systolic blood pressure",
}
# X-axis tick thinning for the discrimination figure. On the log scale the
# seven sizes from 6000 up occupy the same axis width as the four below 3000,
# so labelling all eleven collides at the top end. These three are plotted and
# joined by the trend lines exactly like every other size; only their tick
# labels are suppressed.
UNLABELLED_SIZES = {8000, 16000, 32000}

# Main-text pathway contrast for calibration/stability grids
CONTRAST_PATHWAYS = ["original", "class_weight", "smotenc", "smoteenn"]
# Family-specific extra rows appended after the shared contrast. focal is an
# XGB-only pathway, so it becomes a 5th row in the XGB grids rather than an
# all-"N/A" row in the other three families' figures.
EXTRA_CONTRAST_PATHWAYS = {"xgb": ["focal"]}
N_BOOT_COLS = lambda df: [c for c in df.columns if c.startswith("prob_") and c != "prob_original"]  # noqa: E731


def contrast_pathways(family: str) -> list:
    """Pathway rows for this family's calibration/stability/mape/cii grid."""
    return CONTRAST_PATHWAYS + EXTRA_CONTRAST_PATHWAYS.get(family, [])


def _boot_count(probs: pd.DataFrame) -> int:
    return len(N_BOOT_COLS(probs))


def fig_discrimination(families):
    panels = [
        ("apparent_roc_auc", "Apparent AUROC"),
        ("apparent_auprc", "Apparent AUPRC"),
        ("test_roc_auc", "Test AUROC"),
        ("test_auprc", "Test AUPRC"),
        ("optimism_roc_auc", "AUROC optimism"),
        ("optimism_auprc", "AUPRC optimism"),
    ]
    rows = []
    for family, pathway, size in io.completed_cells(families=families):
        df = io.load_bootstrap_metrics(family, pathway, size)
        boot = df[df["bootstrap_id"] >= 0].copy()
        boot["optimism_roc_auc"] = boot["apparent_roc_auc"] - boot["test_roc_auc"]
        boot["optimism_auprc"] = boot["apparent_auprc"] - boot["test_auprc"]
        for col, _ in panels:
            # Centre and band: mean over the bootstrap replicates
            # with the 2.5-97.5th percentile interval of the same replicates.
            # Nonparametric, so the band cannot leave [0, 1] on the AUROC and
            # AUPRC panels and stays honest where small-n AUPRC is skewed.
            q = boot[col].quantile([0.025, 0.975])
            rows.append(
                {"family": family, "pathway": pathway, "size": size,
                 "panel": col, "ci_lo": q[0.025], "mean": boot[col].mean(),
                 "ci_hi": q[0.975]}
            )
    if not rows:
        print("discrimination: no completed cells for requested families")
        return
    data = pd.DataFrame(rows)
    present = [f for f in config.FAMILIES if f in data["family"].unique()]

    # Shared y-limits per underlying quantity, common across ALL families and
    # pathways, so the same metric is directly comparable between models:
    # AUROC panels (apparent+test) share one scale, AUPRC panels share one,
    # and each optimism panel gets its own (they are differences). Limits
    # follow the 95% band, so nothing is clipped at the panel edge.
    panel_group = {
        "apparent_roc_auc": "auroc", "test_roc_auc": "auroc",
        "apparent_auprc": "auprc", "test_auprc": "auprc",
        "optimism_roc_auc": "opt_auroc", "optimism_auprc": "opt_auprc",
    }
    group_limits = {}
    for group in set(panel_group.values()):
        cols = [c for c, g in panel_group.items() if g == group]
        sub = data[data["panel"].isin(cols)]
        lo, hi = sub["ci_lo"].min(), sub["ci_hi"].max()
        pad = 0.05 * (hi - lo) or 0.01
        group_limits[group] = (lo - pad, hi + pad)

    fig, axes = plt.subplots(
        len(present), len(panels),
        figsize=(4 * len(panels), 3.2 * len(present)),
        squeeze=False, sharex=True,
    )
    for r, family in enumerate(present):
        for c, (col, title) in enumerate(panels):
            ax = axes[r][c]
            sub = data[(data["family"] == family) & (data["panel"] == col)]
            for pathway in config.PATHWAYS:
                s = sub[sub["pathway"] == pathway].sort_values("size")
                if s.empty:
                    continue
                color = PATHWAY_COLORS[pathway]
                ax.plot(s["size"], s["mean"], color=color, marker="o",
                        markersize=3, linewidth=1.2, label=PATHWAY_LABELS[pathway])
                ax.fill_between(s["size"], s["ci_lo"], s["ci_hi"], color=color, alpha=0.15)
            ax.set_ylim(*group_limits[panel_group[col]])
            ax.set_xscale("log")
            x_breaks = [n for n in config.SAMPLE_SIZES
                        if n not in UNLABELLED_SIZES]
            ax.set_xticks(x_breaks)
            ax.set_xticklabels(
                [f"{n}\n({config.EPP[n]})" for n in x_breaks],
                rotation=90, fontsize=6,
            )
            ax.minorticks_off()
            if r == 0:
                ax.set_title(title, fontsize=10)
            if c == 0:
                ax.set_ylabel(FAMILY_LABELS[family], fontsize=10)
            if r == len(present) - 1:
                ax.set_xlabel("Sample size (EPP)", fontsize=9)
    # Collect legend entries across all rows: XGB-only pathways (focal) never
    # appear in the first row's axes.
    by_label = {}
    for row in axes:
        h, l = row[0].get_legend_handles_labels()
        by_label.update(dict(zip(l, h)))
    labels = [PATHWAY_LABELS[p] for p in config.PATHWAYS
              if PATHWAY_LABELS[p] in by_label]
    fig.legend([by_label[l] for l in labels], labels, loc="lower center",
               ncol=len(labels), frameon=False, fontsize=9)
    fig.suptitle("Discrimination performance (mean with 95% CI band) "
                 "across sample sizes, pathways, and model families", y=1.0)
    fig.tight_layout(rect=[0, 0.04, 1, 0.98])
    _save(fig, "discrimination_trends")


def fig_calibration(family):
    pathways = contrast_pathways(family)
    fig, axes = _grid(len(pathways), len(config.LANDMARK_SIZES))
    for r, pathway in enumerate(pathways):
        for c, size in enumerate(config.LANDMARK_SIZES):
            ax = axes[r][c]
            _style_calibration_ax(ax, r, c, pathway, size)
            if (family, pathway) in config.NA_CELLS or not io.is_complete(family, pathway, size):
                _mark_unavailable(ax, family, pathway)
                continue
            probs = io.load_probabilities(family, pathway, size)
            _, y = _dev_sample(size)
            color = PATHWAY_COLORS[pathway]
            for col in N_BOOT_COLS(probs):
                try:
                    pt, pp = calibration_curve(
                        y, probs[col], n_bins=config.CALIBRATION_BINS
                    )
                    ax.plot(pp, pt, color=color, alpha=0.15, linewidth=0.4)
                except ValueError:
                    continue
            pt, pp = calibration_curve(
                y, probs["prob_original"], n_bins=config.CALIBRATION_BINS
            )
            ax.plot(pp, pt, color=color, linewidth=1.3)
            ax.plot([0, 1], [0, 1], linestyle="--", color="#D76C82", linewidth=1)
    fig.suptitle(
        f"Calibration stability — {FAMILY_LABELS[family]} "
        f"(bold: developed model; light: {config.N_BOOTSTRAP} bootstrap models)"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, f"calibration_{family}")


def fig_stability(family, max_points=500):
    rng = np.random.default_rng(config.RANDOM_STATE)
    pathways = contrast_pathways(family)
    fig, axes = _grid(len(pathways), len(config.LANDMARK_SIZES))
    for r, pathway in enumerate(pathways):
        for c, size in enumerate(config.LANDMARK_SIZES):
            ax = axes[r][c]
            _style_square_ax(ax, r, c, pathway, size,
                             "Developed-model risk", "Bootstrap-model risk")
            if (family, pathway) in config.NA_CELLS or not io.is_complete(family, pathway, size):
                _mark_unavailable(ax, family, pathway)
                continue
            probs = io.load_probabilities(family, pathway, size)
            if len(probs) > max_points:
                probs = probs.iloc[
                    rng.choice(len(probs), max_points, replace=False)
                ]
            boot_cols = N_BOOT_COLS(probs)
            orig = probs["prob_original"].values
            x_rep = np.repeat(orig, len(boot_cols))
            y_rep = probs[boot_cols].values.ravel()
            color = PATHWAY_COLORS[pathway]
            ax.scatter(x_rep, y_rep, s=1, alpha=0.05, color=color,
                       rasterized=True)
            lower = probs[boot_cols].quantile(0.025, axis=1)
            upper = probs[boot_cols].quantile(0.975, axis=1)
            order = np.argsort(orig)
            ax.plot(orig[order], lower.values[order], linestyle="--",
                    color=color, linewidth=0.8)
            ax.plot(orig[order], upper.values[order], linestyle="--",
                    color=color, linewidth=0.8)
            ax.plot([0, 1], [0, 1], "k-", linewidth=0.8)
    fig.suptitle(f"Prediction stability — {FAMILY_LABELS[family]}")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, f"stability_{family}")


def fig_mape(family):
    pathways = contrast_pathways(family)
    fig, axes = _grid(len(pathways), len(config.LANDMARK_SIZES))
    for r, pathway in enumerate(pathways):
        for c, size in enumerate(config.LANDMARK_SIZES):
            ax = axes[r][c]
            _style_square_ax(ax, r, c, pathway, size,
                             "Developed-model risk", "MAPE")
            ax.set_ylim(0, 0.5)
            if (family, pathway) in config.NA_CELLS or not io.is_complete(family, pathway, size):
                _mark_unavailable(ax, family, pathway)
                continue
            probs = io.load_probabilities(family, pathway, size)
            mape = mape_per_individual(probs, _boot_count(probs))
            ax.scatter(probs["prob_original"], mape, s=1, alpha=0.3,
                       color=PATHWAY_COLORS[pathway], rasterized=True)
            ax.text(0.02, 0.95, f"mean={mape.mean():.4f}",
                    transform=ax.transAxes, fontsize=7, va="top")
    fig.suptitle(f"Mean absolute prediction error — {FAMILY_LABELS[family]}")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, f"mape_{family}")


def fig_cii(family):
    pathways = contrast_pathways(family)
    fig, axes = _grid(len(pathways), len(config.LANDMARK_SIZES))
    for r, pathway in enumerate(pathways):
        for c, size in enumerate(config.LANDMARK_SIZES):
            ax = axes[r][c]
            _style_square_ax(ax, r, c, pathway, size,
                             "Developed-model risk", "CII")
            ax.set_ylim(0, 1)
            if (family, pathway) in config.NA_CELLS or not io.is_complete(family, pathway, size):
                _mark_unavailable(ax, family, pathway)
                continue
            probs = io.load_probabilities(family, pathway, size)
            cii = cii_per_individual(probs, _boot_count(probs))
            ax.scatter(probs["prob_original"], cii, s=2, alpha=0.4,
                       color=PATHWAY_COLORS[pathway], rasterized=True)
            ax.axvline(config.THRESHOLD, color="salmon", linestyle=":",
                       linewidth=0.8)
    fig.suptitle(
        f"Classification instability (threshold {config.THRESHOLD}) — "
        f"{FAMILY_LABELS[family]}"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, f"cii_{family}")


def fig_smd(reference_family="lr"):
    rows = []
    for family, pathway, size in io.completed_cells(
        families=[reference_family], pathways=config.DATA_LEVEL_PATHWAYS
    ):
        df = io.load_smd(family, pathway, size)
        long = df.melt(id_vars="bootstrap_id", var_name="predictor",
                       value_name="smd")
        long["pathway"], long["size"] = pathway, size
        rows.append(long)
    if not rows:
        print("smd: no completed data-level cells for reference family")
        return
    data = pd.concat(rows, ignore_index=True)
    data["Predictor"] = data["predictor"].map(PREDICTOR_LABELS)
    data["Method"] = data["pathway"].map(PATHWAY_LABELS)

    sizes_present = sorted(data["size"].unique())
    g = sns.catplot(
        data=data, x="smd", y="Predictor", hue="Method", col="size",
        col_order=sizes_present,
        col_wrap=4, kind="point", dodge=0.5, linestyle="none",
        errorbar=("ci", 95), height=3.2, aspect=0.95, capsize=0.2,
        palette=[PATHWAY_COLORS[p] for p in config.DATA_LEVEL_PATHWAYS],
        hue_order=[PATHWAY_LABELS[p] for p in config.DATA_LEVEL_PATHWAYS],
    )
    for ax, size in zip(g.axes.flat, sizes_present):
        ax.set_title(f"n={size} (EPP {config.EPP[size]})")
    g.set_axis_labels("Standardized mean difference (SMD)", "")
    for ax in g.axes.flat:
        ax.axvline(0.1, color="grey", linestyle="--", alpha=0.6, linewidth=1)
        ax.axvline(0.2, color="salmon", linestyle=":", alpha=0.8, linewidth=1)
        ax.set_xlim(left=0)
    g.fig.suptitle(
        f"Mean SMD with 95% CI ({config.N_BOOTSTRAP} bootstraps) vs source sample",
        y=1.02,
    )
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    g.fig.savefig(config.FIGURES_DIR / "smd_comparisons.png",
                  dpi=300, bbox_inches="tight")
    plt.close(g.fig)
    print("wrote smd_comparisons.png")


# --- helpers ---
_dev_cache = {}


def _dev_sample(size):
    if size not in _dev_cache:
        from imbstab.data import get_development_sample
        _dev_cache[size] = get_development_sample(size)
    return _dev_cache[size]


def _grid(nrows, ncols):
    return plt.subplots(
        nrows, ncols, figsize=(3.4 * ncols, 3.4 * nrows), squeeze=False
    )


def _style_calibration_ax(ax, r, c, pathway, size):
    _style_square_ax(ax, r, c, pathway, size,
                     "Predicted probability", "Actual probability")


def _style_square_ax(ax, r, c, pathway, size, xlabel, ylabel):
    ax.set_xlim(0, 1)
    ax.set_aspect("auto")
    if r == 0:
        ax.set_title(f"n={size} (EPP {config.EPP[size]})", fontsize=9)
    if c == 0:
        ax.set_ylabel(f"{PATHWAY_LABELS[pathway]}\n{ylabel}", fontsize=8)
    else:
        ax.set_ylabel("")
    ax.set_xlabel(xlabel, fontsize=8)
    ax.tick_params(labelsize=7)


def _mark_unavailable(ax, family, pathway):
    text = ("N/A for this family"
            if (family, pathway) in config.NA_CELLS else "not yet computed")
    ax.text(0.5, 0.5, text, transform=ax.transAxes,
            ha="center", va="center", fontsize=9, color="grey")


def _save(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png", dpi=300,
                bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {name}.png")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", default="all",
                        choices=["all", "discrimination", "calibration",
                                 "stability", "mape", "cii", "smd"])
    parser.add_argument("--families", nargs="+", default=config.FAMILIES,
                        choices=config.FAMILIES)
    args = parser.parse_args()

    if args.which in ("all", "discrimination"):
        fig_discrimination(args.families)
    for family in args.families:
        if args.which in ("all", "calibration"):
            fig_calibration(family)
        if args.which in ("all", "stability"):
            fig_stability(family)
        if args.which in ("all", "mape"):
            fig_mape(family)
        if args.which in ("all", "cii"):
            fig_cii(family)
    if args.which in ("all", "smd"):
        fig_smd()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
