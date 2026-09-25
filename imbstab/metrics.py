"""Performance and balance metrics.

Definitions: apparent performance is measured on the data the model was
developed/refit on (the raw, imbalanced sample, never the resampled data);
test performance is the bootstrap model evaluated on the development sample.
Threshold-based metrics use the fixed 0.10 decision threshold.
"""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from . import config

DISCRIMINATION_KEYS = (
    "roc_auc", "auprc", "f1", "precision", "recall", "specificity", "npv",
)


def discrimination_metrics(y_true, y_prob, threshold=config.THRESHOLD) -> dict:
    """Ranking metrics plus threshold metrics at the study decision threshold."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, y_prob),
        "auprc": average_precision_score(y_true, y_prob),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "npv": tn / (tn + fn) if (tn + fn) > 0 else 0.0,
    }


def undefined_discrimination_metrics() -> dict:
    """All-NaN counterpart of discrimination_metrics.

    Used where a metric set is structurally undefined rather than zero: the
    developed-model row has no out-of-bag set, and a degenerate out-of-bag
    draw can be single-class. Returning NaN keeps such rows out of means
    instead of biasing them toward 0.
    """
    return {k: float("nan") for k in DISCRIMINATION_KEYS}


def prior_correct(
    p,
    pi_resampled: float,
    pi_original: float,
    eps: float = config.PRIOR_CORRECTION_EPS,
):
    """Undo a training-set prevalence shift on the logit scale.

        logit(p') = logit(p) - logit(pi_resampled) + logit(pi_original)

    A resampler forces training prevalence to ~50%, so predicted risks are
    inflated and the calibration-in-the-large term dominates any
    calibration-sensitive score. This removes that offset — the standard
    correction for oversampled and case-control designs (King & Zeng 2001;
    Saerens et al. 2002).

    Strictly monotone in p, so it cannot change AUC or AUPRC; it only removes
    the common bias that confounds the comparison ACROSS tuning candidates.
    Exactly the identity when pi_resampled == pi_original, which is what makes
    the rule uniform across pathways: the three arms that never move the
    training data's prevalence (original, class_weight, focal) are corrected
    by zero.

    Used for tuning selection only. Stored probabilities stay raw: an
    oversampled model's miscalibration is a finding of this study, not a
    nuisance to be repaired before reporting.
    """
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    if pi_resampled == pi_original:
        return p
    shift = logit(np.clip(pi_resampled, eps, 1.0 - eps)) - logit(
        np.clip(pi_original, eps, 1.0 - eps)
    )
    return expit(logit(p) - shift)


def brier_prior_corrected(
    y_true,
    y_prob,
    pi_resampled: float,
    pi_original: float,
) -> float:
    """Brier score of prior-corrected probabilities (the refit criterion).

    pi_resampled is fixed per cell rather than per fold: no sampler parameter
    is searched (pathways.build_sampler takes none) and build_param_grid only
    ever prefixes 'model__', so the resampled prevalence is identical across
    every candidate in a cell. Holding it constant keeps this a cacheable
    make_scorer metric — a scorer taking (estimator, X, y) would disable
    sklearn's shared predict_proba cache for ALL scorers in the multimetric
    search, costing 5 predict_proba calls per candidate per fold instead of 1.
    The fold-vs-cell approximation is small: each training fold holds 90% of
    the development sample, stratified, so its resampled prevalence differs
    from the cell-level value only through the sampler's rounding.
    """
    return brier_score_loss(
        y_true, prior_correct(y_prob, pi_resampled, pi_original)
    )


def ece_score(
    y_true,
    y_prob,
    n_bins: int = config.ECE_BINS,
    strategy: str = config.ECE_STRATEGY,
) -> float:
    """Expected calibration error: sum over bins of (n_b/n)*|mean(p_b)-mean(y_b)|.

    Bins are equal-frequency by default: at ~7% prevalence,
    equal-width bins leave most of the [0,1] range empty and the score
    degenerates to calibration-in-the-large. Duplicate quantile edges (ties in
    y_prob) merge bins, so the effective bin count can drop below n_bins on
    small or degenerate inputs.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if strategy == "quantile":
        edges = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
    elif strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        raise ValueError(f"Unknown binning strategy '{strategy}'")
    # digitize on interior edges: values == an edge go to the lower bin,
    # so the top bin keeps its right endpoint.
    idx = np.searchsorted(edges[1:-1], y_prob, side="left")
    ece = 0.0
    n = len(y_prob)
    for b in range(len(edges) - 1):
        mask = idx == b
        n_b = int(mask.sum())
        if n_b == 0:
            continue
        ece += (n_b / n) * abs(y_prob[mask].mean() - y_true[mask].mean())
    return float(ece)


def smd(source: pd.DataFrame, resampled: pd.DataFrame) -> dict:
    """Absolute standardized mean difference per predictor.

    Compares a resampled dataset against the sample it was generated from.
    Both frames must be on the same scale (SMD is invariant to a common affine
    transform, so scaled space is fine).
    """
    out = {}
    n1, n2 = len(source), len(resampled)
    for col in source.columns:
        mu1, sd1 = source[col].mean(), source[col].std()
        mu2, sd2 = resampled[col].mean(), resampled[col].std()
        pooled = np.sqrt(
            ((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2) / (n1 + n2 - 2)
        )
        out[col] = abs((mu2 - mu1) / pooled) if pooled > 0 else 0.0
    return out


def mape_per_individual(prob_df: pd.DataFrame, n_bootstrap: int) -> pd.Series:
    """Mean absolute prediction error of bootstrap vs developed-model probabilities."""
    boot_cols = [f"prob_{i}" for i in range(n_bootstrap)]
    return (
        prob_df[boot_cols].sub(prob_df["prob_original"], axis=0).abs().mean(axis=1)
    )


def cii_per_individual(
    prob_df: pd.DataFrame,
    n_bootstrap: int,
    threshold: float = config.THRESHOLD,
) -> pd.Series:
    """Classification instability index: share of bootstrap models disagreeing
    with the developed model's classification at the threshold."""
    boot_cols = [f"prob_{i}" for i in range(n_bootstrap)]
    orig_class = prob_df["prob_original"].values[:, None] >= threshold
    boot_class = prob_df[boot_cols].values >= threshold
    return pd.Series(
        (orig_class != boot_class).mean(axis=1), index=prob_df.index, name="cii"
    )
