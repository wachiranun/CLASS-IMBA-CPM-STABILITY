"""Performance, calibration, stability, and balance metrics (v6).

AUPRC has been removed entirely per the revised study specification.
Primary out-of-bag metrics include:
- OOB AUROC (averaged across bootstrap replicates)
- Threshold-based confusion counts (TP, FP, TN, FN) at 0.05, 0.10, and 0.15
- Pooled OOB calibration: O/E ratio, calibration slope, and ICI via a 5-knot
  restricted cubic spline (RCS) on logit(clip(p, 1e-6, 1 - 1e-6))
- Individual prediction stability: MAPE and CII at 0.05, 0.10, and 0.15
"""

import warnings

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from . import config


def thr_tag(thr: float) -> str:
    """Format a threshold like 0.05 -> '005', 0.10 -> '010', 0.15 -> '015'."""
    return f"{int(round(thr * 100)):03d}"


def auroc_safe(y_true, y_prob) -> float:
    """Return AUROC if both classes exist and all predictions are finite."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    if (
        len(y_true) == 0
        or not np.all(np.isfinite(y_prob))
        or len(np.unique(y_true)) < 2
    ):
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def check_prediction_failure(
    y_prob, std_tol: float = config.FAILURE_PROB_STD_TOL
) -> str | None:
    """Check pre-specified prediction failure criteria (§7).

    Returns a short reason string if failed, else None.
    """
    p = np.asarray(y_prob, dtype=float)
    if len(p) == 0:
        return "empty_predictions"
    if not np.all(np.isfinite(p)):
        return "non_finite_predictions"
    if float(np.std(p)) < std_tol:
        return "constant_predictions"
    return None


def confusion_counts_at_thresholds(
    y_true,
    y_prob,
    thresholds=None,
) -> dict[str, float | int]:
    """Count TP, FP, TN, FN at each decision threshold (high risk: p >= thr).

    If y_prob has non-finite values, returns NaN counts for that replicate so
    failed replicates are excluded from pooled confusion sums rather than
    silently counted as low risk.
    """
    thrs = thresholds if thresholds is not None else config.THRESHOLDS
    y_true = np.asarray(y_true, dtype=np.int8)
    y_prob = np.asarray(y_prob, dtype=float)
    out: dict[str, float | int] = {}

    if len(y_true) == 0 or not np.all(np.isfinite(y_prob)):
        for thr in thrs:
            tag = thr_tag(thr)
            for prefix in ("tp", "fp", "tn", "fn"):
                out[f"{prefix}_{tag}"] = float("nan")
        return out

    pos = y_true == 1
    neg = ~pos
    for thr in thrs:
        tag = thr_tag(thr)
        pred_pos = y_prob >= thr
        pred_neg = ~pred_pos
        out[f"tp_{tag}"] = int(np.sum(pos & pred_pos))
        out[f"fn_{tag}"] = int(np.sum(pos & pred_neg))
        out[f"fp_{tag}"] = int(np.sum(neg & pred_pos))
        out[f"tn_{tag}"] = int(np.sum(neg & pred_neg))
    return out


def classification_from_counts(tp, fp, tn, fn) -> dict[str, float]:
    """Compute sensitivity, specificity, PPV, NPV, and high-risk proportion."""
    total = tp + fp + tn + fn
    return {
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan"),
        "ppv": float(tp / (tp + fp)) if (tp + fp) > 0 else float("nan"),
        "npv": float(tn / (tn + fn)) if (tn + fn) > 0 else float("nan"),
        "high_risk_prop": float((tp + fp) / total) if total > 0 else float("nan"),
    }


def prior_correct(
    p,
    pi_resampled: float,
    pi_original: float,
    eps: float = config.PRIOR_CORRECTION_EPS,
) -> np.ndarray:
    """Undo a training-set prevalence shift on the logit scale.

        logit(p') = logit(p) - logit(pi_resampled) + logit(pi_original)

    Strictly monotone in p, leaving AUROC unchanged and leaving the
    calibration slope of any single model unchanged.
    """
    p_clip = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    if pi_resampled == pi_original:
        return p_clip
    shift = logit(np.clip(pi_resampled, eps, 1.0 - eps)) - logit(
        np.clip(pi_original, eps, 1.0 - eps)
    )
    return expit(logit(p_clip) - shift)


def effective_prevalence_from_weight(pi_original: float, weight: float) -> float:
    """Effective prevalence induced by positive-class weight multiplier w."""
    denom = weight * pi_original + (1.0 - pi_original)
    return float((weight * pi_original) / denom) if denom > 0 else pi_original


def prior_correct_by_weight(
    p,
    weight: float,
    eps: float = config.PRIOR_CORRECTION_EPS,
) -> np.ndarray:
    """Undo a positive-class weighting offset on the logit scale.

        logit(p') = logit(p) - ln(w)

    Mathematically identical to prior_correct(p, pi_eff, pi_original) where
    pi_eff = (w * pi_original) / (w * pi_original + 1 - pi_original).
    """
    p_clip = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    if weight == 1.0 or not np.isfinite(weight) or weight <= 0.0:
        return p_clip
    return expit(logit(p_clip) - np.log(weight))


def brier_prior_corrected(
    y_true,
    y_prob,
    pi_resampled: float,
    pi_original: float,
) -> float:
    """Brier score of prior-corrected probabilities (the CV refit criterion)."""
    return float(
        brier_score_loss(
            y_true, prior_correct(y_prob, pi_resampled, pi_original)
        )
    )


def ece_score(
    y_true,
    y_prob,
    n_bins: int = config.ECE_BINS,
    strategy: str = config.ECE_STRATEGY,
) -> float:
    """Expected calibration error: sum over bins of (n_b/n)*|mean(p_b)-mean(y_b)|."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if strategy == "quantile":
        edges = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
    elif strategy == "uniform":
        edges = np.linspace(0.0, 1.0, n_bins + 1)
    else:
        raise ValueError(f"Unknown binning strategy '{strategy}'")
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


def oe_ratio(y_true, y_prob) -> float:
    """Observed-to-expected event ratio: sum(y) / sum(p)."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    if len(y) == 0 or not np.all(np.isfinite(p)):
        return float("nan")
    expected = float(np.sum(p))
    if expected <= 0.0:
        return float("nan")
    return float(np.sum(y) / expected)


def calibration_slope(
    y_true,
    y_prob,
    eps: float = config.PRIOR_CORRECTION_EPS,
) -> float:
    """Slope from unpenalized logistic regression of outcome on logit(p)."""
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(y_prob, dtype=float)
    if len(y) == 0 or not np.all(np.isfinite(p)) or len(np.unique(y)) < 2:
        return float("nan")
    lp = logit(np.clip(p, eps, 1.0 - eps))
    if float(np.std(lp)) < 1e-12:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(penalty=None, solver="lbfgs", max_iter=500)
        clf.fit(lp.reshape(-1, 1), y)
    return float(clf.coef_[0, 0])


def rcs_basis(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """Harrell restricted cubic spline basis matrix for sorted unique knots.

    Returns array of shape (len(x), K - 1) where column 0 is linear x and
    columns 1..K-2 are the cubic spline terms.
    """
    t = np.asarray(knots, dtype=float)
    K = len(t)
    if K < 3:
        return x.reshape(-1, 1)
    scale = (t[K - 1] - t[0]) ** 2
    if scale <= 0.0:
        return x.reshape(-1, 1)

    cols = [x]
    pos_km2 = np.maximum(x - t[K - 2], 0.0) ** 3
    pos_km1 = np.maximum(x - t[K - 1], 0.0) ** 3
    denom = t[K - 1] - t[K - 2]
    for j in range(K - 2):
        pos_j = np.maximum(x - t[j], 0.0) ** 3
        term = (
            pos_j
            - pos_km2 * ((t[K - 1] - t[j]) / denom)
            + pos_km1 * ((t[K - 2] - t[j]) / denom)
        ) / scale
        cols.append(term)
    return np.column_stack(cols)


def ici_rcs(
    y_true,
    y_prob,
    eps: float = config.PRIOR_CORRECTION_EPS,
    quantiles=config.ICI_RCS_QUANTILES,
    fallback_quantiles=config.ICI_RCS_FALLBACK_QUANTILES,
) -> float:
    """Integrated Calibration Index (ICI) via logistic regression with a
    5-knot restricted cubic spline (RCS) of logit(clip(p, eps, 1 - eps)).

    Automatically falls back to 3 knots, then linear logit, if unique knots
    collapse due to tied predictions. Uses constant mean(y) when predictions
    are constant or outcome is single-class.
    """
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(y_prob, dtype=float)
    if len(y) == 0 or not np.all(np.isfinite(p)):
        return float("nan")
    p_clip = np.clip(p, eps, 1.0 - eps)
    if float(np.std(p_clip)) < 1e-12 or len(np.unique(y)) < 2:
        return float(np.mean(np.abs(p_clip - float(np.mean(y)))))

    lp = logit(p_clip)
    if float(np.std(lp)) < 1e-12:
        return float(np.mean(np.abs(p_clip - float(np.mean(y)))))

    knots = np.unique(np.quantile(lp, quantiles))
    if len(knots) < 5:
        knots = np.unique(np.quantile(lp, fallback_quantiles))
    X_basis = rcs_basis(lp, knots) if len(knots) >= 3 else lp.reshape(-1, 1)

    # Standardize non-constant columns for numerical stability in lbfgs.
    stds = X_basis.std(axis=0)
    keep = stds > 1e-12
    if not np.any(keep):
        return float(np.mean(np.abs(p_clip - float(np.mean(y)))))
    X_std = X_basis[:, keep]
    X_std = (X_std - X_std.mean(axis=0)) / X_std.std(axis=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(penalty=None, solver="lbfgs", max_iter=500)
        clf.fit(X_std, y)
    p_cal = clf.predict_proba(X_std)[:, 1]
    return float(np.mean(np.abs(p_clip - p_cal)))


def calibration_metrics(y_true, y_prob) -> dict[str, float]:
    """Compute O/E ratio, calibration slope, and ICI (5-knot RCS on logit)."""
    return {
        "oe_ratio": oe_ratio(y_true, y_prob),
        "cal_slope": calibration_slope(y_true, y_prob),
        "ici": ici_rcs(y_true, y_prob),
    }


def smd(source: pd.DataFrame, resampled: pd.DataFrame) -> dict[str, float]:
    """Absolute standardized mean difference per predictor."""
    out = {}
    n1, n2 = len(source), len(resampled)
    for col in source.columns:
        mu1, sd1 = source[col].mean(), source[col].std()
        mu2, sd2 = resampled[col].mean(), resampled[col].std()
        pooled = np.sqrt(
            ((n1 - 1) * sd1**2 + (n2 - 1) * sd2**2) / (n1 + n2 - 2)
        )
        out[col] = float(abs((mu2 - mu1) / pooled)) if pooled > 0 else 0.0
    return out


def mape_per_individual(
    prob_orig: np.ndarray, prob_boot_mat: np.ndarray
) -> np.ndarray:
    """Mean absolute prediction error of bootstrap vs developed-model probs."""
    orig = np.asarray(prob_orig, dtype=float)[:, None]
    boot = np.asarray(prob_boot_mat, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(np.abs(boot - orig), axis=1)


def cii_per_individual(
    prob_orig: np.ndarray,
    prob_boot_mat: np.ndarray,
    threshold: float = config.MAIN_THRESHOLD,
) -> np.ndarray:
    """Classification instability index: share of valid bootstrap models
    disagreeing with the developed model's classification at the threshold."""
    orig = np.asarray(prob_orig, dtype=float)[:, None]
    boot = np.asarray(prob_boot_mat, dtype=float)
    valid = np.isfinite(boot) & np.isfinite(orig)
    disagree = ((boot >= threshold) != (orig >= threshold)).astype(float)
    disagree[~valid] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(disagree, axis=1)
