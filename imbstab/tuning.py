"""Hyperparameter tuning: multi-metric 10-fold GridSearchCV per cell (v6).

Scoring records roc_auc, the raw Brier score, the prior-corrected Brier score,
and the expected calibration error (quantile-binned). AUPRC has been removed.
The refit (winning) model is chosen on the PRIOR-CORRECTED Brier score.

During 10-fold CV, prior correction is applied only to the four data-level
pathways; class_weight and focal use pi_resampled == pi_original (unchanged
from the original tuning protocol).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from . import config
from .metrics import brier_prior_corrected, ece_score
from .models import ContinuousScaler, build_param_grid, build_pipeline
from .pathways import build_sampler


def resampled_prevalence(pathway: str, X: pd.DataFrame, y: pd.Series) -> float:
    """Positive-class prevalence of the data the model is fit on in CV.

    Returns the untouched prevalence for original, class_weight, and focal,
    and the resampled prevalence for the four data-level pathways.
    """
    pi_original = float(np.mean(y))
    sampler = build_sampler(pathway)
    if sampler is None:
        return pi_original
    X_scaled = ContinuousScaler(columns=config.CONTINUOUS).fit_transform(X)
    _, y_res = sampler.fit_resample(X_scaled, y)
    return float(np.mean(y_res))


def build_scoring(pi_resampled: float, pi_original: float) -> dict:
    """Resolve config.TUNING_SCORING labels into GridSearchCV scorers."""
    scoring = dict(config.TUNING_SCORING)
    if "ECE" in scoring:
        scoring["ECE"] = make_scorer(
            ece_score, greater_is_better=False, response_method="predict_proba"
        )
    if "BrierCorrected" in scoring:
        scoring["BrierCorrected"] = make_scorer(
            brier_prior_corrected,
            greater_is_better=False,
            response_method="predict_proba",
            pi_resampled=pi_resampled,
            pi_original=pi_original,
        )
    return scoring


def tune_cell(
    family: str,
    pathway: str,
    X: pd.DataFrame,
    y: pd.Series,
    n_jobs: int = -1,
):
    """Grid search for one (family, pathway, size, subsample_id) cell.

    Returns (best_pipeline, cv_results, best_params, diagnostics).
    best_pipeline is already refit on the full development sample.
    """
    pi_original = float(np.mean(y))
    pi_resampled = resampled_prevalence(pathway, X, y)

    pipeline = build_pipeline(family, pathway)
    grid = build_param_grid(family, pathway, y)
    cv = StratifiedKFold(
        n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE
    )
    gcv = GridSearchCV(
        pipeline,
        grid,
        scoring=build_scoring(pi_resampled, pi_original),
        refit=config.TUNING_REFIT,
        cv=cv,
        n_jobs=n_jobs,
        verbose=0,
        error_score="raise",
    )
    gcv.fit(X, y)

    columns = {"params": [str(p) for p in gcv.cv_results_["params"]]}
    for name in config.TUNING_SCORING:
        columns[f"mean_test_{name}"] = gcv.cv_results_[f"mean_test_{name}"]
        columns[f"std_test_{name}"] = gcv.cv_results_[f"std_test_{name}"]
        columns[f"rank_test_{name}"] = gcv.cv_results_[f"rank_test_{name}"]
    columns["mean_fit_time"] = gcv.cv_results_["mean_fit_time"]
    cv_results = pd.DataFrame(columns).sort_values(
        f"rank_test_{config.TUNING_REFIT}"
    )

    best = gcv.best_index_
    auc = gcv.cv_results_["mean_test_AUC"]
    diagnostics = {
        "pi_original": round(pi_original, 6),
        "pi_resampled": round(pi_resampled, 6),
        "n_candidates": int(len(gcv.cv_results_["params"])),
        "best_cv_score": float(gcv.best_score_),
        "selected_rank_test_AUC": int(gcv.cv_results_["rank_test_AUC"][best]),
        "auc_sacrificed": round(float(np.max(auc) - auc[best]), 6),
        "raw_brier_would_select_same": bool(
            int(gcv.cv_results_["rank_test_Brier"][best]) == 1
        ),
    }

    return gcv.best_estimator_, cv_results, gcv.best_params_, diagnostics
