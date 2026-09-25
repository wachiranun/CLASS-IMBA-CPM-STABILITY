"""Hyperparameter tuning: multi-metric 10-fold GridSearchCV per cell.

Scoring records roc_auc, average_precision, the raw Brier score, the
prior-corrected Brier score, and the expected calibration error
(quantile-binned). The refit (winning) model is chosen on the PRIOR-CORRECTED
Brier score: a resampler forces training prevalence to ~50%, so raw Brier
rewards whichever candidate best repairs the resulting inflation (which is
the interpolating one) rather than the candidate that ranks patients best.
Raw Brier, AUC, AP and ECE stay recorded as counterfactual columns.

Resampling happens inside CV folds via the pipeline, so validation folds
contain only original data. Folds are seeded identically across all cells at a
given size (paired comparisons).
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
    """Positive-class prevalence of the data the model will actually be fit on.

    Runs the cell's scaler -> sampler once on the development sample. This is
    a per-CELL constant, not a per-candidate one: build_sampler takes no
    searched parameters and build_param_grid only ever prefixes 'model__'
    (models.py), so every grid point in a cell sees the same resampled
    prevalence. Returns the untouched prevalence for the three arms with no
    sampler (original, class_weight, focal), which makes the correction the
    exact identity there.
    """
    pi_original = float(np.mean(y))
    sampler = build_sampler(pathway)
    if sampler is None:
        return pi_original
    X_scaled = ContinuousScaler(columns=config.CONTINUOUS).fit_transform(X)
    _, y_res = sampler.fit_resample(X_scaled, y)
    return float(np.mean(y_res))


def build_scoring(pi_resampled: float, pi_original: float) -> dict:
    """Resolve config.TUNING_SCORING labels into GridSearchCV scorers.

    Config keeps plain strings so cell manifests stay JSON-serializable; the
    ECE and BrierCorrected entries are sentinels for the custom scorers built
    here (sklearn has neither a calibration-error nor a prior-corrected
    scorer). Sign convention matches the built-in neg_* scorers: greater is
    better, so both are negated.

    Both are built with make_scorer rather than as plain (estimator, X, y)
    callables. That is deliberate: sklearn's _MultimetricScorer shares one
    cached predict_proba across the whole scorer dict only while every entry
    is a make_scorer product. A single plain callable disables that cache for
    ALL five scorers, turning one predict_proba per candidate per fold into
    five. Holding pi_resampled fixed per cell is what allows the corrected
    Brier score to be expressed this way.
    """
    scoring = dict(config.TUNING_SCORING)
    if "ECE" in scoring:
        # ECE is scored on RAW probabilities: it is a recorded counterfactual
        # column describing each candidate's uncorrected calibration.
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


def tune_cell(family: str, pathway: str, X: pd.DataFrame, y: pd.Series):
    """Grid search for one cell.

    Returns (best_pipeline, cv_results, best_params, diagnostics).
    best_pipeline is already refit on the full development sample.

    diagnostics are run-time tripwires for tuning pathologies. They are
    recorded in the manifest and checked afterwards by
    scripts/check_manifests.py, never asserted here: io.save_cell writes
    manifest.json last, so raising would leave the cell permanently
    incomplete, and a resubmitted job array would re-run and re-fail it.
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
        n_jobs=-1,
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
        "selected_rank_test_AUC": int(gcv.cv_results_["rank_test_AUC"][best]),
        # How much cross-validated AUC the refit gave away relative to the
        # best available candidate. A prevalence-confounded refit can
        # surrender several hundredths of AUC under oversampling while
        # giving away ~0 under no resampling. Recorded as a magnitude, not a
        # rank: Brier and AUC are *expected* to disagree somewhat, so a rank
        # threshold would fire on healthy cells.
        "auc_sacrificed": round(float(np.max(auc) - auc[best]), 6),
        # Counterfactual: whether a raw-Brier refit would have picked the
        # same candidate as the prior-corrected one.
        "raw_brier_would_select_same": bool(
            int(gcv.cv_results_["rank_test_Brier"][best]) == 1
        ),
    }

    return gcv.best_estimator_, cv_results, gcv.best_params_, diagnostics
