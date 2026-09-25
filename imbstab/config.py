"""Single source of truth for the experimental factorial.

Every constant that defines the experiment lives here; no other module may
hard-code a design parameter.
"""

import os
from pathlib import Path

# --- Reproducibility ---
RANDOM_STATE = 1234
N_BOOTSTRAP = 500          # bootstrap i is seeded RANDOM_STATE + i in every
                           # cell, so all arms see identical resamples (paired)

# --- Data ---
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = REPO_ROOT / "gusto_dataset.xlsx"
OUTCOME = "day30"
PREDICTORS = ["age", "ste", "htn", "sex", "hyp", "hrt", "pmi", "sysbp"]
# Continuous predictors are standardized before any kNN-based resampling, so
# that synthetic-sample generation is not dominated by the predictor with
# the largest numeric range. The scaler is fit on training data only, inside
# every CV fold and every bootstrap.
CONTINUOUS = ["age", "ste", "sysbp"]
BINARY = ["htn", "sex", "hyp", "hrt", "pmi"]
CATEGORICAL_IDX = [PREDICTORS.index(c) for c in BINARY]  # for SMOTENC

# --- Factorial ---
FAMILIES = ["lr", "rf", "mlp", "xgb"]
PATHWAYS = [
    "original", "class_weight", "focal",
    "smotenc", "adasyn", "smoteenn", "smotetomek",
]
DATA_LEVEL_PATHWAYS = ["smotenc", "adasyn", "smoteenn", "smotetomek"]
# sklearn's MLPClassifier supports neither class_weight nor sample_weight:
# the cell is declared not applicable rather than silently skipped.
# The focal pathway needs a custom training objective, which only XGBoost
# exposes; the other families are declared N/A.
NA_CELLS = {
    ("mlp", "class_weight"),
    ("lr", "focal"),
    ("rf", "focal"),
    ("mlp", "focal"),
}

# Sample-size ladder (development sample sizes drawn from the full data)
SAMPLE_SIZES = [500, 1000, 2000, 3000, 6000, 8000, 12000, 16000, 24000, 32000, 40830]
FULL_SIZE = 40830
N_EVENTS_FULL = 2851
# EPP uses the integer event count of the stratified subsample (events are
# whole patients), e.g. n=500 -> 35 events -> EPP 4.375. prepare_data.py
# prints the realized counts for verification.
EPP = {
    n: round(round(n * N_EVENTS_FULL / FULL_SIZE) / len(PREDICTORS), 3)
    for n in SAMPLE_SIZES
}

# Landmark sizes shown in the main-text stability figures
LANDMARK_SIZES = [500, 2000, 12000, 40830]

# --- Evaluation ---
THRESHOLD = 0.10           # decision threshold for CII and threshold metrics
CALIBRATION_BINS = 10

# The primary performance estimator is the bootstrap optimism-corrected one.
# The out-of-bag estimate (bootstrap model scored on the rows its draw never
# selected) is recorded alongside it as a validity check, because a model
# that memorises its training rows contaminates the test metric (63.2% of
# the development sample is in-bag in any replicate) in a way optimism
# correction cannot detect. Pre-specified reporting rule: if
# mean(corrected - oob) exceeds this in any (family, pathway) stratum, BOTH
# estimates are reported for that stratum and the divergence is treated as a
# result. 0.01 is roughly the resolution below which honest estimators cannot
# be told apart here: 10-fold CV AUC and bootstrap OOB AUROC, computed by
# completely different routes, agree to within about 0.01 in pilot cells.
OOB_DIVERGENCE_DELTA = 0.01

# --- Tuning protocol ---
CV_FOLDS = 10
# Refit on the PRIOR-CORRECTED Brier score.
#
# A resampler forces training prevalence to ~50%, so every candidate's
# predicted risks are inflated toward 0.5 and the calibration-in-the-large
# term dominates the raw Brier score. Deeper, purer-leaf models make more
# extreme predictions, which drags the mean prediction back toward the 7%
# base rate and improves raw Brier while ranking patients worse. Under that
# confound a raw Brier refit systematically selects the most interpolating
# candidate in every oversampled arm. Brier is a proper scoring rule and it
# still fails here, because the comparison ACROSS candidates carries a bias
# none of them is responsible for.
#
# The fix rescales predicted risks on the logit scale to undo the prevalence
# shift before scoring (metrics.prior_correct; King & Zeng 2001, Saerens et
# al. 2002). It is a strictly monotone transform, so AUC and AP are unchanged
# by construction; only the calibration-sensitive comparison moves. The rule
# is uniform ("correct for the prevalence of the training data") and is
# arithmetically the identity in the three arms that never move it
# (original, class_weight, focal: weights and gamma change the loss, not the
# data).
#
# Counterfactual columns. Raw Brier and ECE stay *recorded* per candidate:
# they cost almost nothing (sklearn reuses the cached predict_proba across a
# multimetric search) and they make the refit rule auditable from each cell's
# own tuning_cv.parquet. rank_test_Brier vs rank_test_BrierCorrected states,
# per cell, whether a raw Brier refit would have chosen the same candidate.
# "ECE" and "BrierCorrected" are sentinels for custom scorers built in
# tuning.py; the strings here are the manifest labels.
TUNING_SCORING = {
    "AUC": "roc_auc",
    "AP": "average_precision",
    "Brier": "neg_brier_score",
    "BrierCorrected": "neg_brier_prior_corrected",
    "ECE": "neg_ece_quantile10",
}
TUNING_REFIT = "BrierCorrected"
# Clip applied inside prior_correct before the logit: probabilities of exactly
# 0 or 1 (routine for a saturated forest) would otherwise map to +/-inf.
PRIOR_CORRECTION_EPS = 1e-6
# ECE definition (recorded metric only): equal-frequency (quantile) bins,
# because equal-width bins degenerate to calibration-in-the-large at ~7%
# prevalence. The bin count matches the calibration figures.
ECE_BINS = CALIBRATION_BINS
ECE_STRATEGY = "quantile"

# Distribution-preserving sampling
SAMPLING_N_SPLITS = 10

# --- Hyperparameter grids ---
# Keys are parameters of the 'model' step inside the pipeline; the tuning
# module adds the 'model__' prefix. LR uses a list of dicts for the
# penalty/solver mapping the manuscript documents.
LR_GRID = [
    {"penalty": ["l2"], "solver": ["lbfgs"],
     "C": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]},
    {"penalty": ["l1"], "solver": ["saga"],
     "C": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000]},
    {"penalty": ["elasticnet"], "solver": ["saga"],
     "C": [0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000],
     "l1_ratio": [0, 0.25, 0.5, 0.75, 1]},
    {"penalty": [None], "solver": ["lbfgs"]},
]

# n_estimators fixed (more trees only stabilize; tuning it is noise) and
# min_samples_split dropped (redundant with leaf size).
#
# The grid deliberately excludes the interpolating corner (unbounded depth
# with single-sample leaves), which a random forest reaches trivially and
# which a prevalence-confounded refit would otherwise select:
#   - max_depth is capped at 12; on 8 predictors that is already 4,096
#     potential leaves.
#   - Leaf size is searched as min_weight_fraction_leaf rather than
#     min_samples_leaf. Absolute leaf sizes are not comparable along either
#     axis of this study: 50 is 10% of the sample at n=500 and 0.12% at
#     n=40,830, and oversampling roughly doubles the training set, so any
#     absolute size is relatively weaker in the resampled arms. A weight
#     fraction is proportional to the actual training set and stays
#     comparable across both.
#   - max_features excludes 1.0. With max_features=1.0 and unbounded leaves
#     the forest is bagged fully-grown trees with no decorrelation left.
# 32 combinations; 288 when crossed with the class-weight values.
RF_GRID = {
    "n_estimators": [500],
    "max_depth": [3, 5, 8, 12],
    "min_weight_fraction_leaf": [0.002, 0.005, 0.02, 0.05],
    "max_features": ["sqrt", 0.5],
}

# Fixed (not searched) absolute floor on leaf size, enforced jointly with
# min_weight_fraction_leaf (sklearn requires a split to satisfy both). It
# plugs the two holes a purely relative grid leaves open:
#
#   1. min_weight_fraction_leaf counts *weight*, and RandomForestClassifier
#      implements class_weight by expanding it into sample weights. At
#      prevalence 0.0698 with class_weight={0:1, 1:20} the total weight is
#      2.326n, so a pure-positive leaf satisfies the 0.002 setting with
#      0.00023n samples: 9.5 rows at n=40,830, against 152 in the data-level
#      arms. The relative instrument is ~20x weaker in the class-weight arm.
#   2. At the bottom of the ladder the smallest setting is interpolation
#      anyway: 0.002 of the ~930 SMOTE-NC rows at n=500 is 1.9 samples.
#
# 5 is inert where the relative instrument works (it is dominated by the 152
# rows the 0.002 setting demands at full n) and binding where it fails.
RF_MIN_SAMPLES_LEAF_FLOOR = 5

MLP_GRID = {
    "hidden_layer_sizes": [(16,), (32,), (64,), (32, 16), (64, 32)],
    "alpha": [1e-5, 1e-4, 1e-3, 1e-2],
    "learning_rate_init": [1e-4, 1e-3, 1e-2],
}

# subsample added (stochastic boosting, the classic variance control);
# colsample_bytree deliberately absent (near-meaningless with 8 predictors).
XGB_GRID = {
    "max_depth": [2, 3, 4],
    "learning_rate": [0.03, 0.1],
    "n_estimators": [150, 400],
    "reg_lambda": [1, 10],
    "min_child_weight": [1, 5],
    "subsample": [0.8, 1.0],
}

# Algorithm-level (class-weight) pathway search values. XGB expresses the
# same ratios through scale_pos_weight; 'balanced' is resolved to
# n_negative / n_positive of the development sample at build time.
CLASS_WEIGHT_VALUES = [2, 4, 6, 8, 10, 15, 20]

# Focal pathway (XGB-only): pure gamma-focal loss with no alpha term (which
# would duplicate the class_weight arm), searched over the focusing
# strengths below, crossed with XGB_GRID. gamma=0 is excluded: it reduces to
# plain log loss, i.e. the xgb/original cell. Probabilities are used as-is
# (no post-hoc recalibration), parallel with every other arm.
FOCAL_GAMMA_VALUES = [0.5, 1, 2, 3]

# --- Tuning sensitivity analysis (hybrid bootstrap-depth decision) ---
SENSITIVITY_N_BOOTSTRAP = 20
SENSITIVITY_SIZES = [2000, 12000]
SENSITIVITY_PATHWAYS = ["original", "smotenc"]

# --- Output locations ---
# IMBSTAB_RESULTS redirects all result storage (e.g. to scratch storage on a
# cluster, or so that smoke-test runs never masquerade as completed
# checkpoints).
STUDY_ROOT = REPO_ROOT
RESULTS_DIR = Path(os.environ.get("IMBSTAB_RESULTS", STUDY_ROOT / "results"))
DEV_SAMPLE_DIR = RESULTS_DIR / "dev_samples"
SENSITIVITY_DIR = RESULTS_DIR / "sensitivity"
FIGURES_DIR = STUDY_ROOT / "figures"
EXPORTS_DIR = STUDY_ROOT / "exports"


def iter_cells(families=None, pathways=None, sizes=None):
    """Yield (family, pathway, size) for the requested slice of the factorial,
    smallest sizes first, skipping N/A cells."""
    for n in sorted(sizes or SAMPLE_SIZES):
        for family in families or FAMILIES:
            for pathway in pathways or PATHWAYS:
                if (family, pathway) in NA_CELLS:
                    continue
                yield family, pathway, n
