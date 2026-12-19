"""Single source of truth for the experimental factorial (v6).

Every constant that defines the experiment lives here; no other module may
hard-code a design parameter.
"""

import os
from pathlib import Path

# --- Reproducibility ---
MASTER_SEED = 20261217      # fixed seed for min-overlap subsampling & paired bootstraps
RANDOM_STATE = 1234         # fixed seed for estimators, samplers & 10-fold CV splits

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
# Prior-probability correction sensitivity analysis (§8.7): applied to the
# four data-level pathways (using replicate pi_resampled vs pi_boot) and
# class_weight (using effective prevalence / -ln(w)). Focal loss is pure
# gamma-focal (no alpha term) and is left uncorrected (NaN).
PRIOR_CORRECTION_PATHWAYS = DATA_LEVEL_PATHWAYS + ["class_weight"]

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

# Revised design (§3): number of development samples S per sample size n.
# 101 development samples x 24 algorithm-by-pathway pairs = 2,424 cells.
SAMPLE_PLAN = {
    500: 20,
    1000: 20,
    2000: 20,
    6000: 20,
    12000: 20,
    40830: 1,
}
SAMPLE_SIZES = list(SAMPLE_PLAN.keys())
LANDMARK_SIZES = [500, 2000, 12000, 40830]
FULL_SIZE = 40830
N_EVENTS_FULL = 2851

# Integer event count per development sample: round(n * 2851 / 40830).
N_EVENTS = {
    n: round(n * N_EVENTS_FULL / FULL_SIZE)
    for n in SAMPLE_SIZES
}
EPP = {
    n: round(N_EVENTS[n] / len(PREDICTORS), 3)
    for n in SAMPLE_SIZES
}

# Bootstrap replicate counts (§3, §8):
# 200 replicates per development sample below full cohort;
# 500 replicates stored at full cohort (first 200 reported).
N_BOOTSTRAP_SUBSAMPLE = 200
N_BOOTSTRAP_FULL = 500
N_BOOTSTRAP_REPORTED = 200


def n_bootstrap_for_size(size: int) -> int:
    """Return the number of bootstrap replicates to run for a given size."""
    return N_BOOTSTRAP_FULL if size == FULL_SIZE else N_BOOTSTRAP_SUBSAMPLE


# --- Evaluation ---
THRESHOLDS = [0.05, 0.10, 0.15]
MAIN_THRESHOLD = 0.10
CALIBRATION_BINS = 10
EQUIVALENCE_MARGIN = 0.01

# ICI smoothing method (§8.3): unpenalized logistic regression with a 5-knot
# restricted cubic spline (RCS) on logit(clip(p, 1e-6, 1 - 1e-6)), uniform
# across all sample sizes.
ICI_METHOD = "rcs_logit_5knots"
ICI_RCS_QUANTILES = (0.05, 0.275, 0.50, 0.725, 0.95)
ICI_RCS_FALLBACK_QUANTILES = (0.10, 0.50, 0.90)

# Clip applied before logit transformations (prior correction, slope, ICI).
PRIOR_CORRECTION_EPS = 1e-6

# Pre-specified training-failure criterion (§7): any exception during fit or
# predict, any non-finite prediction, or constant predictions (std < tol).
FAILURE_PROB_STD_TOL = 1e-6

# --- Tuning protocol ---
CV_FOLDS = 10
# Refit on the PRIOR-CORRECTED Brier score.
# AUPRC / average precision has been removed from this study (v6).
# During 10-fold CV, prior correction is applied only to the four data-level
# pathways; class_weight and focal keep pi_resampled == pi_original in tuning
# (matching the original tuning rule).
TUNING_SCORING = {
    "AUC": "roc_auc",
    "Brier": "neg_brier_score",
    "BrierCorrected": "neg_brier_prior_corrected",
    "ECE": "neg_ece_quantile10",
}
TUNING_REFIT = "BrierCorrected"
ECE_BINS = CALIBRATION_BINS
ECE_STRATEGY = "quantile"

# --- Hyperparameter grids ---
# Keys are parameters of the 'model' step inside the pipeline; the tuning
# module adds the 'model__' prefix.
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

# 32 combinations; 288 when crossed with class_weight values.
RF_GRID = {
    "n_estimators": [500],
    "max_depth": [3, 5, 8, 12],
    "min_weight_fraction_leaf": [0.002, 0.005, 0.02, 0.05],
    "max_features": ["sqrt", 0.5],
}

RF_MIN_SAMPLES_LEAF_FLOOR = 5

# MLP training rule (§7, revised): early_stopping disabled so small development
# samples do not lose 10% validation splits with too few events; overfitting is
# controlled via L2 regularization (alpha) tuned by 10-fold CV and max_iter=500.
MLP_MAX_ITER = 500
MLP_EARLY_STOPPING = False
MLP_GRID = {
    "hidden_layer_sizes": [(16,), (32,), (64,), (32, 16), (64, 32)],
    "alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
    "learning_rate_init": [1e-4, 1e-3, 1e-2],
}

# 96 combinations; 768 with class_weight; 384 with focal loss.
XGB_GRID = {
    "max_depth": [2, 3, 4],
    "learning_rate": [0.03, 0.1],
    "n_estimators": [150, 400],
    "reg_lambda": [1, 10],
    "min_child_weight": [1, 5],
    "subsample": [0.8, 1.0],
}

CLASS_WEIGHT_VALUES = [2, 4, 6, 8, 10, 15, 20]
FOCAL_GAMMA_VALUES = [0.5, 1, 2, 3]

# --- Output locations ---
# Default results directory is results_v6/ so any prior results_v5/ is untouched.
STUDY_ROOT = REPO_ROOT
RESULTS_DIR = Path(os.environ.get("IMBSTAB_RESULTS", STUDY_ROOT / "results_v6"))
DEV_SAMPLE_DIR = RESULTS_DIR / "dev_samples"
EXPORTS_DIR = Path(os.environ.get("IMBSTAB_EXPORTS", STUDY_ROOT / "exports"))
TABLES_DIR = Path(os.environ.get("IMBSTAB_TABLES", STUDY_ROOT / "tables"))
FIGURES_DIR = Path(os.environ.get("IMBSTAB_FIGURES", STUDY_ROOT / "figures_R"))


def iter_sample_units(sizes=None, subsample_ids=None, sample_plan=None):
    """Yield (size, subsample_id) sorted by (size, subsample_id).

    subsample_id is 1-based (1..S).
    """
    plan = sample_plan if sample_plan is not None else SAMPLE_PLAN
    allowed_sids = set(subsample_ids) if subsample_ids is not None else None
    for n in sorted(sizes or list(plan.keys())):
        if n not in plan:
            continue
        for sid in range(1, plan[n] + 1):
            if allowed_sids is not None and sid not in allowed_sids:
                continue
            yield n, sid


def iter_cells(
    families=None,
    pathways=None,
    sizes=None,
    subsample_ids=None,
    sample_plan=None,
):
    """Yield (family, pathway, size, subsample_id) for the requested slice,
    skipping N/A cells, ordered by (size, subsample_id, family, pathway)."""
    fams = families or FAMILIES
    pws = pathways or PATHWAYS
    for n, sid in iter_sample_units(
        sizes=sizes, subsample_ids=subsample_ids, sample_plan=sample_plan
    ):
        for family in fams:
            for pathway in pws:
                if (family, pathway) in NA_CELLS:
                    continue
                yield family, pathway, n, sid
