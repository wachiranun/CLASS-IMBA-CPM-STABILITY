"""Model-family factory: estimators, pipelines, and hyperparameter grids.

Each family is wrapped in an imblearn Pipeline:

    scaler (continuous features only) -> sampler (data-level pathways) -> model

so that inside cross-validation folds and bootstrap refits, scaling is fit on
training data only and resampling happens in scaled space.
"""

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from scipy.special import expit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from . import config
from .pathways import build_sampler


class ContinuousScaler(BaseEstimator, TransformerMixin):
    """Standardize a fixed set of continuous columns in place.

    Unlike ColumnTransformer this preserves column order and DataFrame output,
    so SMOTENC's positional categorical indices stay valid.
    """

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        cols = self.columns or []
        self.means_ = X[cols].mean()
        self.stds_ = X[cols].std(ddof=0).replace(0, 1.0)
        return self

    def transform(self, X):
        X = X.copy()
        cols = self.columns or []
        X[cols] = (X[cols] - self.means_) / self.stds_
        return X

    def inverse_transform(self, X):
        X = X.copy()
        cols = self.columns or []
        X[cols] = X[cols] * self.stds_ + self.means_
        return X


class FocalObjective:
    """Pure gamma-focal loss as an XGBoost custom objective.

    FL(p, y) = -y (1-p)^g log p - (1-y) p^g log(1-p), with p = sigmoid(margin)
    and no alpha class-weighting term (that axis belongs to the class_weight
    arm). Returns per-sample gradient and Hessian w.r.t. the margin; g=0
    recovers plain log loss. The Hessian is clipped at a small positive floor
    because focal loss is not convex in the margin everywhere and XGBoost
    requires positive curvature for its Newton step.
    """

    def __init__(self, gamma: float):
        self.gamma = gamma

    def __call__(self, y_true, margin):
        g = self.gamma
        y = np.asarray(y_true, dtype=float)
        p = expit(np.asarray(margin, dtype=float))
        eps = 1e-12
        log_p = np.log(np.clip(p, eps, 1.0))
        log_1p = np.log(np.clip(1.0 - p, eps, 1.0))

        # d/dx of the y=1 term, and its second derivative.
        grad1 = g * p * (1 - p) ** g * log_p - (1 - p) ** (g + 1)
        hess1 = p * (1 - p) ** g * (
            g * ((1 - p - g * p) * log_p + (1 - p)) + (g + 1) * (1 - p)
        )
        # y=0 term by the symmetry p <-> 1-p, x <-> -x.
        grad0 = p ** (g + 1) - g * (1 - p) * p ** g * log_1p
        hess0 = (1 - p) * p ** g * (
            g * ((p - g * (1 - p)) * log_1p + p) + (g + 1) * p
        )

        grad = y * grad1 + (1 - y) * grad0
        hess = np.maximum(y * hess1 + (1 - y) * hess0, 1e-16)
        return grad, hess

    def __repr__(self):
        return f"focal(gamma={self.gamma})"


class FocalXGBClassifier(XGBClassifier):
    """XGBClassifier trained with the focal objective; gamma is searchable.

    predict_proba applies the sigmoid to the raw margin explicitly rather than
    trusting the booster's transform, which is undefined for custom
    objectives. base_score is pinned to 0.5 (zero margin) so the additive
    model starts from p=0.5 in every fit.
    """

    def __init__(self, *, focal_gamma: float = 2.0, **kwargs):
        kwargs.setdefault("base_score", 0.5)
        super().__init__(**kwargs)
        self.focal_gamma = focal_gamma

    def get_xgb_params(self):
        # focal_gamma is consumed here, not by the booster; dropping it
        # silences the per-fit "parameter not used" warning.
        params = super().get_xgb_params()
        params.pop("focal_gamma", None)
        return params

    def fit(self, X, y, **kwargs):
        self.objective = FocalObjective(self.focal_gamma)
        return super().fit(X, y, **kwargs)

    def predict_proba(self, X, **kwargs):
        margin = super().predict(X, output_margin=True, **kwargs)
        p1 = expit(margin)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, **kwargs):
        return (self.predict_proba(X, **kwargs)[:, 1] >= 0.5).astype(int)


def build_estimator(family: str, pathway: str = "original"):
    """Fresh unfitted estimator with fixed (non-searched) settings."""
    rs = config.RANDOM_STATE
    if family == "lr":
        return LogisticRegression(random_state=rs, max_iter=1000)
    if family == "rf":
        # min_samples_leaf is a fixed floor, not a searched knob: sklearn
        # enforces it jointly with the searched min_weight_fraction_leaf, and
        # it is what stops a weighted or small-n cell from reaching leaves of
        # one or two patients (see config.RF_MIN_SAMPLES_LEAF_FLOOR).
        return RandomForestClassifier(
            random_state=rs,
            n_jobs=1,
            min_samples_leaf=config.RF_MIN_SAMPLES_LEAF_FLOOR,
        )
    if family == "mlp":
        return MLPClassifier(random_state=rs, max_iter=1000, early_stopping=True)
    if family == "xgb":
        if pathway == "focal":
            return FocalXGBClassifier(
                random_state=rs, tree_method="hist", n_jobs=1,
            )
        return XGBClassifier(
            random_state=rs, tree_method="hist", n_jobs=1,
            eval_metric="logloss", objective="binary:logistic",
        )
    raise ValueError(f"Unknown family '{family}'")


def build_pipeline(family: str, pathway: str) -> Pipeline:
    if (family, pathway) in config.NA_CELLS:
        raise ValueError(f"Cell ({family}, {pathway}) is declared N/A")
    sampler = build_sampler(pathway)
    steps = [("scaler", ContinuousScaler(columns=config.CONTINUOUS))]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", build_estimator(family, pathway)))
    return Pipeline(steps)


def _balanced_ratio(y: pd.Series) -> float:
    """n_negative / n_positive — XGBoost's analogue of class_weight='balanced'."""
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    return neg / pos if pos else 1.0


def _prefixed(grid, prefix="model__"):
    if isinstance(grid, list):
        return [{f"{prefix}{k}": v for k, v in g.items()} for g in grid]
    return {f"{prefix}{k}": v for k, v in grid.items()}


def build_param_grid(family: str, pathway: str, y: pd.Series):
    """Hyperparameter grid for GridSearchCV over the pipeline.

    For the class_weight pathway, weighting parameters are crossed with the
    family's base grid (LR, RF and XGB; MLP has no class-weight option).
    """
    if family == "lr":
        base = [dict(g) for g in config.LR_GRID]
    elif family == "rf":
        base = dict(config.RF_GRID)
    elif family == "mlp":
        base = dict(config.MLP_GRID)
    elif family == "xgb":
        base = dict(config.XGB_GRID)
    else:
        raise ValueError(f"Unknown family '{family}'")

    if pathway == "focal":
        if family != "xgb":
            raise ValueError(f"No focal-loss support for family '{family}'")
        base["focal_gamma"] = list(config.FOCAL_GAMMA_VALUES)
    elif pathway == "class_weight":
        weight_dicts = [{0: 1, 1: v} for v in config.CLASS_WEIGHT_VALUES]
        if family == "lr":
            for g in base:
                g["class_weight"] = ["balanced"] + weight_dicts
        elif family == "rf":
            base["class_weight"] = (
                ["balanced", "balanced_subsample"] + weight_dicts
            )
        elif family == "xgb":
            base["scale_pos_weight"] = (
                [round(_balanced_ratio(y), 3)] + list(config.CLASS_WEIGHT_VALUES)
            )
        else:
            raise ValueError(f"No class-weight support for family '{family}'")

    return _prefixed(base)


def grid_size(grid) -> int:
    """Number of hyperparameter combinations in a grid."""
    if isinstance(grid, list):
        return sum(grid_size(g) for g in grid)
    return int(np.prod([len(v) for v in grid.values()])) if grid else 0
