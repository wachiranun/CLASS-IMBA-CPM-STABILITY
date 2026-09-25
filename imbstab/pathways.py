"""Imbalance-correction pathway factory.

Data-level pathways return an imblearn sampler that operates in scaled space
(the pipeline scales continuous features first). The algorithm-level
pathway ('class_weight') has no sampler; it is expressed through the model's
hyperparameter grid in models.py. Sampler neighbour settings are imblearn
defaults.
"""

from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import ADASYN, SMOTENC

from . import config


def build_sampler(pathway: str):
    """Return a fresh sampler for a data-level pathway, else None."""
    rs = config.RANDOM_STATE
    if pathway in ("original", "class_weight", "focal"):
        return None
    if pathway == "smotenc":
        return SMOTENC(categorical_features=config.CATEGORICAL_IDX, random_state=rs)
    if pathway == "adasyn":
        return ADASYN(random_state=rs)
    if pathway == "smoteenn":
        return SMOTEENN(random_state=rs)
    if pathway == "smotetomek":
        return SMOTETomek(random_state=rs)
    raise ValueError(f"Unknown pathway '{pathway}'")
