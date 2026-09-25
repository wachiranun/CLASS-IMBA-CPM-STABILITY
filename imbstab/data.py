"""GUSTO-I loading and distribution-preserving development samples.

The development sample at each ladder size is drawn once, cached to disk, and
shared by every family and pathway so that arm comparisons are paired.
"""

import pandas as pd
from scipy.stats import ks_2samp
from sklearn.model_selection import StratifiedShuffleSplit

from . import config


def load_gusto() -> pd.DataFrame:
    """Load the analysis columns of GUSTO-I (cached as parquet for speed)."""
    cache = config.DEV_SAMPLE_DIR / "gusto_full.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = pd.read_excel(config.DATA_FILE)
    data = df[config.PREDICTORS + [config.OUTCOME]].copy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(cache)
    return data


def distribution_preserving_sample(
    data: pd.DataFrame,
    sample_size: int,
    n_splits: int = config.SAMPLING_N_SPLITS,
    random_state: int = config.RANDOM_STATE,
) -> pd.DataFrame:
    """Stratified subsample minimizing the mean KS statistic across predictors.

    Draws `n_splits` stratified candidates and keeps the one whose predictor
    distributions best match the full data.
    """
    splitter = StratifiedShuffleSplit(
        n_splits=n_splits, train_size=sample_size, random_state=random_state
    )
    best_indices, best_avg_ks = None, float("inf")
    for idx, _ in splitter.split(data, data[config.OUTCOME]):
        sample = data.iloc[idx]
        stats = [
            ks_2samp(data[f], sample[f]).statistic for f in config.PREDICTORS
        ]
        avg_ks = sum(stats) / len(stats)
        if avg_ks < best_avg_ks:
            best_avg_ks, best_indices = avg_ks, idx
    return data.iloc[best_indices].copy()


def get_development_sample(size: int) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) for a ladder size; cached so all cells share one sample."""
    cache = config.DEV_SAMPLE_DIR / f"dev_n{size}.parquet"
    if cache.exists():
        sample = pd.read_parquet(cache)
    else:
        full = load_gusto()
        if size >= len(full):
            sample = full.copy()
        else:
            sample = distribution_preserving_sample(full, size)
        cache.parent.mkdir(parents=True, exist_ok=True)
        sample.to_parquet(cache)
    return sample[config.PREDICTORS], sample[config.OUTCOME]
