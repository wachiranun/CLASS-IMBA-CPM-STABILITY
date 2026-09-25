"""Cell result storage: layout, checkpointing, and manifests.

Each cell (family, pathway, size) owns one directory under results/ and is the
unit of recomputation: a cell with status 'complete' in its manifest is never
run again unless forced.
"""

import json
import platform
from datetime import datetime, timezone

import pandas as pd

from . import config


def cell_dir(family: str, pathway: str, size: int):
    return config.RESULTS_DIR / family / pathway / f"n{size}"


def is_complete(family: str, pathway: str, size: int) -> bool:
    manifest = cell_dir(family, pathway, size) / "manifest.json"
    if not manifest.exists():
        return False
    try:
        return json.loads(manifest.read_text())["status"] == "complete"
    except (json.JSONDecodeError, KeyError):
        return False


def _versions() -> dict:
    import imblearn
    import numpy
    import sklearn
    import xgboost

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "imblearn": imblearn.__version__,
        "xgboost": xgboost.__version__,
    }


def save_cell(
    family: str,
    pathway: str,
    size: int,
    *,
    tuning_cv: pd.DataFrame,
    best_params: dict,
    bootstrap_metrics: pd.DataFrame,
    probabilities: pd.DataFrame,
    smd_bootstrap: pd.DataFrame | None,
    runtime_seconds: float,
    diagnostics: dict | None = None,
) -> None:
    d = cell_dir(family, pathway, size)
    d.mkdir(parents=True, exist_ok=True)

    tuning_cv.to_parquet(d / "tuning_cv.parquet")
    (d / "best_params.json").write_text(
        json.dumps(best_params, indent=2, default=str)
    )
    bootstrap_metrics.to_parquet(d / "bootstrap_metrics.parquet")
    probabilities.to_parquet(d / "probabilities.parquet")
    if smd_bootstrap is not None:
        smd_bootstrap.to_parquet(d / "smd_bootstrap.parquet")

    manifest = {
        "status": "complete",
        "family": family,
        "pathway": pathway,
        "size": size,
        "epp": config.EPP[size],
        "n_bootstrap": int(
            bootstrap_metrics["bootstrap_id"].max() + 1
        ),
        "random_state": config.RANDOM_STATE,
        "threshold": config.THRESHOLD,
        "tuning_refit": config.TUNING_REFIT,
        "tuning_scoring": config.TUNING_SCORING,
        # Run-time tripwire diagnostics. Recorded, never asserted: this
        # manifest is written LAST, after every data file, which is what makes
        # a killed cell safe to retry. Raising on a violation would leave the
        # cell permanently un-checkpointed, so a resubmitted job array would
        # re-run and re-fail it forever. scripts/check_manifests.py reads
        # these after the run.
        **(diagnostics or {}),
        "runtime_seconds": round(runtime_seconds, 1),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "versions": _versions(),
    }
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2))


def load_bootstrap_metrics(family, pathway, size) -> pd.DataFrame:
    return pd.read_parquet(cell_dir(family, pathway, size) / "bootstrap_metrics.parquet")


def load_probabilities(family, pathway, size) -> pd.DataFrame:
    return pd.read_parquet(cell_dir(family, pathway, size) / "probabilities.parquet")


def load_smd(family, pathway, size) -> pd.DataFrame:
    return pd.read_parquet(cell_dir(family, pathway, size) / "smd_bootstrap.parquet")


def completed_cells(families=None, pathways=None, sizes=None):
    """Yield (family, pathway, size) for every completed cell in the slice."""
    for family, pathway, size in config.iter_cells(families, pathways, sizes):
        if is_complete(family, pathway, size):
            yield family, pathway, size
