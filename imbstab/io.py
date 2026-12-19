"""Cell result storage: layout, checkpointing, and manifests (v6).

Each cell (family, pathway, size, subsample_id) owns one directory under
results_v6/{family}/{pathway}/n{size}/s{subsample_id}/ and is the unit of
checkpointing: a cell with status 'complete' in its manifest is skipped unless
forced.
"""

import json
import platform
from datetime import datetime, timezone

import pandas as pd

from . import config


def cell_dir(family: str, pathway: str, size: int, subsample_id: int):
    return config.RESULTS_DIR / family / pathway / f"n{size}" / f"s{subsample_id}"


def is_complete(family: str, pathway: str, size: int, subsample_id: int) -> bool:
    manifest = cell_dir(family, pathway, size, subsample_id) / "manifest.json"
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
    subsample_id: int,
    *,
    tuning_cv: pd.DataFrame,
    best_params: dict,
    bootstrap_metrics: pd.DataFrame,
    cell_summary: dict,
    cell_summary_500: dict | None = None,
    probabilities: pd.DataFrame | None = None,
    smd_bootstrap: pd.DataFrame | None = None,
    training_failures: list[dict] | None = None,
    runtime_seconds: float,
    tuning_seconds: float,
    bootstrap_seconds: float,
    diagnostics: dict | None = None,
) -> None:
    d = cell_dir(family, pathway, size, subsample_id)
    d.mkdir(parents=True, exist_ok=True)

    tuning_cv.to_parquet(d / "tuning_cv.parquet", index=False)
    (d / "best_params.json").write_text(
        json.dumps(best_params, indent=2, default=str)
    )
    bootstrap_metrics.to_parquet(d / "bootstrap_metrics.parquet", index=False)
    (d / "cell_summary.json").write_text(
        json.dumps(cell_summary, indent=2, default=str)
    )
    if cell_summary_500 is not None:
        (d / "cell_summary_500.json").write_text(
            json.dumps(cell_summary_500, indent=2, default=str)
        )
    if probabilities is not None:
        probabilities.to_parquet(d / "probabilities.parquet", index=False)
    if smd_bootstrap is not None:
        smd_bootstrap.to_parquet(d / "smd_bootstrap.parquet", index=False)

    failures = training_failures if training_failures is not None else []
    (d / "training_failures.json").write_text(
        json.dumps(failures, indent=2, default=str)
    )

    n_boot = int(bootstrap_metrics["replicate"].max()) if len(bootstrap_metrics) else 0
    manifest = {
        "status": "complete",
        "family": family,
        "pathway": pathway,
        "size": int(size),
        "subsample_id": int(subsample_id),
        "epp": config.EPP[size],
        "n_bootstrap": n_boot,
        "n_bootstrap_reported": int(min(config.N_BOOTSTRAP_REPORTED, n_boot)),
        "master_seed": config.MASTER_SEED,
        "random_state": config.RANDOM_STATE,
        "thresholds": list(config.THRESHOLDS),
        "main_threshold": config.MAIN_THRESHOLD,
        "tuning_refit": config.TUNING_REFIT,
        "tuning_scoring": config.TUNING_SCORING,
        "ici_method": config.ICI_METHOD,
        "mlp_early_stopping": config.MLP_EARLY_STOPPING,
        "mlp_max_iter": config.MLP_MAX_ITER,
        "n_training_failures": len(failures),
        "probabilities_saved": probabilities is not None,
        **(diagnostics or {}),
        "tuning_seconds": round(tuning_seconds, 2),
        "bootstrap_seconds": round(bootstrap_seconds, 2),
        "runtime_seconds": round(runtime_seconds, 2),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "versions": _versions(),
    }
    # Written LAST so an interrupted cell is safely retried.
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2))


def load_manifest(family, pathway, size, subsample_id) -> dict:
    return json.loads(
        (cell_dir(family, pathway, size, subsample_id) / "manifest.json").read_text()
    )


def load_best_params(family, pathway, size, subsample_id) -> dict:
    return json.loads(
        (cell_dir(family, pathway, size, subsample_id) / "best_params.json").read_text()
    )


def load_tuning_cv(family, pathway, size, subsample_id) -> pd.DataFrame:
    return pd.read_parquet(
        cell_dir(family, pathway, size, subsample_id) / "tuning_cv.parquet"
    )


def load_bootstrap_metrics(family, pathway, size, subsample_id) -> pd.DataFrame:
    return pd.read_parquet(
        cell_dir(family, pathway, size, subsample_id) / "bootstrap_metrics.parquet"
    )


def load_cell_summary(family, pathway, size, subsample_id) -> dict:
    return json.loads(
        (cell_dir(family, pathway, size, subsample_id) / "cell_summary.json").read_text()
    )


def load_cell_summary_500(family, pathway, size, subsample_id) -> dict | None:
    p = cell_dir(family, pathway, size, subsample_id) / "cell_summary_500.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_probabilities(family, pathway, size, subsample_id) -> pd.DataFrame:
    return pd.read_parquet(
        cell_dir(family, pathway, size, subsample_id) / "probabilities.parquet"
    )


def load_smd(family, pathway, size, subsample_id) -> pd.DataFrame:
    return pd.read_parquet(
        cell_dir(family, pathway, size, subsample_id) / "smd_bootstrap.parquet"
    )


def load_training_failures(family, pathway, size, subsample_id) -> list[dict]:
    p = cell_dir(family, pathway, size, subsample_id) / "training_failures.json"
    return json.loads(p.read_text()) if p.exists() else []


def completed_cells(
    families=None,
    pathways=None,
    sizes=None,
    subsample_ids=None,
    sample_plan=None,
):
    """Yield (family, pathway, size, subsample_id) for every completed cell."""
    for family, pathway, size, sid in config.iter_cells(
        families=families,
        pathways=pathways,
        sizes=sizes,
        subsample_ids=subsample_ids,
        sample_plan=sample_plan,
    ):
        if is_complete(family, pathway, size, sid):
            yield family, pathway, size, sid
