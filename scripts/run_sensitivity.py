"""Tuning-depth sensitivity analysis.

The main protocol freezes hyperparameters after one grid search per cell.
This script quantifies what that assumption hides: for selected cells
(config.SENSITIVITY_*), it re-runs the FULL grid search inside each of the
first 20 bootstraps and records the re-tuned test performance next to the
frozen-parameter test performance from the main results.

Output: results/sensitivity/{family}/{pathway}/n{size}/retune.parquet
with one row per bootstrap: chosen params (re-tuned) and both test metrics.

Run AFTER the corresponding main cells are complete.
"""

import sys
import time
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imbstab import config, io  # noqa: E402
from imbstab.data import get_development_sample  # noqa: E402
from imbstab.metrics import discrimination_metrics  # noqa: E402
from imbstab.tuning import tune_cell  # noqa: E402


def run_sensitivity_cell(family: str, pathway: str, size: int) -> None:
    out_dir = config.SENSITIVITY_DIR / family / pathway / f"n{size}"
    out_file = out_dir / "retune.parquet"
    if out_file.exists():
        print(f"skip {family}/{pathway}/n{size} (sensitivity done)")
        return
    if not io.is_complete(family, pathway, size):
        print(f"SKIP {family}/{pathway}/n{size}: main cell not complete yet")
        return

    X, y = get_development_sample(size)
    data = pd.concat([X, y], axis=1)
    frozen = io.load_bootstrap_metrics(family, pathway, size).set_index("bootstrap_id")

    rows = []
    for i in range(config.SENSITIVITY_N_BOOTSTRAP):
        t0 = time.time()
        sample = data.sample(
            n=len(data), replace=True, random_state=config.RANDOM_STATE + i
        ).reset_index(drop=True)
        X_boot = sample[config.PREDICTORS]
        y_boot = sample[config.OUTCOME]

        # Full development process on the bootstrap sample: grid search
        # (tuned on the bootstrap), then evaluate on the development sample.
        # The prior correction rides along automatically — tune_cell derives
        # the resampled prevalence from whatever sample it is handed.
        best_pipeline, _, best_params, diagnostics = tune_cell(
            family, pathway, X_boot, y_boot
        )
        p_test = best_pipeline.predict_proba(X)[:, 1]
        retuned = discrimination_metrics(y, p_test)

        rows.append(
            {
                "bootstrap_id": i,
                "retuned_params": str(best_params),
                **{f"retuned_test_{k}": v for k, v in retuned.items()},
                "frozen_test_roc_auc": frozen.loc[i, "test_roc_auc"],
                "frozen_test_auprc": frozen.loc[i, "test_auprc"],
                "retuned_pi_resampled": diagnostics["pi_resampled"],
                "retuned_auc_sacrificed": diagnostics["auc_sacrificed"],
                "tuning_seconds": round(time.time() - t0, 1),
            }
        )
        print(f"  {family}/{pathway}/n{size} bootstrap {i + 1}/"
              f"{config.SENSITIVITY_N_BOOTSTRAP} ({rows[-1]['tuning_seconds']}s)")

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(out_file)
    print(f"done {family}/{pathway}/n{size}")


def main() -> int:
    warnings.filterwarnings("ignore")
    for family in config.FAMILIES:
        for pathway in config.SENSITIVITY_PATHWAYS:
            if (family, pathway) in config.NA_CELLS:
                continue
            for size in config.SENSITIVITY_SIZES:
                run_sensitivity_cell(family, pathway, size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
