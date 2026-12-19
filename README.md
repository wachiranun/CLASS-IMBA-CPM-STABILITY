# Class Imbalance Corrections & Prediction Stability (v6 — HPC Erawan CMU)

Revised simulation study evaluating four model families (`lr`, `rf`, `mlp`, `xgb`) across seven imbalance-handling pathways (`original`, `class_weight`, `focal`, `smotenc`, `adasyn`, `smoteenn`, `smotetomek`; 24 applicable pairs) on the GUSTO-I cohort (`N = 40,830`, `2,851` events, 8 predictors), using the **development sample** as the unit of inference.

## Key Design Changes (v6)

- **Minimum-overlap stratified subsampling** (no post-draw KS selection):
  - `S = 20` development samples at `n = 500, 1,000, 2,000, 6,000, 12,000` (balanced blocks; disjoint at 500/1,000/2,000; ~10.3% overlap at 6,000; ~25.8% overlap at 12,000)
  - `S = 1` at full cohort `n = 40,830`
  - Total: **101 development samples × 24 scenarios = 2,424 cells** (`MASTER_SEED = 20261217`)
- **Paired bootstrap**: `B = 200` replicates per development sample below full cohort; `B = 500` stored at `n = 40,830` (first 200 reported, compared against 500). Seeded solely from `(MASTER_SEED, size, subsample_id, replicate)`.
- **Primary estimator & metrics**: Honest **out-of-bag (OOB)** AUROC, OOB confusion counts (`TP, FP, TN, FN`) at risk thresholds `0.05`, `0.10` (primary), and `0.15`, pooled OOB calibration (`O/E ratio`, `cal_slope`, `ICI` via 5-knot RCS on `logit(clip(p, 1e-6, 1 - 1e-6))`), and individual stability (`MAPE`, `CII` at all 3 thresholds). **AUPRC has been removed.**
- **Prior-probability correction sensitivity**: Applied offline to OOB predictions for the four data-level pathways (`pi_resampled` vs `pi_boot`) and `class_weight` (`-ln(w)` / effective prevalence); `focal` is uncorrected (`NaN`).
- **MLP training rule**: `early_stopping=False`, `max_iter=500`, `alpha = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]` (75 candidates), logging any exceptions / non-finite / constant predictions to `training_failures.csv`.
- **Storage**: Per-individual `probabilities.parquet` saved in `float32` **only at landmark sizes** (`500, 2,000, 12,000, 40,830`; ~8 GB total). Default results directory is `results_v6/` (leaves any `results_v5/` untouched).

## Repository Layout

| Path | Contents |
|---|---|
| `imbstab/config.py` | Single source of truth for factorial, seeds, grids, thresholds, paths |
| `imbstab/data.py` | GUSTO-I loader and minimum-overlap stratified balanced-block sampling |
| `imbstab/models.py` | Pipelines, estimators (updated MLP rule), `FocalXGBClassifier`, weight extractor |
| `imbstab/pathways.py` | Resampler factory (`smotenc`, `adasyn`, `smoteenn`, `smotetomek`) |
| `imbstab/tuning.py` | 10-fold CV grid search (refit on prior-corrected Brier; no AP/AUPRC) |
| `imbstab/metrics.py` | AUROC, threshold counts, calibration (O/E, slope, 5-knot RCS ICI), MAPE, CII, SMD |
| `imbstab/bootstrap.py` | Paired bootstrap engine (`results_v6/{family}/{pathway}/n{size}/s{id}/`) |
| `imbstab/io.py` | Checkpointed storage and manifest read/write |
| `scripts/prepare_data.py` | Generates dev-sample caches, `subsample_manifest.csv`, `overlap_summary.csv` |
| `scripts/run_experiment.py` | Checkpointed CLI runner (supports `--chunk-index`, `--sample-unit-index`, `--cell-index`) |
| `scripts/slurm_erawan_chunk.sh` | Recommended HPC Erawan CMU batch script (32 CPUs, 64 GB, 168 h, 2–3 chunks) |
| `scripts/slurm_array.sh` | Optional SLURM job-array template (101 sample units) |
| `scripts/check_manifests.py` | Post-run gate checking manifests, failures, and runtimes |
| `scripts/make_exports.py` | Builds `exports/` CSV/parquet files for `make_figures.R` and `make_tables.py` |
| `scripts/make_tables.py` | Builds Dummy Tables v3 + §10 summaries (CSVs + `tables/manuscript_tables_v3.xlsx`) |
| `analysis/make_figures.R` | Publication figures in R/ggplot2 (19 Dec 2026 version) |
| `tests/test_pipeline.py` | Unit tests for subsampling, pairing, zero leakage, metrics, and alignment |

## Running on HPC Erawan CMU

Erawan CMU's `cpu` partition provides 32 CPUs/job, 168 h walltime, and limits concurrent/submitted jobs per user (typically 2 running / 3 submitted).

```bash
# 1. Create / activate environment (once)
conda env create -f environment.yml
conda activate imbstab

# 2. Pre-generate all 101 development samples, manifest, and overlap summary (once)
python scripts/prepare_data.py

# 3. Smoke test before launching the full run (isolated folder)
IMBSTAB_RESULTS=smoke_v6 python scripts/prepare_data.py --sizes 500 --n-samples 2
IMBSTAB_RESULTS=smoke_v6 python scripts/run_experiment.py --sizes 500 --subsample-ids 1 2 --n-bootstrap 5 --bootstrap-jobs 4

# 4. Submit 3 balanced largest-first chunks to Erawan cpu partition
sbatch scripts/slurm_erawan_chunk.sh 0 3
sbatch scripts/slurm_erawan_chunk.sh 1 3
sbatch scripts/slurm_erawan_chunk.sh 2 3

# 5. Monitor / check completion (resubmit the exact same sbatch line if a job hits 7 days)
squeue -u "$USER"
python scripts/run_experiment.py --status
python scripts/check_manifests.py

# 6. Export summaries, build Dummy Tables v3, and generate publication figures
python scripts/make_exports.py
python scripts/make_tables.py
Rscript analysis/make_figures.R all
```

## License

MIT. See `LICENSE`.
