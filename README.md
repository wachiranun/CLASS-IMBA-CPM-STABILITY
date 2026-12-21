# Class Imbalance Corrections & Prediction Stability (v6 — HPC Erawan CMU)

Revised simulation study evaluating four model families (`lr`, `rf`, `mlp`, `xgb`) across seven imbalance-handling pathways (`original`, `class_weight`, `focal`, `smotenc`, `adasyn`, `smoteenn`, `smotetomek`; 24 applicable pairs) on the GUSTO-I cohort (`N = 40,830`, `2,851` events, 8 predictors), using the **development sample** as the unit of inference.

## Key Design Changes (v6)

- **Minimum-overlap stratified subsampling** (no post-draw KS selection):
  - `S = 20` development samples at `n = 500, 1,000, 2,000, 6,000, 12,000` (balanced blocks; disjoint at 500/1,000/2,000; ~10.3% overlap at 6,000; ~25.8% overlap at 12,000)
  - `S = 1` at full cohort `n = 40,830`
  - Total: **101 development samples × 24 scenarios = 2,424 cells** (`MASTER_SEED = 20261217`)
- **Paired bootstrap**: `B = 200` replicates per development sample below full cohort; `B = 500` stored at `n = 40,830` (first 200 reported, compared against 500). Seeded solely from `(MASTER_SEED, size, subsample_id, replicate)`.
- **Primary estimator & metrics**: Honest **out-of-bag (OOB)** AUROC, OOB confusion counts (`TP, FP, TN, FN`) at risk thresholds `0.05`, `0.10` (primary), and `0.15`, pooled OOB calibration (`O/E ratio`, `cal_slope`, `ICI` via 5-knot RCS on `logit(clip(p, 1e-6, 1 - 1e-6))`), and individual stability (`MAPE`, `CII` at all 3 thresholds). **AUPRC has been removed.**
- **Prior-probability correction sensitivity**: Applied offline to the four data-level resampling pathways (`SMOTE-NC`, `ADASYN`, `SMOTE-ENN`, `SMOTE-Tomek`) using replicate `pi_resampled` vs `pi_boot`. `No correction (original)`, `Class weighting`, and `Focal loss` are excluded.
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
| `scripts/slurm_erawan_chunk.sh` | HPC Erawan CMU compute job: runs one balanced chunk (32 CPUs, 64 GB, 168 h) |
| `scripts/slurm_erawan_post.sh` | HPC Erawan CMU compute job: runs manifests check, exports, Dummy Tables v3, and R figures (4 CPUs, 32 GB, 2 h) |
| `scripts/slurm_array.sh` | Optional SLURM job-array template (101 sample units) |
| `scripts/check_manifests.py` | Post-run gate checking manifests, failures, and runtimes |
| `scripts/make_exports.py` | Builds `exports/` CSV/parquet files for `make_figures.R` and `make_tables.py` |
| `scripts/make_exports_pc.py` | Offline prior-probability correction exports (`sample_level_pc.csv`, `replicate_pc_long.csv`, `stability_individual_pc.parquet`, `pc_shifts.parquet`) |
| `scripts/make_tables.py` | Builds Dummy Tables v3 + §10 summaries (CSVs + `tables/manuscript_tables_v3.xlsx`) |
| `scripts/make_tables_pc.py` | Builds Prior-Corrected Supplementary Tables (`tables/prior_corrected/*.csv` + `tables/manuscript_tables_v3_prior_corrected.xlsx`) |
| `analysis/make_figures.R` | Publication figures in R/ggplot2 (45 main/supp PNGs + 28 prior-corrected `supp_pc_*.png`) |
| `tests/test_pipeline.py` | Unit tests for subsampling, pairing, zero leakage, metrics, and alignment |

---

## HPC Erawan CMU Runbook (Compute Nodes Only)

> **Policy:** Never run Python/R computation, data preparation, exports, or figure generation directly on the Erawan login node (the login node enforces strict CPU/RAM caps and will `SIGKILL` heavy jobs). Use the login node **only** for `git`, `mkdir`, `sbatch`, `squeue`, `sacct`, and reading logs. Every computation step below runs on the `cpu` partition (`srun` or `sbatch`).
>
> **Erawan `cpu` partition limits:** 32 CPUs/job, 168 h (7 days) walltime, up to 2 running / 3 submitted jobs per user.

### Step 0 — Clone / Update Repository & Prepare Scripts (Login Node)

```bash
git clone https://github.com/wachiranun/CLASS-IMBA-CPM-STABILITY.git
cd CLASS-IMBA-CPM-STABILITY

# Or, if already cloned:
# git pull origin main

# Strip Windows CRLF line endings, set executable permissions, and create logs/ BEFORE any sbatch
sed -i 's/\r$//' scripts/*.sh
chmod +x scripts/*.sh
mkdir -p logs
```

### Step 1 — Create Conda Environments on a Compute Node (Once)

Use two separate conda environments (`imbstab` for Python 3.13 simulation & tables; `imbstab_r` for R + `arrow` figures) so R and Python binaries never conflict:

```bash
# Python 3.13 environment for simulation, exports, and Dummy Tables v3
srun --partition=cpu --cpus-per-task=4 --mem=16G --time=01:00:00 \
    conda env create -f environment.yml

# R environment (pre-built conda-forge binaries; avoids compiling Arrow C++ from source)
srun --partition=cpu --cpus-per-task=4 --mem=16G --time=01:00:00 \
    conda create -n imbstab_r -c conda-forge \
    r-base r-arrow r-readr r-dplyr r-tidyr r-ggplot2 r-purrr -y
```

Verify both environment paths:

```bash
conda activate imbstab
which python && python --version        # should show .../envs/imbstab/bin/python and Python 3.13.x
ls -l "$HOME/.conda/envs/imbstab_r/bin/Rscript" 2>/dev/null || conda env list
```

### Step 2 — Run Unit Tests & Pre-Generate All 101 Development Samples (Compute Node)

Run once **before** launching the simulation chunks so all jobs read the exact same cached `.parquet` samples (`MASTER_SEED = 20261217`):

```bash
conda activate imbstab

# Run unit tests on a compute node
srun --partition=cpu --cpus-per-task=4 --mem=16G --time=00:20:00 \
    "$(which python)" -m unittest discover -s tests -v

# Pre-generate all 101 development samples, subsample_manifest.csv, and overlap_summary.csv
srun --partition=cpu --cpus-per-task=4 --mem=16G --time=00:20:00 \
    "$(which python)" -u scripts/prepare_data.py
```

### Step 3 — Optional End-to-End Smoke Test (Compute Node)

Verify the entire pipeline (data prep -> tuning/bootstrap -> exports -> tables -> 45 R figures) in an isolated folder without touching `results_v6/`:

```bash
conda activate imbstab
srun --partition=cpu --cpus-per-task=8 --mem=32G --time=01:00:00 \
    bash -c '
      set -euo pipefail
      export IMBSTAB_RESULTS=smoke_v6_results
      export IMBSTAB_EXPORTS=smoke_v6_exports
      export IMBSTAB_TABLES=smoke_v6_tables
      export IMBSTAB_FIGURES=smoke_v6_figures
      export IMBSTAB_N_SAMPLES=2
      export IMBSTAB_N_BOOT=5
      PY="'"$(which python)"'"
      RS="$HOME/.conda/envs/imbstab_r/bin/Rscript"

      "$PY" -u scripts/prepare_data.py --sizes 500 --n-samples 2
      "$PY" -u scripts/run_experiment.py --families lr --sizes 500 --subsample-ids 1 2 --n-bootstrap 5 --bootstrap-jobs 8 --tune-jobs 8
      "$PY" -u scripts/check_manifests.py || true
      "$PY" -u scripts/make_exports.py
      "$PY" -u scripts/make_tables.py
      PATH="$(dirname "$RS"):$PATH" "$RS" analysis/make_figures.R all
      rm -rf smoke_v6_results smoke_v6_exports smoke_v6_tables smoke_v6_figures
      echo "Smoke test passed and cleaned up."
    '
```

### Step 4 — Submit the Full Study (2,424 Cells in 3 Balanced Chunks)

Always ensure `imbstab` is active and `logs/` exists before calling `sbatch`. Each chunk uses 32 CPUs, 64 GB RAM, 7-day walltime, and writes checkpoints to `results_v6/`:

```bash
conda activate imbstab
mkdir -p logs

sbatch scripts/slurm_erawan_chunk.sh 0 3
sbatch scripts/slurm_erawan_chunk.sh 1 3
sbatch scripts/slurm_erawan_chunk.sh 2 3
```

> **Resuming after walltime/preemption:** Completed cells write `manifest.json` last and are skipped automatically. If any chunk reaches the 7-day limit, resubmit the exact same `sbatch scripts/slurm_erawan_chunk.sh <K> 3` command.

### Step 5 — Monitor Progress (Safe Lightweight Commands on Login Node)

```bash
# Active / pending jobs
squeue -u "$USER" -o "%.10i %.12j %.6t %.10M %.10l %.4C %.8m %.20R"

# Completed / failed job history (ExitCode, Elapsed, MaxRSS)
sacct -u "$USER" --starttime=today -o JobID,JobName,Partition,State,ExitCode,Elapsed,MaxRSS

# Live logs (verify the first lines show Python 3.13 inside envs/imbstab)
ls -lt logs/
tail -n 30 logs/imbstab_v6_*.out

# Fast count of completed cells (target: 2424)
find results_v6 -name "manifest.json" | wc -l

# Detailed status report (run on a compute node)
srun --partition=cpu --cpus-per-task=1 --mem=4G --time=00:10:00 \
    "$(which python)" scripts/run_experiment.py --status
```

### Step 6 — Post-Processing: Exports, Dummy Tables v3, Prior-Corrected Sensitivity & All 73 R Figures (Compute Node)

Once all 2,424 cells are complete (`find results_v6 -name "manifest.json" | wc -l` == `2424`), submit the post-processing job to a compute node (32 GB RAM):

```bash
conda activate imbstab
mkdir -p logs

# Full post-processing: main (45 PNGs + manuscript_tables_v3.xlsx) AND prior-corrected (28 PNGs + manuscript_tables_v3_prior_corrected.xlsx)
sbatch scripts/slurm_erawan_post.sh

# Or run ONLY the offline prior-probability correction tables & 28 supplementary figures (zero retraining):
sbatch scripts/slurm_erawan_post.sh pc_only
```

Wait for `imbstab_post` to finish (`squeue -u "$USER"`), then inspect the log and verify all outputs:

```bash
tail -n 40 logs/imbstab_post_*.out
ls -lh exports/
ls -lh tables/ tables/prior_corrected/
ls -lh figures_R/*.png | wc -l          # 45 main + 28 supp_pc = 73 PNGs
ls -lh figures_R/supp_pc_*.png | wc -l  # 28 prior-corrected PNGs
ls -lSh figures_R/*.png | tail -n 5     # confirm no tiny/corrupted PNGs
```

To regenerate only a single figure target on a compute node (e.g., `discrimination`, `classification`, `calibration`, `stability`, `mape`, `cii`, `smd`, `supp`, `supp_pc`):

```bash
sbatch scripts/slurm_erawan_post.sh supp_pc
```

---

## Troubleshooting on HPC Erawan CMU

| Symptom | Cause | Fix |
|---|---|---|
| Job fails in 1 s (`ExitCode 1:0`, `MaxRSS 0`) and no log file appears | `logs/` directory did not exist before `sbatch` | Run `mkdir -p logs` before submitting `sbatch` |
| `CondaError: Run 'conda init' before 'conda activate'` or `TypeError: unsupported operand type(s) for \|: 'type' and 'NoneType'` | Non-interactive SLURM shell ran system `base` Python 3.9 instead of `imbstab` Python 3.13 | Always run `conda activate imbstab` before `sbatch` (or set `export IMBSTAB_PYTHON=/path/to/envs/imbstab/bin/python`). The updated `slurm_erawan_*.sh` scripts invoke `imbstab/bin/python` directly and never load `base` Python 3.9 |
| `Rscript analysis/make_figures.R` stops silently mid-run leaving a ~5 KB broken `.png` | Login-node OOM killer terminated `R` | Delete the truncated PNG and run `sbatch scripts/slurm_erawan_post.sh` (runs on a 32 GB compute node; `make_figures.R` now also clears `individual_cache` after each model family) |
| `Error in library(arrow): there is no package called 'arrow'` | System R lacks `arrow` | Create the `imbstab_r` conda env in Step 1 (`conda-forge` binaries) and run via `slurm_erawan_post.sh` |
| `bad interpreter` or `\r` errors in `.sh` scripts | Windows CRLF line endings pushed to Linux | Run `sed -i 's/\r$//' scripts/*.sh && chmod +x scripts/*.sh` |

## License

MIT. See `LICENSE`.
