# Class Imbalance Corrections Failed to Enhance Discrimination, Model Calibration, and Prediction Stability: An Empirical Simulation Study Based on Clinical Dataset

Source code for the simulation study reported in the manuscript above. The
code develops clinical prediction models with four learning algorithms under
seven ways of handling class imbalance, across eleven development sample
sizes, and quantifies discrimination, calibration, and prediction stability
of every combination with a paired bootstrap.

## Study design

- **Data**: the GUSTO-I trial dataset (40,830 patients, 2,851 thirty-day
  deaths, eight predictors: age, ST elevation, hypertension, sex,
  hypotension, tachycardia, previous myocardial infarction, systolic blood
  pressure). The file `gusto_dataset.xlsx` is included in this repository.
- **Model families**: penalized logistic regression (`lr`), random forest
  (`rf`), multilayer perceptron (`mlp`), gradient boosting (`xgb`).
- **Imbalance-correction pathways**: `original` (no correction),
  `class_weight` (cost-sensitive learning), `focal` (focal loss, XGBoost
  only), `smotenc`, `adasyn` (oversampling), `smoteenn`, `smotetomek`
  (combined over- and under-sampling). Cells that cannot exist are declared
  not applicable: MLP has no cost-sensitive option in scikit-learn, and only
  XGBoost exposes a custom objective for focal loss.
- **Sample-size ladder**: 500, 1,000, 2,000, 3,000, 6,000, 8,000, 12,000,
  16,000, 24,000, 32,000 and 40,830 (full data). Development samples are
  drawn by distribution-preserving stratified subsampling.
- **Cell**: one (family, pathway, size) combination, the unit of computation
  and checkpointing. The full factorial is 264 cells.
- **Preprocessing**: continuous predictors are standardized before any
  kNN-based resampling; the scaler is fit on training data only, inside
  every cross-validation fold and every bootstrap.
- **Tuning**: 10-fold grid search per cell. Resampling happens inside the
  folds, so validation folds contain only original data. The refit criterion
  is the prior-corrected Brier score: predicted risks are rescaled on the
  logit scale to undo the resampler's prevalence shift before scoring, which
  removes a confound that otherwise rewards interpolating candidates. Raw
  Brier, AUROC, average precision and expected calibration error are
  recorded for every candidate.
- **Internal validation**: 500 bootstrap resamples, seeded identically in
  every cell so all arms are compared on the same draws. Hyperparameters are
  frozen from the cell's grid search; the full development process
  (resampling and refit) is repeated in each bootstrap. Apparent, test,
  optimism and out-of-bag metrics are recorded per bootstrap, together with
  the test probability vector for stability, MAPE, CII and calibration.
- **Sensitivity analysis**: the full grid search is repeated inside the
  first 20 bootstraps in selected cells to bound what frozen tuning hides.

## Repository layout

| Path | Contents |
|---|---|
| `imbstab/config.py` | Every design constant: factorial, sample sizes, grids, tuning rule, thresholds |
| `imbstab/data.py` | Data loading and distribution-preserving subsampling |
| `imbstab/models.py` | Estimators, pipelines, focal-loss objective, grid construction |
| `imbstab/pathways.py` | Resampler factory for the data-level pathways |
| `imbstab/tuning.py` | Multi-metric grid search and refit rule |
| `imbstab/bootstrap.py` | Paired bootstrap internal validation for one cell |
| `imbstab/metrics.py` | Performance, calibration, stability and balance metrics |
| `imbstab/io.py` | Cell storage, checkpointing and manifests |
| `scripts/prepare_data.py` | Builds the shared development-sample caches (run once) |
| `scripts/run_experiment.py` | Checkpointed runner for any slice of the factorial |
| `scripts/run_sensitivity.py` | Tuning-depth sensitivity analysis |
| `scripts/check_manifests.py` | Post-hoc gate over cell manifests (interpolating fits, refit sacrifice, in-bag fraction) |
| `scripts/make_exports.py` | Long-format CSV exports from stored results |
| `scripts/make_figures.py` | Quick-look figures in Python |
| `scripts/slurm_array.sh` | SLURM job-array template, one task per cell |
| `analysis/make_figures.R` | Publication figures in R/ggplot2 from the exports |
| `environment.yml` | Conda environment with pinned versions |
| `gusto_dataset.xlsx` | The GUSTO-I dataset |

## Environment

```
conda env create -f environment.yml
conda activate imbstab
```

The R figure script needs R >= 4.2 with `arrow`, `readr`, `dplyr`, `tidyr`,
`ggplot2`, `ggh4x` and `purrr`.

## Running the study

All commands run from the repository root. Results are written to
`./results/` unless `IMBSTAB_RESULTS` points elsewhere; set it consistently
for every command below.

```
python scripts/prepare_data.py                          # once, builds dev-sample caches
python scripts/run_experiment.py --status               # what is done
python scripts/run_experiment.py --families lr          # one family
python scripts/run_experiment.py --families rf --sizes 500 1000 2000
python scripts/run_sensitivity.py                       # after the main cells
python scripts/check_manifests.py                       # tripwire gate
python scripts/make_exports.py                          # CSVs -> exports/
python scripts/make_figures.py                          # PNGs -> figures/
Rscript analysis/make_figures.R                         # PNGs -> figures_R/
```

Finished cells are skipped on re-run, so the runner can be interrupted
freely. The full factorial takes multiple days of compute on a workstation;
random-forest and MLP grid searches dominate.

### On a SLURM cluster

The cell is the unit of parallelism: 264 independent jobs.

```
python scripts/prepare_data.py                          # once, before any array
N=$(python scripts/run_experiment.py --n-cells)
sbatch --array=0-$((N-1))%12 scripts/slurm_array.sh
```

Edit the partition, account, environment activation and `IMBSTAB_RESULTS`
lines in `scripts/slurm_array.sh` for your site. Failed or timed-out tasks
are resubmitted with the same command; completed cells skip. The template
pins BLAS and OpenMP to one thread per process so parallelism comes from
joblib only.

## Outputs per cell

Each cell writes to `results/{family}/{pathway}/n{size}/`:

| File | Contents |
|---|---|
| `tuning_cv.parquet` | Full grid: mean, std and rank of AUROC, average precision, raw Brier, prior-corrected Brier and ECE per candidate |
| `best_params.json` | Winning hyperparameters, frozen for the bootstraps |
| `bootstrap_metrics.parquet` | 501 rows: developed model (id -1) plus 500 bootstraps, with `apparent_*`, `test_*` and `oob_*` metrics, `in_bag_fraction`, `n_oob`, `pi_resampled` |
| `probabilities.parquet` | Per-individual `prob_original` plus 500 test probability vectors (raw, uncorrected) |
| `smd_bootstrap.parquet` | Per-bootstrap standardized mean difference per predictor (data-level pathways only) |
| `manifest.json` | Status, seeds, runtime, package versions and the tripwire diagnostics |

`scripts/make_exports.py` collates these into `exports/`:
`discrimination_long.csv`, `estimator_comparison.csv`,
`stability_individual.csv`, `stability_summary.csv` and `smd_long.csv`.

## License

MIT. See `LICENSE`.
