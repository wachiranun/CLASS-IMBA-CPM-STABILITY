#!/bin/bash
# SLURM job-array template: one array task per experiment cell.
#
# EDIT FOR YOUR CLUSTER before submitting: the #SBATCH partition/account/
# time/memory lines, the environment-activation block, and IMBSTAB_RESULTS.
#
# Usage:
#   1. Run once:   python scripts/prepare_data.py
#   2. Size the array (264 cells for the full factorial):
#        N=$(python scripts/run_experiment.py --n-cells)
#        sbatch --array=0-$((N-1))%12 scripts/slurm_array.sh
#      (%12 throttles concurrent tasks; set it from your per-user core cap
#       divided by --cpus-per-task.)
#
# To run a subset (e.g. one family), add the same filter flags to BOTH the
# --n-cells call and the run line below, e.g. --families rf.
#
# Completed cells checkpoint and are skipped, so a partially failed array can
# simply be resubmitted with the same command.

#SBATCH --job-name=imbstab
#SBATCH --partition=compute          # EDIT: your compute partition
##SBATCH --account=YOUR_ACCOUNT      # EDIT and uncomment if your site requires one
#SBATCH --cpus-per-task=16           # grid search and bootstrap refits use all of them
#SBATCH --mem=48G                    # The largest random-forest cells (n=40,830
                                     # under oversampling, 16 workers) peak
                                     # near 18 GB; 48G leaves headroom.
#SBATCH --time=04:00:00              # About 4x the slowest measured cell
                                     # (random forest, class-weight, n=40,830
                                     # at ~1 h on 16 cores).
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
mkdir -p logs

# EDIT: activate the imbstab environment the way your cluster expects, e.g.
#   module load miniconda && conda activate imbstab
# or
#   source ~/miniforge3/etc/profile.d/conda.sh && conda activate imbstab
conda activate imbstab

# One BLAS/OpenMP thread per process: parallelism comes from joblib
# (grid-search folds and bootstrap refits), not nested math threads.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

# EDIT: where cell results are written (a few GB for the full factorial).
# Every command that touches results (prepare_data, --status, sensitivity,
# exports, check_manifests) must export the same path. Leave unset to use
# ./results inside the repository.
export IMBSTAB_RESULTS="${IMBSTAB_RESULTS:-$PWD/results}"

# Extra args are forwarded to the runner, so a filtered slice can be
# submitted without recomputing global cell indices, e.g.:
#   sbatch --array=0-1 scripts/slurm_array.sh --families rf --pathways class_weight smoteenn --sizes 40830
# --cell-index is 0-based WITHIN the filtered slice.
python scripts/run_experiment.py \
    --cell-index "${SLURM_ARRAY_TASK_ID}" \
    --bootstrap-jobs "${SLURM_CPUS_PER_TASK}" \
    "$@"
