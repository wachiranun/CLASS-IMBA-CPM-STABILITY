#!/bin/bash
# SLURM job-array runner for HPC Erawan CMU: one task per (size, subsample_id) unit.
#
# Note: Erawan CMU's cpu partition caps concurrent/submitted jobs per user
# (typically 2 running / 3 submitted). Prefer scripts/slurm_erawan_chunk.sh
# when submitting on Erawan, or use this script when job-array quotas permit.
#
# Usage:
#   1. Run once: python scripts/prepare_data.py
#   2. Submit:
#        U=$(python scripts/run_experiment.py --n-sample-units)
#        sbatch --array=0-$((U-1))%2 scripts/slurm_array.sh

#SBATCH --job-name=imbstab_v6_arr
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=168:00:00
#SBATCH --output=logs/%x_%A_%a.out

set -euo pipefail
mkdir -p logs

if command -v module >/dev/null 2>&1; then
    module load anaconda3 >/dev/null 2>&1 || true
fi
if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]; then
    # shellcheck disable=SC1091
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
fi
set +u
conda activate imbstab
set -u

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export IMBSTAB_RESULTS="${IMBSTAB_RESULTS:-$PWD/results_v6}"

python scripts/run_experiment.py \
    --sample-unit-index "${SLURM_ARRAY_TASK_ID}" \
    --bootstrap-jobs "${SLURM_CPUS_PER_TASK}" \
    --tune-jobs "${SLURM_CPUS_PER_TASK}" \
    "$@"
