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

# Resolve Python inside the imbstab environment without relying on conda init
# (and without letting module load anaconda3 shadow Python 3.13 with base 3.9).
PYTHON_BIN=""
if [ -n "${IMBSTAB_PYTHON:-}" ] && [ -x "${IMBSTAB_PYTHON}" ]; then
    PYTHON_BIN="${IMBSTAB_PYTHON}"
elif [ -n "${CONDA_PREFIX:-}" ] && [[ "${CONDA_PREFIX}" == *imbstab* ]] && [[ "${CONDA_PREFIX}" != *imbstab_r* ]] && [ -x "${CONDA_PREFIX}/bin/python" ]; then
    PYTHON_BIN="${CONDA_PREFIX}/bin/python"
else
    for cand in \
        "$HOME/.conda/envs/imbstab/bin/python" \
        "$HOME/miniconda3/envs/imbstab/bin/python" \
        "$HOME/anaconda3/envs/imbstab/bin/python" \
        "$HOME/miniforge3/envs/imbstab/bin/python"; do
        if [ -x "$cand" ]; then
            PYTHON_BIN="$cand"
            break
        fi
    done
fi
if [ -z "${PYTHON_BIN}" ]; then
    echo "ERROR: Could not locate imbstab Python. Run 'conda activate imbstab' before sbatch or set IMBSTAB_PYTHON." >&2
    exit 1
fi
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export IMBSTAB_RESULTS="${IMBSTAB_RESULTS:-$PWD/results_v6}"

"${PYTHON_BIN}" -u scripts/run_experiment.py \
    --sample-unit-index "${SLURM_ARRAY_TASK_ID}" \
    --bootstrap-jobs "${SLURM_CPUS_PER_TASK}" \
    --tune-jobs "${SLURM_CPUS_PER_TASK}" \
    "$@"
