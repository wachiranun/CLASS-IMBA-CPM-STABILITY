#!/bin/bash
# Chunked SLURM runner for HPC Erawan CMU (cpu partition).
#
# Erawan CMU cpu partition limits: 32 CPUs/job, 168 h walltime, 2 running /
# 3 submitted jobs per user. Dividing the 101 (size, subsample_id) sample
# units into 2 or 3 largest-first round-robin chunks fits comfortably inside
# those limits while keeping every node fully utilized.
#
# Usage (from repository root):
#   1. Run once before submitting:
#        python scripts/prepare_data.py
#   2. Submit 3 balanced chunks (recommended):
#        sbatch scripts/slurm_erawan_chunk.sh 0 3
#        sbatch scripts/slurm_erawan_chunk.sh 1 3
#        sbatch scripts/slurm_erawan_chunk.sh 2 3
#      (Or 2 chunks: 0 2 and 1 2.)
#   3. Completed cells checkpoint in $IMBSTAB_RESULTS (default: ./results_v6),
#      so if a job hits the 7-day limit simply resubmit the same command.

#SBATCH --job-name=imbstab_v6
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=168:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
mkdir -p logs

CHUNK_INDEX="${1:?Usage: sbatch scripts/slurm_erawan_chunk.sh CHUNK_INDEX N_CHUNKS [extra runner args]}"
N_CHUNKS="${2:?Usage: sbatch scripts/slurm_erawan_chunk.sh CHUNK_INDEX N_CHUNKS [extra runner args]}"
shift 2

# Auto-detect and activate the imbstab conda environment on Erawan CMU.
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

# Pin BLAS/OpenMP threads to 1 so parallelism comes strictly from joblib.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Results directory (never touches results_v5/).
export IMBSTAB_RESULTS="${IMBSTAB_RESULTS:-$PWD/results_v6}"

echo "Host: $(hostname) | CPUs: ${SLURM_CPUS_PER_TASK} | Chunk: ${CHUNK_INDEX}/${N_CHUNKS}"
echo "IMBSTAB_RESULTS=${IMBSTAB_RESULTS}"

python scripts/run_experiment.py \
    --chunk-index "${CHUNK_INDEX}" \
    --n-chunks "${N_CHUNKS}" \
    --bootstrap-jobs "${SLURM_CPUS_PER_TASK}" \
    --tune-jobs "${SLURM_CPUS_PER_TASK}" \
    "$@"
