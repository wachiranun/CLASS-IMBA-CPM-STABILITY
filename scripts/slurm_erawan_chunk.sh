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

# Pin BLAS/OpenMP threads to 1 so parallelism comes strictly from joblib.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Results directory (never touches results_v5/).
export IMBSTAB_RESULTS="${IMBSTAB_RESULTS:-$PWD/results_v6}"

echo "Host: $(hostname) | CPUs: ${SLURM_CPUS_PER_TASK} | Chunk: ${CHUNK_INDEX}/${N_CHUNKS}"
echo "Python: ${PYTHON_BIN} ($("${PYTHON_BIN}" --version))"
echo "IMBSTAB_RESULTS=${IMBSTAB_RESULTS}"

"${PYTHON_BIN}" -u scripts/run_experiment.py \
    --chunk-index "${CHUNK_INDEX}" \
    --n-chunks "${N_CHUNKS}" \
    --bootstrap-jobs "${SLURM_CPUS_PER_TASK}" \
    --tune-jobs "${SLURM_CPUS_PER_TASK}" \
    "$@"
