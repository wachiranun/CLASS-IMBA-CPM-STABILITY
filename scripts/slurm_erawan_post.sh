#!/bin/bash
# Post-processing SLURM job for HPC Erawan CMU (compute node only).
#
# Runs manifest diagnostics, long-format exports, Dummy Tables v3, and all
# 45 R/ggplot2 publication figures on a compute node (32 GB RAM) so heavy
# parquet/arrow operations never hit login-node memory limits.
#
# Prerequisites:
#   - conda env `imbstab` (Python 3.13)
#   - conda env `imbstab_r` (R + arrow/readr/dplyr/tidyr/ggplot2/purrr)
#   - mkdir -p logs
#
# Usage (from repository root):
#   mkdir -p logs
#   conda activate imbstab
#   sbatch scripts/slurm_erawan_post.sh
#
# Optional overrides:
#   IMBSTAB_RESULTS=/path/to/results_v6
#   IMBSTAB_PYTHON=/path/to/envs/imbstab/bin/python
#   IMBSTAB_RSCRIPT=/path/to/envs/imbstab_r/bin/Rscript
#   FIG_TARGET=all   (default: all; e.g. discrimination, calibration, smd)

#SBATCH --job-name=imbstab_post
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
mkdir -p logs

# --- Resolve imbstab Python (without invoking conda init / base Python 3.9) ---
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
    echo "ERROR: Could not locate imbstab Python. Activate imbstab before sbatch or set IMBSTAB_PYTHON." >&2
    exit 1
fi

# --- Resolve imbstab_r Rscript ---
RSCRIPT_BIN=""
if [ -n "${IMBSTAB_RSCRIPT:-}" ] && [ -x "${IMBSTAB_RSCRIPT}" ]; then
    RSCRIPT_BIN="${IMBSTAB_RSCRIPT}"
else
    for cand in \
        "$HOME/.conda/envs/imbstab_r/bin/Rscript" \
        "$HOME/miniconda3/envs/imbstab_r/bin/Rscript" \
        "$HOME/anaconda3/envs/imbstab_r/bin/Rscript" \
        "$HOME/miniforge3/envs/imbstab_r/bin/Rscript"; do
        if [ -x "$cand" ]; then
            RSCRIPT_BIN="$cand"
            break
        fi
    done
fi

export IMBSTAB_RESULTS="${IMBSTAB_RESULTS:-$PWD/results_v6}"
export IMBSTAB_EXPORTS="${IMBSTAB_EXPORTS:-$PWD/exports}"
export IMBSTAB_TABLES="${IMBSTAB_TABLES:-$PWD/tables}"
export IMBSTAB_FIGURES="${IMBSTAB_FIGURES:-$PWD/figures_R}"
FIG_TARGET="${1:-${FIG_TARGET:-all}}"

echo "Host: $(hostname) | CPUs: ${SLURM_CPUS_PER_TASK} | Mem: 32G"
echo "Python:  ${PYTHON_BIN} ($("${PYTHON_BIN}" --version))"
echo "Rscript: ${RSCRIPT_BIN:-NOT FOUND}"
echo "Results: ${IMBSTAB_RESULTS}"

echo "=== [1/4] Manifest & runtime check ==="
"${PYTHON_BIN}" -u scripts/check_manifests.py || echo "Note: check_manifests reported diagnostic flags above (continuing to exports)."

echo "=== [2/4] Building exports ==="
"${PYTHON_BIN}" -u scripts/make_exports.py

echo "=== [3/4] Building Dummy Tables v3 ==="
"${PYTHON_BIN}" -u scripts/make_tables.py

echo "=== [4/4] Generating publication figures (${FIG_TARGET}) ==="
if [ -n "${RSCRIPT_BIN}" ]; then
    R_BIN_DIR="$(dirname "${RSCRIPT_BIN}")"
    PATH="${R_BIN_DIR}:${PATH}" "${RSCRIPT_BIN}" analysis/make_figures.R "${FIG_TARGET}"
    echo "Total PNGs in ${IMBSTAB_FIGURES}: $(find "${IMBSTAB_FIGURES}" -maxdepth 1 -name '*.png' | wc -l)"
else
    echo "WARNING: imbstab_r Rscript not found — skipping R figures." >&2
    echo "Create it on a compute node with:" >&2
    echo "  srun --partition=cpu --cpus-per-task=4 --mem=16G --time=01:00:00 conda create -n imbstab_r -c conda-forge r-base r-arrow r-readr r-dplyr r-tidyr r-ggplot2 r-purrr -y" >&2
    exit 1
fi

echo "Post-processing complete."
