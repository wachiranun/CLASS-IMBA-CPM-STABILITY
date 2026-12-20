#!/bin/bash
# Post-processing SLURM job for HPC Erawan CMU (compute node only).
#
# Runs manifest diagnostics, main exports, Dummy Tables v3, offline
# prior-probability correction exports & supplementary tables, and R/ggplot2
# figures on a compute node (32 GB RAM).
#
# Usage (from repository root):
#   mkdir -p logs
#   conda activate imbstab
#   sbatch scripts/slurm_erawan_post.sh             # full post-processing (45 main + 28 PC PNGs)
#   sbatch scripts/slurm_erawan_post.sh pc_only     # offline prior-correction tables & 28 PC PNGs only
#   sbatch scripts/slurm_erawan_post.sh all         # main exports, tables, and 45 main PNGs only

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

MODE="${1:-all_with_pc}"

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

echo "Host: $(hostname) | CPUs: ${SLURM_CPUS_PER_TASK} | Mode: ${MODE}"
echo "Python:  ${PYTHON_BIN} ($("${PYTHON_BIN}" --version))"
echo "Rscript: ${RSCRIPT_BIN:-NOT FOUND}"
echo "Results: ${IMBSTAB_RESULTS}"

if [ "${MODE}" = "pc_only" ]; then
    echo "=== [1/3] Building offline prior-corrected exports ==="
    "${PYTHON_BIN}" -u scripts/make_exports_pc.py --n-jobs "${SLURM_CPUS_PER_TASK}"

    echo "=== [2/3] Building prior-corrected Supplementary Tables ==="
    "${PYTHON_BIN}" -u scripts/make_tables_pc.py

    FIG_TARGET="supp_pc"
    echo "=== [3/3] Generating 28 prior-corrected Supplementary Figures ==="
else
    echo "=== [1/6] Manifest & runtime check ==="
    "${PYTHON_BIN}" -u scripts/check_manifests.py || echo "Note: check_manifests reported diagnostic flags above (continuing)."

    echo "=== [2/6] Building main exports ==="
    "${PYTHON_BIN}" -u scripts/make_exports.py

    echo "=== [3/6] Building main Dummy Tables v3 ==="
    "${PYTHON_BIN}" -u scripts/make_tables.py

    if [ "${MODE}" = "all_with_pc" ]; then
        echo "=== [4/6] Building offline prior-corrected exports ==="
        "${PYTHON_BIN}" -u scripts/make_exports_pc.py --n-jobs "${SLURM_CPUS_PER_TASK}"

        echo "=== [5/6] Building prior-corrected Supplementary Tables ==="
        "${PYTHON_BIN}" -u scripts/make_tables_pc.py
    fi

    FIG_TARGET="${MODE}"
    echo "=== [6/6] Generating R publication figures (${FIG_TARGET}) ==="
fi

if [ -n "${RSCRIPT_BIN}" ]; then
    R_BIN_DIR="$(dirname "${RSCRIPT_BIN}")"
    PATH="${R_BIN_DIR}:${PATH}" "${RSCRIPT_BIN}" analysis/make_figures.R "${FIG_TARGET}"
    echo "Total PNGs in ${IMBSTAB_FIGURES}: $(find "${IMBSTAB_FIGURES}" -maxdepth 1 -name '*.png' | wc -l)"
else
    echo "WARNING: imbstab_r Rscript not found — skipping R figures." >&2
    exit 1
fi

echo "Post-processing (${MODE}) complete."
