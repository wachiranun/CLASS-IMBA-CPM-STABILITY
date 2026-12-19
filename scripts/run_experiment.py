"""Checkpointed experiment runner (v6).

Runs any slice of the 2,424-cell factorial (101 development samples x 24
algorithm-by-pathway pairs). Completed cells (manifest status 'complete') are
skipped so interrupted jobs can be resubmitted freely.

Examples (from the repository root):
    python scripts/prepare_data.py
    python scripts/run_experiment.py --status
    python scripts/run_experiment.py --sizes 500 --subsample-ids 1 2 --n-bootstrap 5
    python scripts/run_experiment.py --chunk-index 0 --n-chunks 3 --bootstrap-jobs 32
    python scripts/run_experiment.py --sample-unit-index 0 --bootstrap-jobs 32
"""

import argparse
import sys
import time
import traceback
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imbstab import config, io  # noqa: E402
from imbstab.bootstrap import run_cell  # noqa: E402


def _assign_chunks(units: list[tuple[int, int]], n_chunks: int) -> list[list[tuple[int, int]]]:
    """Balance heavy (large-n) sample units across chunks via largest-first
    round-robin assignment."""
    ordered = sorted(units, key=lambda u: (-u[0], u[1]))
    chunks: list[list[tuple[int, int]]] = [[] for _ in range(n_chunks)]
    for i, u in enumerate(ordered):
        chunks[i % n_chunks].append(u)
    return chunks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", choices=config.FAMILIES)
    parser.add_argument("--pathways", nargs="+", choices=config.PATHWAYS)
    parser.add_argument("--sizes", nargs="+", type=int, choices=config.SAMPLE_SIZES)
    parser.add_argument("--subsample-ids", nargs="+", type=int, default=None)
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=None,
        help="override bootstrap count (for smoke tests only)",
    )
    parser.add_argument(
        "--bootstrap-jobs",
        type=int,
        default=1,
        help="parallel workers for bootstrap refits (use allocated CPUs on HPC)",
    )
    parser.add_argument(
        "--tune-jobs",
        type=int,
        default=-1,
        help="parallel workers for GridSearchCV (default: -1, or match allocated CPUs)",
    )
    parser.add_argument(
        "--sample-unit-index",
        type=int,
        default=None,
        help="run all selected scenarios for the Nth (size, subsample_id) unit (0-based)",
    )
    parser.add_argument(
        "--n-sample-units",
        action="store_true",
        help="print number of (size, subsample_id) units in slice and exit",
    )
    parser.add_argument(
        "--chunk-index",
        type=int,
        default=None,
        help="run chunk K (0-based) of balanced (size, subsample_id) units",
    )
    parser.add_argument(
        "--n-chunks",
        type=int,
        default=None,
        help="total number of chunks (use with --chunk-index)",
    )
    parser.add_argument(
        "--cell-index",
        type=int,
        default=None,
        help="run only the Nth cell (0-based) of the selected slice",
    )
    parser.add_argument(
        "--n-cells",
        action="store_true",
        help="print the number of cells in the slice and exit",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="recompute cells even if complete",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()

    units = list(
        config.iter_sample_units(sizes=args.sizes, subsample_ids=args.subsample_ids)
    )
    if args.n_sample_units:
        print(len(units))
        return 0

    if args.sample_unit_index is not None:
        if not 0 <= args.sample_unit_index < len(units):
            print(
                f"--sample-unit-index {args.sample_unit_index} out of range "
                f"(slice has {len(units)} units)"
            )
            return 1
        units = [units[args.sample_unit_index]]
    elif args.chunk_index is not None or args.n_chunks is not None:
        if args.chunk_index is None or args.n_chunks is None or args.n_chunks < 1:
            print("Both --chunk-index and --n-chunks (>=1) must be provided together.")
            return 1
        if not 0 <= args.chunk_index < args.n_chunks:
            print(
                f"--chunk-index {args.chunk_index} out of range for --n-chunks {args.n_chunks}"
            )
            return 1
        units = _assign_chunks(units, args.n_chunks)[args.chunk_index]

    unit_set = set(units)
    cells = [
        c
        for c in config.iter_cells(
            families=args.families,
            pathways=args.pathways,
            sizes=args.sizes,
            subsample_ids=args.subsample_ids,
        )
        if (c[2], c[3]) in unit_set
    ]

    if args.n_cells:
        print(len(cells))
        return 0

    if args.cell_index is not None:
        if not 0 <= args.cell_index < len(cells):
            print(
                f"--cell-index {args.cell_index} out of range "
                f"(slice has {len(cells)} cells)"
            )
            return 1
        cells = [cells[args.cell_index]]

    if args.status or args.dry_run:
        done = pending = 0
        for family, pathway, size, sid in cells:
            complete = io.is_complete(family, pathway, size, sid)
            done += complete
            pending += not complete
            if args.dry_run or len(cells) <= 200:
                marker = "DONE" if complete else "...."
                print(f"[{marker}] {family:>4} | {pathway:<12} | n={size:>5} | s={sid:>2}")
        print(
            f"\n{done} complete, {pending} pending "
            f"(of {len(cells)} cells in slice; "
            f"{len(unit_set)} sample units; "
            f"{len(config.NA_CELLS)} family/pathway combos are N/A)"
        )
        return 0

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    from sklearn.exceptions import ConvergenceWarning

    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    tune_jobs = args.tune_jobs
    failures = []
    for family, pathway, size, sid in cells:
        if not args.force and io.is_complete(family, pathway, size, sid):
            print(f"skip {family}/{pathway}/n{size}/s{sid} (complete)")
            continue
        n_boot = (
            args.n_bootstrap
            if args.n_bootstrap is not None
            else config.n_bootstrap_for_size(size)
        )
        print(f"RUN  {family}/{pathway}/n{size}/s{sid} (B={n_boot})")
        t0 = time.time()
        try:
            run_cell(
                family,
                pathway,
                size,
                sid,
                n_bootstrap=n_boot,
                bootstrap_jobs=args.bootstrap_jobs,
                tune_jobs=tune_jobs,
            )
            print(f"done {family}/{pathway}/n{size}/s{sid} in {time.time() - t0:.1f}s")
        except Exception:
            failures.append((family, pathway, size, sid))
            print(f"FAIL {family}/{pathway}/n{size}/s{sid}:")
            traceback.print_exc()

    if failures:
        print(f"\n{len(failures)} cell(s) failed: {failures}")
        return 1
    print("\nAll requested cells complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
