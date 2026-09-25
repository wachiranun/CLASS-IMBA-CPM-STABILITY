"""Checkpointed experiment runner.

Runs any slice of the factorial; finished cells (manifest status 'complete')
are skipped, so the runner can be interrupted and re-invoked freely.

Examples (from the repository root):
    python scripts/run_experiment.py --status
    python scripts/run_experiment.py --families lr --sizes 500 1000
    python scripts/run_experiment.py --families rf                # whole family
    python scripts/run_experiment.py --families mlp --pathways original smotenc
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", nargs="+", choices=config.FAMILIES)
    parser.add_argument("--pathways", nargs="+", choices=config.PATHWAYS)
    parser.add_argument("--sizes", nargs="+", type=int, choices=config.SAMPLE_SIZES)
    parser.add_argument("--n-bootstrap", type=int, default=config.N_BOOTSTRAP,
                        help="override bootstrap count (for smoke runs only)")
    parser.add_argument("--bootstrap-jobs", type=int, default=1,
                        help="parallel workers for bootstrap refits "
                             "(deterministic; use allocated cores on HPC)")
    parser.add_argument("--cell-index", type=int, default=None,
                        help="run only the Nth cell (0-based) of the selected "
                             "slice — for HPC job arrays")
    parser.add_argument("--n-cells", action="store_true",
                        help="print the number of cells in the slice and exit "
                             "(for sizing job arrays)")
    parser.add_argument("--force", action="store_true",
                        help="recompute cells even if complete")
    parser.add_argument("--dry-run", action="store_true",
                        help="list what would run, then exit")
    parser.add_argument("--status", action="store_true",
                        help="print completion status of the slice, then exit")
    args = parser.parse_args()

    cells = list(config.iter_cells(args.families, args.pathways, args.sizes))

    if args.n_cells:
        print(len(cells))
        return 0

    if args.cell_index is not None:
        if not 0 <= args.cell_index < len(cells):
            print(f"--cell-index {args.cell_index} out of range "
                  f"(slice has {len(cells)} cells)")
            return 1
        cells = [cells[args.cell_index]]

    if args.status or args.dry_run:
        done = pending = 0
        for family, pathway, size in cells:
            complete = io.is_complete(family, pathway, size)
            done += complete
            pending += not complete
            marker = "DONE" if complete else "...."
            print(f"[{marker}] {family:>4} | {pathway:<12} | n={size}")
        print(f"\n{done} complete, {pending} pending "
              f"(of {len(cells)} cells in slice; "
              f"{len(config.NA_CELLS)} family/pathway combos are N/A)")
        return 0

    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    failures = []
    for family, pathway, size in cells:
        if not args.force and io.is_complete(family, pathway, size):
            print(f"skip {family}/{pathway}/n{size} (complete)")
            continue
        print(f"RUN  {family}/{pathway}/n{size} "
              f"(n_bootstrap={args.n_bootstrap})")
        t0 = time.time()
        try:
            run_cell(family, pathway, size, n_bootstrap=args.n_bootstrap,
                     bootstrap_jobs=args.bootstrap_jobs)
            print(f"done {family}/{pathway}/n{size} "
                  f"in {time.time() - t0:.0f}s")
        except Exception:
            failures.append((family, pathway, size))
            print(f"FAIL {family}/{pathway}/n{size}:")
            traceback.print_exc()

    if failures:
        print(f"\n{len(failures)} cell(s) failed: {failures}")
        return 1
    print("\nAll requested cells complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
