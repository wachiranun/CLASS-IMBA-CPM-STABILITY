"""Pre-generate all shared development-sample caches, manifest, and overlap summary.

RUN ONCE BEFORE LAUNCHING HPC JOBS so concurrent workers only read shared data.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imbstab import config  # noqa: E402
from imbstab.data import prepare_all_samples  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        choices=config.SAMPLE_SIZES,
        default=None,
        help="subset of sample sizes (default: all 6 sizes)",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=None,
        help="override S for non-full sizes (for smoke tests only)",
    )
    parser.add_argument(
        "--master-seed",
        type=int,
        default=config.MASTER_SEED,
        help=f"master seed (default: {config.MASTER_SEED})",
    )
    args = parser.parse_args()

    sizes = args.sizes if args.sizes is not None else config.SAMPLE_SIZES
    sample_plan = {}
    for n in sorted(sizes):
        if n == config.FULL_SIZE:
            sample_plan[n] = 1
        elif args.n_samples is not None:
            sample_plan[n] = args.n_samples
        else:
            sample_plan[n] = config.SAMPLE_PLAN[n]

    manifest_df, overlap_df = prepare_all_samples(
        sample_plan=sample_plan,
        master_seed=args.master_seed,
        save_to_disk=True,
    )

    print(
        f"Prepared {len(manifest_df):,} manifest rows across "
        f"{sum(sample_plan.values())} development samples "
        f"in {config.RESULTS_DIR}"
    )
    print(overlap_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
