"""Run-time tripwire gate and runtime/failure summary over completed manifests (v6).

Usage:
    python scripts/check_manifests.py
    python scripts/check_manifests.py --verbose
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imbstab import config  # noqa: E402

APPARENT_AUC_CEILING = 0.99
AUC_SACRIFICED_CEILING = 0.02
IN_BAG_FRACTION_RANGE = (0.60, 0.66)


def iter_manifests():
    for family, pathway, size, sid in config.iter_cells():
        path = (
            config.RESULTS_DIR
            / family
            / pathway
            / f"n{size}"
            / f"s{sid}"
            / "manifest.json"
        )
        if path.exists():
            yield json.loads(path.read_text())


def check(manifest: dict) -> list[str]:
    problems = []

    if manifest.get("tuning_refit") != config.TUNING_REFIT:
        problems.append(
            f"tuning_refit={manifest.get('tuning_refit')!r} "
            f"(expected {config.TUNING_REFIT!r})"
        )

    if manifest.get("ici_method") != config.ICI_METHOD:
        problems.append(
            f"ici_method={manifest.get('ici_method')!r} "
            f"(expected {config.ICI_METHOD!r})"
        )

    apparent = manifest.get("apparent_roc_auc")
    if apparent is not None and apparent >= APPARENT_AUC_CEILING:
        problems.append(
            f"apparent_roc_auc={apparent:.4f} - possible interpolating fit"
        )

    sacrificed = manifest.get("auc_sacrificed")
    if sacrificed is not None and sacrificed > AUC_SACRIFICED_CEILING:
        problems.append(
            f"auc_sacrificed={sacrificed:.4f} "
            f"(rank {manifest.get('selected_rank_test_AUC')} of "
            f"{manifest.get('n_candidates')})"
        )

    frac = manifest.get("mean_in_bag_fraction")
    if frac is not None and not (
        IN_BAG_FRACTION_RANGE[0] <= frac <= IN_BAG_FRACTION_RANGE[1]
    ):
        problems.append(
            f"mean_in_bag_fraction={frac:.4f} - expected ~0.632"
        )

    n_fail = manifest.get("n_training_failures", 0)
    if n_fail > 0:
        problems.append(f"n_training_failures={n_fail}")

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    manifests = list(iter_manifests())
    if not manifests:
        print(f"No manifests under {config.RESULTS_DIR} - nothing to check.")
        return 1

    flagged = 0
    corrected_differs = 0
    total_failures = 0
    by_size = defaultdict(lambda: {"count": 0, "tune": 0.0, "boot": 0.0, "total": 0.0})

    for m in manifests:
        cell = f"{m['family']}/{m['pathway']}/n{m['size']}/s{m['subsample_id']}"
        problems = check(m)
        if m.get("raw_brier_would_select_same") is False:
            corrected_differs += 1
        total_failures += int(m.get("n_training_failures", 0))

        sz = m["size"]
        by_size[sz]["count"] += 1
        by_size[sz]["tune"] += float(m.get("tuning_seconds", 0.0))
        by_size[sz]["boot"] += float(m.get("bootstrap_seconds", 0.0))
        by_size[sz]["total"] += float(m.get("runtime_seconds", 0.0))

        if problems:
            flagged += 1
            print(f"FLAG {cell}")
            for p in problems:
                print(f"       {p}")
        elif args.verbose:
            print(
                f"ok   {cell}  apparent={m.get('apparent_roc_auc')} "
                f"sacrificed={m.get('auc_sacrificed')} "
                f"tune={m.get('tuning_seconds')}s boot={m.get('bootstrap_seconds')}s"
            )

    print(f"\n{len(manifests)} cells checked, {flagged} flagged.")
    print(f"{total_failures} total training failure event(s) logged.")
    print(
        f"{corrected_differs} cells where raw Brier would have selected a "
        "different candidate than the prior-corrected refit."
    )
    print("\nRuntime summary by sample size:")
    for sz in sorted(by_size):
        d = by_size[sz]
        print(
            f"  n={sz:>5}: {d['count']:>4} cells | "
            f"tune={d['tune']/60:7.1f}m | boot={d['boot']/60:7.1f}m | "
            f"total={d['total']/60:7.1f}m"
        )
    return 1 if flagged else 0


if __name__ == "__main__":
    raise SystemExit(main())
