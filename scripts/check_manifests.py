"""Run-time tripwire gate over completed cell manifests.

A tuning failure can be invisible while a run executes: if the tuner selects
an interpolating model, the apparent AUROC reaches 1.000 and nothing in the
pipeline objects, yet the bootstrap optimism correction is no longer valid
for that cell. These checks flag such cells from the manifests each cell
writes.

They are a POST-HOC gate, not assertions inside the run. imbstab/io.py writes
manifest.json last, after every data file, which is what makes a killed cell
safe to retry; raising inside run_cell would leave the cell permanently
un-checkpointed and a resubmitted job array would re-run and re-fail it.
Reading the manifests afterwards costs no compute and keeps the evidence.

Usage (IMBSTAB_RESULTS must be set if results live outside ./results, as for
every other results-touching command):

    python scripts/check_manifests.py            # gate all completed cells
    python scripts/check_manifests.py --verbose  # print every cell, not just flags

Exit status is 1 if anything is flagged, so it can gate a shell pipeline.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imbstab import config  # noqa: E402

# An apparent AUROC this high means the model reproduces its own training
# labels: an interpolating fit, for which optimism correction is not valid at
# all.
APPARENT_AUC_CEILING = 0.99

# Cross-validated AUC surrendered by the refit relative to the best available
# candidate. A prevalence-confounded refit can give away several hundredths
# of AUC under oversampling and ~0 under no resampling, so 0.02 sits well
# clear of healthy cells while catching that failure early. A magnitude, not
# a rank: Brier and AUC are *expected* to disagree somewhat, so a rank
# threshold would fire on healthy cells.
AUC_SACRIFICED_CEILING = 0.02

# Theoretical 1 - (1 - 1/N)^N -> 0.632. A cell far off this means the in-bag
# index reconstruction in bootstrap.py is wrong, which would invalidate every
# oob_* number in the cell.
IN_BAG_FRACTION_RANGE = (0.62, 0.64)


def iter_manifests():
    for family, pathway, size in config.iter_cells():
        path = config.RESULTS_DIR / family / pathway / f"n{size}" / "manifest.json"
        if path.exists():
            yield json.loads(path.read_text())


def check(manifest: dict) -> list[str]:
    """Return a list of human-readable violations for one cell."""
    problems = []

    if manifest.get("tuning_refit") != config.TUNING_REFIT:
        problems.append(
            f"tuning_refit={manifest.get('tuning_refit')!r} "
            f"(expected {config.TUNING_REFIT!r}) - stale clone?"
        )

    apparent = manifest.get("apparent_roc_auc")
    if apparent is not None and apparent >= APPARENT_AUC_CEILING:
        problems.append(
            f"apparent_roc_auc={apparent:.4f} - interpolating fit; "
            "optimism correction is not valid for this cell"
        )

    sacrificed = manifest.get("auc_sacrificed")
    if sacrificed is not None and sacrificed > AUC_SACRIFICED_CEILING:
        problems.append(
            f"auc_sacrificed={sacrificed:.4f} - the refit gave away "
            f"{sacrificed:.3f} AUC against the best candidate "
            f"(rank {manifest.get('selected_rank_test_AUC')} of "
            f"{manifest.get('n_candidates')})"
        )

    frac = manifest.get("mean_in_bag_fraction")
    if frac is not None and not (
        IN_BAG_FRACTION_RANGE[0] <= frac <= IN_BAG_FRACTION_RANGE[1]
    ):
        problems.append(
            f"mean_in_bag_fraction={frac:.4f} - expected ~0.632; the "
            "out-of-bag index reconstruction is suspect"
        )

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verbose", action="store_true",
                        help="print a line for every cell, not only flagged ones")
    args = parser.parse_args()

    manifests = list(iter_manifests())
    if not manifests:
        print(f"No manifests under {config.RESULTS_DIR} - nothing to check.")
        print("Is IMBSTAB_RESULTS set correctly?")
        return 1

    flagged = 0
    corrected_differs = 0
    for m in manifests:
        cell = f"{m['family']}/{m['pathway']}/n{m['size']}"
        problems = check(m)
        if m.get("raw_brier_would_select_same") is False:
            corrected_differs += 1
        if problems:
            flagged += 1
            print(f"FLAG {cell}")
            for p in problems:
                print(f"       {p}")
        elif args.verbose:
            print(
                f"ok   {cell}  apparent={m.get('apparent_roc_auc')} "
                f"sacrificed={m.get('auc_sacrificed')} "
                f"pi_res={m.get('pi_resampled')}"
            )

    print(f"\n{len(manifests)} cells checked, {flagged} flagged.")
    # Not a problem, a measurement: how often a raw-Brier refit would have
    # picked a different winner than the prior-corrected refit.
    print(
        f"{corrected_differs} cells where raw Brier would have selected a "
        f"different candidate than the prior-corrected refit."
    )
    return 1 if flagged else 0


if __name__ == "__main__":
    raise SystemExit(main())
