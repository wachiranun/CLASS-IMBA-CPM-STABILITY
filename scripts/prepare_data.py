"""Pre-generate all shared data caches. RUN ONCE BEFORE LAUNCHING JOB ARRAYS.

Development samples are cached files shared by every cell. If many array jobs
start cold at the same time, they race to create the same caches; running this
first (on the login node or as a single dependency job) makes all subsequent
cell jobs read-only on shared data.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from imbstab import config  # noqa: E402
from imbstab.data import get_development_sample, load_gusto  # noqa: E402


def main() -> int:
    full = load_gusto()
    print(f"GUSTO-I cached: {len(full)} rows, "
          f"{int(full[config.OUTCOME].sum())} events")
    for size in config.SAMPLE_SIZES:
        X, y = get_development_sample(size)
        print(f"dev sample n={size}: {len(X)} rows, {int(y.sum())} events "
              f"(EPP {config.EPP[size]})")
    print("All development samples cached — job arrays are safe to launch.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
