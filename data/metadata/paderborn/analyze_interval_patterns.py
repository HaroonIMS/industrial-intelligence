from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")
NOMINAL_INTERVAL = 1 / 64000

for bearing in ["K001", "KA04", "KI04"]:
    print("\n" + "=" * 75)
    print(f"BEARING: {bearing}")
    print("=" * 75)

    paths = sorted((DATA_DIR / bearing).glob("*.mat"))

    for path in paths:
        loaded = loadmat(path, simplify_cells=True)

        recording = next(
            value for key, value in loaded.items()
            if not key.startswith("__")
        )

        axis = next(
            item for item in recording["X"]
            if item["Raster"] == "HostService"
        )

        time = np.asarray(axis["Data"], dtype=float).ravel()
        intervals_us = np.diff(time) * 1e6

        short = intervals_us < NOMINAL_INTERVAL * 0.5e6
        long = intervals_us > NOMINAL_INTERVAL * 1.5e6

        if np.any(short) or np.any(long):
            print(
                f"{path.name}: "
                f"samples={len(time)}, "
                f"short={np.sum(short)}, "
                f"long={np.sum(long)}, "
                f"min={np.min(intervals_us):.4f} us, "
                f"max={np.max(intervals_us):.4f} us, "
                f"mean={np.mean(intervals_us):.4f} us"
            )

            print(
                "  Interval percentiles (us):",
                np.round(
                    np.percentile(
                        intervals_us, [1, 10, 25, 50, 75, 90, 99]
                    ),
                    4
                )
            )

            # Count consecutive short intervals.
            changes = np.diff(
                np.r_[False, short, False].astype(int)
            )
            starts = np.where(changes == 1)[0]
            ends = np.where(changes == -1)[0]
            run_lengths = ends - starts

            if len(run_lengths):
                print(
                    f"  Short-interval groups: {len(run_lengths)}, "
                    f"longest group: {np.max(run_lengths)}"
                )
