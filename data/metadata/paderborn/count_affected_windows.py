from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")

FS = 64000
WINDOW_SIZE = 2048
STEP_SIZE = 1024

WINDOW_DURATION = WINDOW_SIZE / FS
NOMINAL_INTERVAL = 1 / FS

# Examine two gap-severity thresholds.
THRESHOLDS = {
    "more_than_2_samples": 2 * NOMINAL_INTERVAL,
    "more_than_10_samples": 10 * NOMINAL_INTERVAL,
}

results = []

for path in sorted(DATA_DIR.glob("*/*.mat")):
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

    duration = time[-1] - time[0]

    window_starts = (
        time[0]
        + np.arange(
            int((duration - WINDOW_DURATION) / (STEP_SIZE / FS)) + 1
        ) * (STEP_SIZE / FS)
    )

    intervals = np.diff(time)
    interval_ends = time[1:]

    row = {
        "bearing": path.parent.name,
        "file": path.name,
        "total_windows": len(window_starts),
    }

    for name, threshold in THRESHOLDS.items():
        gap_indices = np.where(intervals > threshold)[0]

        affected = 0

        for index in gap_indices:
            gap_start = time[index]
            gap_end = time[index + 1]

            crosses_gap = (
                (window_starts < gap_end)
                & (window_starts + WINDOW_DURATION > gap_start)
            )

            affected += int(np.sum(crosses_gap))

        row[name] = affected

    results.append(row)

print("=" * 75)
print("PADERBORN WINDOW QUALITY REPORT")
print("=" * 75)

for name in THRESHOLDS:
    total = sum(r[name] for r in results)
    print(f"\n{name}:")
    print(f"  Affected windows: {total}")

print("\n" + "=" * 75)
print("TOTAL DATASET")
print("=" * 75)

print("Recordings:", len(results))
print("Candidate windows:", sum(r["total_windows"] for r in results))

for name in THRESHOLDS:
    total = sum(r[name] for r in results)
    print(f"{name}: {total} windows")

print("\nRecordings with affected windows:")

for r in results:
    if r["more_than_10_samples"] > 0:
        print(
            f"{r['file']}: "
            f"{r['more_than_10_samples']} affected windows"
        )
