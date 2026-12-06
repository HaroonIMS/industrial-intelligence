from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")

NOMINAL_US = 1e6 / 64000
GAP_THRESHOLD_US = NOMINAL_US * 1.5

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
    intervals_us = np.diff(time) * 1e6

    gap_indices = np.where(intervals_us > GAP_THRESHOLD_US)[0]

    for index in gap_indices:
        results.append({
            "bearing": path.parent.name,
            "file": path.name,
            "index": index,
            "start": time[index],
            "end": time[index + 1],
            "gap_us": intervals_us[index],
        })

print("=" * 75)
print("LONG TIMESTAMP GAPS ACROSS ALL RECORDINGS")
print("=" * 75)

print(f"Nominal interval: {NOMINAL_US:.4f} us")
print(f"Gap threshold: {GAP_THRESHOLD_US:.4f} us")
print(f"Total long gaps: {len(results)}")

for bearing in ["K001", "KA04", "KI04"]:
    group = [r for r in results if r["bearing"] == bearing]

    print(f"\n{bearing}: {len(group)} long gaps")

    for r in sorted(group, key=lambda x: x["gap_us"], reverse=True):
        print(
            f"  {r['file']}: "
            f"index={r['index']}, "
            f"time={r['start']:.6f}s, "
            f"gap={r['gap_us']:.4f} us"
        )

if results:
    print("\nLargest gap across all recordings:")
    largest = max(results, key=lambda x: x["gap_us"])
    print(largest)
