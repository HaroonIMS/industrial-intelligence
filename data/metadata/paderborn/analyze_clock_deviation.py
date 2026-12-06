from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")
TARGET_FS = 64000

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

    time = np.asarray(axis["Data"], dtype=np.float64).ravel()

    # Compare actual timestamps with an ideal 64 kHz grid.
    ideal_time = time[0] + np.arange(len(time)) / TARGET_FS

    deviation_us = (time - ideal_time) * 1e6

    intervals = np.diff(time)

    results.append({
        "bearing": path.parent.name,
        "file": path.name,
        "samples": len(time),
        "duration": time[-1] - time[0],
        "effective_rate": (len(time) - 1) / (time[-1] - time[0]),
        "mean_deviation": np.mean(deviation_us),
        "max_abs_deviation": np.max(np.abs(deviation_us)),
        "deviation_std": np.std(deviation_us),
        "short_intervals": int(np.sum(intervals < 1 / TARGET_FS * 0.5)),
    })

print("=" * 75)
print("CLOCK DEVIATION FROM IDEAL 64 kHz GRID")
print("=" * 75)

for bearing in ["K001", "KA04", "KI04"]:
    group = [r for r in results if r["bearing"] == bearing]

    deviations = [r["max_abs_deviation"] for r in group]
    rates = [r["effective_rate"] for r in group]

    print(f"\n{bearing}")
    print(f"  Recordings: {len(group)}")
    print(f"  Median effective sampling rate: {np.median(rates):.2f} Hz")
    print(f"  Median maximum deviation: {np.median(deviations):.4f} us")
    print(f"  Worst maximum deviation: {max(deviations):.4f} us")

print("\n" + "=" * 75)
print("MOST IRREGULAR RECORDINGS")
print("=" * 75)

for r in sorted(
    results,
    key=lambda x: x["max_abs_deviation"],
    reverse=True
)[:10]:
    print(
        f"{r['file']}: "
        f"samples={r['samples']}, "
        f"effective_rate={r['effective_rate']:.2f} Hz, "
        f"max_deviation={r['max_abs_deviation']:.4f} us, "
        f"deviation_std={r['deviation_std']:.4f} us"
    )

print("\nTotal recordings:", len(results))
