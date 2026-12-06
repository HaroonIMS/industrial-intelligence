from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")

FS = 64000
NOMINAL_US = 1e6 / FS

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

    short_count = int(np.sum(intervals_us < NOMINAL_US * 0.5))
    long_count = int(np.sum(intervals_us > NOMINAL_US * 1.5))

    duration = time[-1] - time[0]
    expected_samples = round(duration * FS) + 1

    results.append({
        "bearing": path.parent.name,
        "file": path.name,
        "samples": len(time),
        "expected": expected_samples,
        "difference": len(time) - expected_samples,
        "short": short_count,
        "long": long_count,
    })

print("=" * 75)
print("PADERBORN RECORDING QUALITY SUMMARY")
print("=" * 75)

for bearing in ["K001", "KA04", "KI04"]:
    group = [r for r in results if r["bearing"] == bearing]

    print(f"\n{bearing}")
    print("  Recordings:", len(group))
    print("  Short-interval recordings:", sum(r["short"] > 0 for r in group))
    print("  Long-gap recordings:", sum(r["long"] > 0 for r in group))
    print("  Recordings with neither:", sum(
        r["short"] == 0 and r["long"] == 0 for r in group
    ))

    print("  Median sample-count difference:",
          np.median([r["difference"] for r in group]))

print("\n" + "=" * 75)
print("OVERALL")
print("=" * 75)

print("Total recordings:", len(results))
print("With short intervals:", sum(r["short"] > 0 for r in results))
print("With long gaps:", sum(r["long"] > 0 for r in results))
print("With both:", sum(r["short"] > 0 and r["long"] > 0 for r in results))
print("With neither:", sum(r["short"] == 0 and r["long"] == 0 for r in results))

print("\nLargest positive sample-count differences:")

for r in sorted(results, key=lambda x: x["difference"], reverse=True)[:10]:
    print(
        f"{r['file']}: "
        f"actual={r['samples']}, "
        f"expected={r['expected']}, "
        f"difference={r['difference']}, "
        f"short={r['short']}, long={r['long']}"
    )
