from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")

FS = 64000

# Match CWRU's physical window duration.
WINDOW_SIZE = round(2048 * FS / 12000)
STEP_SIZE = WINDOW_SIZE // 2

NOMINAL_INTERVAL = 1 / FS
SHORT_LIMIT = NOMINAL_INTERVAL * 0.5
LONG_LIMIT = NOMINAL_INTERVAL * 1.5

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
    intervals = np.diff(time)

    short = intervals < SHORT_LIMIT
    long = intervals > LONG_LIMIT

    total = 0
    affected = 0

    for start in range(0, len(time) - WINDOW_SIZE + 1, STEP_SIZE):
        end = start + WINDOW_SIZE

        has_short = np.any(short[start:end - 1])
        has_long = np.any(long[start:end - 1])

        total += 1

        if has_short or has_long:
            affected += 1

    results.append({
        "bearing": path.parent.name,
        "file": path.name,
        "total": total,
        "affected": affected,
    })

print("=" * 70)
print("PADERBORN QUALITY CHECK — CWRU-MATCHED WINDOW DURATION")
print("=" * 70)

print(f"Sampling rate: {FS} Hz")
print(f"Window size: {WINDOW_SIZE} samples")
print(f"Step size: {STEP_SIZE} samples")
print(f"Window duration: {WINDOW_SIZE / FS * 1000:.3f} ms")

for bearing in ["K001", "KA04", "KI04"]:
    group = [r for r in results if r["bearing"] == bearing]

    total = sum(r["total"] for r in group)
    affected = sum(r["affected"] for r in group)

    print(f"\n{bearing}")
    print("  Candidate windows:", total)
    print("  Affected windows:", affected)
    print("  Unaffected windows:", total - affected)

total = sum(r["total"] for r in results)
affected = sum(r["affected"] for r in results)

print("\nOVERALL")
print("  Recordings:", len(results))
print("  Candidate windows:", total)
print("  Affected windows:", affected)
print("  Unaffected windows:", total - affected)

if total:
    print(f"  Affected percentage: {100 * affected / total:.4f}%")
