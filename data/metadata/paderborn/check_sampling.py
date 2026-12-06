from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")

measurements = {
    "HostService": [],
    "Mech_4kHz": [],
    "Temp_1Hz": [],
}

for path in sorted(DATA_DIR.glob("*/*.mat")):
    loaded = loadmat(path, simplify_cells=True)
    recording = next(
        value for key, value in loaded.items()
        if not key.startswith("__")
    )

    for axis in recording["X"]:
        raster = axis["Raster"]
        time = np.asarray(axis["Data"], dtype=float).ravel()

        if raster not in measurements:
            continue

        if len(time) < 2:
            continue

        intervals = np.diff(time)

        measurements[raster].append({
            "file": path.name,
            "samples": len(time),
            "duration": time[-1] - time[0],
            "median_dt": np.median(intervals),
            "mean_dt": np.mean(intervals),
            "min_dt": np.min(intervals),
            "max_dt": np.max(intervals),
            "monotonic": bool(np.all(intervals > 0)),
        })

print("=" * 75)
print("PADERBORN TIME-AXIS DIAGNOSTICS")
print("=" * 75)

for raster, records in measurements.items():
    if not records:
        continue

    rates = [1 / r["median_dt"] for r in records]
    durations = [r["duration"] for r in records]
    counts = [r["samples"] for r in records]

    print(f"\n{raster}")
    print("-" * 60)
    print(f"Recordings: {len(records)}")
    print(f"Sample count range: {min(counts)} - {max(counts)}")
    print(f"Duration range: {min(durations):.6f} - {max(durations):.6f} seconds")
    print(f"Median-derived rate range: {min(rates):.2f} - {max(rates):.2f} Hz")
    print(f"All time axes strictly increasing: {all(r['monotonic'] for r in records)}")

    # Find recordings with the greatest difference between median and
    # mean time-step spacing.
    unusual = sorted(
        records,
        key=lambda r: abs(r["mean_dt"] - r["median_dt"]) / r["median_dt"],
        reverse=True
    )[:5]

    print("\nFive recordings with the greatest time-step variation:")

    for r in unusual:
        variation = (
            abs(r["mean_dt"] - r["median_dt"]) / r["median_dt"] * 100
        )
        print(
            f"  {r['file']}: "
            f"samples={r['samples']}, "
            f"duration={r['duration']:.6f}s, "
            f"median_dt={r['median_dt']:.10f}s, "
            f"mean_dt={r['mean_dt']:.10f}s, "
            f"variation={variation:.4f}%"
        )
