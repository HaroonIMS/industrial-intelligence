from pathlib import Path
from collections import defaultdict
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")

files = sorted(DATA_DIR.glob("*/*.mat"))

expected_bearings = {"K001": 20, "KA04": 20, "KI04": 20}

print("=" * 75)
print("PADERBORN DATASET VALIDATION")
print("=" * 75)

print(f"\nTotal MATLAB files found: {len(files)}")

for bearing, expected in expected_bearings.items():
    count = len(list((DATA_DIR / bearing).glob("*.mat")))
    print(f"{bearing}: {count} recordings (expected {expected})")

if len(files) != 60:
    raise SystemExit("ERROR: Expected exactly 60 MATLAB files.")

# Collect information for each measured signal.
results = defaultdict(list)
errors = []

for file_path in files:
    try:
        loaded = loadmat(file_path, simplify_cells=True)

        recording = next(
            value for key, value in loaded.items()
            if not key.startswith("__")
        )

        # Map time axes by their sampling raster.
        time_axes = {
            item["Raster"]: np.asarray(item["Data"]).ravel()
            for item in recording["X"]
        }

        for channel in recording["Y"]:
            name = channel["Name"]
            raster = channel["Raster"]
            values = np.asarray(channel["Data"]).ravel()

            if raster not in time_axes:
                errors.append(f"{file_path.name}: missing time axis {raster}")
                continue

            time = time_axes[raster]

            if len(time) != len(values):
                errors.append(
                    f"{file_path.name}: {name} has {len(values)} samples "
                    f"but its time axis has {len(time)}"
                )
                continue

            if len(time) < 2:
                errors.append(f"{file_path.name}: insufficient time samples")
                continue

            sampling_rate = 1.0 / np.median(np.diff(time))

            results[name].append({
                "file": file_path.name,
                "raster": raster,
                "samples": len(values),
                "sampling_rate": sampling_rate,
                "finite": bool(np.isfinite(values).all()),
            })

    except Exception as error:
        errors.append(f"{file_path}: {error}")

print("\n" + "=" * 75)
print("SIGNAL SUMMARY")
print("=" * 75)

for name, records in sorted(results.items()):
    sample_counts = sorted(set(r["samples"] for r in records))
    rates = [r["sampling_rate"] for r in records]
    rasters = sorted(set(r["raster"] for r in records))
    finite_count = sum(r["finite"] for r in records)

    print(f"\nSignal: {name}")
    print(f"  Recordings: {len(records)}")
    print(f"  Raster: {', '.join(rasters)}")
    print(f"  Sample counts: {sample_counts}")
    print(f"  Sampling rate range: {min(rates):.3f} - {max(rates):.3f} Hz")
    print(f"  Fully finite recordings: {finite_count}/{len(records)}")

print("\n" + "=" * 75)
print("VALIDATION ERRORS")
print("=" * 75)

if errors:
    for error in errors:
        print(error)
else:
    print("No time-axis mismatches or file-reading errors.")

print(f"\nTotal errors: {len(errors)}")
