from pathlib import Path
from scipy.io import loadmat
import numpy as np
import pandas as pd

DATA_DIR = Path("data/raw/paderborn/extracted/K002")

files = sorted(DATA_DIR.glob("N15_M07_F10_K002_*.mat"))

if len(files) != 20:
    raise RuntimeError(f"Expected 20 files, found {len(files)}")

rows = []

for file in files:
    mat = loadmat(file, squeeze_me=True, struct_as_record=False)

    root_name = file.stem
    root = mat[root_name]

    channels = {}

    for channel in root.Y:
        name = channel.Name
        values = np.asarray(channel.Data, dtype=float).ravel()
        channels[name] = values

    row = {"recording": file.name}

    for name in [
        "speed",
        "force",
        "torque",
        "vibration_1",
        "temp_2_bearing_module",
    ]:
        if name not in channels:
            continue

        values = channels[name]
        values = values[np.isfinite(values)]

        row[f"{name}_mean"] = np.mean(values)
        row[f"{name}_std"] = np.std(values)
        row[f"{name}_min"] = np.min(values)
        row[f"{name}_max"] = np.max(values)

    rows.append(row)

df = pd.DataFrame(rows)

output = Path(
    "data/metadata/paderborn/k002_operating_conditions.csv"
)
output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)

print("=" * 85)
print("K002 OPERATING CONDITION AUDIT")
print("=" * 85)

columns = [
    "recording",
    "speed_mean",
    "force_mean",
    "torque_mean",
    "temp_2_bearing_module_mean",
]

print("\nINDIVIDUAL RECORDINGS")
print(df[columns].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

print("\n" + "=" * 85)
print("SUMMARY ACROSS 20 RECORDINGS")
print("=" * 85)

for name in ["speed", "force", "torque", "temp_2_bearing_module"]:
    col = f"{name}_mean"

    if col not in df:
        continue

    print(
        f"{name:25s} "
        f"mean={df[col].mean():.4f}, "
        f"min={df[col].min():.4f}, "
        f"max={df[col].max():.4f}, "
        f"std={df[col].std():.4f}"
    )

print("\nSaved:", output)
print("Recordings audited:", len(df))
