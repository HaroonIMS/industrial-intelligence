from pathlib import Path
from scipy.io import loadmat
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted")

SPECIMENS = ["K001", "K002"]
CONDITION = "N15_M07_F10"

CHANNELS = [
    "speed",
    "force",
    "torque",
    "temp_2_bearing_module",
]

rows = []

for specimen in SPECIMENS:
    folder = BASE / specimen
    files = sorted(folder.glob(f"{CONDITION}_{specimen}_*.mat"))

    if len(files) != 20:
        raise RuntimeError(
            f"{specimen}: expected 20 recordings, found {len(files)}"
        )

    for file in files:
        mat = loadmat(file, squeeze_me=True, struct_as_record=False)
        root = mat[file.stem]

        values_by_name = {
            channel.Name: np.asarray(channel.Data, dtype=float).ravel()
            for channel in root.Y
        }

        row = {
            "specimen": specimen,
            "recording": file.name,
        }

        for name in CHANNELS:
            if name not in values_by_name:
                raise KeyError(f"{name} missing from {file.name}")

            values = values_by_name[name]
            values = values[np.isfinite(values)]

            row[name] = float(np.mean(values))

        rows.append(row)

df = pd.DataFrame(rows)

print("=" * 90)
print("K001 vs K002 — ACTUAL OPERATING CONDITION COMPARISON")
print("=" * 90)

for channel in CHANNELS:
    print(f"\n{channel.upper()}")

    summary = df.groupby("specimen")[channel].agg(
        ["count", "mean", "std", "min", "max"]
    )

    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))

    means = summary["mean"]
    difference = means["K002"] - means["K001"]

    print(f"K002 - K001 mean difference: {difference:.4f}")

output = Path(
    "data/metadata/paderborn/k001_k002_operating_comparison.csv"
)
df.to_csv(output, index=False)

print("\nSaved:", output)
print("\nTotal recordings:", len(df))
