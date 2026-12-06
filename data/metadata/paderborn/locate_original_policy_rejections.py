from pathlib import Path
from scipy.io import loadmat
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted")
OUTPUT = Path(
    "data/metadata/paderborn/"
    "six_specimens_original_policy_rejected_windows.csv"
)

SPECIMENS = ["K001", "K002", "KA04", "KI04", "KA15", "KI14"]

FS = 64000
WINDOW = 10923
STEP = WINDOW // 2

SHORT_LIMIT = 0.5 / FS
LONG_LIMIT = 1.5 / FS

rows = []

for specimen in SPECIMENS:
    files = sorted((BASE / specimen).glob("*.mat"))

    for path in files:
        loaded = loadmat(path, simplify_cells=True)

        recording = next(
            value for key, value in loaded.items()
            if not key.startswith("__")
        )

        host = next(
            item for item in recording["X"]
            if item["Raster"] == "HostService"
        )

        time = np.asarray(
            host["Data"], dtype=float
        ).ravel()

        intervals = np.diff(time)

        short = intervals < SHORT_LIMIT
        long = intervals > LONG_LIMIT

        for number, start in enumerate(
            range(0, len(time) - WINDOW + 1, STEP)
        ):
            end = start + WINDOW

            short_count = int(short[start:end - 1].sum())
            long_count = int(long[start:end - 1].sum())

            if short_count == 0 and long_count == 0:
                continue

            rows.append({
                "specimen": specimen,
                "recording": path.stem,
                "window_number": number,
                "start_sample": start,
                "end_sample": end,
                "start_seconds": time[start] - time[0],
                "end_seconds": time[end - 1] - time[0],
                "short_interval_count": short_count,
                "long_interval_count": long_count,
                "rejection_reason": (
                    "short_and_long"
                    if short_count and long_count
                    else "short"
                    if short_count
                    else "long"
                ),
            })

df = pd.DataFrame(rows)

if df.empty:
    raise RuntimeError("No rejected windows found.")

df.to_csv(OUTPUT, index=False)

print("=" * 90)
print("ORIGINAL POLICY — REJECTED WINDOW LOCATIONS")
print("=" * 90)

print("\nRejected windows by specimen:")
print(df.groupby("specimen").size().to_string())

print("\nRejection reasons:")
print(df["rejection_reason"].value_counts().to_string())

print("\nFirst and last rejected window per specimen:")
summary = df.groupby("specimen").agg(
    recordings=("recording", "nunique"),
    rejected_windows=("window_number", "size"),
    earliest_rejection_seconds=("start_seconds", "min"),
    latest_rejection_seconds=("start_seconds", "max"),
)

print(summary.round(4).to_string())

print("\nMost affected recordings:")
print(
    df.groupby(["specimen", "recording"])
    .size()
    .sort_values(ascending=False)
    .head(15)
    .to_string()
)

print("\nTotal rejected windows:", len(df))
print("Saved:", OUTPUT)
