from pathlib import Path
from scipy.io import loadmat
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted/KI14")
rows = []

print("=" * 90)
print("KI14 HOSTSERVICE TIMESTAMP INTERVAL AUDIT")
print("=" * 90)

for path in sorted(BASE.glob("N15_M07_F10_KI14_*.mat")):
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    root = mat[path.stem]

    host_time = None
    vibration = None

    for item in np.asarray(root.X, dtype=object).ravel():
        if getattr(item, "Raster", None) == "HostService":
            host_time = np.asarray(item.Data, dtype=float).ravel()

    for channel in root.Y:
        if channel.Name == "vibration_1":
            vibration = np.asarray(channel.Data, dtype=float).ravel()
            break

    if host_time is None or vibration is None:
        print("ERROR:", path.name, "missing time vector or vibration")
        continue

    dt = np.diff(host_time)
    positive_dt = dt[dt > 0]

    if positive_dt.size == 0:
        print("ERROR:", path.name, "no positive time intervals")
        continue

    median_dt = np.median(positive_dt)
    gap_threshold = 1.5 * median_dt

    rows.append({
        "recording": path.name,
        "samples": vibration.size,
        "timestamps": host_time.size,
        "duration_seconds": host_time[-1] - host_time[0],
        "median_interval_us": median_dt * 1e6,
        "median_sampling_khz": 1 / median_dt / 1000,
        "min_interval_us": np.min(positive_dt) * 1e6,
        "max_interval_us": np.max(dt) * 1e6,
        "p99_interval_us": np.percentile(positive_dt, 99) * 1e6,
        "large_gaps": int(np.sum(dt > gap_threshold)),
        "non_increasing": int(np.sum(dt <= 0)),
        "timestamp_sample_match": host_time.size == vibration.size,
    })

df = pd.DataFrame(rows)

print("\nPER-RECORDING RESULTS")
print(
    df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nSUMMARY")
for column in [
    "samples",
    "duration_seconds",
    "median_interval_us",
    "median_sampling_khz",
    "max_interval_us",
    "p99_interval_us",
    "large_gaps",
    "non_increasing",
]:
    print(
        f"{column:25s}",
        f"min={df[column].min():.4f}",
        f"median={df[column].median():.4f}",
        f"max={df[column].max():.4f}",
    )

output = Path(
    "data/metadata/paderborn/ki14_timestamp_interval_audit.csv"
)
df.to_csv(output, index=False)

print("\nSaved:", output)
print("Recordings audited:", len(df))
print("Timestamp/sample mismatches:", (~df["timestamp_sample_match"]).sum())
print("Total non-increasing intervals:", df["non_increasing"].sum())
