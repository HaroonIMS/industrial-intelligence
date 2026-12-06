from pathlib import Path
from scipy.io import loadmat
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted/KI14")
OUTPUT = Path("data/metadata/paderborn/ki14_timestamp_audit.csv")

def get_item(items, attribute, value):
    for item in np.asarray(items, dtype=object).ravel():
        if getattr(item, attribute, None) == value:
            return item
    raise ValueError(f"Could not find {attribute}={value}")

results = []

for path in sorted(BASE.glob("N15_M07_F10_KI14_*.mat")):
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    root = mat[path.stem]

    time_item = get_item(root.X, "Raster", "HostService")
    host_time = np.asarray(time_item.Data, dtype=float).ravel()

    dt_us = np.diff(host_time) * 1e6
    median_dt = float(np.median(dt_us))

    short_indices = np.where(dt_us < 0.75 * median_dt)[0]

    clusters = np.split(
        short_indices,
        np.where(np.diff(short_indices) > 1)[0] + 1
    )

    largest = max(clusters, key=len) if len(clusters) else []

    if len(largest):
        first = int(largest[0])
        last = int(largest[-1])

        cluster_start = float(host_time[first + 1])
        cluster_end = float(host_time[last + 1])
        cluster_duration_ms = (cluster_end - cluster_start) * 1000
    else:
        cluster_start = np.nan
        cluster_end = np.nan
        cluster_duration_ms = 0.0

    signal_lengths = {
        getattr(item, "Name", ""):
        len(np.asarray(item.Data).ravel())
        for item in np.asarray(root.Y, dtype=object).ravel()
    }

    required = [
        "phase_current_1",
        "phase_current_2",
        "vibration_1"
    ]

    lengths_match = all(
        signal_lengths.get(name) == len(host_time)
        for name in required
    )

    results.append({
        "recording": path.stem,
        "measurement_id": int(root.Info.MeasurementID),
        "host_samples": len(host_time),
        "median_interval_us": median_dt,
        "minimum_interval_us": float(np.min(dt_us)),
        "short_interval_count": len(short_indices),
        "largest_cluster_count": len(largest),
        "cluster_start_seconds": cluster_start,
        "cluster_end_seconds": cluster_end,
        "cluster_duration_ms": cluster_duration_ms,
        "signal_lengths_match": lengths_match,
    })

df = pd.DataFrame(results)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nKI14 TIMESTAMP QUALITY AUDIT")
print("=" * 110)
print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nSummary")
print("=" * 110)
print("Recordings:", len(df))
print("Recordings with short intervals:", (df.short_interval_count > 0).sum())
print("Recordings with clusters >= 100:", (df.largest_cluster_count >= 100).sum())
print("Recordings with matching signal lengths:", df.signal_lengths_match.sum())
print("Total HostService samples:", df.host_samples.sum())

print("\nSaved:", OUTPUT)
