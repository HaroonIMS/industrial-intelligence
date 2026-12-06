from pathlib import Path
from scipy.io import loadmat
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted/KI14")
rows = []

for path in sorted(BASE.glob("N15_M07_F10_KI14_*.mat")):
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    root = mat[path.stem]

    host_time = None

    for item in np.asarray(root.X, dtype=object).ravel():
        if getattr(item, "Raster", None) == "HostService":
            host_time = np.asarray(item.Data, dtype=float).ravel()
            break

    if host_time is None:
        print("ERROR: missing HostService time:", path.name)
        continue

    dt = np.diff(host_time)
    median_dt = np.median(dt)

    rows.append({
        "recording": path.name,
        "samples": len(host_time),
        "duration_s": host_time[-1] - host_time[0],
        "mean_interval_us": np.mean(dt) * 1e6,
        "median_interval_us": median_dt * 1e6,
        "std_interval_us": np.std(dt) * 1e6,
        "p01_interval_us": np.percentile(dt, 1) * 1e6,
        "p05_interval_us": np.percentile(dt, 5) * 1e6,
        "p95_interval_us": np.percentile(dt, 95) * 1e6,
        "p99_interval_us": np.percentile(dt, 99) * 1e6,
        "effective_rate_khz": 1 / np.mean(dt) / 1000,
        "intervals_below_75pct_median": int(
            np.sum(dt < 0.75 * median_dt)
        ),
        "intervals_above_125pct_median": int(
            np.sum(dt > 1.25 * median_dt)
        ),
        "intervals_above_150pct_median": int(
            np.sum(dt > 1.5 * median_dt)
        ),
    })

df = pd.DataFrame(rows)

print("=" * 100)
print("KI14 SAMPLING VARIABILITY")
print("=" * 100)

columns = [
    "recording",
    "samples",
    "mean_interval_us",
    "median_interval_us",
    "std_interval_us",
    "p01_interval_us",
    "p99_interval_us",
    "effective_rate_khz",
    "intervals_below_75pct_median",
    "intervals_above_125pct_median",
]

print(df[columns].to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

print("\nSUMMARY")
for column in columns[1:]:
    print(
        f"{column:38s}"
        f" min={df[column].min():.4f}"
        f" median={df[column].median():.4f}"
        f" max={df[column].max():.4f}"
    )

output = Path(
    "data/metadata/paderborn/ki14_sampling_variability.csv"
)
df.to_csv(output, index=False)

print("\nSaved:", output)
print("Recordings analyzed:", len(df))
