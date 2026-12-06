from pathlib import Path
from scipy.io import loadmat
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted/KI14")
OUTPUT = Path(
    "data/metadata/paderborn/ki14_timestamp_anomaly_blocks.csv"
)

def get_item(items, attribute, value):
    for item in np.asarray(items, dtype=object).ravel():
        if getattr(item, attribute, None) == value:
            return item
    raise ValueError(f"Missing {attribute}={value}")


results = []

print("=" * 105)
print("KI14 CONTIGUOUS TIMESTAMP ANOMALY BLOCKS")
print("=" * 105)

for number in range(1, 21):
    recording = f"KI14_{number}"
    path = BASE / f"N15_M07_F10_{recording}.mat"

    mat = loadmat(
        path,
        squeeze_me=True,
        struct_as_record=False
    )
    root = mat[path.stem]

    timestamps = np.asarray(
        get_item(root.X, "Raster", "HostService").Data,
        dtype=float
    ).ravel()

    intervals = np.diff(timestamps)
    median_dt = np.median(intervals)
    threshold = 0.75 * median_dt

    short = intervals < threshold

    padded = np.r_[False, short, False].astype(int)
    changes = np.diff(padded)

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    runs = []

    for start, end in zip(starts, ends):
        count = int(end - start)

        if count < 3:
            continue

        start_time = timestamps[start]
        end_time = timestamps[end]

        row = {
            "recording": recording,
            "start_interval_index": int(start),
            "end_interval_index_exclusive": int(end),
            "short_interval_count": count,
            "start_timestamp_seconds": float(start_time),
            "end_timestamp_seconds": float(end_time),
            "actual_elapsed_seconds": float(end_time - start_time),
            "median_short_interval_us": float(
                np.median(intervals[start:end]) * 1e6
            ),
            "recording_median_interval_us": float(
                median_dt * 1e6
            ),
        }

        results.append(row)
        runs.append(row)

    small_runs = int(np.sum((ends - starts) < 3))

    print(f"\n{recording}")
    print(
        f"  Median interval: {median_dt * 1e6:.4f} us"
    )
    print(f"  Total short intervals: {int(short.sum())}")
    print(f"  Runs of 3+ intervals: {len(runs)}")
    print(f"  Smaller runs (1–2 intervals): {small_runs}")

    for run in runs:
        print(
            f"  Samples {run['start_interval_index']:7d}"
            f"–{run['end_interval_index_exclusive']:7d} | "
            f"count={run['short_interval_count']:6d} | "
            f"actual time="
            f"{run['start_timestamp_seconds']:.6f}"
            f"–{run['end_timestamp_seconds']:.6f}s | "
            f"elapsed={run['actual_elapsed_seconds']:.6f}s | "
            f"median dt={run['median_short_interval_us']:.4f} us"
        )

df = pd.DataFrame(results)
df.to_csv(OUTPUT, index=False)

print("\n" + "=" * 105)
print("SUMMARY")
print("=" * 105)
print("Continuous anomaly blocks:", len(df))

if not df.empty:
    print(
        df.groupby("recording").agg(
            blocks=("short_interval_count", "count"),
            total_short_intervals=("short_interval_count", "sum"),
            longest_block=("short_interval_count", "max"),
        ).to_string()
    )

print("\nSaved:", OUTPUT)
