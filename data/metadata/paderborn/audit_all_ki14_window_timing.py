from pathlib import Path
from scipy.io import loadmat
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted/KI14")
OUTPUT = Path(
    "data/metadata/paderborn/ki14_window_timing_quality.csv"
)

WINDOW = 2560
STEP = 1280

CATEGORIES = [
    "clean_or_negligible",
    "partially_affected",
    "mostly_affected",
    "almost_entirely_affected",
]


def get_item(items, attribute, value):
    for item in np.asarray(items, dtype=object).ravel():
        if getattr(item, attribute, None) == value:
            return item

    raise ValueError(f"Missing {attribute}={value}")


results = []

for number in range(1, 21):
    recording = f"KI14_{number}"
    filename = f"N15_M07_F10_{recording}.mat"
    path = BASE / filename

    if not path.exists():
        raise FileNotFoundError(path)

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

    if len(intervals) == 0:
        raise ValueError(f"No timestamp intervals: {recording}")

    if not np.all(np.isfinite(intervals)):
        raise ValueError(f"Non-finite intervals: {recording}")

    if np.any(intervals <= 0):
        raise ValueError(f"Non-increasing timestamps: {recording}")

    median_dt = float(np.median(intervals))
    short_threshold = 0.75 * median_dt

    recording_rows = []

    for start in range(
        0,
        len(timestamps) - WINDOW + 1,
        STEP
    ):
        end = start + WINDOW

        window_intervals = intervals[start:end - 1]

        short_count = int(
            np.sum(window_intervals < short_threshold)
        )

        short_fraction = short_count / len(window_intervals)

        if short_fraction <= 0.001:
            category = CATEGORIES[0]
        elif short_fraction <= 0.25:
            category = CATEGORIES[1]
        elif short_fraction <= 0.75:
            category = CATEGORIES[2]
        else:
            category = CATEGORIES[3]

        row = {
            "recording": recording,
            "start_sample": start,
            "end_sample": end,
            "nominal_start_seconds": start / 64000.0,
            "window_interval_count": len(window_intervals),
            "recording_median_interval_us": median_dt * 1e6,
            "window_median_interval_us": (
                np.median(window_intervals) * 1e6
            ),
            "short_interval_count": short_count,
            "short_interval_fraction": short_fraction,
            "timing_category": category,
        }

        results.append(row)
        recording_rows.append(row)

    subset = pd.DataFrame(recording_rows)

    counts = (
        subset["timing_category"]
        .value_counts()
        .reindex(CATEGORIES, fill_value=0)
    )

    print(
        f"{recording:8s} "
        f"samples={len(timestamps):7d} "
        f"windows={len(subset):4d} "
        f"clean={counts[CATEGORIES[0]]:3d} "
        f"partial={counts[CATEGORIES[1]]:3d} "
        f"mostly={counts[CATEGORIES[2]]:3d} "
        f"severe={counts[CATEGORIES[3]]:3d}"
    )

df = pd.DataFrame(results)
df.to_csv(OUTPUT, index=False)

print("\n" + "=" * 95)
print("ALL KI14 RECORDINGS — WINDOW TIMING QUALITY")
print("=" * 95)

print("\nOverall category counts:")
print(
    df["timing_category"]
    .value_counts()
    .reindex(CATEGORIES, fill_value=0)
    .to_string()
)

print("\nOverall category percentages:")
print(
    (
        df["timing_category"]
        .value_counts(normalize=True)
        .reindex(CATEGORIES, fill_value=0) * 100
    ).round(2).to_string()
)

print("\nTotal windows:", len(df))
print("Total recordings:", df["recording"].nunique())
print("Saved:", OUTPUT)
