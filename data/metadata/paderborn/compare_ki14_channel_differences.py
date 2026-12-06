from pathlib import Path
from scipy.io import loadmat
import numpy as np

BASE = Path("data/raw/paderborn/extracted/KI14")
FILES = ["KI14_10", "KI14_18", "KI14_20"]

CHANNELS = [
    "vibration_1",
    "phase_current_1",
    "phase_current_2",
]

def get_channel(root, name):
    for item in np.asarray(root.Y, dtype=object).ravel():
        if getattr(item, "Name", None) == name:
            return np.asarray(item.Data, dtype=float).ravel()
    return None

def describe(signal, timestamps):
    differences = np.diff(signal)
    dt = np.diff(timestamps)

    if len(signal) > 1:
        correlation = np.corrcoef(signal[:-1], signal[1:])[0, 1]
    else:
        correlation = np.nan

    return {
        "samples": len(signal),
        "std": np.std(signal),
        "rms": np.sqrt(np.mean(signal ** 2)),
        "median_abs_diff": np.median(np.abs(differences)),
        "mean_abs_diff": np.mean(np.abs(differences)),
        "p95_abs_diff": np.percentile(np.abs(differences), 95),
        "lag1_corr": correlation,
        "median_dt_us": np.median(dt) * 1e6,
    }

for filename in FILES:
    path = BASE / f"N15_M07_F10_{filename}.mat"
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    root = mat[path.stem]

    host_time = None

    for item in np.asarray(root.X, dtype=object).ravel():
        if getattr(item, "Raster", None) == "HostService":
            host_time = np.asarray(item.Data, dtype=float).ravel()
            break

    if host_time is None:
        print("Missing HostService timestamps:", filename)
        continue

    dt_us = np.diff(host_time) * 1e6
    short = np.where(dt_us < 0.75 * np.median(dt_us))[0]

    clusters = np.split(
        short,
        np.where(np.diff(short) > 1)[0] + 1
    )
    cluster = max(clusters, key=len)

    start = int(cluster[0]) + 1
    end = int(cluster[-1]) + 1

    before_end = host_time[start]
    before_start = before_end - 0.020

    inside_start = host_time[start]
    inside_end = min(host_time[end], inside_start + 0.020)

    before_mask = (
        (host_time >= before_start) &
        (host_time < before_end)
    )
    inside_mask = (
        (host_time >= inside_start) &
        (host_time < inside_end)
    )

    print("\n" + "=" * 90)
    print(filename)
    print("=" * 90)

    for channel_name in CHANNELS:
        signal = get_channel(root, channel_name)

        if signal is None or len(signal) != len(host_time):
            print("\n", channel_name, "- missing or length mismatch")
            continue

        before = describe(
            signal[before_mask],
            host_time[before_mask]
        )
        inside = describe(
            signal[inside_mask],
            host_time[inside_mask]
        )

        print(f"\nCHANNEL: {channel_name}")

        for key in before:
            normal_value = before[key]
            short_value = inside[key]

            print(
                f"{key:20s} "
                f"normal={normal_value:14.6f} "
                f"short={short_value:14.6f}"
            )

        ratio = (
            inside["median_abs_diff"] /
            before["median_abs_diff"]
            if before["median_abs_diff"] != 0
            else np.nan
        )

        print(f"Median absolute difference ratio: {ratio:.4f}")

print("\nCross-channel comparison complete.")
