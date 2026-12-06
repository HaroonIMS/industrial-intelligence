from pathlib import Path
from scipy.io import loadmat
import numpy as np

BASE = Path("data/raw/paderborn/extracted/KI14")
FILES = ["KI14_10", "KI14_18", "KI14_20"]

CHANNELS = ["phase_current_1", "phase_current_2"]

def get_channel(root, name):
    for item in np.asarray(root.Y, dtype=object).ravel():
        if getattr(item, "Name", None) == name:
            return np.asarray(item.Data, dtype=float).ravel()
    return None

def metrics(signal):
    signal = np.asarray(signal, dtype=float)
    differences = np.diff(signal)

    return {
        "samples": len(signal),
        "mean": np.mean(signal),
        "std": np.std(signal),
        "rms": np.sqrt(np.mean(signal ** 2)),
        "median_abs_diff": np.median(np.abs(differences)),
        "mean_abs_diff": np.mean(np.abs(differences)),
        "lag1_corr": np.corrcoef(signal[:-1], signal[1:])[0, 1],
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

    print("\n" + "=" * 85)
    print(filename)
    print("=" * 85)

    for channel in CHANNELS:
        signal = get_channel(root, channel)

        normal = signal[before_mask]
        short_section = signal[inside_mask]

        # Test all four possible starting offsets.
        print(f"\n{channel}")
        print("NORMAL SECTION:", metrics(normal))

        for offset in range(4):
            reduced = short_section[offset::4]

            print(
                f"SHORT SECTION — every fourth sample, "
                f"offset {offset}:"
            )
            print(metrics(reduced))

print("\nCurrent-channel decimation comparison complete.")
