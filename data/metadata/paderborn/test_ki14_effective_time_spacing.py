from pathlib import Path
from scipy.io import loadmat
import numpy as np

BASE = Path("data/raw/paderborn/extracted/KI14")
FILES = ["KI14_10", "KI14_18", "KI14_20"]

CHANNELS = ["phase_current_1", "phase_current_2", "vibration_1"]

def get_channel(root, name):
    for item in np.asarray(root.Y, dtype=object).ravel():
        if getattr(item, "Name", None) == name:
            return np.asarray(item.Data, dtype=float).ravel()
    return None

def autocorrelation(signal, lag):
    a = signal[:-lag]
    b = signal[lag:]
    return np.corrcoef(a, b)[0, 1]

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

    normal_dt = np.median(np.diff(host_time[before_mask])) * 1e6
    short_dt = np.median(np.diff(host_time[inside_mask])) * 1e6

    equivalent_lag = max(1, round(normal_dt / short_dt))

    print("\n" + "=" * 85)
    print(filename)
    print(f"Normal interval: {normal_dt:.4f} us")
    print(f"Short interval:  {short_dt:.4f} us")
    print(f"Equivalent short-section lag: {equivalent_lag}")
    print("=" * 85)

    for channel in CHANNELS:
        signal = get_channel(root, channel)

        normal = signal[before_mask]
        inside = signal[inside_mask]

        print(f"\n{channel}")
        print(f"Normal lag 1: {autocorrelation(normal, 1):.6f}")
        print(
            f"Short lag {equivalent_lag}: "
            f"{autocorrelation(inside, equivalent_lag):.6f}"
        )
        print(f"Short lag 1: {autocorrelation(inside, 1):.6f}")

print("\nEffective time-spacing test complete.")
