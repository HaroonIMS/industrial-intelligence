from pathlib import Path
from scipy.io import loadmat
from scipy.signal import welch
import numpy as np

BASE = Path("data/raw/paderborn/extracted/KI14")
FILES = ["KI14_10", "KI14_18", "KI14_20"]

def get_channel(root, name):
    for item in np.asarray(root.Y, dtype=object).ravel():
        if getattr(item, "Name", None) == name:
            return np.asarray(item.Data, dtype=float).ravel()
    return None

def report(label, signal, timestamps):
    dt = np.diff(timestamps)
    dv = np.diff(signal)

    slope = np.abs(dv / dt)

    print(f"\n{label}")
    print("Samples:", len(signal))
    print(f"Duration: {timestamps[-1] - timestamps[0]:.6f} s")
    print(f"Mean interval: {np.mean(dt) * 1e6:.4f} us")
    print(f"Median interval: {np.median(dt) * 1e6:.4f} us")
    print(f"Signal standard deviation: {np.std(signal):.6f}")
    print(f"Signal RMS: {np.sqrt(np.mean(signal**2)):.6f}")
    print(f"Median absolute slope: {np.median(slope):.3f}")
    print(f"95th percentile absolute slope: {np.percentile(slope, 95):.3f}")
    print(f"99th percentile absolute slope: {np.percentile(slope, 99):.3f}")

    # Interpolate to a common 64 kHz grid for comparable PSD estimates.
    fs = 64000.0
    uniform_time = np.arange(
        timestamps[0],
        timestamps[-1],
        1.0 / fs
    )

    uniform_signal = np.interp(
        uniform_time,
        timestamps,
        signal
    )

    if len(uniform_signal) >= 256:
        frequencies, power = welch(
            uniform_signal,
            fs=fs,
            nperseg=min(2048, len(uniform_signal))
        )

        band_power = np.sum(power[(frequencies >= 0) & (frequencies <= 6000)])

        print(f"Uniform-grid samples: {len(uniform_signal)}")
        print(f"Power up to 6 kHz: {band_power:.8f}")

for filename in FILES:
    path = BASE / f"N15_M07_F10_{filename}.mat"
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    root = mat[path.stem]

    host_time = None

    for item in np.asarray(root.X, dtype=object).ravel():
        if getattr(item, "Raster", None) == "HostService":
            host_time = np.asarray(item.Data, dtype=float).ravel()
            break

    vibration = get_channel(root, "vibration_1")

    if host_time is None or vibration is None:
        print("Missing data:", filename)
        continue

    dt_us = np.diff(host_time) * 1e6
    short = np.where(dt_us < 0.75 * np.median(dt_us))[0]

    splits = np.where(np.diff(short) > 1)[0] + 1
    clusters = np.split(short, splits)
    cluster = max(clusters, key=len)

    start = int(cluster[0]) + 1
    end = int(cluster[-1]) + 1

    # Use equal-duration segments of approximately 20 ms.
    duration = 0.020

    before_end = host_time[start]
    before_start = before_end - duration

    inside_start = host_time[start]
    inside_end = min(host_time[end], inside_start + duration)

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

    report(
        "NORMAL TIMING — BEFORE BLOCK",
        vibration[before_mask],
        host_time[before_mask]
    )

    report(
        "SHORT TIMING — INSIDE BLOCK",
        vibration[inside_mask],
        host_time[inside_mask]
    )

print("\nSignal timing analysis complete.")
