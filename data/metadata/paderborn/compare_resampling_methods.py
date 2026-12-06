from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")
FS = 64000

FILES = [
    DATA_DIR / "K001/N15_M07_F10_K001_1.mat",
    DATA_DIR / "KA04/N15_M07_F10_KA04_1.mat",
    DATA_DIR / "KI04/N15_M07_F10_KI04_1.mat",
    DATA_DIR / "KA04/N15_M07_F10_KA04_2.mat",
    DATA_DIR / "KI04/N15_M07_F10_KI04_8.mat",
]


def load_signal(path):
    loaded = loadmat(path, simplify_cells=True)

    recording = next(
        value for key, value in loaded.items()
        if not key.startswith("__")
    )

    axis = next(
        item for item in recording["X"]
        if item["Raster"] == "HostService"
    )

    channel = next(
        item for item in recording["Y"]
        if item["Name"] == "vibration_1"
    )

    return (
        np.asarray(axis["Data"], dtype=np.float64).ravel(),
        np.asarray(channel["Data"], dtype=np.float64).ravel(),
    )


def rms(signal):
    return np.sqrt(np.mean(signal ** 2))


for path in FILES:
    time, signal = load_signal(path)

    duration = time[-1] - time[0]
    count = int(np.floor(duration * FS)) + 1

    # Method 1: retain the original sample sequence.
    # This assumes samples were acquired at nominally 64 kHz.
    index_signal = signal[:count]

    # Method 2: interpolate using actual timestamps.
    target_time = time[0] + np.arange(count) / FS
    timestamp_signal = np.interp(target_time, time, signal)

    intervals_us = np.diff(time) * 1e6
    short_count = np.sum(intervals_us < (1e6 / FS) * 0.5)
    long_count = np.sum(intervals_us > (1e6 / FS) * 1.5)

    print("\n" + "=" * 70)
    print(path.name)
    print("=" * 70)

    print("Original samples:", len(signal))
    print("Comparison samples:", count)
    print("Short intervals:", short_count)
    print("Long intervals:", long_count)

    print(f"Original sample RMS: {rms(signal):.8f}")
    print(f"Index-based RMS: {rms(index_signal):.8f}")
    print(f"Timestamp-interpolated RMS: {rms(timestamp_signal):.8f}")

    print(
        "Timestamp interpolation change:",
        f"{100 * (rms(timestamp_signal) - rms(index_signal)) / rms(index_signal):.3f}%"
    )
