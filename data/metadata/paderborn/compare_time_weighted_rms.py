from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")
FS = 64000

FILES = [
    DATA_DIR / "K001/N15_M07_F10_K001_1.mat",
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
        np.asarray(axis["Data"], dtype=float).ravel(),
        np.asarray(channel["Data"], dtype=float).ravel(),
    )


for path in FILES:
    time, signal = load_signal(path)

    duration = time[-1] - time[0]

    # Ordinary sample-based RMS.
    ordinary_rms = np.sqrt(np.mean(signal ** 2))

    # Time-weighted RMS using trapezoidal integration.
    squared_signal = signal ** 2

    time_weighted_energy = np.sum(
        (squared_signal[:-1] + squared_signal[1:]) / 2
        * np.diff(time)
    )

    time_weighted_rms = np.sqrt(
        time_weighted_energy / duration
    )

    # Resample to a uniform 64 kHz timeline.
    count = int(np.floor(duration * FS)) + 1
    target_time = time[0] + np.arange(count) / FS

    resampled = np.interp(target_time, time, signal)

    resampled_rms = np.sqrt(np.mean(resampled ** 2))

    print("\n" + "=" * 65)
    print(path.name)
    print("=" * 65)

    print(f"Original sample-based RMS: {ordinary_rms:.8f}")
    print(f"Original time-weighted RMS: {time_weighted_rms:.8f}")
    print(f"Resampled RMS: {resampled_rms:.8f}")

    print(
        "Difference between time-weighted and resampled RMS:",
        f"{100 * (resampled_rms - time_weighted_rms) / time_weighted_rms:.3f}%"
    )
