from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")

FS = 64000
NOMINAL_INTERVAL = 1 / FS
GAP_LIMIT = 1.5 * NOMINAL_INTERVAL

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

    time_axis = next(
        item for item in recording["X"]
        if item["Raster"] == "HostService"
    )

    vibration = next(
        item for item in recording["Y"]
        if item["Name"] == "vibration_1"
    )

    time = np.asarray(time_axis["Data"], dtype=np.float64).ravel()
    signal = np.asarray(vibration["Data"], dtype=np.float64).ravel()

    return time, signal


for path in FILES:
    time, signal = load_signal(path)

    # Uniform target timeline, anchored to the first timestamp.
    count = int(np.floor((time[-1] - time[0]) * FS)) + 1
    target_time = time[0] + np.arange(count) / FS

    # Identify unusually long intervals.
    intervals = np.diff(time)
    gap_indices = np.where(intervals > GAP_LIMIT)[0]

    # Interpolate using actual timestamps.
    resampled = np.interp(target_time, time, signal)

    # Mark target samples that would require interpolation
    # across a long timestamp gap.
    invalid = np.zeros(len(target_time), dtype=bool)

    for index in gap_indices:
        left = time[index]
        right = time[index + 1]

        affected = (
            (target_time > left)
            & (target_time < right)
        )

        invalid |= affected

    valid = ~invalid

    print("\n" + "=" * 70)
    print(path.name)
    print("=" * 70)

    print("Original samples:", len(signal))
    print("Resampled samples:", len(resampled))
    print("Long timestamp gaps:", len(gap_indices))
    print("Invalid resampled samples:", np.sum(invalid))
    print("Valid resampled samples:", np.sum(valid))

    print(f"Original RMS: {np.sqrt(np.mean(signal**2)):.8f}")
    print(
        f"Resampled RMS (all): "
        f"{np.sqrt(np.mean(resampled**2)):.8f}"
    )

    if np.any(valid):
        print(
            f"Resampled RMS (valid regions): "
            f"{np.sqrt(np.mean(resampled[valid]**2)):.8f}"
        )

    print(
        f"Invalid percentage: "
        f"{100 * np.mean(invalid):.5f}%"
    )
