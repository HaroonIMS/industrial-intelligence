from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")

FILES = [
    DATA_DIR / "K001/N15_M07_F10_K001_1.mat",
    DATA_DIR / "KA04/N15_M07_F10_KA04_2.mat",
    DATA_DIR / "KA04/N15_M07_F10_KA04_3.mat",
    DATA_DIR / "KI04/N15_M07_F10_KI04_20.mat",
]

TARGET_FS = 64000


def load_vibration(path):
    loaded = loadmat(path, simplify_cells=True)

    recording = next(
        value for key, value in loaded.items()
        if not key.startswith("__")
    )

    time_axis = next(
        item for item in recording["X"]
        if item["Raster"] == "HostService"
    )

    vibration_channel = next(
        item for item in recording["Y"]
        if item["Name"] == "vibration_1"
    )

    time = np.asarray(time_axis["Data"], dtype=np.float64).ravel()
    signal = np.asarray(
        vibration_channel["Data"], dtype=np.float64
    ).ravel()

    return time, signal


print("=" * 75)
print("PADERBORN RESAMPLING PILOT")
print("=" * 75)

for path in FILES:
    time, original = load_vibration(path)

    duration = time[-1] - time[0]

    # Create a uniform 64 kHz grid without extrapolating.
    sample_count = int(np.floor(duration * TARGET_FS)) + 1

    uniform_time = (
        time[0] + np.arange(sample_count) / TARGET_FS
    )

    if uniform_time[-1] > time[-1]:
        raise ValueError(f"Target grid exceeds source time: {path.name}")

    resampled = np.interp(
        uniform_time,
        time,
        original
    )

    print(f"\nRecording: {path.name}")
    print("-" * 60)

    print(f"Original samples: {len(original)}")
    print(f"Resampled samples: {len(resampled)}")
    print(f"Original duration: {duration:.8f} seconds")
    print(f"Target sampling rate: {TARGET_FS} Hz")

    print("\nOriginal signal:")
    print(f"  Mean: {np.mean(original):.8f}")
    print(f"  Standard deviation: {np.std(original):.8f}")
    print(f"  RMS: {np.sqrt(np.mean(original ** 2)):.8f}")

    print("\nResampled signal:")
    print(f"  Mean: {np.mean(resampled):.8f}")
    print(f"  Standard deviation: {np.std(resampled):.8f}")
    print(f"  RMS: {np.sqrt(np.mean(resampled ** 2)):.8f}")

    print(f"\nAll resampled values finite: {np.isfinite(resampled).all()}")

print("\n" + "=" * 75)
print("RESAMPLING PILOT COMPLETE")
print("=" * 75)
