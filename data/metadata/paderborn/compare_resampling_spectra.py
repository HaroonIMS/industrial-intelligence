from pathlib import Path
from scipy.io import loadmat
from scipy.signal import welch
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

    channel = next(
        item for item in recording["Y"]
        if item["Name"] == "vibration_1"
    )

    time = np.asarray(time_axis["Data"], dtype=np.float64).ravel()
    signal = np.asarray(channel["Data"], dtype=np.float64).ravel()

    return time, signal


def calculate_spectrum(signal, sampling_rate):
    frequencies, power = welch(
        signal,
        fs=sampling_rate,
        nperseg=8192
    )

    dominant_frequency = frequencies[np.argmax(power)]

    total_power = np.trapezoid(power, frequencies)

    bands = {
        "0-5 kHz": (0, 5000),
        "5-10 kHz": (5000, 10000),
        "10-20 kHz": (10000, 20000),
        "20-30 kHz": (20000, 30000),
    }

    band_percentages = {}

    for name, (low, high) in bands.items():
        mask = (frequencies >= low) & (frequencies < high)

        band_power = np.trapezoid(
            power[mask],
            frequencies[mask]
        ) if np.sum(mask) > 1 else 0

        band_percentages[name] = (
            band_power / total_power * 100
            if total_power > 0 else 0
        )

    return dominant_frequency, band_percentages


print("=" * 75)
print("ORIGINAL VS RESAMPLED FREQUENCY ANALYSIS")
print("=" * 75)

for path in FILES:
    time, original = load_vibration(path)

    duration = time[-1] - time[0]
    count = int(np.floor(duration * TARGET_FS)) + 1

    uniform_time = time[0] + np.arange(count) / TARGET_FS

    resampled = np.interp(
        uniform_time,
        time,
        original
    )

    original_rms = np.sqrt(np.mean(original ** 2))
    resampled_rms = np.sqrt(np.mean(resampled ** 2))

    original_frequency, original_bands = calculate_spectrum(
        original, TARGET_FS
    )

    resampled_frequency, resampled_bands = calculate_spectrum(
        resampled, TARGET_FS
    )

    print(f"\nRecording: {path.name}")
    print("-" * 65)

    print(f"Original RMS: {original_rms:.6f}")
    print(f"Resampled RMS: {resampled_rms:.6f}")

    print(
        f"RMS change: "
        f"{(resampled_rms / original_rms - 1) * 100:.2f}%"
    )

    print(f"Original dominant frequency: {original_frequency:.2f} Hz")
    print(f"Resampled dominant frequency: {resampled_frequency:.2f} Hz")

    print("\nFrequency-band power distribution:")

    for band in original_bands:
        before = original_bands[band]
        after = resampled_bands[band]

        print(
            f"  {band}: "
            f"original={before:.2f}%, "
            f"resampled={after:.2f}%"
        )

print("\n" + "=" * 75)
print("SPECTRAL COMPARISON COMPLETE")
print("=" * 75)
