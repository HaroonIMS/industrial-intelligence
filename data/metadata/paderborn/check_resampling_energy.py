from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly, welch

DATA_DIR = Path("data/raw/paderborn/extracted")

FILES = [
    ("K001", DATA_DIR / "K001/N15_M07_F10_K001_1.mat"),
    ("KA04", DATA_DIR / "KA04/N15_M07_F10_KA04_1.mat"),
    ("KI04", DATA_DIR / "KI04/N15_M07_F10_KI04_1.mat"),
]

FS = 64000
TARGET_FS = 12000
WINDOW_SIZE = 10923
STEP_SIZE = 5461
CUTOFF = 6000

SHORT_LIMIT = 0.5 / FS
LONG_LIMIT = 1.5 / FS


def get_data(item):
    return np.asarray(item["Data"], dtype=np.float64).reshape(-1)


def load_vibration(path):
    contents = loadmat(path, simplify_cells=True)

    measurement = next(
        value for key, value in contents.items()
        if not key.startswith("__") and isinstance(value, dict)
    )

    x_axes = measurement["X"]
    y_channels = measurement["Y"]

    if isinstance(x_axes, dict):
        x_axes = [x_axes]

    if isinstance(y_channels, dict):
        y_channels = [y_channels]

    time = next(
        get_data(axis)
        for axis in x_axes
        if axis.get("Raster") == "HostService"
    )

    vibration = next(
        get_data(channel)
        for channel in y_channels
        if channel.get("Name") == "vibration_1"
    )

    if len(time) != len(vibration):
        raise ValueError("Time and vibration lengths do not match")

    return time, vibration


def find_clean_window(time, signal):
    for start in range(0, len(signal) - WINDOW_SIZE + 1, STEP_SIZE):
        end = start + WINDOW_SIZE
        intervals = np.diff(time[start:end])

        if np.any(intervals < SHORT_LIMIT):
            continue

        if np.any(intervals > LONG_LIMIT):
            continue

        return start, end

    raise RuntimeError("No clean window found")


def main():
    print("=" * 72)
    print("RESAMPLING ENERGY DIAGNOSTIC")
    print("=" * 72)

    for bearing, path in FILES:
        time, signal = load_vibration(path)

        start, end = find_clean_window(time, signal)

        original_time = time[start:end]
        original_signal = signal[start:end]

        uniform_time = np.linspace(
            original_time[0],
            original_time[-1],
            WINDOW_SIZE,
        )

        uniform_signal = np.interp(
            uniform_time,
            original_time,
            original_signal,
        )

        # Examine the original signal's frequency distribution.
        frequencies, power = welch(
            uniform_signal,
            fs=FS,
            nperseg=8192,
            scaling="density",
        )

        low_mask = frequencies <= CUTOFF
        high_mask = frequencies > CUTOFF

        low_energy = np.trapezoid(
            power[low_mask],
            frequencies[low_mask],
        )

        high_energy = np.trapezoid(
            power[high_mask],
            frequencies[high_mask],
        )

        total_energy = low_energy + high_energy

        # Resample using the same method as the previous pilot.
        resampled = resample_poly(
            uniform_signal,
            up=3,
            down=16,
        )

        final_signal = resampled[:2048]

        original_rms = np.sqrt(np.mean(uniform_signal ** 2))
        resampled_rms = np.sqrt(np.mean(final_signal ** 2))

        low_percentage = 100 * low_energy / total_energy
        high_percentage = 100 * high_energy / total_energy

        print(f"\nBearing: {bearing}")
        print("-" * 50)
        print(f"Original 64 kHz RMS:       {original_rms:.6f}")
        print(f"Resampled 12 kHz RMS:      {resampled_rms:.6f}")
        print(f"RMS ratio (%):             {100 * resampled_rms / original_rms:.2f}%")

        print("\nFrequency energy distribution:")
        print(f"Energy below/equal 6 kHz:  {low_percentage:.2f}%")
        print(f"Energy above 6 kHz:        {high_percentage:.2f}%")

        print("\nPSD-based RMS estimates:")
        print(f"Below 6 kHz RMS estimate:  {np.sqrt(low_energy):.6f}")
        print(f"Above 6 kHz RMS estimate:  {np.sqrt(high_energy):.6f}")

        print("\nValidation:")
        print(f"All resampled values finite: {np.isfinite(final_signal).all()}")
        print(f"Final sample count: {len(final_signal)}")

    print("\n" + "=" * 72)
    print("ENERGY DIAGNOSTIC COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()
