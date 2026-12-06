from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly, welch


DATA_DIR = Path("data/raw/paderborn/extracted")

BEARING_FILES = [
    ("K001", DATA_DIR / "K001/N15_M07_F10_K001_1.mat"),
    ("KA04", DATA_DIR / "KA04/N15_M07_F10_KA04_1.mat"),
    ("KI04", DATA_DIR / "KI04/N15_M07_F10_KI04_1.mat"),
]

ORIGINAL_FS = 64000
TARGET_FS = 12000

WINDOW_SIZE = 10923
STEP_SIZE = 5461
TARGET_WINDOW_SIZE = 2048

SHORT_LIMIT = 0.5 / ORIGINAL_FS
LONG_LIMIT = 1.5 / ORIGINAL_FS


def get_signal_data(item):
    """Extract a numeric Data array from a MATLAB structure."""
    if not isinstance(item, dict):
        raise TypeError(f"Expected dictionary, got {type(item)}")

    if "Data" not in item:
        raise KeyError(f"No Data field. Available fields: {list(item.keys())}")

    return np.asarray(item["Data"], dtype=np.float64).reshape(-1)


def get_paderborn_signals(path):
    """Load the vibration signal and its matching time axis."""
    contents = loadmat(path, simplify_cells=True)

    candidates = [
        value for key, value in contents.items()
        if not key.startswith("__") and isinstance(value, dict)
    ]

    if not candidates:
        raise ValueError(f"No MATLAB measurement structure found in {path}")

    measurement = candidates[0]
    x_axes = measurement["X"]
    y_channels = measurement["Y"]

    if isinstance(x_axes, dict):
        x_axes = [x_axes]
    if isinstance(y_channels, dict):
        y_channels = [y_channels]

    time = None
    for axis in x_axes:
        if axis.get("Raster") == "HostService":
            time = get_signal_data(axis)
            break

    vibration = None
    for channel in y_channels:
        if channel.get("Name") == "vibration_1":
            vibration = get_signal_data(channel)
            break

    if time is None or vibration is None:
        raise ValueError(
            f"Could not find HostService time axis or vibration_1 in {path}"
        )

    if len(time) != len(vibration):
        raise ValueError(
            f"Time/signal length mismatch: {len(time)} vs {len(vibration)}"
        )

    return time, vibration


def find_first_clean_window(time, signal):
    """Find the first window that passes the existing timestamp checks."""
    for start in range(0, len(signal) - WINDOW_SIZE + 1, STEP_SIZE):
        end = start + WINDOW_SIZE
        intervals = np.diff(time[start:end])

        if np.any(intervals < SHORT_LIMIT):
            continue

        if np.any(intervals > LONG_LIMIT):
            continue

        return start, end

    raise RuntimeError("No clean window found in this recording")


def spectral_features(signal, sampling_rate):
    """Calculate spectral features using a consistent Welch configuration."""
    frequencies, power = welch(
        signal,
        fs=sampling_rate,
        nperseg=TARGET_WINDOW_SIZE,
    )

    # Ignore the zero-frequency component when finding dominant frequency.
    dominant_index = np.argmax(power[1:]) + 1
    dominant_frequency = frequencies[dominant_index]

    total_power = np.sum(power)
    if total_power <= 0:
        raise ValueError("Signal has zero spectral power")

    probabilities = power / total_power
    probabilities = probabilities[probabilities > 0]

    spectral_entropy = -np.sum(probabilities * np.log2(probabilities))
    spectral_centroid = np.sum(frequencies * power) / total_power

    return {
        "dominant_frequency_hz": dominant_frequency,
        "spectral_centroid_hz": spectral_centroid,
        "spectral_entropy": spectral_entropy,
    }


def main():
    print("=" * 72)
    print("PADERBORN 64 kHz -> 12 kHz RESAMPLING PILOT")
    print("=" * 72)

    for bearing, path in BEARING_FILES:
        print(f"\nBearing: {bearing}")
        print(f"File: {path}")

        time, signal = get_paderborn_signals(path)

        start, end = find_first_clean_window(time, signal)

        original_time = time[start:end]
        original_signal = signal[start:end]

        # Reconstruct a uniformly sampled 64 kHz window using its
        # measured start and end timestamps.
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

        # Anti-alias filtering and rational resampling: 64000 * 3 / 16 = 12000.
        resampled = resample_poly(uniform_signal, up=3, down=16)

        # resample_poly returns 2049 samples for this input length.
        # Use the first 2048 samples to match the CWRU feature window.
        if len(resampled) < TARGET_WINDOW_SIZE:
            raise ValueError(
                f"Resampling produced only {len(resampled)} samples"
            )

        harmonized = resampled[:TARGET_WINDOW_SIZE]

        original_features = spectral_features(
            harmonized,
            TARGET_FS,
        )

        print(f"Original window samples: {len(original_signal)}")
        print(f"Uniform 64 kHz samples:  {len(uniform_signal)}")
        print(f"Resampled samples:       {len(resampled)}")
        print(f"Final 12 kHz samples:    {len(harmonized)}")
        print(f"Window start:            {original_time[0]:.6f} seconds")
        print(f"Window end:              {original_time[-1]:.6f} seconds")

        print("\nAmplitude check:")
        print(f"  Uniform 64 kHz RMS: {np.sqrt(np.mean(uniform_signal**2)):.6f}")
        print(f"  Final 12 kHz RMS:   {np.sqrt(np.mean(harmonized**2)):.6f}")

        print("\n12 kHz spectral features:")
        for name, value in original_features.items():
            print(f"  {name}: {value:.4f}")

        print("\nChecks:")
        print(f"  All final samples finite: {np.isfinite(harmonized).all()}")
        print(f"  Final sample count correct: {len(harmonized) == TARGET_WINDOW_SIZE}")
        print(f"  Target Nyquist frequency: {TARGET_FS / 2:.0f} Hz")
        print(f"  Welch frequency resolution: {TARGET_FS / TARGET_WINDOW_SIZE:.4f} Hz")

    print("\n" + "=" * 72)
    print("PILOT COMPLETED")
    print("No existing feature CSV files were modified.")
    print("=" * 72)


if __name__ == "__main__":
    main()
