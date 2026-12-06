from pathlib import Path

import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.signal import welch
from scipy.stats import skew, kurtosis


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/raw/paderborn/extracted")
OUTPUT_DIR = Path("data/processed/paderborn")

OUTPUT_FILE = OUTPUT_DIR / "paderborn_features.csv"
QUALITY_FILE = OUTPUT_DIR / "paderborn_recording_quality.csv"

SAMPLING_RATE = 64000

WINDOW_SIZE = 10923
STEP_SIZE = WINDOW_SIZE // 2

NOMINAL_INTERVAL = 1 / SAMPLING_RATE
SHORT_LIMIT = NOMINAL_INTERVAL * 0.5
LONG_LIMIT = NOMINAL_INTERVAL * 1.5

BEARING_LABELS = {
    "K001": "Normal",
    "KA04": "Outer-race fault",
    "KI04": "Inner-race fault",
}


# ============================================================
# FEATURE EXTRACTION
# Same 11 feature definitions as the CWRU pipeline.
# ============================================================

def extract_features(signal, sampling_rate):

    signal = np.asarray(signal, dtype=np.float64).flatten()

    mean_value = np.mean(signal)
    std_value = np.std(signal)
    rms_value = np.sqrt(np.mean(signal ** 2))

    peak_to_peak = np.ptp(signal)
    absolute_peak = np.max(np.abs(signal))

    skewness = skew(signal)
    kurt = kurtosis(signal, fisher=False)

    crest_factor = (
        absolute_peak / rms_value
        if rms_value > 0 else 0.0
    )

    frequencies, power = welch(
        signal,
        fs=sampling_rate,
        nperseg=min(2048, len(signal))
    )

    dominant_frequency = frequencies[
        np.argmax(power[1:]) + 1
    ]

    total_power = np.sum(power)

    if total_power > 0:
        probabilities = power / total_power

        spectral_entropy = -np.sum(
            probabilities * np.log2(probabilities + 1e-12)
        )

        spectral_centroid = (
            np.sum(frequencies * power) / total_power
        )
    else:
        spectral_entropy = 0.0
        spectral_centroid = 0.0

    return {
        "mean": mean_value,
        "std": std_value,
        "rms": rms_value,
        "peak_to_peak": peak_to_peak,
        "absolute_peak": absolute_peak,
        "skewness": skewness,
        "kurtosis": kurt,
        "crest_factor": crest_factor,
        "dominant_frequency": dominant_frequency,
        "spectral_centroid": spectral_centroid,
        "spectral_entropy": spectral_entropy,
    }


# ============================================================
# LOAD MATLAB RECORDING
# ============================================================

def load_recording(path):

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

    time = np.asarray(
        time_axis["Data"],
        dtype=np.float64
    ).ravel()

    signal = np.asarray(
        vibration["Data"],
        dtype=np.float64
    ).ravel()

    if len(time) != len(signal):
        raise ValueError(
            f"Timestamp/signal length mismatch: {path.name}"
        )

    if not np.all(np.isfinite(time)):
        raise ValueError(f"Invalid timestamps: {path.name}")

    if not np.all(np.isfinite(signal)):
        raise ValueError(f"Invalid signal values: {path.name}")

    intervals = np.diff(time)

    if np.any(intervals <= 0):
        raise ValueError(
            f"Timestamps are not strictly increasing: {path.name}"
        )

    return time, signal


# ============================================================
# PROCESS ONE RECORDING
# ============================================================

def process_recording(path):

    bearing_id = path.parent.name
    condition = BEARING_LABELS[bearing_id]

    time, signal = load_recording(path)

    intervals = np.diff(time)

    # Match the timestamp-quality audit thresholds.
    short_intervals = intervals < SHORT_LIMIT
    long_intervals = intervals > LONG_LIMIT

    candidate_starts = range(
        0,
        len(signal) - WINDOW_SIZE + 1,
        STEP_SIZE
    )

    feature_rows = []

    candidate_count = 0
    affected_count = 0

    for window_number, start in enumerate(candidate_starts):

        end = start + WINDOW_SIZE
        candidate_count += 1

        # Check every timestamp interval inside this window.
        window_short = np.any(
            short_intervals[start:end - 1]
        )

        window_long = np.any(
            long_intervals[start:end - 1]
        )

        if window_short or window_long:
            affected_count += 1
            continue

        # Use the actual timestamp span of this window.
        original_time = time[start:end]
        original_signal = signal[start:end]

        actual_duration = original_time[-1] - original_time[0]

        if actual_duration <= 0:
            raise ValueError(
                f"Invalid window duration in {path.name}"
            )

        # Resample accepted window onto an evenly spaced grid.
        uniform_time = np.linspace(
            original_time[0],
            original_time[-1],
            WINDOW_SIZE
        )

        window = np.interp(
            uniform_time,
            original_time,
            original_signal
        )

        # Estimate the effective sampling rate from this
        # window's actual timestamp span.
        effective_sampling_rate = (
            (WINDOW_SIZE - 1) / actual_duration
        )

        features = extract_features(
            window,
            effective_sampling_rate
        )

        row = {
            "recording_id": path.stem,
            "source_file": path.name,
            "bearing_id": bearing_id,
            "condition": condition,
            "operating_condition": "N15_M07_F10",
            "sampling_rate_hz": effective_sampling_rate,
            "window_number": window_number,
            "start_sample": start,
            "end_sample": end,
            "start_seconds": original_time[0] - time[0],
            "window_size": WINDOW_SIZE,
            "window_duration_seconds": actual_duration,
        }

        row.update(features)
        feature_rows.append(row)

    quality = {
        "recording_id": path.stem,
        "source_file": path.name,
        "bearing_id": bearing_id,
        "condition": condition,
        "original_samples": len(signal),
        "duration_seconds": time[-1] - time[0],
        "short_intervals": int(np.sum(short_intervals)),
        "long_intervals": int(np.sum(long_intervals)),
        "candidate_windows": candidate_count,
        "affected_windows": affected_count,
        "accepted_windows": len(feature_rows),
    }

    return feature_rows, quality


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_features = []
    all_quality = []

    print("=" * 70)
    print("PADERBORN FEATURE EXTRACTION — CORRECTED")
    print("=" * 70)

    print(f"Nominal sampling rate: {SAMPLING_RATE} Hz")
    print(f"Window size: {WINDOW_SIZE}")
    print(f"Step size: {STEP_SIZE}")
    print(
        f"Nominal window duration: "
        f"{1000 * WINDOW_SIZE / SAMPLING_RATE:.3f} ms"
    )

    files = sorted(DATA_DIR.glob("*/*.mat"))

    if len(files) != 60:
        raise RuntimeError(
            f"Expected 60 MATLAB recordings, found {len(files)}"
        )

    for path in files:

        print(f"\nProcessing: {path.name}")

        features, quality = process_recording(path)

        all_features.extend(features)
        all_quality.append(quality)

        print(f"  Condition: {quality['condition']}")
        print(f"  Candidate windows: {quality['candidate_windows']}")
        print(f"  Excluded windows: {quality['affected_windows']}")
        print(f"  Accepted windows: {quality['accepted_windows']}")

    feature_df = pd.DataFrame(all_features)
    quality_df = pd.DataFrame(all_quality)

    if feature_df.empty:
        raise RuntimeError("No valid feature windows were extracted.")

    numeric_values = feature_df.select_dtypes(
        include=[np.number]
    ).to_numpy()

    if not np.all(np.isfinite(numeric_values)):
        raise RuntimeError("Non-finite extracted features detected.")

    # Verify the window accounting.
    if (
        quality_df["candidate_windows"].sum()
        != quality_df["affected_windows"].sum()
        + quality_df["accepted_windows"].sum()
    ):
        raise RuntimeError("Window accounting check failed.")

    feature_df.to_csv(OUTPUT_FILE, index=False)
    quality_df.to_csv(QUALITY_FILE, index=False)

    print("\n" + "=" * 70)
    print("CORRECTED EXTRACTION COMPLETE")
    print("=" * 70)

    print("Recordings:", len(quality_df))
    print("Candidate windows:", quality_df["candidate_windows"].sum())
    print("Excluded windows:", quality_df["affected_windows"].sum())
    print("Accepted windows:", len(feature_df))
    print("Numerical features: 11")

    print("\nWindows per condition:")
    print(feature_df.groupby("condition").size().to_string())

    print("\nWindow quality by bearing:")
    print(
        quality_df.groupby("bearing_id")[
            ["candidate_windows", "affected_windows", "accepted_windows"]
        ].sum().to_string()
    )

    print("\nSaved:")
    print(OUTPUT_FILE)
    print(QUALITY_FILE)


if __name__ == "__main__":
    main()
