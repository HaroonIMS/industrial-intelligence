from pathlib import Path

import numpy as np

from scipy.io import loadmat
from scipy.signal import welch
from scipy.stats import skew, kurtosis


# ============================================================
# CONFIGURATION — PRESERVED FROM ORIGINAL RESEARCH EXTRACTOR
# ============================================================

SAMPLING_RATE = 64000

WINDOW_SIZE = 10923
STEP_SIZE = WINDOW_SIZE // 2

NOMINAL_INTERVAL = 1 / SAMPLING_RATE
SHORT_LIMIT = NOMINAL_INTERVAL * 0.5
LONG_LIMIT = NOMINAL_INTERVAL * 1.5

AMPLITUDE_FEATURES = [
    "mean",
    "std",
    "rms",
    "peak_to_peak",
    "absolute_peak",
]

UNCHANGED_FEATURES = [
    "skewness",
    "kurtosis",
    "crest_factor",
    "dominant_frequency",
    "spectral_centroid",
    "spectral_entropy",
]

FEATURES = AMPLITUDE_FEATURES + UNCHANGED_FEATURES

SPECIMEN_METADATA = {
    "K001": {
        "condition": "Normal",
        "damage_mechanism": "Healthy",
    },
    "K002": {
        "condition": "Normal",
        "damage_mechanism": "Healthy",
    },
    "KA04": {
        "condition": "Outer-race fault",
        "damage_mechanism": "Fatigue pitting",
    },
    "KA15": {
        "condition": "Outer-race fault",
        "damage_mechanism": "Plastic deformation",
    },
}


# ============================================================
# FEATURE EXTRACTION — ORIGINAL 11 DEFINITIONS
# ============================================================

def extract_features(signal, sampling_rate):

    signal = np.asarray(
        signal,
        dtype=np.float64,
    ).flatten()

    if len(signal) < 2:
        raise ValueError("Signal window is too short.")

    if not np.isfinite(signal).all():
        raise ValueError("Signal contains non-finite values.")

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
        nperseg=min(2048, len(signal)),
    )

    dominant_frequency = frequencies[
        np.argmax(power[1:]) + 1
    ]

    total_power = np.sum(power)

    if total_power > 0:
        probabilities = power / total_power

        spectral_entropy = -np.sum(
            probabilities
            * np.log2(probabilities + 1e-12)
        )

        spectral_centroid = (
            np.sum(frequencies * power) / total_power
        )
    else:
        spectral_entropy = 0.0
        spectral_centroid = 0.0

    result = {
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

    if not np.isfinite(
        np.asarray(list(result.values()), dtype=float)
    ).all():
        raise ValueError("Feature extraction produced non-finite values.")

    return result


# ============================================================
# LOAD MATLAB RECORDING
# ============================================================

def load_recording(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(path)

    loaded = loadmat(
        path,
        simplify_cells=True,
    )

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
        dtype=np.float64,
    ).ravel()

    signal = np.asarray(
        vibration["Data"],
        dtype=np.float64,
    ).ravel()

    if len(time) != len(signal):
        raise ValueError(
            f"Timestamp/signal length mismatch: {path.name}"
        )

    if len(time) < WINDOW_SIZE:
        raise ValueError(
            f"Recording is shorter than one window: {path.name}"
        )

    if not np.isfinite(time).all():
        raise ValueError(
            f"Invalid timestamps: {path.name}"
        )

    if not np.isfinite(signal).all():
        raise ValueError(
            f"Invalid signal values: {path.name}"
        )

    intervals = np.diff(time)

    if np.any(intervals <= 0):
        raise ValueError(
            f"Timestamps are not strictly increasing: {path.name}"
        )

    return time, signal


# ============================================================
# PROCESS ONE COMPLETE RECORDING
# ============================================================

def extract_recording_features(path, bearing_id=None):

    path = Path(path)

    if bearing_id is None:
        bearing_id = path.parent.name

    # Unknown identity is allowed for application inference.
    # The model must predict the condition from signal features,
    # not receive the known dataset condition as an input.
    metadata = SPECIMEN_METADATA.get(
        bearing_id,
        {
            "condition": "Unknown",
            "damage_mechanism": "Unknown",
        },
    )

    time, signal = load_recording(path)

    intervals = np.diff(time)

    short_intervals = intervals < SHORT_LIMIT
    long_intervals = intervals > LONG_LIMIT

    candidate_starts = range(
        0,
        len(signal) - WINDOW_SIZE + 1,
        STEP_SIZE,
    )

    feature_rows = []

    candidate_count = 0
    affected_count = 0
    short_affected_count = 0
    long_affected_count = 0
    both_affected_count = 0

    for window_number, start in enumerate(candidate_starts):

        end = start + WINDOW_SIZE

        candidate_count += 1

        window_short = bool(
            np.any(short_intervals[start:end - 1])
        )

        window_long = bool(
            np.any(long_intervals[start:end - 1])
        )

        if window_short:
            short_affected_count += 1

        if window_long:
            long_affected_count += 1

        if window_short and window_long:
            both_affected_count += 1

        if window_short or window_long:
            affected_count += 1
            continue

        original_time = time[start:end]
        original_signal = signal[start:end]

        actual_duration = (
            original_time[-1] - original_time[0]
        )

        if actual_duration <= 0:
            raise ValueError(
                f"Invalid window duration: {path.name}"
            )

        uniform_time = np.linspace(
            original_time[0],
            original_time[-1],
            WINDOW_SIZE,
        )

        window = np.interp(
            uniform_time,
            original_time,
            original_signal,
        )

        effective_sampling_rate = (
            (WINDOW_SIZE - 1) / actual_duration
        )

        features = extract_features(
            window,
            effective_sampling_rate,
        )

        row = {
            "recording_id": path.stem,
            "source_file": path.name,
            "bearing_id": bearing_id,
            "condition": metadata["condition"],
            "damage_mechanism": metadata["damage_mechanism"],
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

    if not feature_rows:
        raise ValueError(
            f"No valid windows extracted from {path.name}"
        )

    quality = {
        "recording_id": path.stem,
        "source_file": path.name,
        "bearing_id": bearing_id,
        "condition": metadata["condition"],
        "damage_mechanism": metadata["damage_mechanism"],
        "original_samples": len(signal),
        "duration_seconds": time[-1] - time[0],
        "short_intervals": int(short_intervals.sum()),
        "long_intervals": int(long_intervals.sum()),
        "candidate_windows": candidate_count,
        "affected_windows": affected_count,
        "short_affected_windows": short_affected_count,
        "long_affected_windows": long_affected_count,
        "both_affected_windows": both_affected_count,
        "accepted_windows": len(feature_rows),
    }

    if candidate_count != affected_count + len(feature_rows):
        raise RuntimeError(
            "Window accounting verification failed."
        )

    return feature_rows, quality
