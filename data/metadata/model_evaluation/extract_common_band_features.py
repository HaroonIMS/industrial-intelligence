from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import welch


CWRU_RAW = Path("data/raw/cwru_12k_drive_end")
PADERBORN_RAW = Path("data/raw/paderborn/extracted")

CWRU_FEATURES = Path("data/processed/cwru_features.csv")
PADERBORN_FEATURES = Path("data/processed/paderborn/paderborn_features.csv")

OUTPUT_DIR = Path("data/processed/common_band")

CWRU_FS = 12000
COMMON_MAX_FREQUENCY = 6000

PADERBORN_FS = 64000
SHORT_LIMIT = 0.5 / PADERBORN_FS
LONG_LIMIT = 1.5 / PADERBORN_FS


def calculate_common_band_features(signal, sampling_rate):
    """
    Calculate spectral features using the complete window.

    Both datasets have approximately 170.7 ms windows.
    The frequency features are restricted to 0-6000 Hz.
    """
    signal = np.asarray(signal, dtype=np.float64)

    if not np.isfinite(signal).all():
        raise ValueError("Signal contains non-finite values")

    frequencies, power = welch(
        signal,
        fs=sampling_rate,
        nperseg=len(signal),
    )

    mask = frequencies <= COMMON_MAX_FREQUENCY

    common_frequencies = frequencies[mask]
    common_power = power[mask]

    if len(common_frequencies) < 2:
        raise ValueError("Insufficient frequency bins in common band")

    total_power = np.sum(common_power)

    if not np.isfinite(total_power) or total_power <= 0:
        raise ValueError("Invalid spectral power")

    # Ignore DC when finding the dominant frequency.
    dominant_index = np.argmax(common_power[1:]) + 1
    dominant_frequency = common_frequencies[dominant_index]

    spectral_centroid = (
        np.sum(common_frequencies * common_power) / total_power
    )

    probabilities = common_power / total_power
    probabilities = probabilities[probabilities > 0]

    spectral_entropy = -np.sum(
        probabilities * np.log2(probabilities)
    )

    return {
        "dominant_frequency_0_6k": float(dominant_frequency),
        "spectral_centroid_0_6k": float(spectral_centroid),
        "spectral_entropy_0_6k": float(spectral_entropy),
        "frequency_resolution_hz": float(
            sampling_rate / len(signal)
        ),
    }


def load_cwru_signal(source_file, variable_name, cache):
    key = (source_file, variable_name)

    if key not in cache:
        path = CWRU_RAW / source_file

        if not path.exists():
            raise FileNotFoundError(path)

        mat = loadmat(path)

        if variable_name not in mat:
            raise KeyError(
                f"{variable_name} not found in {path}"
            )

        cache[key] = np.asarray(
            mat[variable_name],
            dtype=np.float64,
        ).reshape(-1)

    return cache[key]


def load_paderborn_recording(source_file, cache):
    if source_file not in cache:
        path = next(PADERBORN_RAW.glob(f"*/{source_file}"), None)

        if path is None:
            raise FileNotFoundError(
                f"Could not locate Paderborn recording: {source_file}"
            )

        contents = loadmat(path, simplify_cells=True)

        measurement = next(
            value
            for key, value in contents.items()
            if not key.startswith("__") and isinstance(value, dict)
        )

        axes = measurement["X"]
        channels = measurement["Y"]

        if isinstance(axes, dict):
            axes = [axes]

        if isinstance(channels, dict):
            channels = [channels]

        time = next(
            np.asarray(axis["Data"], dtype=np.float64).reshape(-1)
            for axis in axes
            if axis.get("Raster") == "HostService"
        )

        vibration = next(
            np.asarray(channel["Data"], dtype=np.float64).reshape(-1)
            for channel in channels
            if channel.get("Name") == "vibration_1"
        )

        if len(time) != len(vibration):
            raise ValueError(
                f"Time/signal length mismatch: {source_file}"
            )

        cache[source_file] = (time, vibration)

    return cache[source_file]


def extract_cwru():
    print("\nProcessing CWRU...")

    df = pd.read_csv(CWRU_FEATURES)
    cache = {}
    results = []

    for row in df.itertuples(index=False):
        signal = load_cwru_signal(
            row.source_file,
            row.variable_name,
            cache,
        )

        start = int(row.start_sample)
        end = int(row.end_sample)
        window = signal[start:end]

        if len(window) != 2048:
            raise ValueError(
                f"Unexpected CWRU window length: "
                f"{row.recording_id}, window {row.window_number}"
            )

        features = calculate_common_band_features(
            window,
            CWRU_FS,
        )

        results.append({
            "dataset": "CWRU",
            "recording_id": str(row.recording_id),
            "source_file": row.source_file,
            "condition": row.condition,
            "window_number": int(row.window_number),
            "start_sample": start,
            "end_sample": end,
            "window_duration_seconds": len(window) / CWRU_FS,
            **features,
        })

    result = pd.DataFrame(results)

    print(f"CWRU windows processed: {len(result)}")
    print(f"CWRU recordings: {result['recording_id'].nunique()}")

    return result


def extract_paderborn():
    print("\nProcessing Paderborn...")

    df = pd.read_csv(PADERBORN_FEATURES)
    cache = {}
    results = []

    for row in df.itertuples(index=False):
        time, vibration = load_paderborn_recording(
            row.source_file,
            cache,
        )

        start = int(row.start_sample)
        end = int(row.end_sample)

        original_time = time[start:end]
        original_signal = vibration[start:end]

        if len(original_signal) != 10923:
            raise ValueError(
                f"Unexpected Paderborn window length: "
                f"{row.recording_id}, window {row.window_number}"
            )

        intervals = np.diff(original_time)

        # Recheck the timestamp-quality criteria used in the
        # existing Paderborn feature extraction pipeline.
        if (
            np.any(intervals < SHORT_LIMIT)
            or np.any(intervals > LONG_LIMIT)
        ):
            raise ValueError(
                f"Previously accepted window now fails timestamp "
                f"quality checks: {row.recording_id}, "
                f"window {row.window_number}"
            )

        # Reconstruct a uniformly sampled window, preserving the
        # established preprocessing approach.
        uniform_time = np.linspace(
            original_time[0],
            original_time[-1],
            len(original_signal),
        )

        uniform_signal = np.interp(
            uniform_time,
            original_time,
            original_signal,
        )

        effective_fs = (
            (len(uniform_signal) - 1)
            / (original_time[-1] - original_time[0])
        )

        features = calculate_common_band_features(
            uniform_signal,
            effective_fs,
        )

        results.append({
            "dataset": "Paderborn",
            "recording_id": str(row.recording_id),
            "source_file": row.source_file,
            "condition": row.condition,
            "window_number": int(row.window_number),
            "start_sample": start,
            "end_sample": end,
            "window_duration_seconds": (
                original_time[-1] - original_time[0]
            ),
            **features,
        })

    result = pd.DataFrame(results)

    print(f"Paderborn windows processed: {len(result)}")
    print(f"Paderborn recordings: {result['recording_id'].nunique()}")

    return result


def validate_result(df, expected_cwru, expected_paderborn):
    required = [
        "dataset",
        "recording_id",
        "condition",
        "window_number",
        "dominant_frequency_0_6k",
        "spectral_centroid_0_6k",
        "spectral_entropy_0_6k",
        "frequency_resolution_hz",
    ]

    if not set(required).issubset(df.columns):
        raise ValueError("Required output columns are missing")

    if len(df) != expected_cwru + expected_paderborn:
        raise ValueError("Unexpected total number of output windows")

    feature_columns = [
        "dominant_frequency_0_6k",
        "spectral_centroid_0_6k",
        "spectral_entropy_0_6k",
        "frequency_resolution_hz",
    ]

    if not np.isfinite(df[feature_columns].to_numpy()).all():
        raise ValueError("Non-finite output features detected")

    if df.duplicated(
        ["dataset", "recording_id", "window_number"]
    ).any():
        raise ValueError("Duplicate recording/window identifiers")

    if (df["dominant_frequency_0_6k"] > 6000).any():
        raise ValueError("Dominant frequency exceeds common band")

    print("\nAll output validation checks passed.")


def main():
    print("=" * 72)
    print("COMMON-BAND SPECTRAL FEATURE EXTRACTION")
    print("=" * 72)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cwru = extract_cwru()
    paderborn = extract_paderborn()

    combined = pd.concat(
        [cwru, paderborn],
        ignore_index=True,
    )

    validate_result(
        combined,
        expected_cwru=len(pd.read_csv(CWRU_FEATURES)),
        expected_paderborn=len(pd.read_csv(PADERBORN_FEATURES)),
    )

    cwru_path = OUTPUT_DIR / "cwru_common_band_features.csv"
    paderborn_path = OUTPUT_DIR / "paderborn_common_band_features.csv"
    combined_path = OUTPUT_DIR / "combined_common_band_features.csv"

    cwru.to_csv(cwru_path, index=False)
    paderborn.to_csv(paderborn_path, index=False)
    combined.to_csv(combined_path, index=False)

    print("\n" + "=" * 72)
    print("EXTRACTION SUMMARY")
    print("=" * 72)

    print(
        combined.groupby(["dataset", "condition"])
        .size()
        .to_string()
    )

    print("\nFrequency resolution:")
    print(
        combined.groupby("dataset")["frequency_resolution_hz"]
        .agg(["min", "median", "max"])
        .to_string()
    )

    print("\nSaved files:")
    print(cwru_path)
    print(paderborn_path)
    print(combined_path)

    print("\nExisting feature files were not modified.")
    print("COMMON-BAND FEATURE EXTRACTION COMPLETED")


if __name__ == "__main__":
    main()
