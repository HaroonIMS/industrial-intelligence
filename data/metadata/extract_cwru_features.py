from pathlib import Path

import numpy as np
import pandas as pd

from scipy.io import loadmat
from scipy.signal import welch
from scipy.stats import skew, kurtosis


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/raw/cwru_12k_drive_end")
OUTPUT_DIR = Path("data/processed")
OUTPUT_FILE = OUTPUT_DIR / "cwru_features.csv"

SAMPLING_RATE = 12000
WINDOW_SIZE = 2048
OVERLAP = 1024
STEP_SIZE = WINDOW_SIZE - OVERLAP


# ============================================================
# RECORDING METADATA
#
# The 99.mat file contains both X098 and X099.
# X098 is an exact duplicate of the signal in 98.mat.
# Therefore, we process X098 from 98.mat only.
# ============================================================

RECORDINGS = [
    ("97",  "Normal",           0, "97.mat",  "X097_DE_time"),
    ("98",  "Normal",           1, "98.mat",  "X098_DE_time"),
    ("99",  "Normal",           2, "99.mat",  "X099_DE_time"),
    ("100", "Normal",           3, "100.mat", "X100_DE_time"),

    ("105", "Inner-race fault", 0, "105.mat", "X105_DE_time"),
    ("106", "Inner-race fault", 1, "106.mat", "X106_DE_time"),
    ("107", "Inner-race fault", 2, "107.mat", "X107_DE_time"),
    ("108", "Inner-race fault", 3, "108.mat", "X108_DE_time"),

    ("118", "Ball fault",       0, "118.mat", "X118_DE_time"),
    ("119", "Ball fault",       1, "119.mat", "X119_DE_time"),
    ("120", "Ball fault",       2, "120.mat", "X120_DE_time"),
    ("121", "Ball fault",       3, "121.mat", "X121_DE_time"),

    ("130", "Outer-race fault", 0, "130.mat", "X130_DE_time"),
    ("131", "Outer-race fault", 1, "131.mat", "X131_DE_time"),
    ("132", "Outer-race fault", 2, "132.mat", "X132_DE_time"),
    ("133", "Outer-race fault", 3, "133.mat", "X133_DE_time"),
]


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(signal):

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
        fs=SAMPLING_RATE,
        nperseg=min(2048, len(signal))
    )

    # Ignore DC when finding the dominant frequency.
    dominant_frequency = frequencies[
        np.argmax(power[1:]) + 1
    ]

    total_power = np.sum(power)

    if total_power > 0:
        probabilities = power / total_power

        spectral_entropy = -np.sum(
            probabilities * np.log2(
                probabilities + 1e-12
            )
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
# PROCESS RECORDINGS
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []
    recording_summary = []

    print("=" * 65)
    print("CWRU FEATURE EXTRACTION")
    print("=" * 65)

    for (
        recording_id,
        condition,
        motor_load_hp,
        source_file,
        variable_name
    ) in RECORDINGS:

        file_path = DATA_DIR / source_file

        if not file_path.exists():
            raise FileNotFoundError(
                f"Missing source file: {file_path}"
            )

        print(f"\nProcessing recording {recording_id}")
        print(f"  File: {source_file}")
        print(f"  Variable: {variable_name}")
        print(f"  Condition: {condition}")
        print(f"  Motor load: {motor_load_hp} HP")

        data = loadmat(file_path)

        if variable_name not in data:
            raise KeyError(
                f"{variable_name} not found in {source_file}"
            )

        signal = np.asarray(
            data[variable_name],
            dtype=np.float64
        ).flatten()

        if not np.all(np.isfinite(signal)):
            raise ValueError(
                f"Non-finite signal values in {source_file}"
            )

        rpm_variable = f"X{int(recording_id):03d}RPM"

        if rpm_variable in data:
            motor_rpm = float(
                np.asarray(data[rpm_variable]).squeeze()
            )
        else:
            motor_rpm = None

        window_count = 0

        for start in range(
            0,
            len(signal) - WINDOW_SIZE + 1,
            STEP_SIZE
        ):

            end = start + WINDOW_SIZE
            window = signal[start:end]

            features = extract_features(window)

            row = {
                "recording_id": recording_id,
                "source_file": source_file,
                "variable_name": variable_name,
                "condition": condition,
                "motor_load_hp": motor_load_hp,
                "motor_rpm": motor_rpm,
                "window_number": window_count,
                "start_sample": start,
                "end_sample": end,
                "start_seconds": start / SAMPLING_RATE,
            }

            row.update(features)

            all_rows.append(row)
            window_count += 1

        recording_summary.append({
            "recording_id": recording_id,
            "condition": condition,
            "motor_load_hp": motor_load_hp,
            "samples": len(signal),
            "windows": window_count,
            "motor_rpm": motor_rpm,
        })

        print(f"  Signal samples: {len(signal):,}")
        print(f"  Extracted windows: {window_count}")
        print(f"  RPM: {motor_rpm if motor_rpm is not None else 'Unavailable'}")

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    df = pd.DataFrame(all_rows)

    df.to_csv(OUTPUT_FILE, index=False)

    summary_df = pd.DataFrame(recording_summary)

    summary_file = OUTPUT_DIR / "cwru_recording_summary.csv"

    summary_df.to_csv(summary_file, index=False)

    # ========================================================
    # FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("EXTRACTION COMPLETE")
    print("=" * 65)

    print(f"Total recordings: {len(recording_summary)}")
    print(f"Total windows: {len(df)}")
    print(f"Numerical features: 11")

    print("\nWindows per condition:")
    print(df.groupby("condition").size().to_string())

    print("\nWindows per motor load:")
    print(df.groupby("motor_load_hp").size().to_string())

    print("\nRPM availability:")
    print(
        df.groupby("recording_id")["motor_rpm"]
        .first()
        .to_string()
    )

    print(f"\nFeature dataset: {OUTPUT_FILE}")
    print(f"Recording summary: {summary_file}")

    print("\n" + "=" * 65)


if __name__ == "__main__":
    main()
