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

OUTPUT_FILE = OUTPUT_DIR / "paderborn_six_specimens_features.csv"
QUALITY_FILE = (
    OUTPUT_DIR / "paderborn_six_specimens_recording_quality.csv"
)

AUDIT_FILE = Path(
    "data/metadata/paderborn/"
    "six_specimens_original_policy_quality.csv"
)

SAMPLING_RATE = 64000

WINDOW_SIZE = 10923
STEP_SIZE = WINDOW_SIZE // 2

NOMINAL_INTERVAL = 1 / SAMPLING_RATE
SHORT_LIMIT = NOMINAL_INTERVAL * 0.5
LONG_LIMIT = NOMINAL_INTERVAL * 1.5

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
    "KI04": {
        "condition": "Inner-race fault",
        "damage_mechanism": "Fatigue pitting",
    },
    "KA15": {
        "condition": "Outer-race fault",
        "damage_mechanism": "Plastic deformation",
    },
    "KI14": {
        "condition": "Mixed damage",
        "damage_mechanism": (
            "Inner-race fatigue pitting + "
            "outer-ring plastic deformation"
        ),
    },
}

EXPECTED_RECORDINGS_PER_SPECIMEN = 20


# ============================================================
# FEATURE EXTRACTION
# Preserve the original 11 feature definitions.
# ============================================================

def extract_features(signal, sampling_rate):

    signal = np.asarray(
        signal, dtype=np.float64
    ).flatten()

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
        time_axis["Data"], dtype=np.float64
    ).ravel()

    signal = np.asarray(
        vibration["Data"], dtype=np.float64
    ).ravel()

    if len(time) != len(signal):
        raise ValueError(
            f"Timestamp/signal length mismatch: {path.name}"
        )

    if not np.all(np.isfinite(time)):
        raise ValueError(
            f"Invalid timestamps: {path.name}"
        )

    if not np.all(np.isfinite(signal)):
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
# PROCESS ONE RECORDING
# ============================================================

def process_recording(path):

    bearing_id = path.parent.name
    metadata = SPECIMEN_METADATA[bearing_id]

    condition = metadata["condition"]
    damage_mechanism = metadata["damage_mechanism"]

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

        # Preserve the original interpolation approach.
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
            "condition": condition,
            "damage_mechanism": damage_mechanism,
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
        "damage_mechanism": damage_mechanism,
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

    return feature_rows, quality


# ============================================================
# VERIFY AGAINST THE INDEPENDENT QUALITY AUDIT
# ============================================================

def verify_quality_against_audit(quality_df):

    if not AUDIT_FILE.exists():
        raise FileNotFoundError(
            f"Required audit file not found: {AUDIT_FILE}"
        )

    audit_df = pd.read_csv(AUDIT_FILE)

    columns = [
        "recording",
        "candidate_windows",
        "affected_windows",
        "accepted_windows",
        "short_intervals",
        "long_intervals",
    ]

    expected = audit_df[columns].copy()
    expected = expected.rename(
        columns={"recording": "recording_id"}
    )

    actual = quality_df[[
        "recording_id",
        "candidate_windows",
        "affected_windows",
        "accepted_windows",
        "short_intervals",
        "long_intervals",
    ]].copy()

    comparison = actual.merge(
        expected,
        on="recording_id",
        how="outer",
        suffixes=("_actual", "_audit"),
        indicator=True,
        validate="one_to_one",
    )

    if not (comparison["_merge"] == "both").all():
        raise RuntimeError(
            "Recording inventory differs from the independent audit."
        )

    for column in columns[1:]:
        if not np.array_equal(
            comparison[f"{column}_actual"].to_numpy(),
            comparison[f"{column}_audit"].to_numpy(),
        ):
            raise RuntimeError(
                f"Quality mismatch against audit: {column}"
            )

    print(
        "\nIndependent quality audit verification: PASSED"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_features = []
    all_quality = []

    print("=" * 75)
    print("PADERBORN SIX-SPECIMEN FEATURE EXTRACTION")
    print("=" * 75)

    print("Nominal sampling rate:", SAMPLING_RATE, "Hz")
    print("Window size:", WINDOW_SIZE)
    print("Step size:", STEP_SIZE)
    print(
        "Nominal window duration:",
        round(1000 * WINDOW_SIZE / SAMPLING_RATE, 3),
        "ms",
    )

    files = []

    for specimen in SPECIMEN_METADATA:
        specimen_files = sorted(
            (DATA_DIR / specimen).glob("*.mat")
        )

        if len(specimen_files) != EXPECTED_RECORDINGS_PER_SPECIMEN:
            raise RuntimeError(
                f"{specimen}: expected "
                f"{EXPECTED_RECORDINGS_PER_SPECIMEN} recordings, "
                f"found {len(specimen_files)}"
            )

        files.extend(specimen_files)

    if len(files) != 120:
        raise RuntimeError(
            f"Expected 120 MATLAB recordings, found {len(files)}"
        )

    for index, path in enumerate(files, start=1):

        print(
            f"\n[{index}/120] Processing: "
            f"{path.parent.name}/{path.name}"
        )

        features, quality = process_recording(path)

        all_features.extend(features)
        all_quality.append(quality)

        print("  Condition:", quality["condition"])
        print("  Candidate:", quality["candidate_windows"])
        print("  Rejected:", quality["affected_windows"])
        print("  Accepted:", quality["accepted_windows"])

    feature_df = pd.DataFrame(all_features)
    quality_df = pd.DataFrame(all_quality)

    if feature_df.empty:
        raise RuntimeError(
            "No valid feature windows were extracted."
        )

    # Verify all numeric values are finite.
    numeric_values = feature_df.select_dtypes(
        include=[np.number]
    ).to_numpy()

    if not np.all(np.isfinite(numeric_values)):
        raise RuntimeError(
            "Non-finite extracted feature values detected."
        )

    # Verify window accounting.
    if (
        quality_df["candidate_windows"].sum()
        != quality_df["affected_windows"].sum()
        + quality_df["accepted_windows"].sum()
    ):
        raise RuntimeError(
            "Window accounting verification failed."
        )

    # Verify accepted feature rows equal quality totals.
    if len(feature_df) != quality_df["accepted_windows"].sum():
        raise RuntimeError(
            "Feature row count does not match accepted windows."
        )

    # Cross-check against the separate original-policy audit.
    verify_quality_against_audit(quality_df)

    # Write separate files. Original three-specimen files
    # are not overwritten.
    feature_df.to_csv(OUTPUT_FILE, index=False)
    quality_df.to_csv(QUALITY_FILE, index=False)

    print("\n" + "=" * 75)
    print("SIX-SPECIMEN EXTRACTION COMPLETE")
    print("=" * 75)

    print("Recordings:", len(quality_df))
    print(
        "Candidate windows:",
        int(quality_df["candidate_windows"].sum()),
    )
    print(
        "Rejected windows:",
        int(quality_df["affected_windows"].sum()),
    )
    print("Accepted feature windows:", len(feature_df))
    print("Numerical features: 11")

    print("\nWindows per classification:")
    print(
        feature_df.groupby("condition").size().to_string()
    )

    print("\nWindows per physical specimen:")
    print(
        feature_df.groupby("bearing_id").size().to_string()
    )

    print("\nDamage mechanisms:")
    print(
        feature_df.groupby(
            ["bearing_id", "condition", "damage_mechanism"]
        ).size().to_string()
    )

    print("\nQuality totals by specimen:")
    print(
        quality_df.groupby("bearing_id")[
            [
                "candidate_windows",
                "affected_windows",
                "accepted_windows",
            ]
        ].sum().to_string()
    )

    print("\nSaved files:")
    print(OUTPUT_FILE)
    print(QUALITY_FILE)

    print(
        "\nOriginal three-specimen feature files were not modified."
    )


if __name__ == "__main__":
    main()
