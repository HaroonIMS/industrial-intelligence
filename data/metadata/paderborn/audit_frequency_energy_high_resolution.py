from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.signal import welch


DATA_DIR = Path("data/raw/paderborn/extracted")
OUTPUT_DIR = Path("data/metadata/paderborn")

NOMINAL_FS = 64000
WINDOW_SIZE = 10923
STEP_SIZE = 5461

SHORT_LIMIT = 0.5 / NOMINAL_FS
LONG_LIMIT = 1.5 / NOMINAL_FS
CUTOFF = 6000

BEARINGS = ["K001", "KA04", "KI04"]


def get_data(item):
    return np.asarray(item["Data"], dtype=np.float64).reshape(-1)


def load_recording(path):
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
        get_data(axis)
        for axis in axes
        if axis.get("Raster") == "HostService"
    )

    vibration = next(
        get_data(channel)
        for channel in channels
        if channel.get("Name") == "vibration_1"
    )

    if len(time) != len(vibration):
        raise ValueError(f"Time/signal length mismatch: {path}")

    return time, vibration


def calculate_energy_distribution(signal, sampling_rate):
    frequencies, psd = welch(
        signal,
        fs=sampling_rate,
        nperseg=len(signal),
    )

    # Include the exact 6 kHz boundary in both integrations.
    cutoff_psd = np.interp(CUTOFF, frequencies, psd)

    low_mask = frequencies < CUTOFF
    high_mask = frequencies > CUTOFF

    low_frequencies = np.append(frequencies[low_mask], CUTOFF)
    low_psd = np.append(psd[low_mask], cutoff_psd)

    high_frequencies = np.insert(frequencies[high_mask], 0, CUTOFF)
    high_psd = np.insert(psd[high_mask], 0, cutoff_psd)

    low_energy = np.trapezoid(low_psd, low_frequencies)
    high_energy = np.trapezoid(high_psd, high_frequencies)

    total_energy = low_energy + high_energy

    if total_energy <= 0:
        raise ValueError("Signal has zero spectral energy")

    return (
        100 * low_energy / total_energy,
        100 * high_energy / total_energy,
        frequencies[1] - frequencies[0],
    )


def main():
    results = []

    print("=" * 72)
    print("PADERBORN HIGH-RESOLUTION FREQUENCY ENERGY AUDIT")
    print("=" * 72)
    print(f"Welch segment length: {WINDOW_SIZE}")
    print("Frequency band boundary: 6000 Hz")

    for bearing in BEARINGS:
        files = sorted(
            (DATA_DIR / bearing).glob("N15_M07_F10_*.mat")
        )

        print(f"\nProcessing {bearing}: {len(files)} recordings")

        for file_path in files:
            time, vibration = load_recording(file_path)

            accepted = 0
            rejected = 0

            for start in range(
                0,
                len(vibration) - WINDOW_SIZE + 1,
                STEP_SIZE,
            ):
                end = start + WINDOW_SIZE
                intervals = np.diff(time[start:end])

                if (
                    np.any(intervals < SHORT_LIMIT)
                    or np.any(intervals > LONG_LIMIT)
                ):
                    rejected += 1
                    continue

                original_time = time[start:end]
                original_signal = vibration[start:end]

                # Preserve the same timestamp interpolation approach
                # used by the existing Paderborn feature pipeline.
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

                effective_fs = (
                    (WINDOW_SIZE - 1)
                    / (original_time[-1] - original_time[0])
                )

                low_pct, high_pct, resolution = (
                    calculate_energy_distribution(
                        uniform_signal,
                        effective_fs,
                    )
                )

                results.append({
                    "bearing": bearing,
                    "recording_id": file_path.stem,
                    "window_number": accepted,
                    "effective_sampling_rate_hz": effective_fs,
                    "frequency_resolution_hz": resolution,
                    "low_energy_pct": low_pct,
                    "high_energy_pct": high_pct,
                })

                accepted += 1

            print(
                f"  {file_path.name}: "
                f"{accepted} accepted, {rejected} rejected"
            )

    df = pd.DataFrame(results)

    if df.empty:
        raise RuntimeError("No valid windows were processed")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    detail_path = (
        OUTPUT_DIR / "frequency_energy_high_resolution_windows.csv"
    )
    summary_path = (
        OUTPUT_DIR / "frequency_energy_high_resolution_summary.csv"
    )

    df.to_csv(detail_path, index=False)

    summary = (
        df.groupby("bearing")
        .agg(
            recordings=("recording_id", "nunique"),
            accepted_windows=("high_energy_pct", "count"),
            low_energy_median_pct=("low_energy_pct", "median"),
            low_energy_mean_pct=("low_energy_pct", "mean"),
            high_energy_median_pct=("high_energy_pct", "median"),
            high_energy_mean_pct=("high_energy_pct", "mean"),
            high_energy_p90_pct=(
                "high_energy_pct",
                lambda values: values.quantile(0.90),
            ),
            frequency_resolution_hz=(
                "frequency_resolution_hz",
                "median",
            ),
        )
        .reset_index()
    )

    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 72)
    print("HIGH-RESOLUTION ENERGY SUMMARY")
    print("=" * 72)

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.3f}",
        )
    )

    print("\nCWRU reference frequency resolution: 5.859375 Hz")
    print("Paderborn target: approximately 5.86 Hz")

    print("\nTotal accepted windows:", len(df))
    print("Total recordings:", df["recording_id"].nunique())

    print("\nSaved:")
    print(detail_path)
    print(summary_path)

    print("\nAudit completed. Original datasets were not modified.")


if __name__ == "__main__":
    main()
