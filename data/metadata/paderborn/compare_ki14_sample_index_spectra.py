from pathlib import Path
from scipy.io import loadmat
from scipy.signal import periodogram, find_peaks
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted/KI14")
OUTPUT = Path(
    "data/metadata/paderborn/ki14_sample_index_spectra.csv"
)

FILES = ["KI14_10", "KI14_18", "KI14_20"]

CHANNELS = [
    "phase_current_1",
    "phase_current_2",
    "vibration_1",
]

NOMINAL_FS = 64000.0
NFFT = 65536
WINDOW_SECONDS = 0.020

def get_item(items, attribute, value):
    for item in np.asarray(items, dtype=object).ravel():
        if getattr(item, attribute, None) == value:
            return item
    raise ValueError(f"Missing {attribute}={value}")

def get_signal(root, name):
    for item in np.asarray(root.Y, dtype=object).ravel():
        if getattr(item, "Name", None) == name:
            return np.asarray(item.Data, dtype=float).ravel()
    raise ValueError(f"Missing channel: {name}")

def spectrum_by_sample_index(signal):
    signal = signal - np.mean(signal)

    # fs=1 means the frequency axis is cycles per sample.
    cycles, power = periodogram(
        signal,
        fs=1.0,
        window="hann",
        detrend="constant",
        nfft=NFFT,
        scaling="spectrum"
    )

    valid = cycles > 0
    cycles = cycles[valid]
    power = power[valid]

    peak_indices, _ = find_peaks(power)

    if len(peak_indices) == 0:
        peak_indices = np.array([np.argmax(power)])

    strongest = peak_indices[
        np.argsort(power[peak_indices])[::-1][:5]
    ]

    return cycles, power, strongest

results = []

for filename in FILES:
    path = BASE / f"N15_M07_F10_{filename}.mat"

    mat = loadmat(
        path,
        squeeze_me=True,
        struct_as_record=False
    )
    root = mat[path.stem]

    host_time = np.asarray(
        get_item(root.X, "Raster", "HostService").Data,
        dtype=float
    ).ravel()

    intervals = np.diff(host_time) * 1e6
    short = np.where(intervals < 0.75 * np.median(intervals))[0]

    clusters = np.split(
        short,
        np.where(np.diff(short) > 1)[0] + 1
    )
    cluster = max(clusters, key=len)

    start = host_time[int(cluster[0]) + 1]

    periods = {
        "before": (start - WINDOW_SECONDS, start),
        "during": (start, start + WINDOW_SECONDS),
    }

    print("\n" + "=" * 100)
    print(filename)

    for channel in CHANNELS:
        signal = get_signal(root, channel)

        for period_name, (left, right) in periods.items():
            mask = (host_time >= left) & (host_time < right)
            values = signal[mask]

            if len(values) < 100:
                raise ValueError(
                    f"Insufficient samples: {filename}, "
                    f"{channel}, {period_name}"
                )

            cycles, power, strongest = spectrum_by_sample_index(values)

            # Actual median interval for the selected samples.
            sample_times = host_time[mask]
            actual_fs = 1.0 / np.median(np.diff(sample_times))

            print(
                f"\n{channel} / {period_name}: "
                f"{len(values)} samples"
            )
            print(
                f"Assumed during-section rate: "
                f"{actual_fs:.1f} samples/s"
            )

            for rank, index in enumerate(strongest, start=1):
                normalized_frequency = cycles[index]

                nominal_frequency = (
                    normalized_frequency * NOMINAL_FS
                )
                timestamp_frequency = (
                    normalized_frequency * actual_fs
                )

                print(
                    f"  Peak {rank}: "
                    f"{normalized_frequency:.6f} cycles/sample | "
                    f"64 kHz: {nominal_frequency:.1f} Hz | "
                    f"timestamp rate: {timestamp_frequency:.1f} Hz"
                )

                if rank == 1:
                    results.append({
                        "recording": filename,
                        "channel": channel,
                        "period": period_name,
                        "samples": len(values),
                        "assumed_timestamp_rate_hz": actual_fs,
                        "dominant_cycles_per_sample": normalized_frequency,
                        "dominant_frequency_at_64khz_hz": nominal_frequency,
                        "dominant_frequency_at_timestamp_rate_hz":
                            timestamp_frequency,
                    })

df = pd.DataFrame(results)
df.to_csv(OUTPUT, index=False)

print("\n" + "=" * 100)
print("DOMINANT FREQUENCY SUMMARY")
print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

print("\nSaved:", OUTPUT)
print("Sample-index spectral analysis complete.")
