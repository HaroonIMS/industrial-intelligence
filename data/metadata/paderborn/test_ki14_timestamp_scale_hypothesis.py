from pathlib import Path
from scipy.io import loadmat
from scipy.signal import lombscargle
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted/KI14")
OUTPUT = Path(
    "data/metadata/paderborn/ki14_timestamp_scale_test.csv"
)

FILES = ["KI14_10", "KI14_18", "KI14_20"]

CHANNELS = [
    "phase_current_1",
    "phase_current_2",
    "vibration_1",
]

NOMINAL_FS = 64000.0
FREQUENCIES = np.arange(50.0, 20000.0, 25.0)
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

def dominant_frequency(time, signal):
    time = time - time[0]
    signal = signal - np.mean(signal)

    power = lombscargle(
        time,
        signal,
        2 * np.pi * FREQUENCIES,
        precenter=False,
        normalize=True
    )

    return float(FREQUENCIES[np.argmax(power)])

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

    cluster_start = host_time[int(cluster[0]) + 1]
    cluster_end = host_time[int(cluster[-1]) + 1]

    periods = {
        "before": (
            cluster_start - WINDOW_SECONDS,
            cluster_start
        ),
        "during": (
            cluster_start,
            cluster_start + WINDOW_SECONDS
        ),
    }

    print("\n" + "=" * 95)
    print(filename)
    print("Cluster duration:", f"{(cluster_end-cluster_start)*1000:.3f} ms")

    for channel in CHANNELS:
        signal = get_signal(root, channel)

        for period_name, (start, end) in periods.items():
            mask = (host_time >= start) & (host_time < end)

            original_time = host_time[mask]
            values = signal[mask]

            if len(values) < 100:
                raise ValueError(
                    f"Too few samples: {filename}, {channel}, {period_name}"
                )

            # Interpretation A: trust the original timestamps.
            frequency_actual = dominant_frequency(
                original_time,
                values
            )

            # Interpretation B: treat sample indices as nominal 64 kHz.
            nominal_time = np.arange(len(values)) / NOMINAL_FS

            frequency_nominal = dominant_frequency(
                nominal_time,
                values
            )

            row = {
                "recording": filename,
                "channel": channel,
                "period": period_name,
                "samples": len(values),
                "actual_interval_us": np.median(
                    np.diff(original_time)
                ) * 1e6,
                "frequency_using_actual_timestamps_hz": frequency_actual,
                "frequency_using_nominal_64khz_hz": frequency_nominal,
            }

            results.append(row)

            print(
                f"{channel:18s} {period_name:7s} "
                f"n={len(values):5d} "
                f"actual={frequency_actual:8.1f} Hz "
                f"nominal64k={frequency_nominal:8.1f} Hz"
            )

df = pd.DataFrame(results)
df.to_csv(OUTPUT, index=False)

print("\n" + "=" * 95)
print("BEFORE / DURING FREQUENCY COMPARISON")
print("=" * 95)

for channel in CHANNELS:
    subset = df[df.channel == channel]

    before = subset[subset.period == "before"].set_index("recording")
    during = subset[subset.period == "during"].set_index("recording")

    comparison = pd.DataFrame({
        "actual_before": before.frequency_using_actual_timestamps_hz,
        "actual_during": during.frequency_using_actual_timestamps_hz,
        "nominal_before": before.frequency_using_nominal_64khz_hz,
        "nominal_during": during.frequency_using_nominal_64khz_hz,
    })

    print(f"\n{channel}")
    print(comparison.to_string(float_format=lambda x: f"{x:.1f}"))

print("\nSaved:", OUTPUT)
print("Timestamp scale hypothesis test complete.")
