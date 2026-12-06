from pathlib import Path
from scipy.io import loadmat
from scipy.signal import lombscargle
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted/KI14")
OUTPUT = Path(
    "data/metadata/paderborn/ki14_time_aware_spectral_comparison.csv"
)

FILES = ["KI14_4", "KI14_10", "KI14_18", "KI14_20"]

CHANNELS = [
    "phase_current_1",
    "phase_current_2",
    "vibration_1",
]

WINDOW_SECONDS = 0.020
FREQUENCIES = np.arange(50.0, 20000.0, 25.0)

def get_item(items, attribute, value):
    for item in np.asarray(items, dtype=object).ravel():
        if getattr(item, attribute, None) == value:
            return item
    raise ValueError(f"Missing {attribute}={value}")

def get_signal(root, name):
    for item in np.asarray(root.Y, dtype=object).ravel():
        if getattr(item, "Name", None) == name:
            return np.asarray(item.Data, dtype=float).ravel()
    raise ValueError(f"Missing signal: {name}")

def calculate_spectrum(time, signal):
    time = time - time[0]
    signal = signal - np.mean(signal)

    angular_frequency = 2 * np.pi * FREQUENCIES

    power = lombscargle(
        time,
        signal,
        angular_frequency,
        precenter=False,
        normalize=True
    )

    total = np.sum(power)
    if total <= 0:
        raise ValueError("Invalid spectral power")

    dominant_frequency = FREQUENCIES[np.argmax(power)]

    centroid = np.sum(FREQUENCIES * power) / total

    low = np.sum(power[FREQUENCIES < 6000]) / total
    high = np.sum(power[FREQUENCIES >= 6000]) / total

    return dominant_frequency, centroid, low, high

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

    transition_time = host_time[int(cluster[0]) + 1]

    periods = {
        "before": (
            transition_time - WINDOW_SECONDS,
            transition_time
        ),
        "during": (
            transition_time,
            transition_time + WINDOW_SECONDS
        ),
    }

    print("\n" + "=" * 90)
    print(filename)
    print("Transition:", f"{transition_time:.6f} s")

    for channel in CHANNELS:
        signal = get_signal(root, channel)

        for period_name, (start, end) in periods.items():
            mask = (host_time >= start) & (host_time < end)

            t = host_time[mask]
            x = signal[mask]

            if len(t) < 100:
                raise ValueError(
                    f"Insufficient samples: {filename}, {channel}, "
                    f"{period_name}"
                )

            peak, centroid, low, high = calculate_spectrum(t, x)

            result = {
                "recording": filename,
                "channel": channel,
                "period": period_name,
                "samples": len(x),
                "duration_ms": (t[-1] - t[0]) * 1000,
                "median_interval_us": np.median(np.diff(t)) * 1e6,
                "dominant_frequency_hz": peak,
                "spectral_centroid_hz": centroid,
                "power_fraction_0_6khz": low,
                "power_fraction_6_20khz": high,
            }

            results.append(result)

            print(
                f"{channel:18s} {period_name:7s} "
                f"n={len(x):5d} "
                f"peak={peak:8.1f} Hz "
                f"centroid={centroid:8.1f} Hz "
                f"low={low:.4f} "
                f"high={high:.4f}"
            )

df = pd.DataFrame(results)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\n" + "=" * 90)
print("SUMMARY: DURING / BEFORE COMPARISON")

for channel in CHANNELS:
    subset = df[df.channel == channel]

    before = subset[subset.period == "before"].set_index("recording")
    during = subset[subset.period == "during"].set_index("recording")

    print(f"\n{channel}")

    comparison = pd.DataFrame({
        "peak_before": before.dominant_frequency_hz,
        "peak_during": during.dominant_frequency_hz,
        "centroid_before": before.spectral_centroid_hz,
        "centroid_during": during.spectral_centroid_hz,
        "low_before": before.power_fraction_0_6khz,
        "low_during": during.power_fraction_0_6khz,
    })

    print(comparison.to_string(float_format=lambda x: f"{x:.4f}"))

print("\nSaved:", OUTPUT)
print("Time-aware spectral comparison complete.")
