from pathlib import Path
from scipy.io import loadmat
from scipy.signal import periodogram, find_peaks
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted/KI14")
OUTPUT = Path(
    "data/metadata/paderborn/ki14_control_spectral_comparison.csv"
)

ANOMALOUS = ["KI14_10", "KI14_18", "KI14_20"]
CONTROLS = ["KI14_1", "KI14_2", "KI14_3"]

CHANNELS = [
    "phase_current_1",
    "phase_current_2",
    "vibration_1",
]

FS = 64000.0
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


def load_recording(name):
    path = BASE / f"N15_M07_F10_{name}.mat"
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    root = mat[path.stem]

    times = np.asarray(
        get_item(root.X, "Raster", "HostService").Data,
        dtype=float
    ).ravel()

    signals = {
        channel: get_signal(root, channel)
        for channel in CHANNELS
    }

    return times, signals


def find_anomaly_start(times):
    intervals = np.diff(times) * 1e6
    short = np.where(intervals < 0.75 * np.median(intervals))[0]

    clusters = np.split(
        short,
        np.where(np.diff(short) > 1)[0] + 1
    )

    cluster = max(clusters, key=len)
    return float(times[int(cluster[0]) + 1])


def analyze(values):
    values = values - np.mean(values)

    frequencies, power = periodogram(
        values,
        fs=FS,
        window="hann",
        detrend="constant",
        nfft=NFFT,
        scaling="spectrum"
    )

    peaks, _ = find_peaks(power)
    if len(peaks) == 0:
        peaks = np.array([np.argmax(power)])

    strongest = peaks[np.argsort(power[peaks])[::-1][:3]]

    return [
        (float(frequencies[i]), float(power[i]))
        for i in strongest
    ]


records = {}

for name in ANOMALOUS + CONTROLS:
    times, signals = load_recording(name)
    records[name] = (times, signals)

results = []

for anomaly_name in ANOMALOUS:
    anomaly_times, _ = records[anomaly_name]
    start = find_anomaly_start(anomaly_times)

    periods = {
        "before": (start - WINDOW_SECONDS, start),
        "during": (start, start + WINDOW_SECONDS),
    }

    print("\n" + "=" * 100)
    print(f"Reference anomaly: {anomaly_name}")
    print(f"Reference start: {start:.6f} seconds")

    comparison_names = [anomaly_name] + CONTROLS

    for name in comparison_names:
        times, signals = records[name]

        for period, (left, right) in periods.items():
            mask = (times >= left) & (times < right)

            for channel in CHANNELS:
                values = signals[channel][mask]

                if len(values) < 100:
                    print(
                        f"Skipping {name} {period} {channel}: "
                        f"only {len(values)} samples"
                    )
                    continue

                peaks = analyze(values)
                dominant_hz, dominant_power = peaks[0]

                results.append({
                    "reference_anomaly": anomaly_name,
                    "recording": name,
                    "is_reference_anomaly": name == anomaly_name,
                    "period": period,
                    "channel": channel,
                    "samples": len(values),
                    "dominant_frequency_at_64khz_hz": dominant_hz,
                    "dominant_peak_power": dominant_power,
                    "second_peak_hz": peaks[1][0] if len(peaks) > 1 else np.nan,
                    "third_peak_hz": peaks[2][0] if len(peaks) > 2 else np.nan,
                })

                print(
                    f"{name:9s} {period:7s} {channel:18s} "
                    f"n={len(values):5d} "
                    f"peak={dominant_hz:8.1f} Hz"
                )

df = pd.DataFrame(results)
df.to_csv(OUTPUT, index=False)

print("\n" + "=" * 100)
print("SAVED:", OUTPUT)
print("Control spectral comparison complete.")
