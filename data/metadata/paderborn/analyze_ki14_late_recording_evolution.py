from pathlib import Path
from scipy.io import loadmat
from scipy.signal import periodogram
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted/KI14")
OUTPUT = Path(
    "data/metadata/paderborn/ki14_late_recording_evolution.csv"
)

FILES = [
    "KI14_1", "KI14_2", "KI14_3",
    "KI14_10", "KI14_18", "KI14_20",
]

START_INDEX = 240000
WINDOW_SIZE = 2560
STEP_SIZE = 1280
NOMINAL_FS = 64000.0

CHANNELS = [
    "phase_current_1",
    "phase_current_2",
    "vibration_1",
]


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


def dominant_frequency(values, max_frequency):
    values = values - np.mean(values)

    frequencies, power = periodogram(
        values,
        fs=NOMINAL_FS,
        window="hann",
        detrend="constant",
        scaling="spectrum"
    )

    valid = (
        (frequencies > 0) &
        (frequencies <= max_frequency)
    )

    index = np.argmax(power[valid])
    return float(frequencies[valid][index])


results = []

for filename in FILES:
    path = BASE / f"N15_M07_F10_{filename}.mat"

    mat = loadmat(
        path,
        squeeze_me=True,
        struct_as_record=False
    )
    root = mat[path.stem]

    times = np.asarray(
        get_item(root.X, "Raster", "HostService").Data,
        dtype=float
    ).ravel()

    signals = {
        channel: get_signal(root, channel)
        for channel in CHANNELS
    }

    if any(len(values) != len(times) for values in signals.values()):
        raise ValueError(f"Signal/time length mismatch: {filename}")

    global_median_dt = np.median(np.diff(times))

    print("\n" + "=" * 110)
    print(filename)
    print(
        "start_idx  end_idx   median_dt_us  short_dt  "
        "current1_Hz  current2_Hz  vibration_Hz  vibration_RMS  vib_power_0_6k"
    )

    for start in range(
        START_INDEX,
        len(times) - WINDOW_SIZE + 1,
        STEP_SIZE
    ):
        end = start + WINDOW_SIZE

        segment_times = times[start:end]
        intervals = np.diff(segment_times)

        median_dt_us = np.median(intervals) * 1e6
        short_count = int(
            np.sum(intervals < 0.75 * global_median_dt)
        )

        current1 = signals["phase_current_1"][start:end]
        current2 = signals["phase_current_2"][start:end]
        vibration = signals["vibration_1"][start:end]

        current1_peak = dominant_frequency(current1, 2000)
        current2_peak = dominant_frequency(current2, 2000)
        vibration_peak = dominant_frequency(vibration, 20000)

        frequencies, power = periodogram(
            vibration - np.mean(vibration),
            fs=NOMINAL_FS,
            window="hann",
            detrend="constant",
            scaling="spectrum"
        )

        total_power = np.sum(power[frequencies > 0])
        low_power = np.sum(
            power[(frequencies > 0) & (frequencies <= 6000)]
        )

        low_fraction = (
            low_power / total_power
            if total_power > 0 else np.nan
        )

        vibration_rms = float(
            np.sqrt(np.mean(vibration ** 2))
        )

        row = {
            "recording": filename,
            "start_sample": start,
            "end_sample": end,
            "nominal_start_seconds": start / NOMINAL_FS,
            "median_timestamp_interval_us": median_dt_us,
            "short_intervals": short_count,
            "current1_peak_hz": current1_peak,
            "current2_peak_hz": current2_peak,
            "vibration_peak_hz": vibration_peak,
            "vibration_rms": vibration_rms,
            "vibration_power_fraction_0_6khz": low_fraction,
        }

        results.append(row)

        print(
            f"{start:9d} {end:8d} "
            f"{median_dt_us:13.4f} {short_count:9d} "
            f"{current1_peak:12.1f} {current2_peak:12.1f} "
            f"{vibration_peak:13.1f} {vibration_rms:14.5f} "
            f"{low_fraction:15.4f}"
        )

df = pd.DataFrame(results)
df.to_csv(OUTPUT, index=False)

print("\n" + "=" * 110)
print("Saved:", OUTPUT)
print("Late-recording fixed-index analysis complete.")
