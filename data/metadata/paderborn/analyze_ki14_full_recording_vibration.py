from pathlib import Path
from scipy.io import loadmat
from scipy.signal import periodogram
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted/KI14")
OUTPUT = Path(
    "data/metadata/paderborn/ki14_full_recording_vibration.csv"
)

FILES = [
    "KI14_1", "KI14_2", "KI14_3",
    "KI14_10", "KI14_18", "KI14_20",
]

FS = 64000.0
WINDOW = 4096
STEP = 2048


def get_item(items, attribute, value):
    for item in np.asarray(items, dtype=object).ravel():
        if getattr(item, attribute, None) == value:
            return item
    raise ValueError(f"Missing {attribute}={value}")


def get_signal(root):
    for item in np.asarray(root.Y, dtype=object).ravel():
        if getattr(item, "Name", None) == "vibration_1":
            return np.asarray(item.Data, dtype=float).ravel()
    raise ValueError("Missing vibration_1")


results = []

for filename in FILES:
    path = BASE / f"N15_M07_F10_{filename}.mat"
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    root = mat[path.stem]

    times = np.asarray(
        get_item(root.X, "Raster", "HostService").Data,
        dtype=float
    ).ravel()

    vibration = get_signal(root)

    if len(times) != len(vibration):
        raise ValueError(f"Length mismatch: {filename}")

    intervals = np.diff(times)
    median_dt = np.median(intervals)

    short_count_total = np.sum(intervals < 0.75 * median_dt)

    print("\n" + "=" * 100)
    print(filename)
    print("Samples:", len(vibration))
    print("Short intervals:", short_count_total)

    for start in range(0, len(vibration) - WINDOW + 1, STEP):
        end = start + WINDOW
        values = vibration[start:end]
        values = values - np.mean(values)

        frequencies, power = periodogram(
            values,
            fs=FS,
            window="hann",
            detrend="constant",
            scaling="spectrum"
        )

        positive = frequencies > 0
        frequencies = frequencies[positive]
        power = power[positive]

        peak_frequency = frequencies[np.argmax(power)]

        total = np.sum(power)

        def fraction(low, high):
            selected = (
                (frequencies >= low) &
                (frequencies < high)
            )
            return float(np.sum(power[selected]) / total)

        row = {
            "recording": filename,
            "start_sample": start,
            "end_sample": end,
            "nominal_start_seconds": start / FS,
            "median_timestamp_interval_us": (
                np.median(intervals[start:end - 1]) * 1e6
            ),
            "short_intervals": int(
                np.sum(intervals[start:end - 1] < 0.75 * median_dt)
            ),
            "dominant_frequency_hz": float(peak_frequency),
            "rms": float(np.sqrt(np.mean(values ** 2))),
            "power_fraction_0_6khz": fraction(0, 6000),
            "power_fraction_6_12khz": fraction(6000, 12000),
            "power_fraction_12_20khz": fraction(12000, 20000),
        }

        results.append(row)

    subset = pd.DataFrame([
        r for r in results if r["recording"] == filename
    ])

    print(
        subset[
            [
                "nominal_start_seconds",
                "median_timestamp_interval_us",
                "short_intervals",
                "dominant_frequency_hz",
                "rms",
                "power_fraction_0_6khz",
                "power_fraction_6_12khz",
                "power_fraction_12_20khz",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

df = pd.DataFrame(results)
df.to_csv(OUTPUT, index=False)

print("\n" + "=" * 100)
print("Saved:", OUTPUT)
print("Full-recording vibration analysis complete.")
