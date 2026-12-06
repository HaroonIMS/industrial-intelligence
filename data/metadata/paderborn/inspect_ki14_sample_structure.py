from pathlib import Path
from scipy.io import loadmat
import numpy as np

BASE = Path("data/raw/paderborn/extracted/KI14")

FILES = ["KI14_4", "KI14_10", "KI14_18", "KI14_20"]

CHANNELS = [
    "vibration_1",
    "phase_current_1",
    "phase_current_2",
]

def get_channel(root, name):
    for item in np.asarray(root.Y, dtype=object).ravel():
        if getattr(item, "Name", None) == name:
            return np.asarray(item.Data, dtype=float).ravel()
    return None

def inspect(signal, label):
    signal = np.asarray(signal, dtype=float)
    differences = np.diff(signal)

    print(f"\n{label}")
    print("Samples:", len(signal))
    print("Unique values:", len(np.unique(signal)))
    print(
        "Repeated adjacent values:",
        np.sum(differences == 0),
        f"({100 * np.mean(differences == 0):.4f}%)"
    )

    print("Lag correlations:")
    for lag in range(1, 9):
        if len(signal) > lag:
            correlation = np.corrcoef(
                signal[:-lag],
                signal[lag:]
            )[0, 1]
            print(f"  Lag {lag}: {correlation:.6f}")

    print("Difference quantiles:")
    for q in [0, 25, 50, 75, 95, 99, 100]:
        print(
            f"  {q:3d}%: "
            f"{np.percentile(np.abs(differences), q):.8f}"
        )

for filename in FILES:
    path = BASE / f"N15_M07_F10_{filename}.mat"
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    root = mat[path.stem]

    host_time = None

    for item in np.asarray(root.X, dtype=object).ravel():
        if getattr(item, "Raster", None) == "HostService":
            host_time = np.asarray(item.Data, dtype=float).ravel()
            break

    if host_time is None:
        print("Missing timestamps:", filename)
        continue

    dt = np.diff(host_time) * 1e6
    short = np.where(dt < 0.75 * np.median(dt))[0]

    if len(short) == 0:
        print("No short intervals:", filename)
        continue

    clusters = np.split(
        short,
        np.where(np.diff(short) > 1)[0] + 1
    )
    cluster = max(clusters, key=len)

    start = int(cluster[0]) + 1
    end = int(cluster[-1]) + 1

    before_end = host_time[start]
    before_start = before_end - 0.020

    inside_start = host_time[start]
    inside_end = min(host_time[end], inside_start + 0.020)

    before_mask = (
        (host_time >= before_start) &
        (host_time < before_end)
    )

    inside_mask = (
        (host_time >= inside_start) &
        (host_time < inside_end)
    )

    print("\n" + "=" * 85)
    print(filename)
    print("=" * 85)

    for channel in CHANNELS:
        signal = get_channel(root, channel)

        if signal is None:
            print("Missing:", channel)
            continue

        inspect(signal[before_mask], channel + " — NORMAL")
        inspect(signal[inside_mask], channel + " — SHORT TIMING")

print("\nSample structure inspection complete.")
