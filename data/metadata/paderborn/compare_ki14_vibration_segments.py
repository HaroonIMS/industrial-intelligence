from pathlib import Path
from scipy.io import loadmat
import numpy as np

BASE = Path("data/raw/paderborn/extracted/KI14")

RECORDINGS = [
    "KI14_4",
    "KI14_10",
    "KI14_18",
    "KI14_20",
]

def describe(label, signal, timestamps):
    signal = np.asarray(signal, dtype=float)
    timestamps = np.asarray(timestamps, dtype=float)

    differences = np.diff(signal)

    if len(signal) > 1 and np.std(signal[:-1]) > 0 and np.std(signal[1:]) > 0:
        corr1 = np.corrcoef(signal[:-1], signal[1:])[0, 1]
    else:
        corr1 = np.nan

    print(f"\n{label}")
    print("Samples:", len(signal))
    print(f"Duration: {timestamps[-1] - timestamps[0]:.8f} seconds")
    print(f"Mean: {np.mean(signal):.6f}")
    print(f"Standard deviation: {np.std(signal):.6f}")
    print(f"Minimum: {np.min(signal):.6f}")
    print(f"Maximum: {np.max(signal):.6f}")
    print(f"RMS: {np.sqrt(np.mean(signal ** 2)):.6f}")
    print(f"Mean absolute adjacent difference: {np.mean(np.abs(differences)):.6f}")
    print(f"Maximum absolute adjacent difference: {np.max(np.abs(differences)):.6f}")
    print(f"Lag-1 correlation: {corr1:.6f}")

for name in RECORDINGS:
    path = BASE / f"N15_M07_F10_{name}.mat"
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    root = mat[path.stem]

    host_time = None
    vibration = None

    for item in np.asarray(root.X, dtype=object).ravel():
        if getattr(item, "Raster", None) == "HostService":
            host_time = np.asarray(item.Data, dtype=float).ravel()
            break

    for item in np.asarray(root.Y, dtype=object).ravel():
        if getattr(item, "Name", None) == "vibration_1":
            vibration = np.asarray(item.Data, dtype=float).ravel()
            break

    if host_time is None or vibration is None:
        print("ERROR: missing data:", name)
        continue

    dt = np.diff(host_time) * 1e6
    threshold = 0.75 * np.median(dt)
    short_indices = np.where(dt < threshold)[0]

    splits = np.where(np.diff(short_indices) > 1)[0] + 1
    clusters = np.split(short_indices, splits)
    cluster = max(clusters, key=len)

    start = int(cluster[0])
    end = int(cluster[-1])

    # Intervals start at sample index i and end at i+1.
    block_start_sample = start + 1
    block_end_sample = end + 1

    # Compare up to 1,000 samples immediately before the block
    # with up to 1,000 samples from inside it.
    before_start = max(0, block_start_sample - 1000)

    before_signal = vibration[before_start:block_start_sample]
    before_time = host_time[before_start:block_start_sample]

    inside_signal = vibration[
        block_start_sample:min(block_end_sample + 1, block_start_sample + 1000)
    ]
    inside_time = host_time[
        block_start_sample:min(block_end_sample + 1, block_start_sample + 1000)
    ]

    print("\n" + "=" * 90)
    print(name)
    print("=" * 90)

    print(f"Block starts at: {host_time[block_start_sample]:.9f} s")
    print(f"Block ends at:   {host_time[block_end_sample]:.9f} s")

    describe("NORMAL INTERVALS — BEFORE BLOCK", before_signal, before_time)
    describe("SHORT INTERVALS — INSIDE BLOCK", inside_signal, inside_time)

print("\nVibration comparison complete.")
