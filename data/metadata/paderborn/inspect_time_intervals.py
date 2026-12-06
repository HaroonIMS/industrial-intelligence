from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")

files_to_check = [
    DATA_DIR / "K001/N15_M07_F10_K001_1.mat",
    DATA_DIR / "KA04/N15_M07_F10_KA04_2.mat",
    DATA_DIR / "KA04/N15_M07_F10_KA04_3.mat",
    DATA_DIR / "KI04/N15_M07_F10_KI04_20.mat",
]

print("=" * 75)
print("HOSTSERVICE TIMESTAMP INTERVAL INSPECTION")
print("=" * 75)

for path in files_to_check:
    loaded = loadmat(path, simplify_cells=True)
    recording = next(
        value for key, value in loaded.items()
        if not key.startswith("__")
    )

    axis = next(
        item for item in recording["X"]
        if item["Raster"] == "HostService"
    )

    time = np.asarray(axis["Data"], dtype=float).ravel()
    intervals = np.diff(time)

    print(f"\nRecording: {path.name}")
    print(f"Samples: {len(time)}")
    print(f"Duration: {time[-1] - time[0]:.8f} seconds")

    print("\nInterval statistics (microseconds):")

    for percentile in [0, 1, 5, 25, 50, 75, 95, 99, 100]:
        value = np.percentile(intervals, percentile) * 1_000_000
        print(f"  P{percentile:02d}: {value:.6f}")

    nominal_interval = 1 / 64000
    close = np.abs(intervals - nominal_interval) <= nominal_interval * 0.01

    print(f"\nIntervals within 1% of 64 kHz spacing: {close.mean() * 100:.2f}%")
    print(f"Intervals shorter than half nominal: {(intervals < nominal_interval / 2).sum()}")
    print(f"Intervals longer than 1.5x nominal: {(intervals > nominal_interval * 1.5).sum()}")
