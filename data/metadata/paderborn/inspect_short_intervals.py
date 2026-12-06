from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")

FILES = [
    DATA_DIR / "K001/N15_M07_F10_K001_1.mat",
    DATA_DIR / "KA04/N15_M07_F10_KA04_2.mat",
    DATA_DIR / "KI04/N15_M07_F10_KI04_20.mat",
]

THRESHOLD = (1 / 64000) * 0.5


def load_recording(path):
    loaded = loadmat(path, simplify_cells=True)

    recording = next(
        value for key, value in loaded.items()
        if not key.startswith("__")
    )

    time_axis = next(
        item for item in recording["X"]
        if item["Raster"] == "HostService"
    )

    channel = next(
        item for item in recording["Y"]
        if item["Name"] == "vibration_1"
    )

    return (
        np.asarray(time_axis["Data"], dtype=float).ravel(),
        np.asarray(channel["Data"], dtype=float).ravel(),
    )


for path in FILES:
    time, signal = load_recording(path)
    intervals = np.diff(time)

    short_indices = np.where(intervals < THRESHOLD)[0]

    print("\n" + "=" * 75)
    print(path.name)
    print("=" * 75)

    print(f"Total samples: {len(signal)}")
    print(f"Short intervals: {len(short_indices)}")

    if len(short_indices) == 0:
        print("No short intervals found.")
        continue

    print("\nFirst five short-interval examples:")

    for index in short_indices[:5]:
        start = max(0, index - 2)
        end = min(len(time), index + 4)

        print(f"\nSample index: {index}")
        print("Local timestamps and vibration values:")

        for j in range(start, end):
            print(
                f"  index={j:7d} "
                f"time={time[j]:.9f} "
                f"vibration={signal[j]:.8f}"
            )

        print(
            f"  Short interval: "
            f"{intervals[index] * 1e6:.4f} microseconds"
        )
