from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")

FILES = [
    (
        DATA_DIR / "K001/N15_M07_F10_K001_10.mat",
        238039,
    ),
    (
        DATA_DIR / "KI04/N15_M07_F10_KI04_8.mat",
        237369,
    ),
    (
        DATA_DIR / "K001/N15_M07_F10_K001_17.mat",
        160997,
    ),
]


for path, index in FILES:
    loaded = loadmat(path, simplify_cells=True)

    recording = next(
        value for key, value in loaded.items()
        if not key.startswith("__")
    )

    axis = next(
        item for item in recording["X"]
        if item["Raster"] == "HostService"
    )

    channel = next(
        item for item in recording["Y"]
        if item["Name"] == "vibration_1"
    )

    time = np.asarray(axis["Data"], dtype=float).ravel()
    signal = np.asarray(channel["Data"], dtype=float).ravel()

    print("\n" + "=" * 75)
    print(path.name)
    print("=" * 75)

    print(f"Gap between sample {index} and {index + 1}")
    print(f"Gap duration: {(time[index + 1] - time[index]) * 1e6:.4f} us")

    print("\nSamples immediately before and after the gap:")

    start = max(0, index - 5)
    end = min(len(time), index + 7)

    for j in range(start, end):
        if j == index + 1:
            print("  -------- GAP --------")

        print(
            f"  index={j:7d} "
            f"time={time[j]:.9f} "
            f"vibration={signal[j]:.8f}"
        )

    print("\nNearby intervals:")

    for j in range(start, min(end - 1, len(time) - 1)):
        print(
            f"  {j} -> {j + 1}: "
            f"{(time[j + 1] - time[j]) * 1e6:.4f} us"
        )
