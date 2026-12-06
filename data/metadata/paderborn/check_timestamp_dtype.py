from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")

files = [
    DATA_DIR / "K001/N15_M07_F10_K001_1.mat",
    DATA_DIR / "KA04/N15_M07_F10_KA04_2.mat",
    DATA_DIR / "KA04/N15_M07_F10_KA04_3.mat",
    DATA_DIR / "KI04/N15_M07_F10_KI04_20.mat",
]

for path in files:
    loaded = loadmat(path, simplify_cells=True)
    recording = next(
        value for key, value in loaded.items()
        if not key.startswith("__")
    )

    axis = next(
        item for item in recording["X"]
        if item["Raster"] == "HostService"
    )

    time = np.asarray(axis["Data"]).ravel()
    intervals = np.diff(time)

    print("\n" + "=" * 65)
    print(path.name)
    print("=" * 65)

    print(f"Timestamp data type: {time.dtype}")
    print(f"Timestamp array shape: {time.shape}")
    print(f"First timestamp: {time[0]:.12f}")
    print(f"Last timestamp: {time[-1]:.12f}")

    unique, counts = np.unique(
        np.round(intervals * 1e6, 4),
        return_counts=True
    )

    order = np.argsort(counts)[::-1]

    print("\nFive most common interval values (microseconds):")

    for index in order[:5]:
        print(f"  {unique[index]:.4f} us: {counts[index]} occurrences")
