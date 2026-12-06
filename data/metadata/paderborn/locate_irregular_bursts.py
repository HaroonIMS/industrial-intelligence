from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")

FILES = [
    DATA_DIR / "K001/N15_M07_F10_K001_10.mat",
    DATA_DIR / "K001/N15_M07_F10_K001_12.mat",
    DATA_DIR / "KA04/N15_M07_F10_KA04_2.mat",
    DATA_DIR / "KA04/N15_M07_F10_KA04_3.mat",
    DATA_DIR / "KI04/N15_M07_F10_KI04_17.mat",
]

THRESHOLD = 1e6 / 64000 * 0.5  # microseconds


for path in FILES:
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
    intervals = np.diff(time) * 1e6

    short = intervals < THRESHOLD

    changes = np.diff(
        np.r_[False, short, False].astype(int)
    )

    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    print("\n" + "=" * 70)
    print(path.name)
    print("=" * 70)

    print(f"Total samples: {len(time)}")
    print(f"Total short intervals: {np.sum(short)}")

    for start, end in zip(starts, ends):
        print(
            f"  Burst: samples {start} to {end}, "
            f"count={end-start}, "
            f"start_time={time[start]:.6f}s, "
            f"end_time={time[end]:.6f}s, "
            f"duration={time[end]-time[start]:.6f}s"
        )
