from pathlib import Path
from scipy.io import loadmat
import numpy as np

BASE = Path("data/raw/paderborn/extracted/KI14")

RECORDINGS = {
    "KI14_1": 248010,
    "KI14_4": 249410,
    "KI14_10": 249421,
    "KI14_18": 248769,
    "KI14_20": 249156,
}

def show_structure(label, value):
    fields = getattr(value, "_fieldnames", None)

    if fields is not None:
        print(f"\n{label}:")
        print("Fields:", fields)

        for field in fields:
            item = getattr(value, field)

            if field in ("Name", "Raster", "XIndex", "DownSampling"):
                print(f"  {field}: {item}")

            elif field == "Data":
                arr = np.asarray(item)
                print(f"  Data shape: {arr.shape}, dtype: {arr.dtype}")

    else:
        arr = np.asarray(value)
        print(f"{label}: type={type(value)}, shape={arr.shape}")


for name, approximate_index in RECORDINGS.items():
    path = BASE / f"N15_M07_F10_{name}.mat"

    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    root = mat[path.stem]

    print("\n" + "=" * 100)
    print(name)
    print("=" * 100)

    print("Top-level fields:", root._fieldnames)

    # Inspect all top-level MATLAB structures.
    for field in root._fieldnames:
        value = getattr(root, field)

        if field == "X":
            for i, item in enumerate(np.asarray(value, dtype=object).ravel()):
                show_structure(f"X[{i}]", item)

        elif field == "Y":
            for i, item in enumerate(np.asarray(value, dtype=object).ravel()):
                show_structure(f"Y[{i}]", item)

    # Find HostService timestamps.
    host_time = None

    for item in np.asarray(root.X, dtype=object).ravel():
        if getattr(item, "Raster", None) == "HostService":
            host_time = np.asarray(item.Data, dtype=float).ravel()
            break

    if host_time is None:
        print("ERROR: HostService timestamps missing")
        continue

    dt = np.diff(host_time) * 1e6

    # Locate all intervals below 75% of the median.
    threshold = 0.75 * np.median(dt)
    short_indices = np.where(dt < threshold)[0]

    if len(short_indices) == 0:
        print("\nNo short intervals.")
        continue

    # Select the largest short-interval cluster.
    splits = np.where(np.diff(short_indices) > 1)[0] + 1
    clusters = np.split(short_indices, splits)
    cluster = max(clusters, key=len)

    start = int(cluster[0])
    end = int(cluster[-1])

    print("\nLargest short-interval block:")
    print("Start interval:", start)
    print("End interval:", end)
    print("Number of short intervals:", len(cluster))

    # Display timestamp intervals around the block boundaries.
    print("\nIntervals around block START:")
    for i in range(max(0, start - 5), min(len(dt), start + 8)):
        print(f"Index {i:8d}: {dt[i]:10.4f} us")

    print("\nIntervals around block END:")
    for i in range(max(0, end - 5), min(len(dt), end + 8)):
        print(f"Index {i:8d}: {dt[i]:10.4f} us")

    # Show timestamp progression and relative spacing.
    print("\nTimestamp samples around block START:")
    for i in range(max(0, start - 3), min(len(host_time), start + 7)):
        print(f"Index {i:8d}: {host_time[i]:.9f} s")

print("\nTransition inspection complete.")
