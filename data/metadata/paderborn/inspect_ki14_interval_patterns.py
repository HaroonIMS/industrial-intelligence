from pathlib import Path
from scipy.io import loadmat
import numpy as np

BASE = Path("data/raw/paderborn/extracted/KI14")
FILES = ["KI14_4", "KI14_10", "KI14_18", "KI14_20"]

def get_host_time(root):
    for item in np.asarray(root.X, dtype=object).ravel():
        if getattr(item, "Raster", None) == "HostService":
            return np.asarray(item.Data, dtype=float).ravel()
    raise ValueError("HostService timestamps not found")

for filename in FILES:
    path = BASE / f"N15_M07_F10_{filename}.mat"

    mat = loadmat(
        path,
        squeeze_me=True,
        struct_as_record=False
    )
    root = mat[path.stem]

    timestamps = get_host_time(root)
    intervals = np.diff(timestamps) * 1e6

    median_interval = np.median(intervals)
    short_indices = np.where(intervals < 0.75 * median_interval)[0]

    clusters = np.split(
        short_indices,
        np.where(np.diff(short_indices) > 1)[0] + 1
    )
    cluster = max(clusters, key=len)

    first = int(cluster[0])
    last = int(cluster[-1])

    print("\n" + "=" * 90)
    print(filename)
    print("=" * 90)

    print("Normal median interval:", f"{median_interval:.6f} us")
    print("Cluster length:", len(cluster))
    print("Cluster begins:", f"{timestamps[first + 1]:.9f} s")
    print("Cluster ends:", f"{timestamps[last + 1]:.9f} s")

    print("\nInterval value frequencies inside cluster:")

    values, counts = np.unique(
        np.round(intervals[first:last + 1], 4),
        return_counts=True
    )

    order = np.argsort(counts)[::-1]

    for index in order[:10]:
        print(
            f"{values[index]:10.4f} us : "
            f"{counts[index]:8d} occurrences"
        )

    print("\nIntervals around cluster start:")
    print(np.round(intervals[max(0, first - 8):first + 12], 4))

    print("\nIntervals around cluster end:")
    print(np.round(intervals[max(0, last - 10):last + 10], 4))

    print("\nLong intervals inside cluster:")
    inside = intervals[first:last + 1]
    long = inside[inside > 1.25 * median_interval]

    print("Count:", len(long))
    if len(long):
        print("Values:", np.round(long[:20], 4))

print("\nInterval-pattern inspection complete.")
