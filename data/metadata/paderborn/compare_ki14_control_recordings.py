from pathlib import Path
from scipy.io import loadmat
import numpy as np

BASE = Path("data/raw/paderborn/extracted/KI14")

FILES = [
    "KI14_1",
    "KI14_2",
    "KI14_3",
    "KI14_10",
    "KI14_18",
    "KI14_20",
]

def get_host_time(root):
    for item in np.asarray(root.X, dtype=object).ravel():
        if getattr(item, "Raster", None) == "HostService":
            return np.asarray(item.Data, dtype=float).ravel()
    raise ValueError("HostService timestamps not found")

def get_channel(root, name):
    for item in np.asarray(root.Y, dtype=object).ravel():
        if getattr(item, "Name", None) == name:
            return np.asarray(item.Data, dtype=float).ravel()
    raise ValueError(f"Channel not found: {name}")

for filename in FILES:
    path = BASE / f"N15_M07_F10_{filename}.mat"

    mat = loadmat(
        path,
        squeeze_me=True,
        struct_as_record=False
    )

    root = mat[path.stem]
    host_time = get_host_time(root)

    dt_us = np.diff(host_time) * 1e6
    median_dt = np.median(dt_us)

    short_indices = np.where(dt_us < 0.75 * median_dt)[0]

    if len(short_indices):
        clusters = np.split(
            short_indices,
            np.where(np.diff(short_indices) > 1)[0] + 1
        )
        largest_cluster = max(clusters, key=len)
        cluster_start = int(largest_cluster[0])
        cluster_end = int(largest_cluster[-1])
    else:
        largest_cluster = []
        cluster_start = None
        cluster_end = None

    current_1 = get_channel(root, "phase_current_1")
    current_2 = get_channel(root, "phase_current_2")
    vibration = get_channel(root, "vibration_1")

    print("\n" + "=" * 85)
    print(filename)
    print("=" * 85)

    print("Measurement ID:", root.Info.MeasurementID)
    print("Software origin:", root.Description.General.Origin)
    print("HostService samples:", len(host_time))
    print("Signal lengths:", len(current_1), len(current_2), len(vibration))

    print(f"Median interval: {median_dt:.4f} us")
    print(f"Minimum interval: {np.min(dt_us):.4f} us")
    print(f"Maximum interval: {np.max(dt_us):.4f} us")
    print(f"Intervals below 75% median: {len(short_indices)}")

    if len(largest_cluster):
        print("Largest short-interval cluster:", len(largest_cluster))
        print("Cluster start time:", host_time[cluster_start + 1])
        print("Cluster end time:", host_time[cluster_end + 1])
        print(
            "Cluster median interval:",
            f"{np.median(dt_us[largest_cluster]):.4f} us"
        )
    else:
        print("No substantial short-interval cluster")

    print("Measurement start:", root.Description.Measurement.StartTimestamp)
    print("Measurement stop:", root.Description.Measurement.StopTimestamp)
    print("Current 1 std:", np.std(current_1))
    print("Current 2 std:", np.std(current_2))
    print("Vibration std:", np.std(vibration))

print("\nControl-recording comparison complete.")
