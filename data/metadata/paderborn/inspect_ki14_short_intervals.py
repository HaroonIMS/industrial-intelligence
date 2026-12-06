from pathlib import Path
from scipy.io import loadmat
import numpy as np

BASE = Path("data/raw/paderborn/extracted/KI14")

RECORDINGS = [
    "N15_M07_F10_KI14_1.mat",
    "N15_M07_F10_KI14_4.mat",
    "N15_M07_F10_KI14_15.mat",
    "N15_M07_F10_KI14_10.mat",
    "N15_M07_F10_KI14_18.mat",
    "N15_M07_F10_KI14_20.mat",
]

for filename in RECORDINGS:
    path = BASE / filename

    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    root = mat[path.stem]

    host_time = None

    for item in np.asarray(root.X, dtype=object).ravel():
        if getattr(item, "Raster", None) == "HostService":
            host_time = np.asarray(item.Data, dtype=float).ravel()
            break

    if host_time is None:
        print("ERROR: HostService timestamps missing:", filename)
        continue

    dt_us = np.diff(host_time) * 1e6
    median_us = np.median(dt_us)
    threshold = 0.75 * median_us

    short_indices = np.where(dt_us < threshold)[0]

    # Group consecutive short intervals into clusters.
    clusters = []

    if len(short_indices):
        split_positions = np.where(
            np.diff(short_indices) > 1
        )[0] + 1

        groups = np.split(short_indices, split_positions)

        clusters = [
            (int(group[0]), len(group))
            for group in groups
        ]

    print("\n" + "=" * 90)
    print(filename)
    print("=" * 90)

    print("Samples:", len(host_time))
    print(f"Duration: {host_time[-1] - host_time[0]:.9f} seconds")
    print(f"Median interval: {median_us:.4f} us")
    print(f"Short interval threshold: {threshold:.4f} us")
    print("Short intervals:", len(short_indices))
    print("Short interval clusters:", len(clusters))

    if clusters:
        print("Largest cluster:", max(length for _, length in clusters))

    print("\nMost frequent interval lengths (rounded to 3 decimals):")

    values, counts = np.unique(
        np.round(dt_us, 3),
        return_counts=True
    )

    order = np.argsort(counts)[::-1][:10]

    for index in order:
        print(
            f"{values[index]:10.3f} us : "
            f"{counts[index]:8d} occurrences"
        )

    print("\nFirst 10 short-interval clusters:")

    for start, length in clusters[:10]:
        print(
            f"Start interval index={start}, "
            f"cluster length={length}"
        )

    print("\nFirst 10 short intervals with neighbors:")

    for index in short_indices[:10]:
        previous_dt = (
            dt_us[index - 1] if index > 0 else float("nan")
        )
        next_dt = (
            dt_us[index + 1]
            if index + 1 < len(dt_us)
            else float("nan")
        )

        print(
            f"Index={index:7d} | "
            f"previous={previous_dt:9.4f} us | "
            f"short={dt_us[index]:9.4f} us | "
            f"next={next_dt:9.4f} us"
        )

print("\nInspection complete.")
