from pathlib import Path
from scipy.io import loadmat
import numpy as np

BASE = Path("data/raw/paderborn/extracted/KI14")

FILES = ["KI14_4", "KI14_10", "KI14_18", "KI14_20"]

def get_item(items, attribute, value):
    for item in np.asarray(items, dtype=object).ravel():
        if getattr(item, attribute, None) == value:
            return item
    raise ValueError(f"Missing {attribute}={value}")

def get_signal(root, name):
    for item in np.asarray(root.Y, dtype=object).ravel():
        if getattr(item, "Name", None) == name:
            return np.asarray(item.Data, dtype=float).ravel()
    raise ValueError(f"Missing channel {name}")

def describe(signal):
    return (
        f"n={len(signal)}, "
        f"mean={np.mean(signal):.6f}, "
        f"std={np.std(signal):.6f}, "
        f"min={np.min(signal):.6f}, "
        f"max={np.max(signal):.6f}"
    )

for filename in FILES:
    path = BASE / f"N15_M07_F10_{filename}.mat"
    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    root = mat[path.stem]

    host_time = np.asarray(
        get_item(root.X, "Raster", "HostService").Data,
        dtype=float
    ).ravel()

    mech_time = np.asarray(
        get_item(root.X, "Raster", "Mech_4kHz").Data,
        dtype=float
    ).ravel()

    dt_us = np.diff(host_time) * 1e6
    short = np.where(dt_us < 0.75 * np.median(dt_us))[0]

    clusters = np.split(
        short,
        np.where(np.diff(short) > 1)[0] + 1
    )
    cluster = max(clusters, key=len)

    start_index = int(cluster[0]) + 1
    end_index = int(cluster[-1]) + 1

    transition_time = host_time[start_index]
    cluster_end_time = host_time[end_index]

    before_start = transition_time - 0.050
    inside_end = min(cluster_end_time, transition_time + 0.050)

    before_host = (
        (host_time >= before_start) &
        (host_time < transition_time)
    )
    inside_host = (
        (host_time >= transition_time) &
        (host_time <= inside_end)
    )

    before_mech = (
        (mech_time >= before_start) &
        (mech_time < transition_time)
    )
    inside_mech = (
        (mech_time >= transition_time) &
        (mech_time <= inside_end)
    )

    print("\n" + "=" * 90)
    print(filename)
    print(f"Cluster length: {len(cluster)}")
    print(f"Transition time: {transition_time:.6f} s")
    print(f"Cluster end: {cluster_end_time:.6f} s")

    print("\nHOSTSERVICE SAMPLE COUNTS")
    print("Before:", before_host.sum())
    print("During:", inside_host.sum())

    print("\nMECHANICAL SAMPLE COUNTS")
    print("Before:", before_mech.sum())
    print("During:", inside_mech.sum())

    print("\nMECHANICAL CHANNELS")
    for channel in ["speed", "force", "torque"]:
        signal = get_signal(root, channel)

        print(f"\n{channel}")
        print("Before:", describe(signal[before_mech]))
        print("During:", describe(signal[inside_mech]))

    print("\nHOSTSERVICE CHANNELS")
    for channel in [
        "phase_current_1",
        "phase_current_2",
        "vibration_1"
    ]:
        signal = get_signal(root, channel)

        print(f"\n{channel}")
        print("Before:", describe(signal[before_host]))
        print("During:", describe(signal[inside_host]))

print("\nMechanical transition comparison complete.")
