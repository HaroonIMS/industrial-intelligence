from pathlib import Path
from scipy.io import loadmat
import numpy as np

BASE = Path("data/raw/paderborn/extracted/KI14")

FILES = [
    "N15_M07_F10_KI14_1.mat",
    "N15_M07_F10_KI14_10.mat",
    "N15_M07_F10_KI14_18.mat",
    "N15_M07_F10_KI14_20.mat",
]

def describe(obj, name, depth=0, max_depth=3):
    indent = "  " * depth
    print(f"{indent}{name}: type={type(obj).__name__}")

    if isinstance(obj, np.ndarray):
        print(f"{indent}  shape={obj.shape}, dtype={obj.dtype}")

        if obj.size <= 10 and obj.dtype != object:
            print(f"{indent}  values={obj}")
        return

    fields = getattr(obj, "_fieldnames", None)

    if fields:
        print(f"{indent}  fields={fields}")

        if depth < max_depth:
            for field in fields:
                value = getattr(obj, field)
                describe(value, field, depth + 1, max_depth)
        return

    if isinstance(obj, (str, int, float, np.number)):
        print(f"{indent}  value={obj}")

for filename in FILES:
    path = BASE / filename

    print("\n" + "=" * 85)
    print(filename)
    print("=" * 85)

    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    root = mat[path.stem]

    describe(root.X, "X")
    describe(root.Info, "Info")

    print("\nCHANNEL TIMING METADATA")

    for channel in root.Y:
        if channel.Name in [
            "vibration_1",
            "phase_current_1",
            "speed",
        ]:
            print(f"\n{channel.Name}")
            print("  Samples:", np.asarray(channel.Data).size)
            print("  Raster:", channel.Raster)
            print("  XIndex:", channel.XIndex)
            print("  DownSampling:", channel.DownSampling)
            print("  Device:", channel.Device)

