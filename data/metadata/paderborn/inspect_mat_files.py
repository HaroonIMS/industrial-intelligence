from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")

samples = {
    "Healthy": DATA_DIR / "K001/N15_M07_F10_K001_1.mat",
    "Outer-ring damage": DATA_DIR / "KA04/N15_M07_F10_KA04_1.mat",
    "Inner-ring damage": DATA_DIR / "KI04/N15_M07_F10_KI04_1.mat",
}


def inspect(value, name, depth=0):
    indent = "  " * depth

    if isinstance(value, dict):
        print(f"{indent}{name}: dictionary ({len(value)} fields)")

        for key, item in value.items():
            inspect(item, key, depth + 1)

    elif isinstance(value, list):
        print(f"{indent}{name}: list ({len(value)} elements)")

        for index, item in enumerate(value):
            inspect(item, f"[{index}]", depth + 1)

    elif isinstance(value, np.ndarray):
        print(
            f"{indent}{name}: ndarray, "
            f"shape={value.shape}, dtype={value.dtype}"
        )

        if value.dtype.names:
            for field in value.dtype.names:
                inspect(value[field], field, depth + 1)

        elif value.dtype == object and value.size <= 30:
            for index, item in enumerate(value.flat):
                inspect(item, f"[{index}]", depth + 1)

        elif np.issubdtype(value.dtype, np.number) and value.size:
            print(f"{indent}  Min: {np.nanmin(value):.6g}")
            print(f"{indent}  Max: {np.nanmax(value):.6g}")
            print(f"{indent}  First 5 values: {value.ravel()[:5]}")

    elif isinstance(value, (str, bytes)):
        print(f"{indent}{name}: {value!r}")

    elif np.isscalar(value):
        print(f"{indent}{name}: {value!r}")

    else:
        print(f"{indent}{name}: {type(value).__name__}")


for label, path in samples.items():
    print("\n" + "=" * 80)
    print(f"CONDITION: {label}")
    print(f"FILE: {path.name}")
    print("=" * 80)

    try:
        data = loadmat(path, simplify_cells=True)

        recording = next(
            value for key, value in data.items()
            if not key.startswith("__")
        )

        for field in ("Info", "X", "Y", "Description"):
            print(f"\n--- {field} ---")
            inspect(recording[field], field)

    except Exception as error:
        print(f"ERROR: {error}")
