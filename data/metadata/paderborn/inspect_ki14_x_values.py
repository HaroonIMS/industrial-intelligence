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

for filename in FILES:
    path = BASE / filename

    mat = loadmat(path, squeeze_me=True, struct_as_record=False)
    root = mat[path.stem]

    print("\n" + "=" * 80)
    print(filename)
    print("=" * 80)

    x_values = np.asarray(root.X, dtype=object).ravel()

    print("Number of X entries:", len(x_values))

    for i, item in enumerate(x_values):
        print(f"\nX[{i}]")
        print("Type:", type(item).__name__)

        if isinstance(item, np.ndarray):
            print("Shape:", item.shape)
            print("Dtype:", item.dtype)

            if item.size <= 20:
                print("Values:", item)
            else:
                try:
                    numeric = np.asarray(item, dtype=float).ravel()
                    print("First 10:", numeric[:10])
                    print("Last 10:", numeric[-10:])
                    print("Min:", np.nanmin(numeric))
                    print("Max:", np.nanmax(numeric))
                except (TypeError, ValueError):
                    print("First entries:", item.ravel()[:5])

        elif hasattr(item, "_fieldnames"):
            print("Fields:", item._fieldnames)

            for field in item._fieldnames:
                value = getattr(item, field)
                print(f"  {field}: {value}")

        else:
            print("Value:", item)
