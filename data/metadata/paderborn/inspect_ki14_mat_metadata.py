from pathlib import Path
from scipy.io import loadmat
import numpy as np

BASE = Path("data/raw/paderborn/extracted/KI14")
FILES = ["KI14_10", "KI14_18", "KI14_20"]

def describe(value, indent=0):
    prefix = " " * indent

    if hasattr(value, "_fieldnames"):
        print(f"{prefix}Structure fields: {value._fieldnames}")

        for field in value._fieldnames:
            item = getattr(value, field)
            print(f"{prefix}{field}:")

            if isinstance(item, (str, bytes)):
                print(f"{prefix}  {item}")
            elif np.isscalar(item):
                print(f"{prefix}  {item}")
            elif isinstance(item, np.ndarray) and item.size <= 10:
                print(f"{prefix}  {item}")
            elif hasattr(item, "_fieldnames"):
                describe(item, indent + 4)
            else:
                print(
                    f"{prefix}  type={type(item).__name__}, "
                    f"shape={getattr(item, 'shape', None)}, "
                    f"dtype={getattr(item, 'dtype', None)}"
                )
    else:
        print(f"{prefix}{value}")

for filename in FILES:
    path = BASE / f"N15_M07_F10_{filename}.mat"

    print("\n" + "=" * 90)
    print(filename)
    print("=" * 90)

    mat = loadmat(
        path,
        squeeze_me=True,
        struct_as_record=False
    )

    print("\nMATLAB top-level variables:")
    for key, value in mat.items():
        if key.startswith("__"):
            continue

        print(
            f"{key}: type={type(value).__name__}, "
            f"shape={getattr(value, 'shape', None)}"
        )

    root = mat[path.stem]

    print("\nRoot structure:")
    describe(root)

    print("\nX acquisition metadata:")
    for item in np.asarray(root.X, dtype=object).ravel():
        print("\nRaster:", getattr(item, "Raster", None))
        print("Name:", getattr(item, "Name", None))
        print("Unit:", getattr(item, "Unit", None))
        print("Data length:", len(np.asarray(item.Data).ravel()))

    print("\nY channel metadata:")
    for item in np.asarray(root.Y, dtype=object).ravel():
        print("\nName:", getattr(item, "Name", None))
        print("Unit:", getattr(item, "Unit", None))
        print("Data length:", len(np.asarray(item.Data).ravel()))

print("\nMetadata inspection complete.")
