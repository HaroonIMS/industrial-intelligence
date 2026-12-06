from pathlib import Path
from scipy.io import loadmat
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted")

SPECIMENS = ["KA15", "KI14"]

EXPECTED_CHANNELS = [
    "force",
    "phase_current_1",
    "phase_current_2",
    "speed",
    "temp_2_bearing_module",
    "torque",
    "vibration_1",
]

OPERATING_CHANNELS = [
    "speed",
    "force",
    "torque",
    "temp_2_bearing_module",
]

rows = []
errors = []

print("=" * 85)
print("PADERBORN KA15 / KI14 MAT-FILE INTEGRITY AUDIT")
print("=" * 85)

for specimen in SPECIMENS:
    files = sorted(
        (BASE / specimen).glob(f"N15_M07_F10_{specimen}_*.mat")
    )

    print(f"\n{specimen}: {len(files)} recordings found")

    if len(files) != 20:
        errors.append(
            f"{specimen}: expected 20 files, found {len(files)}"
        )

    for file in files:
        try:
            mat = loadmat(
                file,
                squeeze_me=True,
                struct_as_record=False,
            )

            if file.stem not in mat:
                raise KeyError(f"MAT variable {file.stem} not found")

            root = mat[file.stem]

            channels = {
                channel.Name: np.asarray(
                    channel.Data, dtype=float
                ).ravel()
                for channel in root.Y
            }

            missing = set(EXPECTED_CHANNELS) - set(channels)

            if missing:
                raise KeyError(
                    f"Missing channels: {sorted(missing)}"
                )

            row = {
                "specimen": specimen,
                "recording": file.name,
            }

            for channel_name in EXPECTED_CHANNELS:
                values = channels[channel_name]
                finite = values[np.isfinite(values)]

                if values.size == 0:
                    raise ValueError(
                        f"{channel_name}: empty channel"
                    )

                if finite.size == 0:
                    raise ValueError(
                        f"{channel_name}: no finite samples"
                    )

                row[f"{channel_name}_samples"] = values.size
                row[f"{channel_name}_finite"] = finite.size

            for channel_name in OPERATING_CHANNELS:
                values = channels[channel_name]
                finite = values[np.isfinite(values)]

                row[f"{channel_name}_mean"] = float(
                    np.mean(finite)
                )

            rows.append(row)

        except Exception as exc:
            errors.append(f"{file.name}: {exc}")

    print(f"{specimen}: processing completed")

df = pd.DataFrame(rows)

if not df.empty:
    print("\n" + "=" * 85)
    print("RECORDING COUNTS")
    print("=" * 85)
    print(df.groupby("specimen").size().to_string())

    print("\n" + "=" * 85)
    print("CHANNEL SAMPLE COUNTS — MIN / MEDIAN / MAX")
    print("=" * 85)

    for specimen in SPECIMENS:
        subset = df[df["specimen"] == specimen]

        print(f"\n{specimen}")

        for channel in EXPECTED_CHANNELS:
            column = f"{channel}_samples"

            if column in subset:
                values = subset[column]

                print(
                    f"{channel:22s} "
                    f"min={values.min():8.0f} "
                    f"median={values.median():8.0f} "
                    f"max={values.max():8.0f}"
                )

    print("\n" + "=" * 85)
    print("ACTUAL OPERATING CONDITION MEANS")
    print("=" * 85)

    for channel in OPERATING_CHANNELS:
        print(f"\n{channel.upper()}")

        summary = df.groupby("specimen")[f"{channel}_mean"].agg(
            ["count", "mean", "std", "min", "max"]
        )

        print(
            summary.to_string(
                float_format=lambda x: f"{x:.4f}"
            )
        )

    output = Path(
        "data/metadata/paderborn/"
        "ka15_ki14_recording_integrity.csv"
    )

    df.to_csv(output, index=False)
    print("\nSaved:", output)

print("\n" + "=" * 85)
print("AUDIT ERRORS")
print("=" * 85)

if errors:
    for error in errors:
        print("ERROR:", error)
else:
    print("No errors detected.")

print("\nTotal successfully audited:", len(df))
print("Total errors:", len(errors))

if len(df) == 40 and not errors:
    print("\nRESULT: PASS — all 40 recordings passed the audit.")
else:
    print("\nRESULT: REVIEW REQUIRED — investigate the errors above.")
