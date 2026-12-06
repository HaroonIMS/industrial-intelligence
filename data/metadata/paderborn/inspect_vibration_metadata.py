from pathlib import Path
from scipy.io import loadmat
import numpy as np

FILE = Path(
    "data/raw/paderborn/extracted/K001/"
    "N15_M07_F10_K001_1.mat"
)

mat = loadmat(FILE, simplify_cells=True)

recording = mat["N15_M07_F10_K001_1"]

description = recording.get("Description", {})
measurement = description.get("Measurement", {})
general = description.get("General", {})
recording_info = description.get("Recording", {})

print("=" * 70)
print("PADERBORN VIBRATION METADATA")
print("=" * 70)

print("\nGENERAL INFORMATION")
for key, value in general.items():
    print(f"{key}: {value}")

print("\nRECORDING INFORMATION")
for key, value in recording_info.items():
    print(f"{key}: {value}")

print("\nMEASUREMENT INFORMATION")
for key, value in measurement.items():
    print(f"{key}: {value}")

print("\nVIBRATION CHANNEL INFORMATION")

for channel in recording["Y"]:
    if channel.get("Name") == "vibration_1":
        for key, value in channel.items():
            if key != "Data":
                print(f"{key}: {value}")

        signal = np.asarray(channel["Data"], dtype=float)

        print("\nSignal statistics:")
        print("Samples:", len(signal))
        print("Minimum:", np.min(signal))
        print("Maximum:", np.max(signal))
        print("Mean:", np.mean(signal))
        print("RMS:", np.sqrt(np.mean(signal ** 2)))
        break
