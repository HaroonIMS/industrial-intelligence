from pathlib import Path
from scipy.io import loadmat
import numpy as np
import pandas as pd

BASE = Path("data/raw/paderborn/extracted")
OUTPUT = Path(
    "data/metadata/paderborn/six_specimens_original_policy_quality.csv"
)

SPECIMENS = ["K001", "K002", "KA04", "KI04", "KA15", "KI14"]

SAMPLING_RATE = 64000
WINDOW_SIZE = 10923
STEP_SIZE = WINDOW_SIZE // 2

NOMINAL_INTERVAL = 1 / SAMPLING_RATE
SHORT_LIMIT = NOMINAL_INTERVAL * 0.5
LONG_LIMIT = NOMINAL_INTERVAL * 1.5


def load_host_timestamps(path):
    loaded = loadmat(path, simplify_cells=True)

    recording = next(
        value for key, value in loaded.items()
        if not key.startswith("__")
    )

    host = next(
        item for item in recording["X"]
        if item["Raster"] == "HostService"
    )

    vibration = next(
        item for item in recording["Y"]
        if item["Name"] == "vibration_1"
    )

    time = np.asarray(host["Data"], dtype=float).ravel()
    signal = np.asarray(vibration["Data"], dtype=float).ravel()

    if len(time) != len(signal):
        raise ValueError(f"Length mismatch: {path.name}")

    if not np.all(np.isfinite(time)):
        raise ValueError(f"Invalid timestamps: {path.name}")

    if not np.all(np.isfinite(signal)):
        raise ValueError(f"Invalid vibration values: {path.name}")

    intervals = np.diff(time)

    if np.any(intervals <= 0):
        raise ValueError(f"Non-increasing timestamps: {path.name}")

    return time, intervals


results = []

for specimen in SPECIMENS:
    folder = BASE / specimen
    files = sorted(folder.glob("*.mat"))

    if len(files) != 20:
        raise RuntimeError(
            f"{specimen}: expected 20 recordings, found {len(files)}"
        )

    for path in files:
        time, intervals = load_host_timestamps(path)

        short = intervals < SHORT_LIMIT
        long = intervals > LONG_LIMIT

        candidate_count = 0
        affected_count = 0
        short_affected_windows = 0
        long_affected_windows = 0
        both_affected_windows = 0

        for start in range(
            0,
            len(time) - WINDOW_SIZE + 1,
            STEP_SIZE
        ):
            end = start + WINDOW_SIZE
            candidate_count += 1

            has_short = bool(np.any(short[start:end - 1]))
            has_long = bool(np.any(long[start:end - 1]))

            if has_short or has_long:
                affected_count += 1

            if has_short:
                short_affected_windows += 1

            if has_long:
                long_affected_windows += 1

            if has_short and has_long:
                both_affected_windows += 1

        results.append({
            "specimen": specimen,
            "recording": path.stem,
            "original_samples": len(time),
            "duration_seconds": time[-1] - time[0],
            "short_intervals": int(short.sum()),
            "long_intervals": int(long.sum()),
            "candidate_windows": candidate_count,
            "affected_windows": affected_count,
            "short_affected_windows": short_affected_windows,
            "long_affected_windows": long_affected_windows,
            "both_affected_windows": both_affected_windows,
            "accepted_windows": candidate_count - affected_count,
        })

df = pd.DataFrame(results)
df.to_csv(OUTPUT, index=False)

print("=" * 90)
print("SIX-SPECIMEN QUALITY AUDIT — ORIGINAL EXTRACTION POLICY")
print("=" * 90)

print("\nSummary by specimen:")

summary = df.groupby("specimen")[
    [
        "original_samples",
        "short_intervals",
        "long_intervals",
        "candidate_windows",
        "affected_windows",
        "accepted_windows",
    ]
].sum()

summary["rejection_pct"] = (
    summary["affected_windows"]
    / summary["candidate_windows"] * 100
)

print(summary.round(3).to_string())

print("\nOverall totals:")
for column in [
    "candidate_windows",
    "affected_windows",
    "accepted_windows",
]:
    print(f"{column}: {df[column].sum()}")

print("\nRecordings:", len(df))
print("Specimens:", df["specimen"].nunique())
print("\nSaved:", OUTPUT)
print("No original MATLAB files or feature datasets were modified.")
