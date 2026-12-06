from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[3]

CWRU_FILE = PROJECT_DIR / "data/processed/cwru_features.csv"
PADERBORN_FILE = (
    PROJECT_DIR / "data/processed/paderborn/paderborn_features.csv"
)

OUTPUT_DIR = PROJECT_DIR / "data/metadata/model_evaluation"

FEATURES = [
    "mean",
    "std",
    "rms",
    "peak_to_peak",
    "absolute_peak",
    "skewness",
    "kurtosis",
    "crest_factor",
    "dominant_frequency",
    "spectral_centroid",
    "spectral_entropy",
]

CLASSES = [
    "Normal",
    "Inner-race fault",
    "Outer-race fault",
]


def load_dataset(path, dataset_name):
    df = pd.read_csv(path)

    df = df[df["condition"].isin(CLASSES)].copy()
    df["dataset"] = dataset_name

    return df


print("=" * 75)
print("CWRU VS PADERBORN: FEATURE DISTRIBUTION ANALYSIS")
print("=" * 75)

cwru = load_dataset(CWRU_FILE, "CWRU")
paderborn = load_dataset(PADERBORN_FILE, "Paderborn")

combined = pd.concat(
    [cwru, paderborn],
    ignore_index=True,
)

# One row per recording.
# Each recording contributes its median feature values.
recording_features = (
    combined.groupby(
        ["dataset", "recording_id", "condition"],
        as_index=False,
    )[FEATURES]
    .median()
)

recording_features.to_csv(
    OUTPUT_DIR / "dataset_recording_feature_values.csv",
    index=False,
)

# Summarize recording-level distributions by dataset and condition.
summary = (
    recording_features.groupby(
        ["dataset", "condition"]
    )[FEATURES]
    .agg(["median", "mean", "std", "min", "max"])
)

summary.to_csv(
    OUTPUT_DIR / "dataset_feature_distribution_summary.csv"
)

# Create a simpler comparison of class medians.
class_medians = (
    recording_features.groupby(
        ["dataset", "condition"]
    )[FEATURES]
    .median()
)

print("\n========== RECORDING-LEVEL FEATURE MEDIANS ==========")

for condition in CLASSES:
    print(f"\n{'=' * 65}")
    print("CONDITION:", condition)
    print("=" * 65)

    comparison = pd.DataFrame({
        "CWRU": class_medians.loc[("CWRU", condition)],
        "Paderborn": class_medians.loc[("Paderborn", condition)],
    })

    comparison["Paderborn_minus_CWRU"] = (
        comparison["Paderborn"] - comparison["CWRU"]
    )

    print(comparison.round(5).to_string())


print("\n========== RECORDING COUNTS ==========")

print(
    recording_features.groupby(
        ["dataset", "condition"]
    ).size().to_string()
)

print("\nFiles saved:")
print("- dataset_recording_feature_values.csv")
print("- dataset_feature_distribution_summary.csv")

print("\nFEATURE COMPARISON COMPLETED.")
