from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns


# --------------------------------------------------
# 1. PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[3]

FEATURE_FILE = PROJECT_DIR / "data/processed/cwru_features.csv"
OUTPUT_DIR = PROJECT_DIR / "data/metadata/eda"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook")

print("=" * 65)
print("INDUSTRIAL INTELLIGENCE - CWRU EXPLORATORY DATA ANALYSIS")
print("=" * 65)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(FEATURE_FILE)

print("\n========== DATASET OVERVIEW ==========")
print(f"Total windows: {len(df)}")
print(f"Unique recordings: {df['recording_id'].nunique()}")
print(f"Conditions: {df['condition'].nunique()}")
print(f"Feature columns: {df.shape[1]}")

features = [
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

required_columns = ["recording_id", "condition", "motor_load_hp"] + features

missing_columns = [
    column for column in required_columns if column not in df.columns
]

if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

if df[required_columns].isna().any().any():
    raise ValueError(
        "Required EDA columns contain missing values. "
        "Inspect the feature CSV before continuing."
    )

if not np.isfinite(df[features].to_numpy()).all():
    raise ValueError("Non-finite numerical feature values detected.")

print("\nDataset validation: PASSED")


# --------------------------------------------------
# 3. CONDITION SUMMARY
# --------------------------------------------------

condition_summary = (
    df.groupby("condition")[features]
    .agg(["mean", "median", "std"])
    .round(5)
)

condition_summary.to_csv(
    OUTPUT_DIR / "condition_feature_summary.csv"
)

print("\n========== WINDOWS PER CONDITION ==========")
print(df["condition"].value_counts().to_string())

print("\n========== RMS BY CONDITION ==========")
print(
    df.groupby("condition")["rms"]
    .agg(["count", "mean", "median", "std"])
    .round(5)
    .to_string()
)


# --------------------------------------------------
# 4. VISUALIZATION 1: CLASS DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.countplot(
    data=df,
    x="condition",
    hue="condition",
    order=sorted(df["condition"].unique()),
    palette="Set2",
    legend=False,
)

plt.title("CWRU Bearing Condition - Window Distribution")
plt.xlabel("Bearing Condition")
plt.ylabel("Number of Windows")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "01_condition_distribution.png",
    dpi=200,
)
plt.close()


# --------------------------------------------------
# 5. VISUALIZATION 2: RMS DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(11, 6))

sns.boxplot(
    data=df,
    x="condition",
    y="rms",
    hue="condition",
    order=sorted(df["condition"].unique()),
    palette="Set2",
    legend=False,
)

plt.title("Vibration RMS Distribution Across Conditions")
plt.xlabel("Bearing Condition")
plt.ylabel("RMS Amplitude")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "02_rms_distribution.png",
    dpi=200,
)
plt.close()


# --------------------------------------------------
# 6. VISUALIZATION 3: KURTOSIS DISTRIBUTION
# --------------------------------------------------

plt.figure(figsize=(11, 6))

sns.boxplot(
    data=df,
    x="condition",
    y="kurtosis",
    hue="condition",
    order=sorted(df["condition"].unique()),
    palette="Set2",
    legend=False,
)

plt.title("Kurtosis Distribution Across Bearing Conditions")
plt.xlabel("Bearing Condition")
plt.ylabel("Kurtosis (Pearson)")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "03_kurtosis_distribution.png",
    dpi=200,
)
plt.close()


# --------------------------------------------------
# 7. VISUALIZATION 4: FEATURE CORRELATION
# --------------------------------------------------

correlation = df[features].corr()

correlation.to_csv(
    OUTPUT_DIR / "feature_correlation.csv"
)

plt.figure(figsize=(13, 10))

sns.heatmap(
    correlation,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True,
    linewidths=0.5,
)

plt.title("Correlation Between Extracted Vibration Features")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "04_feature_correlation.png",
    dpi=200,
)
plt.close()


# --------------------------------------------------
# 8. VISUALIZATION 5: RMS BY MOTOR LOAD
# --------------------------------------------------

plt.figure(figsize=(11, 6))

sns.boxplot(
    data=df,
    x="motor_load_hp",
    y="rms",
    hue="condition",
    palette="Set2",
)

plt.title("Vibration RMS Across Motor Loads and Conditions")
plt.xlabel("Motor Load (HP)")
plt.ylabel("RMS Amplitude")
plt.legend(title="Bearing Condition")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "05_rms_by_motor_load.png",
    dpi=200,
)
plt.close()


# --------------------------------------------------
# 9. RECORDING-LEVEL SUMMARY
# --------------------------------------------------

recording_summary = (
    df.groupby(
        ["recording_id", "condition", "motor_load_hp"],
        as_index=False,
    )
    .agg(
        window_count=("rms", "count"),
        mean_rms=("rms", "mean"),
        median_rms=("rms", "median"),
        mean_kurtosis=("kurtosis", "mean"),
        mean_crest_factor=("crest_factor", "mean"),
    )
    .round(5)
)

recording_summary.to_csv(
    OUTPUT_DIR / "recording_level_summary.csv",
    index=False,
)


# --------------------------------------------------
# 10. FINAL OUTPUT
# --------------------------------------------------

print("\n========== GENERATED FILES ==========")

for file_path in sorted(OUTPUT_DIR.iterdir()):
    if file_path.is_file():
        print(f"{file_path.name} ({file_path.stat().st_size / 1024:.1f} KB)")

print("\n========== RECORDING-LEVEL SUMMARY ==========")
print(recording_summary.to_string(index=False))

print("\nEDA COMPLETED SUCCESSFULLY.")
