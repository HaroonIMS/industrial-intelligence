from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GroupKFold


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[3]

DATA_FILE = PROJECT_DIR / "data/processed/cwru_features.csv"
OUTPUT_DIR = PROJECT_DIR / "data/metadata/model_evaluation"

TARGET = "condition"
RECORDING_GROUP = "recording_id"
LOAD_GROUP = "motor_load_hp"

FULL_FEATURES = [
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

REDUCED_FEATURES = [
    feature for feature in FULL_FEATURES if feature != "std"
]

RANDOM_STATE = 42
N_SPLITS = 4

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

print("=" * 70)
print("INDUSTRIAL INTELLIGENCE")
print("LEAVE-ONE-MOTOR-LOAD-OUT EVALUATION")
print("=" * 70)

df = pd.read_csv(DATA_FILE)

required = [
    TARGET,
    RECORDING_GROUP,
    LOAD_GROUP,
] + FULL_FEATURES

missing = [column for column in required if column not in df.columns]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df[required].isna().any().any():
    raise ValueError("Missing values detected in required columns.")

if not np.isfinite(df[FULL_FEATURES].to_numpy()).all():
    raise ValueError("Non-finite feature values detected.")

# Each recording must belong to exactly one condition and load.
recording_check = (
    df.groupby(RECORDING_GROUP)[[TARGET, LOAD_GROUP]]
    .nunique()
)

if (recording_check > 1).any().any():
    raise ValueError("Inconsistent recording metadata detected.")

classes = sorted(df[TARGET].unique())
loads = sorted(df[LOAD_GROUP].unique())

if len(loads) != N_SPLITS:
    raise ValueError(
        f"Expected {N_SPLITS} motor loads, found {loads}"
    )

# Every load must contain all four bearing conditions.
load_conditions = df.groupby(LOAD_GROUP)[TARGET].nunique()

if not (load_conditions == len(classes)).all():
    raise ValueError("Not every load contains all bearing conditions.")

print("\n========== DATASET ==========")
print(f"Windows: {len(df)}")
print(f"Recordings: {df[RECORDING_GROUP].nunique()}")
print(f"Conditions: {classes}")
print(f"Motor loads: {loads}")

print("\nRecordings per motor load and condition:")
print(
    df.groupby([LOAD_GROUP, TARGET])[RECORDING_GROUP]
    .nunique()
    .unstack()
    .to_string()
)

print("\nDataset validation: PASSED")


# --------------------------------------------------
# 3. CREATE LOAD-AWARE FOLDS
# --------------------------------------------------

cv = GroupKFold(n_splits=N_SPLITS)

splits = list(
    cv.split(
        df[FULL_FEATURES],
        df[TARGET],
        groups=df[LOAD_GROUP],
    )
)

print("\n========== LOAD HOLDOUT VERIFICATION ==========")

for fold, (train_idx, test_idx) in enumerate(splits, start=1):

    train_loads = set(df.iloc[train_idx][LOAD_GROUP])
    test_loads = set(df.iloc[test_idx][LOAD_GROUP])

    if train_loads.intersection(test_loads):
        raise ValueError("Motor-load leakage detected.")

    test_recordings = set(
        df.iloc[test_idx][RECORDING_GROUP]
    )

    train_recordings = set(
        df.iloc[train_idx][RECORDING_GROUP]
    )

    if train_recordings.intersection(test_recordings):
        raise ValueError("Recording leakage detected.")

    if len(test_loads) != 1:
        raise ValueError("Expected exactly one held-out motor load.")

    test_classes = set(df.iloc[test_idx][TARGET])

    if test_classes != set(classes):
        raise ValueError("Test fold is missing a bearing condition.")

    print(f"\nFold {fold}")
    print(f"Training loads: {sorted(train_loads)}")
    print(f"Unseen test load: {sorted(test_loads)}")
    print(f"Training recordings: {len(train_recordings)}")
    print(f"Testing recordings: {len(test_recordings)}")

print("\nLoad and recording leakage checks: PASSED")


# --------------------------------------------------
# 4. RUN EXPERIMENTS
# --------------------------------------------------

experiments = {
    "full_11_features": FULL_FEATURES,
    "reduced_10_features": REDUCED_FEATURES,
}

all_metrics = []
all_predictions = []
all_recording_scores = []

for experiment_name, features in experiments.items():

    print("\n" + "=" * 70)
    print(f"EXPERIMENT: {experiment_name}")
    print(f"Features: {len(features)}")
    print("=" * 70)

    for fold, (train_idx, test_idx) in enumerate(splits, start=1):

        train_df = df.iloc[train_idx].copy()
        test_df = df.iloc[test_idx].copy()

        X_train = train_df[features]
        y_train = train_df[TARGET]

        X_test = test_df[features]
        y_test = test_df[TARGET]

        # Equal total training weight for every recording.
        windows_per_recording = (
            train_df.groupby(RECORDING_GROUP)[RECORDING_GROUP]
            .transform("count")
        )

        sample_weights = 1.0 / windows_per_recording.to_numpy()
        sample_weights *= len(sample_weights) / sample_weights.sum()

        model = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        model.fit(
            X_train,
            y_train,
            sample_weight=sample_weights,
        )

        predictions = model.predict(X_test)

        fold_accuracy = accuracy_score(y_test, predictions)

        fold_macro_f1 = f1_score(
            y_test,
            predictions,
            labels=classes,
            average="macro",
            zero_division=0,
        )

        fold_balanced_accuracy = balanced_accuracy_score(
            y_test,
            predictions,
        )

        prediction_df = pd.DataFrame({
            "experiment": experiment_name,
            "fold": fold,
            "held_out_load_hp": test_df[LOAD_GROUP].to_numpy(),
            "recording_id": test_df[RECORDING_GROUP].to_numpy(),
            "condition": y_test.to_numpy(),
            "prediction": predictions,
        })

        prediction_df["correct"] = (
            prediction_df["condition"] ==
            prediction_df["prediction"]
        )

        recording_scores = (
            prediction_df.groupby(
                ["recording_id", "condition", "held_out_load_hp"],
                as_index=False,
            )
            .agg(
                recording_accuracy=("correct", "mean")
            )
        )

        recording_scores["experiment"] = experiment_name
        recording_scores["fold"] = fold

        # Equal contribution from each condition and recording.
        recording_balanced_accuracy = (
            recording_scores.groupby("condition")[
                "recording_accuracy"
            ].mean().mean()
        )

        all_predictions.append(prediction_df)
        all_recording_scores.append(recording_scores)

        all_metrics.append({
            "experiment": experiment_name,
            "fold": fold,
            "held_out_load_hp": int(test_df[LOAD_GROUP].iloc[0]),
            "accuracy": fold_accuracy,
            "macro_f1": fold_macro_f1,
            "balanced_accuracy": fold_balanced_accuracy,
            "recording_balanced_accuracy": (
                recording_balanced_accuracy
            ),
        })

        print(
            f"Fold {fold} | "
            f"Held-out load: {int(test_df[LOAD_GROUP].iloc[0])} HP | "
            f"Accuracy: {fold_accuracy:.4f} | "
            f"Macro F1: {fold_macro_f1:.4f} | "
            f"Balanced Accuracy: {fold_balanced_accuracy:.4f} | "
            f"Recording-balanced Accuracy: "
            f"{recording_balanced_accuracy:.4f}"
        )

        print("\nPer-class report:")
        print(
            classification_report(
                y_test,
                predictions,
                labels=classes,
                target_names=classes,
                zero_division=0,
            )
        )


# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

metrics_df = pd.DataFrame(all_metrics)
predictions_df = pd.concat(all_predictions, ignore_index=True)
recording_df = pd.concat(all_recording_scores, ignore_index=True)

metrics_df.to_csv(
    OUTPUT_DIR / "load_holdout_fold_metrics.csv",
    index=False,
)

predictions_df.to_csv(
    OUTPUT_DIR / "load_holdout_predictions.csv",
    index=False,
)

recording_df.to_csv(
    OUTPUT_DIR / "load_holdout_recording_metrics.csv",
    index=False,
)


# --------------------------------------------------
# 6. SUMMARY
# --------------------------------------------------

metric_columns = [
    "accuracy",
    "macro_f1",
    "balanced_accuracy",
    "recording_balanced_accuracy",
]

summary_rows = []

for experiment, group in metrics_df.groupby("experiment"):

    row = {"experiment": experiment}

    for metric in metric_columns:
        row[f"{metric}_mean"] = group[metric].mean()
        row[f"{metric}_std"] = group[metric].std(ddof=1)

    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    OUTPUT_DIR / "load_holdout_summary.csv",
    index=False,
)

print("\n" + "=" * 70)
print("FINAL LEAVE-ONE-MOTOR-LOAD-OUT SUMMARY")
print("=" * 70)

print(summary_df.round(4).to_string(index=False))

print("\nResults saved in:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for path in sorted(OUTPUT_DIR.glob("load_holdout_*.csv")):
    print(f"- {path.name}")

print("\nLEAVE-ONE-MOTOR-LOAD-OUT EXPERIMENT COMPLETED.")
