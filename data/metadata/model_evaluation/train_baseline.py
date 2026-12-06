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
from sklearn.model_selection import StratifiedGroupKFold


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[3]

DATA_FILE = PROJECT_DIR / "data/processed/cwru_features.csv"
OUTPUT_DIR = PROJECT_DIR / "data/metadata/model_evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "condition"
GROUP = "recording_id"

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

N_SPLITS = 4
RANDOM_STATE = 42


# --------------------------------------------------
# 2. LOAD AND VALIDATE DATA
# --------------------------------------------------

print("=" * 70)
print("INDUSTRIAL INTELLIGENCE - BASELINE MODEL EVALUATION")
print("=" * 70)

df = pd.read_csv(DATA_FILE)

required_columns = [TARGET, GROUP] + FULL_FEATURES

missing = [
    column for column in required_columns
    if column not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df[required_columns].isna().any().any():
    raise ValueError("Missing values found in required model columns.")

if not np.isfinite(df[FULL_FEATURES].to_numpy()).all():
    raise ValueError("Non-finite feature values found.")

# Each original recording must belong to exactly one condition.
conditions_per_recording = (
    df.groupby(GROUP)[TARGET].nunique()
)

if not (conditions_per_recording == 1).all():
    raise ValueError(
        "A recording ID is associated with multiple conditions."
    )

classes = sorted(df[TARGET].unique())

recording_counts = (
    df.groupby([TARGET, GROUP])
    .size()
    .reset_index(name="windows")
)

recordings_per_class = (
    recording_counts.groupby(TARGET)[GROUP].nunique()
)

if not (recordings_per_class >= N_SPLITS).all():
    raise ValueError(
        "Each condition needs at least four distinct recordings "
        "for this 4-fold experiment."
    )

X_full = df[FULL_FEATURES]
y = df[TARGET]
groups = df[GROUP]

print("\n========== DATASET ==========")
print(f"Windows: {len(df)}")
print(f"Recordings: {groups.nunique()}")
print(f"Conditions: {classes}")
print(f"Full features: {len(FULL_FEATURES)}")
print(f"Reduced features: {len(REDUCED_FEATURES)}")

print("\nRecordings per condition:")
print(recordings_per_class.to_string())

print("\nDataset validation: PASSED")


# --------------------------------------------------
# 3. CREATE RECORDING-AWARE FOLDS
# --------------------------------------------------

cv = StratifiedGroupKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

splits = list(cv.split(X_full, y, groups))

print("\n========== CROSS-VALIDATION FOLDS ==========")

for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    # Ensure no recording appears in both sets.
    overlap = train_groups.intersection(test_groups)

    if overlap:
        raise ValueError(
            f"Recording leakage detected in fold {fold_number}: {overlap}"
        )

    test_class_counts = (
        df.iloc[test_idx][[GROUP, TARGET]]
        .drop_duplicates()
        .groupby(TARGET)[GROUP]
        .nunique()
    )

    print(f"\nFold {fold_number}")
    print(f"Training recordings: {len(train_groups)}")
    print(f"Testing recordings: {len(test_groups)}")
    print("Test recordings per condition:")
    print(test_class_counts.to_string())

    if set(test_class_counts.index) != set(classes):
        raise ValueError(
            f"Fold {fold_number} does not contain every condition."
        )

print("\nRecording leakage check: PASSED")


# --------------------------------------------------
# 4. MODEL EXPERIMENTS
# --------------------------------------------------

experiments = {
    "full_11_features": FULL_FEATURES,
    "reduced_10_features": REDUCED_FEATURES,
}

all_fold_metrics = []
all_predictions = []
all_recording_metrics = []


for experiment_name, feature_columns in experiments.items():

    print("\n" + "=" * 70)
    print(f"EXPERIMENT: {experiment_name}")
    print(f"Number of features: {len(feature_columns)}")
    print("=" * 70)

    experiment_predictions = []

    for fold_number, (train_idx, test_idx) in enumerate(
        splits, start=1
    ):

        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]

        X_train = train_df[feature_columns]
        y_train = train_df[TARGET]

        X_test = test_df[feature_columns]
        y_test = test_df[TARGET]

        # Give each training recording equal total sample weight.
        windows_per_recording = train_df.groupby(GROUP)[GROUP].transform(
            "count"
        )

        sample_weights = 1.0 / windows_per_recording.to_numpy()

        # Normalize weights to have an average of 1.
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
            "fold": fold_number,
            "recording_id": test_df[GROUP].to_numpy(),
            "condition": y_test.to_numpy(),
            "prediction": predictions,
        })

        experiment_predictions.append(prediction_df)

        # Every test recording is evaluated separately.
        prediction_df["correct"] = (
            prediction_df["condition"] == prediction_df["prediction"]
        )

        recording_scores = (
            prediction_df.groupby(
                ["recording_id", "condition"],
                as_index=False,
            )
            .agg(
                recording_accuracy=("correct", "mean")
            )
        )

        # Equal weight for every recording within each condition,
        # followed by equal weight for all four conditions.
        recording_balanced_accuracy = (
            recording_scores.groupby("condition")[
                "recording_accuracy"
            ]
            .mean()
            .mean()
        )

        all_recording_metrics.append(
            recording_scores.assign(
                experiment=experiment_name,
                fold=fold_number,
            )
        )

        all_fold_metrics.append({
            "experiment": experiment_name,
            "fold": fold_number,
            "accuracy": fold_accuracy,
            "macro_f1": fold_macro_f1,
            "balanced_accuracy": fold_balanced_accuracy,
            "recording_balanced_accuracy": (
                recording_balanced_accuracy
            ),
        })

        print(
            f"Fold {fold_number}: "
            f"Accuracy={fold_accuracy:.4f}, "
            f"Macro F1={fold_macro_f1:.4f}, "
            f"Balanced Accuracy={fold_balanced_accuracy:.4f}, "
            f"Recording-balanced Accuracy="
            f"{recording_balanced_accuracy:.4f}"
        )

    experiment_oof = pd.concat(
        experiment_predictions,
        ignore_index=True,
    )

    all_predictions.append(experiment_oof)

    # Each window receives exactly one out-of-fold prediction.
    if len(experiment_oof) != len(df):
        raise ValueError(
            f"Expected {len(df)} predictions, "
            f"received {len(experiment_oof)}."
        )

    if experiment_oof["recording_id"].nunique() != groups.nunique():
        raise ValueError("Not all recordings received predictions.")

    print("\nOut-of-fold classification report:")
    print(
        classification_report(
            experiment_oof["condition"],
            experiment_oof["prediction"],
            labels=classes,
            target_names=classes,
            zero_division=0,
        )
    )


# --------------------------------------------------
# 5. SAVE METRICS AND PREDICTIONS
# --------------------------------------------------

fold_metrics_df = pd.DataFrame(all_fold_metrics)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True,
)

recording_metrics_df = pd.concat(
    all_recording_metrics,
    ignore_index=True,
)

fold_metrics_df.to_csv(
    OUTPUT_DIR / "fold_metrics.csv",
    index=False,
)

predictions_df.to_csv(
    OUTPUT_DIR / "cross_validation_predictions.csv",
    index=False,
)

recording_metrics_df.to_csv(
    OUTPUT_DIR / "recording_metrics.csv",
    index=False,
)


# --------------------------------------------------
# 6. SUMMARIZE CROSS-VALIDATION RESULTS
# --------------------------------------------------

metric_columns = [
    "accuracy",
    "macro_f1",
    "balanced_accuracy",
    "recording_balanced_accuracy",
]

summary_rows = []

for experiment_name, group in fold_metrics_df.groupby("experiment"):

    row = {"experiment": experiment_name}

    for metric in metric_columns:
        row[f"{metric}_mean"] = group[metric].mean()
        row[f"{metric}_std"] = group[metric].std(ddof=1)

    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)

summary_df.to_csv(
    OUTPUT_DIR / "experiment_summary.csv",
    index=False,
)

print("\n" + "=" * 70)
print("FINAL CROSS-VALIDATION SUMMARY")
print("=" * 70)

print(summary_df.round(4).to_string(index=False))

print("\nResults saved in:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for path in sorted(OUTPUT_DIR.glob("*.csv")):
    print(f"- {path.name}")

print("\nBASELINE EXPERIMENTS COMPLETED SUCCESSFULLY.")
