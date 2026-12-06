from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parents[3]

CWRU_FILE = PROJECT_DIR / "data/processed/cwru_features.csv"
PADERBORN_FILE = (
    PROJECT_DIR / "data/processed/paderborn/paderborn_features.csv"
)

OUTPUT_DIR = PROJECT_DIR / "data/metadata/model_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "condition"
GROUP = "recording_id"

CLASSES = [
    "Normal",
    "Inner-race fault",
    "Outer-race fault",
]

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
    feature for feature in FULL_FEATURES
    if feature != "std"
]

RANDOM_STATE = 42


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

print("=" * 75)
print("CROSS-DATASET VALIDATION: CWRU -> PADERBORN")
print("=" * 75)

cwru = pd.read_csv(CWRU_FILE)
paderborn = pd.read_csv(PADERBORN_FILE)

required_columns = [TARGET, GROUP] + FULL_FEATURES

for name, df in [
    ("CWRU", cwru),
    ("Paderborn", paderborn),
]:
    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} is missing required columns: {missing}"
        )

    if df[required_columns].isna().any().any():
        raise ValueError(
            f"{name} contains missing model values."
        )

    if not np.isfinite(
        df[FULL_FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            f"{name} contains non-finite feature values."
        )

    if not (
        df.groupby(GROUP)[TARGET].nunique() == 1
    ).all():
        raise ValueError(
            f"{name}: a recording has multiple condition labels."
        )


# ============================================================
# KEEP ONLY THE THREE SHARED CLASSES
# ============================================================

cwru = cwru[cwru[TARGET].isin(CLASSES)].copy()
paderborn = paderborn[
    paderborn[TARGET].isin(CLASSES)
].copy()

if set(cwru[TARGET].unique()) != set(CLASSES):
    raise ValueError("CWRU does not contain all three shared classes.")

if set(paderborn[TARGET].unique()) != set(CLASSES):
    raise ValueError(
        "Paderborn does not contain all three shared classes."
    )

print("\n========== DATASET SUMMARY ==========")

print("\nCWRU training dataset")
print("Windows:", len(cwru))
print("Recordings:", cwru[GROUP].nunique())
print(cwru[TARGET].value_counts().to_string())

print("\nPaderborn independent test dataset")
print("Windows:", len(paderborn))
print("Recordings:", paderborn[GROUP].nunique())
print(paderborn[TARGET].value_counts().to_string())

print("\nDataset validation: PASSED")


# ============================================================
# VERIFY DATASET SEPARATION
# ============================================================

cwru_recordings = set(cwru[GROUP].unique())
paderborn_recordings = set(paderborn[GROUP].unique())

if cwru_recordings.intersection(paderborn_recordings):
    raise ValueError(
        "Recording IDs overlap between datasets."
    )

print("\nDataset separation check: PASSED")


# ============================================================
# MODEL EXPERIMENTS
# ============================================================

experiments = {
    "full_11_features": FULL_FEATURES,
    "reduced_10_features": REDUCED_FEATURES,
}

all_metrics = []
all_window_predictions = []
all_recording_predictions = []


for experiment_name, feature_columns in experiments.items():

    print("\n" + "=" * 75)
    print("EXPERIMENT:", experiment_name)
    print("Features:", len(feature_columns))
    print("=" * 75)

    X_train = cwru[feature_columns]
    y_train = cwru[TARGET]

    X_test = paderborn[feature_columns]
    y_test = paderborn[TARGET]

    # Give each original CWRU recording equal total weight.
    windows_per_recording = (
        cwru.groupby(GROUP)[GROUP].transform("count")
    )

    sample_weights = (
        1.0 / windows_per_recording.to_numpy()
    )

    sample_weights *= (
        len(sample_weights) / sample_weights.sum()
    )

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # Fit only on CWRU.
    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
    )

    # Paderborn is used only for prediction.
    predictions = model.predict(X_test)

    # --------------------------------------------------------
    # WINDOW-LEVEL METRICS
    # --------------------------------------------------------

    window_accuracy = accuracy_score(
        y_test,
        predictions,
    )

    window_macro_f1 = f1_score(
        y_test,
        predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0,
    )

    window_balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions,
    )

    print("\nWINDOW-LEVEL RESULTS")
    print(f"Accuracy: {window_accuracy:.4f}")
    print(f"Macro F1: {window_macro_f1:.4f}")
    print(
        f"Balanced accuracy: {window_balanced_accuracy:.4f}"
    )

    print("\nWindow-level classification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=CLASSES,
            target_names=CLASSES,
            zero_division=0,
        )
    )

    window_cm = confusion_matrix(
        y_test,
        predictions,
        labels=CLASSES,
    )

    window_cm_df = pd.DataFrame(
        window_cm,
        index=[f"actual_{c}" for c in CLASSES],
        columns=[f"predicted_{c}" for c in CLASSES],
    )

    window_cm_df.to_csv(
        OUTPUT_DIR / f"{experiment_name}_window_confusion_matrix.csv"
    )

    window_predictions = paderborn[
        [GROUP, "source_file", TARGET, "window_number"]
    ].copy()

    window_predictions["experiment"] = experiment_name
    window_predictions["prediction"] = predictions
    window_predictions["correct"] = (
        window_predictions[TARGET]
        == window_predictions["prediction"]
    )

    all_window_predictions.append(window_predictions)

    # --------------------------------------------------------
    # RECORDING-LEVEL METRICS
    # --------------------------------------------------------

    # Majority vote across windows in each recording.
    recording_data = window_predictions.copy()

    recording_predictions = (
        recording_data.groupby(
            [GROUP, TARGET],
            as_index=False,
        )
        .agg(
            prediction=(
                "prediction",
                lambda values: values.value_counts().index[0],
            ),
            windows=("prediction", "size"),
            window_accuracy=("correct", "mean"),
        )
    )

    recording_accuracy = accuracy_score(
        recording_predictions[TARGET],
        recording_predictions["prediction"],
    )

    recording_macro_f1 = f1_score(
        recording_predictions[TARGET],
        recording_predictions["prediction"],
        labels=CLASSES,
        average="macro",
        zero_division=0,
    )

    recording_balanced_accuracy = balanced_accuracy_score(
        recording_predictions[TARGET],
        recording_predictions["prediction"],
    )

    print("\nRECORDING-LEVEL RESULTS")
    print(f"Accuracy: {recording_accuracy:.4f}")
    print(f"Macro F1: {recording_macro_f1:.4f}")
    print(
        f"Balanced accuracy: {recording_balanced_accuracy:.4f}"
    )

    print("\nRecording-level classification report:")
    print(
        classification_report(
            recording_predictions[TARGET],
            recording_predictions["prediction"],
            labels=CLASSES,
            target_names=CLASSES,
            zero_division=0,
        )
    )

    recording_cm = confusion_matrix(
        recording_predictions[TARGET],
        recording_predictions["prediction"],
        labels=CLASSES,
    )

    recording_cm_df = pd.DataFrame(
        recording_cm,
        index=[f"actual_{c}" for c in CLASSES],
        columns=[f"predicted_{c}" for c in CLASSES],
    )

    recording_cm_df.to_csv(
        OUTPUT_DIR
        / f"{experiment_name}_recording_confusion_matrix.csv"
    )

    recording_predictions["experiment"] = experiment_name

    all_recording_predictions.append(
        recording_predictions
    )

    all_metrics.append({
        "experiment": experiment_name,
        "features": len(feature_columns),
        "training_dataset": "CWRU",
        "test_dataset": "Paderborn",
        "training_windows": len(cwru),
        "training_recordings": cwru[GROUP].nunique(),
        "test_windows": len(paderborn),
        "test_recordings": paderborn[GROUP].nunique(),
        "window_accuracy": window_accuracy,
        "window_macro_f1": window_macro_f1,
        "window_balanced_accuracy": window_balanced_accuracy,
        "recording_accuracy": recording_accuracy,
        "recording_macro_f1": recording_macro_f1,
        "recording_balanced_accuracy": (
            recording_balanced_accuracy
        ),
    })


# ============================================================
# SAVE RESULTS
# ============================================================

metrics_df = pd.DataFrame(all_metrics)

window_predictions_df = pd.concat(
    all_window_predictions,
    ignore_index=True,
)

recording_predictions_df = pd.concat(
    all_recording_predictions,
    ignore_index=True,
)

metrics_df.to_csv(
    OUTPUT_DIR / "cross_dataset_metrics.csv",
    index=False,
)

window_predictions_df.to_csv(
    OUTPUT_DIR / "cross_dataset_window_predictions.csv",
    index=False,
)

recording_predictions_df.to_csv(
    OUTPUT_DIR / "cross_dataset_recording_predictions.csv",
    index=False,
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("CROSS-DATASET VALIDATION SUMMARY")
print("=" * 75)

print(
    metrics_df[
        [
            "experiment",
            "window_accuracy",
            "window_macro_f1",
            "window_balanced_accuracy",
            "recording_accuracy",
            "recording_macro_f1",
            "recording_balanced_accuracy",
        ]
    ].round(4).to_string(index=False)
)

print("\nResults saved in:")
print(OUTPUT_DIR)

print("\nCROSS-DATASET VALIDATION COMPLETED.")


