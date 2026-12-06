from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedGroupKFold


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "data/processed/paderborn/"
    "paderborn_six_specimens_features.csv"
)

OUTPUT_DIR = Path(
    "data/metadata/model_evaluation/"
    "six_specimen_recording_cv"
)

CLASSES = [
    "Normal",
    "Inner-race fault",
    "Outer-race fault",
    "Mixed damage",
]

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

N_SPLITS = 4
RANDOM_STATE = 42


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    data = pd.read_csv(INPUT_FILE)

    required_columns = [
        "recording_id",
        "bearing_id",
        "condition",
        *FEATURES,
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    data["recording_id"] = data["recording_id"].astype(str)

    if data[required_columns].isna().any().any():
        raise ValueError("Missing values detected.")

    if not data["condition"].isin(CLASSES).all():
        raise ValueError("Unexpected classification label.")

    numeric = data[FEATURES].to_numpy(dtype=float)

    if not np.isfinite(numeric).all():
        raise ValueError("Non-finite feature values detected.")

    # Each recording must belong to one specimen and one class.
    consistency = data.groupby("recording_id").agg(
        specimens=("bearing_id", "nunique"),
        labels=("condition", "nunique"),
    )

    if (consistency["specimens"] != 1).any():
        raise ValueError("A recording maps to multiple specimens.")

    if (consistency["labels"] != 1).any():
        raise ValueError("A recording has inconsistent labels.")

    return data.reset_index(drop=True)


# ============================================================
# EQUAL TOTAL WEIGHT PER RECORDING
# ============================================================

def recording_weights(recording_ids):

    counts = pd.Series(recording_ids).value_counts()

    return np.array([
        1.0 / counts[recording_id]
        for recording_id in recording_ids
    ])


# ============================================================
# EVALUATION
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PADERBORN SIX-SPECIMEN RECORDING-INDEPENDENT EVALUATION")
    print("=" * 80)

    data = load_data()

    X = data[FEATURES].to_numpy(dtype=float)
    y = data["condition"].to_numpy()
    groups = data["recording_id"].to_numpy()

    print("\nDataset:")
    print("Windows:", len(data))
    print("Recordings:", data["recording_id"].nunique())
    print("Physical specimens:", data["bearing_id"].nunique())
    print("Features:", len(FEATURES))

    print("\nClass distribution:")
    print(data["condition"].value_counts().to_string())

    print("\nRecordings per class:")
    print(
        data.groupby("condition")["recording_id"]
        .nunique()
        .to_string()
    )

    print("\nPhysical specimens per class:")
    print(
        data.groupby("condition")["bearing_id"]
        .nunique()
        .to_string()
    )

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    splits = list(
        splitter.split(
            X,
            y,
            groups=groups,
        )
    )

    predictions = np.empty(len(data), dtype=object)
    probabilities = np.zeros((len(data), len(CLASSES)))
    prediction_count = np.zeros(len(data), dtype=int)
    fold_numbers = np.zeros(len(data), dtype=int)

    fold_summaries = []

    for fold, (train_idx, test_idx) in enumerate(
        splits, start=1
    ):

        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])

        # No recording may cross the train/test boundary.
        if train_groups & test_groups:
            raise RuntimeError(
                f"Recording leakage in fold {fold}"
            )

        train_classes = set(y[train_idx])
        test_classes = set(y[test_idx])

        if train_classes != set(CLASSES):
            raise RuntimeError(
                f"Training fold {fold} is missing a class."
            )

        if test_classes != set(CLASSES):
            raise RuntimeError(
                f"Testing fold {fold} is missing a class."
            )

        model = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        model.fit(
            X[train_idx],
            y[train_idx],
            sample_weight=recording_weights(
                groups[train_idx]
            ),
        )

        fold_probabilities = model.predict_proba(X[test_idx])

        fold_predictions = model.classes_[
            np.argmax(fold_probabilities, axis=1)
        ]

        predictions[test_idx] = fold_predictions
        prediction_count[test_idx] += 1
        fold_numbers[test_idx] = fold

        for column, label in enumerate(model.classes_):
            probabilities[test_idx, CLASSES.index(label)] = (
                fold_probabilities[:, column]
            )

        test_recording_count = len(test_groups)

        fold_summaries.append({
            "fold": fold,
            "training_recordings": len(train_groups),
            "testing_recordings": test_recording_count,
            "training_windows": len(train_idx),
            "testing_windows": len(test_idx),
        })

        print(
            f"\nFold {fold}: "
            f"training recordings={len(train_groups)}, "
            f"testing recordings={test_recording_count}, "
            f"training windows={len(train_idx)}, "
            f"testing windows={len(test_idx)}"
        )

    if not np.all(prediction_count == 1):
        raise RuntimeError(
            "Every window must receive exactly one prediction."
        )

    # ========================================================
    # WINDOW-LEVEL METRICS
    # Secondary results; overlapping windows are correlated.
    # ========================================================

    window_accuracy = accuracy_score(y, predictions)

    window_f1 = f1_score(
        y,
        predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0,
    )

    window_balanced = balanced_accuracy_score(
        y, predictions
    )

    # ========================================================
    # RECORDING-LEVEL AGGREGATION
    # Primary evaluation results.
    # ========================================================

    frame = pd.DataFrame({
        "recording_id": groups,
        "bearing_id": data["bearing_id"].to_numpy(),
        "true_condition": y,
        "predicted_condition": predictions,
        "fold": fold_numbers,
    })

    for index, label in enumerate(CLASSES):
        frame[f"probability_{label}"] = probabilities[:, index]

    recording_rows = []

    for recording_id, group in frame.groupby("recording_id"):

        if group["true_condition"].nunique() != 1:
            raise RuntimeError(
                f"Inconsistent labels: {recording_id}"
            )

        if group["fold"].nunique() != 1:
            raise RuntimeError(
                f"Recording assigned to multiple folds: {recording_id}"
            )

        mean_probabilities = group[
            [f"probability_{label}" for label in CLASSES]
        ].mean().to_numpy()

        predicted_class = CLASSES[
            np.argmax(mean_probabilities)
        ]

        recording_rows.append({
            "recording_id": recording_id,
            "bearing_id": group["bearing_id"].iloc[0],
            "true_condition": group["true_condition"].iloc[0],
            "predicted_condition": predicted_class,
            "fold": int(group["fold"].iloc[0]),
            "windows": len(group),
        })

    recording_results = pd.DataFrame(recording_rows)

    true_recording = recording_results["true_condition"]
    predicted_recording = recording_results["predicted_condition"]

    recording_accuracy = accuracy_score(
        true_recording,
        predicted_recording,
    )

    recording_f1 = f1_score(
        true_recording,
        predicted_recording,
        labels=CLASSES,
        average="macro",
        zero_division=0,
    )

    recording_balanced = balanced_accuracy_score(
        true_recording,
        predicted_recording,
    )

    matrix = confusion_matrix(
        true_recording,
        predicted_recording,
        labels=CLASSES,
    )

    # ========================================================
    # RESULTS
    # ========================================================

    print("\n" + "=" * 80)
    print("WINDOW-LEVEL METRICS — SECONDARY")
    print("=" * 80)

    print(f"Accuracy:          {window_accuracy:.4f}")
    print(f"Macro F1:          {window_f1:.4f}")
    print(f"Balanced accuracy: {window_balanced:.4f}")

    print("\n" + "=" * 80)
    print("RECORDING-LEVEL METRICS — PRIMARY")
    print("=" * 80)

    print(f"Accuracy:          {recording_accuracy:.4f}")
    print(f"Macro F1:          {recording_f1:.4f}")
    print(f"Balanced accuracy: {recording_balanced:.4f}")

    print("\nRecording-level confusion matrix:")
    print(
        pd.DataFrame(
            matrix,
            index=[f"Actual {label}" for label in CLASSES],
            columns=[f"Predicted {label}" for label in CLASSES],
        ).to_string()
    )

    print("\nRecording-level predictions by physical specimen:")
    print(
        recording_results.groupby(
            ["bearing_id", "true_condition", "predicted_condition"]
        ).size().to_string()
    )

    # ========================================================
    # SAVE OUTPUTS
    # ========================================================

    metrics = pd.DataFrame([{
        "experiment": "five_class_recording_independent",
        "folds": N_SPLITS,
        "features": len(FEATURES),
        "windows": len(data),
        "recordings": len(recording_results),
        "specimens": data["bearing_id"].nunique(),
        "window_accuracy": window_accuracy,
        "window_macro_f1": window_f1,
        "window_balanced_accuracy": window_balanced,
        "recording_accuracy": recording_accuracy,
        "recording_macro_f1": recording_f1,
        "recording_balanced_accuracy": recording_balanced,
    }])

    metrics.to_csv(
        OUTPUT_DIR / "metrics.csv",
        index=False,
    )

    recording_results.to_csv(
        OUTPUT_DIR / "recording_predictions.csv",
        index=False,
    )

    pd.DataFrame(fold_summaries).to_csv(
        OUTPUT_DIR / "fold_summary.csv",
        index=False,
    )

    pd.DataFrame(
        matrix,
        index=CLASSES,
        columns=CLASSES,
    ).to_csv(
        OUTPUT_DIR / "recording_confusion_matrix.csv"
    )

    print("\nSaved outputs:")
    print(OUTPUT_DIR / "metrics.csv")
    print(OUTPUT_DIR / "recording_predictions.csv")
    print(OUTPUT_DIR / "fold_summary.csv")
    print(OUTPUT_DIR / "recording_confusion_matrix.csv")

    print("\nEvaluation completed.")

    print(
        "\nInterpretation: this is recording-independent evaluation. "
        "Physical specimens can occur in both training and testing "
        "folds, so these results do not establish unseen-specimen "
        "generalization."
    )


if __name__ == "__main__":
    main()
