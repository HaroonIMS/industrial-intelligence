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


PROCESSED = Path("data/processed")
OUTPUT = PROCESSED / "common_band" / "feature_group_experiment"

CLASSES = [
    "Normal",
    "Inner-race fault",
    "Outer-race fault",
]

TIME_FEATURES = [
    "mean", "std", "rms", "peak_to_peak",
    "absolute_peak", "skewness", "kurtosis", "crest_factor",
]

SPECTRAL_FEATURES = [
    "dominant_frequency_0_6k",
    "spectral_centroid_0_6k",
    "spectral_entropy_0_6k",
]

FEATURE_GROUPS = {
    "time_domain": TIME_FEATURES,
    "common_band_spectral": SPECTRAL_FEATURES,
    "combined": TIME_FEATURES + SPECTRAL_FEATURES,
}


def load_data():
    original = pd.read_csv(
        PROCESSED / "paderborn" / "paderborn_features.csv"
    )
    spectral = pd.read_csv(
        PROCESSED / "common_band" / "paderborn_common_band_features.csv"
    )

    original["recording_id"] = original["recording_id"].astype(str)
    spectral["recording_id"] = spectral["recording_id"].astype(str)

    data = original.merge(
        spectral[
            ["recording_id", "window_number", *SPECTRAL_FEATURES]
        ],
        on=["recording_id", "window_number"],
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(original):
        raise ValueError("Some Paderborn windows did not match")

    data = data[data["condition"].isin(CLASSES)].copy()

    return data.reset_index(drop=True)


def recording_weights(recording_ids):
    counts = pd.Series(recording_ids).value_counts()
    return np.array([1.0 / counts[r] for r in recording_ids])


def evaluate(data, name, features, splits):
    print(f"\n{'=' * 72}")
    print(f"FEATURE GROUP: {name.upper()}")
    print(f"{'=' * 72}")

    X = data[features].to_numpy(dtype=float)
    y = data["condition"].to_numpy()
    groups = data["recording_id"].to_numpy()

    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite features in {name}")

    predictions = np.empty(len(data), dtype=object)
    prediction_count = np.zeros(len(data), dtype=int)
    probabilities = np.zeros((len(data), len(CLASSES)))

    for fold, (train_idx, test_idx) in enumerate(splits, start=1):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])

        if train_groups & test_groups:
            raise ValueError("Recording leakage detected")

        model = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

        model.fit(
            X[train_idx],
            y[train_idx],
            sample_weight=recording_weights(groups[train_idx]),
        )

        fold_probabilities = model.predict_proba(X[test_idx])
        fold_predictions = model.classes_[
            np.argmax(fold_probabilities, axis=1)
        ]

        predictions[test_idx] = fold_predictions
        prediction_count[test_idx] += 1

        for column, label in enumerate(model.classes_):
            probabilities[test_idx, CLASSES.index(label)] = (
                fold_probabilities[:, column]
            )

        print(
            f"Fold {fold}: "
            f"training recordings={len(train_groups)}, "
            f"testing recordings={len(test_groups)}"
        )

    if not np.all(prediction_count == 1):
        raise ValueError("Every window must have exactly one prediction")

    window_accuracy = accuracy_score(y, predictions)
    window_f1 = f1_score(
        y, predictions, labels=CLASSES,
        average="macro", zero_division=0,
    )
    window_balanced = balanced_accuracy_score(y, predictions)

    # Aggregate out-of-fold probabilities by recording.
    frame = pd.DataFrame({
        "recording_id": groups,
        "true_condition": y,
    })

    for index, label in enumerate(CLASSES):
        frame[f"probability_{label}"] = probabilities[:, index]

    recording_rows = []

    for recording_id, group in frame.groupby("recording_id"):
        true_labels = group["true_condition"].unique()

        if len(true_labels) != 1:
            raise ValueError("Inconsistent recording labels")

        mean_probability = group[
            [f"probability_{label}" for label in CLASSES]
        ].mean().to_numpy()

        recording_rows.append({
            "recording_id": recording_id,
            "true_condition": true_labels[0],
            "predicted_condition": CLASSES[
                np.argmax(mean_probability)
            ],
            "windows": len(group),
        })

    recording_results = pd.DataFrame(recording_rows)

    true_recording = recording_results["true_condition"]
    predicted_recording = recording_results["predicted_condition"]

    recording_accuracy = accuracy_score(
        true_recording, predicted_recording
    )
    recording_f1 = f1_score(
        true_recording, predicted_recording,
        labels=CLASSES, average="macro", zero_division=0,
    )
    recording_balanced = balanced_accuracy_score(
        true_recording, predicted_recording
    )

    print("\nWindow-level metrics:")
    print(f"Accuracy:          {window_accuracy:.4f}")
    print(f"Macro F1:          {window_f1:.4f}")
    print(f"Balanced accuracy: {window_balanced:.4f}")

    print("\nRecording-level metrics:")
    print(f"Accuracy:          {recording_accuracy:.4f}")
    print(f"Macro F1:          {recording_f1:.4f}")
    print(f"Balanced accuracy: {recording_balanced:.4f}")

    matrix = confusion_matrix(
        true_recording, predicted_recording, labels=CLASSES
    )

    print("\nRecording-level confusion matrix:")
    print(pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in CLASSES],
        columns=[f"Predicted {label}" for label in CLASSES],
    ).to_string())

    recording_results.insert(0, "feature_group", name)

    metrics = {
        "feature_group": name,
        "number_of_features": len(features),
        "windows": len(data),
        "recordings": data["recording_id"].nunique(),
        "window_accuracy": window_accuracy,
        "window_macro_f1": window_f1,
        "window_balanced_accuracy": window_balanced,
        "recording_accuracy": recording_accuracy,
        "recording_macro_f1": recording_f1,
        "recording_balanced_accuracy": recording_balanced,
    }

    return metrics, recording_results


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("PADERBORN WITHIN-DATASET FEATURE-GROUP EVALUATION")
    print("=" * 72)

    data = load_data()

    print(f"\nWindows: {len(data)}")
    print(f"Recordings: {data['recording_id'].nunique()}")

    print("\nClass distribution:")
    print(data["condition"].value_counts().to_string())

    print("\nRecordings per class:")
    print(data.groupby("condition")["recording_id"].nunique().to_string())

    splitter = StratifiedGroupKFold(
        n_splits=4,
        shuffle=True,
        random_state=42,
    )

    splits = list(
        splitter.split(
            data,
            data["condition"],
            groups=data["recording_id"],
        )
    )

    all_metrics = []
    all_predictions = []

    for name, features in FEATURE_GROUPS.items():
        metrics, predictions = evaluate(
            data, name, features, splits
        )
        all_metrics.append(metrics)
        all_predictions.append(predictions)

    metrics_df = pd.DataFrame(all_metrics)
    predictions_df = pd.concat(all_predictions, ignore_index=True)

    metrics_df.to_csv(
        OUTPUT / "paderborn_feature_group_metrics.csv",
        index=False,
    )
    predictions_df.to_csv(
        OUTPUT / "paderborn_feature_group_recording_predictions.csv",
        index=False,
    )

    print("\n" + "=" * 72)
    print("FINAL PADERBORN COMPARISON")
    print("=" * 72)

    columns = [
        "feature_group",
        "number_of_features",
        "window_accuracy",
        "window_macro_f1",
        "recording_accuracy",
        "recording_macro_f1",
        "recording_balanced_accuracy",
    ]

    print(metrics_df[columns].to_string(
        index=False,
        float_format=lambda value: f"{value:.4f}",
    ))

    print(f"\nSaved results in: {OUTPUT}")
    print("\nPADERBORN EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
