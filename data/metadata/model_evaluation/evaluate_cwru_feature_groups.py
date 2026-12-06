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
    "Ball fault",
]

TIME_FEATURES = [
    "mean",
    "std",
    "rms",
    "peak_to_peak",
    "absolute_peak",
    "skewness",
    "kurtosis",
    "crest_factor",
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

RANDOM_STATE = 42
N_SPLITS = 4


def load_data():
    original = pd.read_csv(PROCESSED / "cwru_features.csv")
    spectral = pd.read_csv(
        PROCESSED / "common_band" / "cwru_common_band_features.csv"
    )

    original["recording_id"] = original["recording_id"].astype(str)
    spectral["recording_id"] = spectral["recording_id"].astype(str)

    data = original.merge(
        spectral[
            [
                "recording_id",
                "window_number",
                *SPECTRAL_FEATURES,
            ]
        ],
        on=["recording_id", "window_number"],
        how="inner",
        validate="one_to_one",
    )

    if len(data) != len(original):
        raise ValueError("Some CWRU windows did not match spectral features")

    if not set(data["condition"].unique()).issubset(set(CLASSES)):
        raise ValueError("Unexpected class label found")

    return data.reset_index(drop=True)


def make_recording_weights(recording_ids):
    counts = pd.Series(recording_ids).value_counts()

    return np.array([
        1.0 / counts[recording_id]
        for recording_id in recording_ids
    ])


def evaluate_group(data, feature_name, features, splits):
    print(f"\n{'=' * 72}")
    print(f"FEATURE GROUP: {feature_name.upper()}")
    print(f"{'=' * 72}")

    X = data[features].to_numpy(dtype=float)
    y = data["condition"].to_numpy()
    groups = data["recording_id"].to_numpy()

    if not np.isfinite(X).all():
        raise ValueError(f"{feature_name}: non-finite feature values")

    # Every window receives exactly one out-of-fold prediction.
    oof_predictions = np.empty(len(data), dtype=object)
    oof_probabilities = np.zeros((len(data), len(CLASSES)))
    prediction_count = np.zeros(len(data), dtype=int)

    for fold_number, (train_idx, test_idx) in enumerate(splits, start=1):
        train_recordings = set(groups[train_idx])
        test_recordings = set(groups[test_idx])

        if train_recordings & test_recordings:
            raise ValueError("Recording leakage detected")

        model = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        weights = make_recording_weights(groups[train_idx])

        model.fit(
            X[train_idx],
            y[train_idx],
            sample_weight=weights,
        )

        probabilities = model.predict_proba(X[test_idx])
        predictions = model.classes_[np.argmax(probabilities, axis=1)]

        oof_predictions[test_idx] = predictions

        for model_column, class_name in enumerate(model.classes_):
            class_column = CLASSES.index(class_name)
            oof_probabilities[test_idx, class_column] = (
                probabilities[:, model_column]
            )

        prediction_count[test_idx] += 1

        print(
            f"Fold {fold_number}: "
            f"train recordings={len(train_recordings)}, "
            f"test recordings={len(test_recordings)}, "
            f"test windows={len(test_idx)}"
        )

    if not np.all(prediction_count == 1):
        raise ValueError("Each window must receive exactly one prediction")

    window_accuracy = accuracy_score(y, oof_predictions)
    window_macro_f1 = f1_score(
        y,
        oof_predictions,
        labels=CLASSES,
        average="macro",
        zero_division=0,
    )
    window_balanced_accuracy = balanced_accuracy_score(
        y,
        oof_predictions,
    )

    # Aggregate out-of-fold probabilities by recording.
    window_results = pd.DataFrame({
        "recording_id": groups,
        "true_condition": y,
        "predicted_condition": oof_predictions,
    })

    for index, class_name in enumerate(CLASSES):
        window_results[f"probability_{class_name}"] = (
            oof_probabilities[:, index]
        )

    recording_results = []

    probability_columns = [
        f"probability_{class_name}" for class_name in CLASSES
    ]

    for recording_id, group in window_results.groupby("recording_id"):
        true_labels = group["true_condition"].unique()

        if len(true_labels) != 1:
            raise ValueError("Inconsistent class labels within a recording")

        mean_probabilities = group[probability_columns].mean().to_numpy()
        predicted_class = CLASSES[np.argmax(mean_probabilities)]

        recording_results.append({
            "recording_id": recording_id,
            "true_condition": true_labels[0],
            "predicted_condition": predicted_class,
            "windows": len(group),
        })

    recording_results = pd.DataFrame(recording_results)

    recording_accuracy = accuracy_score(
        recording_results["true_condition"],
        recording_results["predicted_condition"],
    )
    recording_macro_f1 = f1_score(
        recording_results["true_condition"],
        recording_results["predicted_condition"],
        labels=CLASSES,
        average="macro",
        zero_division=0,
    )
    recording_balanced_accuracy = balanced_accuracy_score(
        recording_results["true_condition"],
        recording_results["predicted_condition"],
    )

    print("\nWindow-level metrics:")
    print(f"Accuracy:          {window_accuracy:.4f}")
    print(f"Macro F1:          {window_macro_f1:.4f}")
    print(f"Balanced accuracy: {window_balanced_accuracy:.4f}")

    print("\nRecording-level metrics:")
    print(f"Accuracy:          {recording_accuracy:.4f}")
    print(f"Macro F1:          {recording_macro_f1:.4f}")
    print(f"Balanced accuracy: {recording_balanced_accuracy:.4f}")

    matrix = confusion_matrix(
        recording_results["true_condition"],
        recording_results["predicted_condition"],
        labels=CLASSES,
    )

    print("\nRecording-level confusion matrix:")
    print(pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in CLASSES],
        columns=[f"Predicted {label}" for label in CLASSES],
    ).to_string())

    metrics = {
        "feature_group": feature_name,
        "number_of_features": len(features),
        "recordings": data["recording_id"].nunique(),
        "windows": len(data),
        "window_accuracy": window_accuracy,
        "window_macro_f1": window_macro_f1,
        "window_balanced_accuracy": window_balanced_accuracy,
        "recording_accuracy": recording_accuracy,
        "recording_macro_f1": recording_macro_f1,
        "recording_balanced_accuracy": recording_balanced_accuracy,
    }

    window_results.insert(0, "feature_group", feature_name)
    recording_results.insert(0, "feature_group", feature_name)

    return metrics, window_results, recording_results


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CWRU WITHIN-DATASET FEATURE-GROUP EVALUATION")
    print("=" * 72)

    data = load_data()

    print(f"\nWindows: {len(data)}")
    print(f"Recordings: {data['recording_id'].nunique()}")

    print("\nClass distribution:")
    print(data["condition"].value_counts().to_string())

    print("\nRecording distribution:")
    print(
        data.groupby("condition")["recording_id"]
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
            data,
            data["condition"],
            groups=data["recording_id"],
        )
    )

    # Confirm that every recording appears in exactly one test fold.
    test_recordings = [
        recording_id
        for _, test_idx in splits
        for recording_id in data.iloc[test_idx]["recording_id"].unique()
    ]

    if len(test_recordings) != len(set(test_recordings)):
        raise ValueError("A recording appears in multiple test folds")

    all_metrics = []
    all_windows = []
    all_recordings = []

    for name, features in FEATURE_GROUPS.items():
        metrics, windows, recordings = evaluate_group(
            data,
            name,
            features,
            splits,
        )

        all_metrics.append(metrics)
        all_windows.append(windows)
        all_recordings.append(recordings)

    metrics_df = pd.DataFrame(all_metrics)
    windows_df = pd.concat(all_windows, ignore_index=True)
    recordings_df = pd.concat(all_recordings, ignore_index=True)

    metrics_df.to_csv(
        OUTPUT / "cwru_feature_group_metrics.csv",
        index=False,
    )
    windows_df.to_csv(
        OUTPUT / "cwru_feature_group_window_predictions.csv",
        index=False,
    )
    recordings_df.to_csv(
        OUTPUT / "cwru_feature_group_recording_predictions.csv",
        index=False,
    )

    print("\n" + "=" * 72)
    print("FINAL CWRU COMPARISON")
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

    print(
        metrics_df[columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved results:")
    print(OUTPUT / "cwru_feature_group_metrics.csv")
    print(OUTPUT / "cwru_feature_group_window_predictions.csv")
    print(OUTPUT / "cwru_feature_group_recording_predictions.csv")

    print("\nCWRU FEATURE-GROUP EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
