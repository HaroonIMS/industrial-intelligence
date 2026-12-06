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


PROCESSED = Path("data/processed")
OUTPUT = PROCESSED / "common_band" / "feature_group_experiment"

SHARED_CLASSES = [
    "Normal",
    "Inner-race fault",
    "Outer-race fault",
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


def load_dataset(dataset):
    if dataset == "CWRU":
        original_path = PROCESSED / "cwru_features.csv"
        spectral_path = (
            PROCESSED / "common_band" / "cwru_common_band_features.csv"
        )
    else:
        original_path = (
            PROCESSED / "paderborn" / "paderborn_features.csv"
        )
        spectral_path = (
            PROCESSED / "common_band" / "paderborn_common_band_features.csv"
        )

    original = pd.read_csv(original_path)
    spectral = pd.read_csv(spectral_path)

    original["recording_id"] = original["recording_id"].astype(str)
    spectral["recording_id"] = spectral["recording_id"].astype(str)

    keys = ["recording_id", "window_number"]

    merged = original.merge(
        spectral[
            keys + SPECTRAL_FEATURES
        ],
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    if len(merged) != len(original):
        raise ValueError(
            f"{dataset}: not all original windows matched spectral features. "
            f"Original={len(original)}, matched={len(merged)}"
        )

    merged = merged[
        merged["condition"].isin(SHARED_CLASSES)
    ].copy()

    merged["dataset"] = dataset

    return merged


def recording_balanced_weights(recording_ids):
    """Give each training recording equal total sample weight."""
    counts = pd.Series(recording_ids).value_counts()

    return np.array([
        1.0 / counts[recording_id]
        for recording_id in recording_ids
    ])


def evaluate_feature_group(name, features, train, test):
    print(f"\n{'=' * 72}")
    print(f"EXPERIMENT: {name.upper()}")
    print(f"{'=' * 72}")

    X_train = train[features].to_numpy(dtype=float)
    X_test = test[features].to_numpy(dtype=float)

    y_train = train["condition"].to_numpy()
    y_test = test["condition"].to_numpy()

    if not np.isfinite(X_train).all():
        raise ValueError(f"{name}: invalid training features")

    if not np.isfinite(X_test).all():
        raise ValueError(f"{name}: invalid testing features")

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    weights = recording_balanced_weights(
        train["recording_id"].to_numpy()
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=weights,
    )

    probabilities = model.predict_proba(X_test)
    predictions = model.classes_[np.argmax(probabilities, axis=1)]

    # Window-level evaluation.
    window_accuracy = accuracy_score(y_test, predictions)
    window_macro_f1 = f1_score(
        y_test,
        predictions,
        labels=SHARED_CLASSES,
        average="macro",
        zero_division=0,
    )
    window_balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions,
    )

    # Recording-level evaluation: average probabilities across all
    # windows belonging to each recording, then select the most
    # probable class.
    probability_columns = [
        f"probability_{label}" for label in model.classes_
    ]

    prediction_frame = pd.DataFrame({
        "recording_id": test["recording_id"].to_numpy(),
        "true_condition": y_test,
        "predicted_condition": predictions,
    })

    for index, column in enumerate(probability_columns):
        prediction_frame[column] = probabilities[:, index]

    recording_rows = []

    for recording_id, group in prediction_frame.groupby("recording_id"):
        true_labels = group["true_condition"].unique()

        if len(true_labels) != 1:
            raise ValueError(
                f"Recording {recording_id} has inconsistent true labels"
            )

        mean_probabilities = group[probability_columns].mean()

        predicted_label = model.classes_[
            np.argmax(mean_probabilities.to_numpy())
        ]

        recording_rows.append({
            "recording_id": recording_id,
            "true_condition": true_labels[0],
            "predicted_condition": predicted_label,
            "windows": len(group),
        })

    recording_predictions = pd.DataFrame(recording_rows)

    recording_accuracy = accuracy_score(
        recording_predictions["true_condition"],
        recording_predictions["predicted_condition"],
    )

    recording_macro_f1 = f1_score(
        recording_predictions["true_condition"],
        recording_predictions["predicted_condition"],
        labels=SHARED_CLASSES,
        average="macro",
        zero_division=0,
    )

    recording_balanced_accuracy = balanced_accuracy_score(
        recording_predictions["true_condition"],
        recording_predictions["predicted_condition"],
    )

    metrics = {
        "feature_group": name,
        "number_of_features": len(features),
        "training_windows": len(train),
        "training_recordings": train["recording_id"].nunique(),
        "testing_windows": len(test),
        "testing_recordings": test["recording_id"].nunique(),
        "window_accuracy": window_accuracy,
        "window_macro_f1": window_macro_f1,
        "window_balanced_accuracy": window_balanced_accuracy,
        "recording_accuracy": recording_accuracy,
        "recording_macro_f1": recording_macro_f1,
        "recording_balanced_accuracy": recording_balanced_accuracy,
    }

    print(f"Features: {len(features)}")
    print(f"Training windows: {len(train)}")
    print(f"Training recordings: {train['recording_id'].nunique()}")
    print(f"Testing windows: {len(test)}")
    print(f"Testing recordings: {test['recording_id'].nunique()}")

    print("\nWindow-level results:")
    print(f"  Accuracy:          {window_accuracy:.4f}")
    print(f"  Macro F1:          {window_macro_f1:.4f}")
    print(f"  Balanced accuracy: {window_balanced_accuracy:.4f}")

    print("\nRecording-level results:")
    print(f"  Accuracy:          {recording_accuracy:.4f}")
    print(f"  Macro F1:          {recording_macro_f1:.4f}")
    print(f"  Balanced accuracy: {recording_balanced_accuracy:.4f}")

    print("\nRecording-level confusion matrix:")
    matrix = confusion_matrix(
        recording_predictions["true_condition"],
        recording_predictions["predicted_condition"],
        labels=SHARED_CLASSES,
    )

    print(pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in SHARED_CLASSES],
        columns=[f"Predicted {label}" for label in SHARED_CLASSES],
    ).to_string())

    print("\nRecording-level class results:")
    print(
        recording_predictions.groupby(
            ["true_condition", "predicted_condition"]
        ).size().to_string()
    )

    prediction_frame.insert(0, "feature_group", name)
    recording_predictions.insert(0, "feature_group", name)

    return metrics, prediction_frame, recording_predictions, matrix


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET FEATURE GROUP EXPERIMENT")
    print("=" * 72)

    cwru = load_dataset("CWRU")
    paderborn = load_dataset("Paderborn")

    train = cwru.copy()
    test = paderborn.copy()

    if set(train["condition"].unique()) != set(SHARED_CLASSES):
        raise ValueError("CWRU does not contain all three shared classes")

    if set(test["condition"].unique()) != set(SHARED_CLASSES):
        raise ValueError("Paderborn does not contain all three shared classes")

    if set(train["recording_id"]) & set(test["recording_id"]):
        raise ValueError("Training and testing recording IDs overlap")

    print("\nDataset summary:")
    print(f"CWRU training windows: {len(train)}")
    print(f"CWRU training recordings: {train['recording_id'].nunique()}")
    print(f"Paderborn test windows: {len(test)}")
    print(f"Paderborn test recordings: {test['recording_id'].nunique()}")

    print("\nTraining class distribution:")
    print(train["condition"].value_counts().to_string())

    print("\nTesting class distribution:")
    print(test["condition"].value_counts().to_string())

    all_metrics = []
    all_window_predictions = []
    all_recording_predictions = []

    for name, features in FEATURE_GROUPS.items():
        (
            metrics,
            window_predictions,
            recording_predictions,
            matrix,
        ) = evaluate_feature_group(
            name,
            features,
            train,
            test,
        )

        all_metrics.append(metrics)
        all_window_predictions.append(window_predictions)
        all_recording_predictions.append(recording_predictions)

        matrix_df = pd.DataFrame(
            matrix,
            index=SHARED_CLASSES,
            columns=SHARED_CLASSES,
        )

        matrix_df.to_csv(
            OUTPUT / f"{name}_recording_confusion_matrix.csv"
        )

    metrics_df = pd.DataFrame(all_metrics)
    window_df = pd.concat(
        all_window_predictions,
        ignore_index=True,
    )
    recording_df = pd.concat(
        all_recording_predictions,
        ignore_index=True,
    )

    metrics_df.to_csv(
        OUTPUT / "feature_group_metrics.csv",
        index=False,
    )

    window_df.to_csv(
        OUTPUT / "feature_group_window_predictions.csv",
        index=False,
    )

    recording_df.to_csv(
        OUTPUT / "feature_group_recording_predictions.csv",
        index=False,
    )

    print("\n" + "=" * 72)
    print("FINAL COMPARISON")
    print("=" * 72)

    display_columns = [
        "feature_group",
        "number_of_features",
        "window_accuracy",
        "window_macro_f1",
        "window_balanced_accuracy",
        "recording_accuracy",
        "recording_macro_f1",
        "recording_balanced_accuracy",
    ]

    print(
        metrics_df[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved results in:")
    print(OUTPUT)

    print("\nEXPERIMENT COMPLETED")
    print("CWRU was used for training; Paderborn was held out for testing.")
    print("No original dataset or feature file was modified.")


if __name__ == "__main__":
    main()
