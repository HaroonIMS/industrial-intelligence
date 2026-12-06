from datetime import datetime, timezone
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import RandomForestClassifier

from src.ml.paderborn_preprocessing import (
    FEATURES,
    AMPLITUDE_FEATURES,
    UNCHANGED_FEATURES,
)


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "data/processed/paderborn/"
    "paderborn_six_specimens_features.csv"
)

OUTPUT_DIR = Path("artifacts/models")

MODEL_FILE = OUTPUT_DIR / "paderborn_rf.joblib"
METADATA_FILE = OUTPUT_DIR / "paderborn_rf_metadata.json"

CLASSES = [
    "Normal",
    "Outer-race fault",
]

SPECIMEN_LABELS = {
    "K001": "Normal",
    "K002": "Normal",
    "KA04": "Outer-race fault",
    "KA15": "Outer-race fault",
}

RANDOM_STATE = 42
N_ESTIMATORS = 300


# ============================================================
# LOAD AND VALIDATE TRAINING DATA
# ============================================================

def load_training_data():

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

    # Only the four specimens used in the binary experiment.
    data = data[
        data["bearing_id"].isin(SPECIMEN_LABELS)
    ].copy()

    data = data[
        data["condition"].isin(CLASSES)
    ].copy()

    if data.empty:
        raise ValueError("No eligible training data found.")

    if data[required_columns].isna().any().any():
        raise ValueError("Missing values found in training data.")

    feature_values = data[FEATURES].to_numpy(dtype=float)

    if not np.isfinite(feature_values).all():
        raise ValueError(
            "Non-finite feature values found."
        )

    # Every recording must belong to one specimen and one class.
    consistency = data.groupby("recording_id").agg(
        specimen_count=("bearing_id", "nunique"),
        class_count=("condition", "nunique"),
    )

    if (consistency["specimen_count"] != 1).any():
        raise ValueError(
            "A recording maps to multiple specimens."
        )

    if (consistency["class_count"] != 1).any():
        raise ValueError(
            "A recording has inconsistent class labels."
        )

    # Validate the expected specimen/class mapping.
    for specimen, expected_class in SPECIMEN_LABELS.items():

        subset = data[data["bearing_id"] == specimen]

        if subset.empty:
            raise ValueError(
                f"Missing expected specimen: {specimen}"
            )

        if set(subset["condition"].unique()) != {expected_class}:
            raise ValueError(
                f"Unexpected class for specimen {specimen}."
            )

        recording_count = subset["recording_id"].nunique()

        if recording_count != 20:
            raise ValueError(
                f"{specimen}: expected 20 recordings, "
                f"found {recording_count}."
            )

    if set(data["condition"].unique()) != set(CLASSES):
        raise ValueError(
            "Training dataset does not contain both classes."
        )

    return data.reset_index(drop=True)


# ============================================================
# RECORDING-LEVEL RMS NORMALIZATION
# ============================================================

def normalize_recordings(data):

    data = data.copy()

    references = (
        data.groupby("recording_id")
        .agg(
            bearing_id=("bearing_id", "first"),
            condition=("condition", "first"),
            median_recording_rms=("rms", "median"),
            windows=("rms", "size"),
        )
        .reset_index()
    )

    reference_values = references[
        "median_recording_rms"
    ].to_numpy(dtype=float)

    if not np.isfinite(reference_values).all():
        raise ValueError(
            "Invalid recording RMS reference."
        )

    if (reference_values <= 0).any():
        raise ValueError(
            "A recording has a non-positive RMS reference."
        )

    reference_map = references.set_index(
        "recording_id"
    )["median_recording_rms"]

    data["recording_rms_reference"] = (
        data["recording_id"].map(reference_map)
    )

    if data["recording_rms_reference"].isna().any():
        raise RuntimeError(
            "Some windows do not have an RMS reference."
        )

    for feature in AMPLITUDE_FEATURES:
        data[feature] = (
            data[feature] / data["recording_rms_reference"]
        )

    normalized_values = data[
        FEATURES
    ].to_numpy(dtype=float)

    if not np.isfinite(normalized_values).all():
        raise ValueError(
            "Non-finite values after normalization."
        )

    return data, references


# ============================================================
# EQUAL TOTAL TRAINING WEIGHT PER RECORDING
# ============================================================

def calculate_recording_weights(recording_ids):

    counts = pd.Series(
        recording_ids
    ).value_counts()

    weights = np.array([
        1.0 / counts[recording_id]
        for recording_id in recording_ids
    ])

    # Each recording must contribute a total weight of one.
    weight_totals = pd.Series(
        weights,
        index=recording_ids,
    ).groupby(level=0).sum()

    if not np.allclose(
        weight_totals.to_numpy(),
        np.ones(len(weight_totals)),
    ):
        raise RuntimeError(
            "Equal recording weight verification failed."
        )

    return weights


# ============================================================
# TRAIN AND SAVE MODEL
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 75)
    print("PADERBORN APPLICATION MODEL TRAINING")
    print("=" * 75)

    print("\nLoading and validating training data...")

    data = load_training_data()

    print("Training windows:", len(data))
    print("Training recordings:", data["recording_id"].nunique())
    print("Training specimens:", data["bearing_id"].nunique())

    print("\nWindows per class:")
    print(data["condition"].value_counts().to_string())

    print("\nRecordings per specimen:")
    print(
        data.groupby("bearing_id")[
            "recording_id"
        ].nunique().to_string()
    )

    print("\nApplying recording-level RMS normalization...")

    data, references = normalize_recordings(data)

    print("Normalization references:", len(references))
    print("Normalized features:", AMPLITUDE_FEATURES)
    print("Unchanged features:", UNCHANGED_FEATURES)

    X_train = data[FEATURES].to_numpy(dtype=float)
    y_train = data["condition"].to_numpy()

    sample_weights = calculate_recording_weights(
        data["recording_id"].to_numpy()
    )

    print("\nTraining Random Forest...")

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
    )

    if list(model.classes_) != CLASSES:
        raise RuntimeError(
            f"Unexpected model class order: {model.classes_}"
        )

    print("\nModel training completed.")

    # Save the estimator.
    joblib.dump(
        model,
        MODEL_FILE,
        compress=3,
    )

    # Save enough metadata to reproduce and validate inference.
    metadata = {
        "model_name": "Paderborn Random Forest",
        "model_type": "RandomForestClassifier",
        "dataset": "Paderborn bearing dataset",
        "training_input": str(INPUT_FILE),
        "training_specimens": list(SPECIMEN_LABELS.keys()),
        "training_classes": CLASSES,
        "training_recordings": int(
            data["recording_id"].nunique()
        ),
        "training_windows": int(len(data)),
        "normalization": {
            "method": "median window RMS per complete recording",
            "normalized_features": AMPLITUDE_FEATURES,
            "unchanged_features": UNCHANGED_FEATURES,
            "reference_requires_complete_recording": True,
        },
        "feature_names": FEATURES,
        "window_size": 10923,
        "step_size": 10923 // 2,
        "sampling_rate_hz_nominal": 64000,
        "recording_weighting": (
            "Each training recording receives equal total sample weight."
        ),
        "random_forest": {
            "n_estimators": N_ESTIMATORS,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        },
        "scikit_learn_version": sklearn.__version__,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "evaluation_note": (
            "Prototype trained on all four selected specimens. "
            "This artifact has no independent test set. "
            "Refer to the separate specimen-holdout experiment "
            "for evaluation evidence. Results from two specimen "
            "holdout directions do not establish generalization "
            "to arbitrary industrial equipment."
        ),
    }

    with METADATA_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
        )

    print("\n" + "=" * 75)
    print("MODEL SAVED SUCCESSFULLY")
    print("=" * 75)

    print("Model:", MODEL_FILE)
    print("Metadata:", METADATA_FILE)
    print("Classes:", model.classes_.tolist())
    print("Features:", len(FEATURES))
    print("Training recordings:", metadata["training_recordings"])
    print("Training windows:", metadata["training_windows"])

    print("\nThis model is a prototype, not an independently")
    print("evaluated production model.")


if __name__ == "__main__":
    main()
