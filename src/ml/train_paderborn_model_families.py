from datetime import datetime, timezone
from pathlib import Path
import json

import joblib
import numpy as np
import sklearn

from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.ml.paderborn_preprocessing import (
    FEATURES,
    AMPLITUDE_FEATURES,
    UNCHANGED_FEATURES,
)

from src.ml.train_paderborn_model import (
    INPUT_FILE,
    OUTPUT_DIR,
    CLASSES,
    SPECIMEN_LABELS,
    RANDOM_STATE,
    load_training_data,
    normalize_recordings,
    calculate_recording_weights,
)


# ============================================================
# MODEL ARTIFACT CONFIGURATION
# ============================================================

MODEL_CONFIGURATIONS = {
    "extra_trees": {
        "filename": "paderborn_extra_trees.joblib",
        "metadata_filename": "paderborn_extra_trees_metadata.json",
        "display_name": "Paderborn Extra Trees",
        "model_type": "ExtraTreesClassifier",
    },
    "logistic_regression": {
        "filename": "paderborn_logistic_regression.joblib",
        "metadata_filename": "paderborn_logistic_regression_metadata.json",
        "display_name": "Paderborn Logistic Regression",
        "model_type": "Pipeline",
        "estimator_type": "LogisticRegression",
    },
    "hist_gradient_boosting": {
        "filename": "paderborn_hist_gradient_boosting.joblib",
        "metadata_filename": "paderborn_hist_gradient_boosting_metadata.json",
        "display_name": "Paderborn HistGradientBoosting",
        "model_type": "HistGradientBoostingClassifier",
    },
}


# ============================================================
# RESEARCH-ALIGNED MODEL CONFIGURATIONS
# ============================================================

def build_models():

    return {
        "extra_trees": ExtraTreesClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=3000,
                random_state=RANDOM_STATE,
            )),
        ]),

        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.1,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }


def get_estimator_classes(model, model_name):

    if model_name == "logistic_regression":
        return list(
            model.named_steps["classifier"].classes_
        )

    return list(model.classes_)


def fit_model(
    model,
    model_name,
    X_train,
    y_train,
    sample_weights,
):

    if model_name == "logistic_regression":

        model.fit(
            X_train,
            y_train,
            classifier__sample_weight=sample_weights,
        )

    else:

        model.fit(
            X_train,
            y_train,
            sample_weight=sample_weights,
        )


# ============================================================
# METADATA
# ============================================================

def build_metadata(
    model_name,
    model,
    training_data,
):

    config = MODEL_CONFIGURATIONS[model_name]

    metadata = {
        "model_name": config["display_name"],
        "model_family": model_name,
        "model_type": config["model_type"],
        "dataset": "Paderborn bearing dataset",
        "training_input": str(INPUT_FILE),
        "training_specimens": list(SPECIMEN_LABELS.keys()),
        "training_classes": CLASSES,
        "training_recordings": int(
            training_data["recording_id"].nunique()
        ),
        "training_windows": int(len(training_data)),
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
        "random_state": RANDOM_STATE,
        "model_configuration": {},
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

    if model_name == "extra_trees":

        metadata["model_configuration"] = {
            "n_estimators": 300,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
        }

    elif model_name == "logistic_regression":

        metadata["model_configuration"] = {
            "scaler": "StandardScaler",
            "classifier": "LogisticRegression",
            "class_weight": "balanced",
            "max_iter": 3000,
            "random_state": RANDOM_STATE,
        }

    elif model_name == "hist_gradient_boosting":

        metadata["model_configuration"] = {
            "max_iter": 150,
            "learning_rate": 0.1,
            "max_leaf_nodes": 15,
            "l2_regularization": 1.0,
            "random_state": RANDOM_STATE,
        }

    metadata["estimator_classes"] = get_estimator_classes(
        model,
        model_name,
    )

    return metadata


# ============================================================
# TRAIN AND SAVE
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 78)
    print("PADERBORN ADDITIONAL MODEL FAMILY TRAINING")
    print("=" * 78)

    print("\nLoading and validating training data...")

    data = load_training_data()

    print("Training input:", INPUT_FILE)
    print("Training windows:", len(data))
    print("Training recordings:", data["recording_id"].nunique())
    print("Training specimens:", data["bearing_id"].nunique())

    print("\nApplying the existing recording-level RMS normalization...")

    data, references = normalize_recordings(data)

    print("Recording normalization references:", len(references))
    print("Normalized features:", AMPLITUDE_FEATURES)
    print("Unchanged features:", UNCHANGED_FEATURES)

    X_train = data[FEATURES].to_numpy(dtype=float)
    y_train = data["condition"].to_numpy()

    if X_train.shape[1] != len(FEATURES):
        raise RuntimeError("Unexpected feature count.")

    if not np.isfinite(X_train).all():
        raise ValueError("Training features contain non-finite values.")

    sample_weights = calculate_recording_weights(
        data["recording_id"].to_numpy()
    )

    if len(sample_weights) != len(data):
        raise RuntimeError("Sample-weight count mismatch.")

    print("\nTraining sample weighting:")
    print("Each recording receives equal total weight.")

    models = build_models()

    for model_name, model in models.items():

        config = MODEL_CONFIGURATIONS[model_name]

        model_file = OUTPUT_DIR / config["filename"]
        metadata_file = OUTPUT_DIR / config["metadata_filename"]

        print("\n" + "=" * 78)
        print("TRAINING:", config["display_name"])
        print("=" * 78)

        fit_model(
            model=model,
            model_name=model_name,
            X_train=X_train,
            y_train=y_train,
            sample_weights=sample_weights,
        )

        estimator_classes = get_estimator_classes(
            model,
            model_name,
        )

        if estimator_classes != CLASSES:
            raise RuntimeError(
                f"{model_name}: unexpected class order "
                f"{estimator_classes}"
            )

        print("Training completed.")
        print("Classes:", estimator_classes)

        # Save the model artifact.
        joblib.dump(
            model,
            model_file,
            compress=3,
        )

        metadata = build_metadata(
            model_name,
            model,
            data,
        )

        with metadata_file.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                metadata,
                file,
                indent=4,
            )

        # Reload both files to verify that they can be used.
        saved_model = joblib.load(model_file)

        with metadata_file.open(
            "r",
            encoding="utf-8",
        ) as file:
            saved_metadata = json.load(file)

        saved_classes = get_estimator_classes(
            saved_model,
            model_name,
        )

        if saved_classes != CLASSES:
            raise RuntimeError(
                f"{model_name}: saved model class validation failed."
            )

        if saved_metadata["feature_names"] != FEATURES:
            raise RuntimeError(
                f"{model_name}: saved feature order validation failed."
            )

        if saved_metadata["training_classes"] != CLASSES:
            raise RuntimeError(
                f"{model_name}: saved metadata class validation failed."
            )

        print("Saved model:", model_file)
        print("Saved metadata:", metadata_file)
        print("Reload verification: PASSED")

    print("\n" + "=" * 78)
    print("ADDITIONAL MODEL TRAINING COMPLETED")
    print("=" * 78)

    print("\nThe existing Random Forest artifact was not modified.")

    print("\nAll application model artifacts:")

    for filename in [
        "paderborn_rf.joblib",
        "paderborn_extra_trees.joblib",
        "paderborn_logistic_regression.joblib",
        "paderborn_hist_gradient_boosting.joblib",
    ]:

        path = OUTPUT_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Expected model artifact is missing: {path}"
            )

        print(f"VERIFIED: {path}")

    print("\nImportant:")
    print(
        "These are application training artifacts, not independent "
        "evaluation results."
    )
    print(
        "Use the separate specimen-holdout experiments when "
        "interpreting model performance."
    )


if __name__ == "__main__":
    main()
