from pathlib import Path
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from src.ml.paderborn_preprocessing import (
    FEATURES,
    AMPLITUDE_FEATURES,
    UNCHANGED_FEATURES,
    extract_recording_features,
)


MODEL_DIRECTORY = Path("artifacts/models")

EXPECTED_CLASSES = [
    "Normal",
    "Outer-race fault",
]

MODEL_CONFIGURATIONS = [
    {
        "model_family": "random_forest",
        "model_name": "Paderborn Random Forest",
        "model_file": "paderborn_rf.joblib",
        "metadata_file": "paderborn_rf_metadata.json",
        "model_type": "RandomForestClassifier",
    },
    {
        "model_family": "extra_trees",
        "model_name": "Paderborn Extra Trees",
        "model_file": "paderborn_extra_trees.joblib",
        "metadata_file": "paderborn_extra_trees_metadata.json",
        "model_type": "ExtraTreesClassifier",
    },
    {
        "model_family": "logistic_regression",
        "model_name": "Paderborn Logistic Regression",
        "model_file": "paderborn_logistic_regression.joblib",
        "metadata_file": "paderborn_logistic_regression_metadata.json",
        "model_type": "Pipeline",
    },
    {
        "model_family": "hist_gradient_boosting",
        "model_name": "Paderborn HistGradientBoosting",
        "model_file": "paderborn_hist_gradient_boosting.joblib",
        "metadata_file": "paderborn_hist_gradient_boosting_metadata.json",
        "model_type": "HistGradientBoostingClassifier",
    },
]


def get_model_classes(model):
    """Return estimator classes, including for a Pipeline."""

    if hasattr(model, "classes_"):
        return list(model.classes_)

    if (
        hasattr(model, "named_steps")
        and "classifier" in model.named_steps
    ):
        return list(model.named_steps["classifier"].classes_)

    raise ValueError(
        "Unable to determine the trained model's class order."
    )


def load_model_family():
    """Load and validate all four trained model artifacts."""

    loaded_models = {}

    for configuration in MODEL_CONFIGURATIONS:
        model_path = MODEL_DIRECTORY / configuration["model_file"]
        metadata_path = MODEL_DIRECTORY / configuration["metadata_file"]

        if not model_path.is_file():
            raise FileNotFoundError(model_path)

        if not metadata_path.is_file():
            raise FileNotFoundError(metadata_path)

        model = joblib.load(model_path)

        with metadata_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            metadata = json.load(file)

        if metadata.get("model_type") != configuration["model_type"]:
            raise ValueError(
                f"Unexpected model type in {metadata_path}: "
                f"{metadata.get('model_type')}"
            )

        metadata_family = metadata.get(
            "model_family",
            "random_forest"
            if configuration["model_family"] == "random_forest"
            else None,
        )

        if metadata_family != configuration["model_family"]:
            raise ValueError(
                f"Unexpected model family in {metadata_path}: "
                f"{metadata_family}"
            )

        if metadata.get("feature_names") != FEATURES:
            raise ValueError(
                f"Feature order mismatch in {metadata_path}."
            )

        if metadata.get("training_classes") != EXPECTED_CLASSES:
            raise ValueError(
                f"Unexpected training classes in {metadata_path}."
            )

        normalization = metadata.get("normalization", {})

        if normalization.get(
            "normalized_features"
        ) != AMPLITUDE_FEATURES:
            raise ValueError(
                f"Amplitude normalization mismatch in {metadata_path}."
            )

        if normalization.get(
            "unchanged_features"
        ) != UNCHANGED_FEATURES:
            raise ValueError(
                f"Unchanged feature configuration mismatch in {metadata_path}."
            )

        model_classes = get_model_classes(model)

        if model_classes != EXPECTED_CLASSES:
            raise ValueError(
                f"Unexpected estimator classes for "
                f"{configuration['model_name']}: {model_classes}"
            )

        if not hasattr(model, "predict_proba"):
            raise ValueError(
                f"{configuration['model_name']} does not support "
                "predict_proba."
            )

        loaded_models[configuration["model_family"]] = {
            "configuration": configuration,
            "model": model,
            "metadata": metadata,
        }

    return loaded_models


def normalize_recording_features(feature_rows):
    """Apply the same complete-recording normalization used in training."""

    data = pd.DataFrame(feature_rows)

    missing = [
        feature for feature in FEATURES
        if feature not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    values = data[FEATURES].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Extracted features contain non-finite values."
        )

    # Match the training procedure:
    # median RMS across all accepted windows in this recording.
    reference_rms = float(data["rms"].median())

    if not np.isfinite(reference_rms) or reference_rms <= 0:
        raise ValueError(
            "Invalid recording-level RMS reference."
        )

    for feature in AMPLITUDE_FEATURES:
        data[feature] = data[feature] / reference_rms

    X = data[FEATURES].to_numpy(dtype=float)

    if not np.isfinite(X).all():
        raise ValueError(
            "Normalized features contain non-finite values."
        )

    return X, reference_rms


def predict_with_model(model, X):
    """Return one recording-level prediction and mean class scores."""

    window_scores = np.asarray(
        model.predict_proba(X),
        dtype=float,
    )

    if window_scores.ndim != 2:
        raise ValueError(
            "Model returned prediction scores with an unexpected shape."
        )

    if window_scores.shape != (len(X), len(EXPECTED_CLASSES)):
        raise ValueError(
            "Model returned an unexpected number of windows or classes: "
            f"{window_scores.shape}"
        )

    if not np.isfinite(window_scores).all():
        raise ValueError(
            "Model returned non-finite prediction scores."
        )

    # Average window-level scores to obtain recording-level scores.
    mean_scores = window_scores.mean(axis=0)

    classes = get_model_classes(model)
    predicted_index = int(np.argmax(mean_scores))
    predicted_class = str(classes[predicted_index])

    class_scores = {
        str(class_name): float(score)
        for class_name, score in zip(classes, mean_scores)
    }

    return {
        "predicted_condition": predicted_class,
        "mean_model_scores": class_scores,
        "windows_evaluated": int(len(X)),
    }


def predict_recording(recording_path):
    """Evaluate one complete recording with all four trained models."""

    recording_path = Path(recording_path)

    if not recording_path.is_file():
        raise FileNotFoundError(recording_path)

    print("Loading and validating all four models...")
    model_family = load_model_family()

    print("Extracting vibration features...")
    # Specimen identity is deliberately unknown to the predictor.
    feature_rows, quality = extract_recording_features(
        recording_path,
        bearing_id="UNKNOWN",
    )

    print("Applying recording-level normalization...")
    X, reference_rms = normalize_recording_features(feature_rows)

    if X.shape[1] != len(FEATURES):
        raise RuntimeError(
            "Unexpected number of model features."
        )

    print("Running all four models...")

    model_results = {}

    for model_family_name, model_information in model_family.items():
        configuration = model_information["configuration"]
        model = model_information["model"]

        print(f"  Predicting with {configuration['model_name']}...")

        prediction = predict_with_model(model, X)

        model_results[model_family_name] = {
            "model_name": configuration["model_name"],
            "model_type": configuration["model_type"],
            **prediction,
        }

    # Count predictions without allowing one model to override another.
    prediction_counts = {
        class_name: sum(
            1
            for result in model_results.values()
            if result["predicted_condition"] == class_name
        )
        for class_name in EXPECTED_CLASSES
    }

    total_models = len(model_results)
    largest_agreement = max(prediction_counts.values())

    agreement = {
        "prediction_counts": prediction_counts,
        "models_evaluated": total_models,
        "largest_agreement_count": int(largest_agreement),
        "largest_agreement_ratio": float(
            largest_agreement / total_models
        ),
        "unanimous": bool(largest_agreement == total_models),
        "interpretation": (
            "Agreement describes how many models returned the same "
            "class. It is not a measured probability of equipment failure."
        ),
    }

    result = {
        "recording": recording_path.name,
        "model_results": model_results,
        "model_agreement": agreement,
        "accepted_windows": int(len(X)),
        "candidate_windows": int(quality["candidate_windows"]),
        "rejected_windows": int(quality["affected_windows"]),
        "recording_duration_seconds": float(
            quality["duration_seconds"]
        ),
        "recording_rms_reference": reference_rms,
        "specimen_identity_used_for_prediction": False,
        "normalization": (
            "Median RMS across all accepted windows "
            "in the complete recording"
        ),
        "inference_mode": "Complete-recording offline multi-model inference",
        "score_interpretation": (
            "Mean window-level model classification scores. "
            "These scores are not calibrated probabilities."
        ),
        "prediction_authority": (
            "No single model has authority over the other models. "
            "Each model prediction is reported separately."
        ),
    }

    return result


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a complete Paderborn bearing vibration recording "
            "using four machine-learning model families."
        )
    )

    parser.add_argument(
        "recording",
        help="Path to a Paderborn MATLAB recording (.mat).",
    )

    args = parser.parse_args()

    print("=" * 75)
    print("PADERBORN MULTI-MODEL BEARING CONDITION INFERENCE")
    print("=" * 75)

    result = predict_recording(args.recording)

    print("\n" + "=" * 75)
    print("MULTI-MODEL INFERENCE RESULT")
    print("=" * 75)

    print(
        json.dumps(
            result,
            indent=4,
        )
    )

    print("\nIMPORTANT:")
    print(
        "Each model's prediction is reported independently."
    )
    print(
        "Agreement is descriptive and does not establish correctness."
    )
    print(
        "Model scores are not calibrated failure probabilities."
    )
    print(
        "This prototype requires a complete recording."
    )


if __name__ == "__main__":
    main()
