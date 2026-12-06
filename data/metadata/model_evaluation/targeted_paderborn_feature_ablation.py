from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)


INPUT_FILE = Path(
    "data/processed/paderborn/"
    "paderborn_six_specimens_features.csv"
)

OUTPUT_DIR = Path(
    "data/metadata/model_evaluation/"
    "targeted_feature_ablation"
)

SPECIMENS = ["K001", "K002", "KA04", "KA15"]

CLASSES = ["Normal", "Outer-race fault"]

AMPLITUDE = [
    "mean",
    "std",
    "rms",
    "peak_to_peak",
    "absolute_peak",
]

SHAPE = [
    "skewness",
    "kurtosis",
    "crest_factor",
]

SPECTRAL = [
    "dominant_frequency",
    "spectral_centroid",
    "spectral_entropy",
]

UNCHANGED = SHAPE + SPECTRAL

ALL_FEATURES = AMPLITUDE + UNCHANGED

CONFIGURATIONS = {
    "all_normalized": ALL_FEATURES,

    "without_mean": [
        "std",
        "rms",
        "peak_to_peak",
        "absolute_peak",
    ] + UNCHANGED,

    "without_peak_features": [
        "mean",
        "std",
        "rms",
    ] + UNCHANGED,

    "without_skewness_kurtosis": AMPLITUDE + [
        "crest_factor",
    ] + SPECTRAL,

    "without_spectral": AMPLITUDE + SHAPE,

    "shape_spectral_only": UNCHANGED,
}

EXPERIMENTS = [
    {
        "name": "K001_KA04_to_K002_KA15",
        "train": ["K001", "KA04"],
        "test": ["K002", "KA15"],
    },
    {
        "name": "K002_KA15_to_K001_KA04",
        "train": ["K002", "KA15"],
        "test": ["K001", "KA04"],
    },
]

RANDOM_STATE = 42


def load_data():

    data = pd.read_csv(INPUT_FILE)

    data = data[
        data["bearing_id"].isin(SPECIMENS)
        & data["condition"].isin(CLASSES)
    ].copy()

    if data.empty:
        raise ValueError("No eligible data found.")

    if data["recording_id"].isna().any():
        raise ValueError("Missing recording IDs.")

    if data[ALL_FEATURES].isna().any().any():
        raise ValueError("Missing feature values.")

    specimen_counts = (
        data.groupby("bearing_id")["recording_id"]
        .nunique()
    )

    print("Recordings per specimen:")
    print(specimen_counts.to_string())

    if not (specimen_counts == 20).all():
        raise ValueError(
            "Expected exactly 20 recordings per specimen."
        )

    recording_specimens = (
        data.groupby("recording_id")["bearing_id"]
        .nunique()
    )

    if (recording_specimens != 1).any():
        raise ValueError(
            "A recording is associated with multiple specimens."
        )

    references = (
        data.groupby("recording_id")["rms"]
        .median()
        .rename("recording_rms_reference")
    )

    if (references <= 0).any():
        raise ValueError("Invalid RMS reference.")

    data = data.join(
        references,
        on="recording_id",
        validate="many_to_one",
    )

    for feature in AMPLITUDE:
        data[feature] = (
            data[feature] / data["recording_rms_reference"]
        )

    if not np.isfinite(
        data[ALL_FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite feature values.")

    return data.reset_index(drop=True)


def recording_weights(recording_ids):

    counts = pd.Series(recording_ids).value_counts()

    return np.array([
        1.0 / counts[recording_id]
        for recording_id in recording_ids
    ])


def evaluate_recordings(frame, probabilities, classes):

    predictions = []

    for recording_id, indices in frame.groupby(
        "recording_id"
    ).groups.items():

        positions = frame.index.get_indexer(indices)

        group = frame.loc[indices]

        mean_probability = probabilities[
            positions
        ].mean(axis=0)

        predicted = classes[np.argmax(mean_probability)]

        predictions.append({
            "recording_id": recording_id,
            "bearing_id": group["bearing_id"].iloc[0],
            "true_condition": group["condition"].iloc[0],
            "predicted_condition": predicted,
        })

    predictions = pd.DataFrame(predictions)

    metrics = {
        "recordings": len(predictions),
        "accuracy": accuracy_score(
            predictions["true_condition"],
            predictions["predicted_condition"],
        ),
        "macro_f1": f1_score(
            predictions["true_condition"],
            predictions["predicted_condition"],
            labels=CLASSES,
            average="macro",
            zero_division=0,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            predictions["true_condition"],
            predictions["predicted_condition"],
        ),
    }

    return metrics, predictions


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()

    print("\n" + "=" * 85)
    print("TARGETED PADERBORN FEATURE ABLATION")
    print("=" * 85)

    print("Windows:", len(data))
    print("Recordings:", data["recording_id"].nunique())
    print("Configurations:", len(CONFIGURATIONS))

    all_results = []
    all_predictions = []

    for configuration, features in CONFIGURATIONS.items():

        print("\n" + "=" * 85)
        print("CONFIGURATION:", configuration)
        print("Feature count:", len(features))
        print("Features:", features)
        print("=" * 85)

        for experiment in EXPERIMENTS:

            train = data[
                data["bearing_id"].isin(experiment["train"])
            ].copy()

            test = data[
                data["bearing_id"].isin(experiment["test"])
            ].copy()

            if set(train["bearing_id"]) & set(test["bearing_id"]):
                raise RuntimeError("Specimen leakage detected.")

            if set(train["condition"]) != set(CLASSES):
                raise RuntimeError(
                    "Training data does not contain both classes."
                )

            if set(test["condition"]) != set(CLASSES):
                raise RuntimeError(
                    "Testing data does not contain both classes."
                )

            model = RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )

            model.fit(
                train[features].to_numpy(dtype=float),
                train["condition"].to_numpy(),
                sample_weight=recording_weights(
                    train["recording_id"].to_numpy()
                ),
            )

            probabilities = model.predict_proba(
                test[features].to_numpy(dtype=float)
            )

            metrics, predictions = evaluate_recordings(
                test,
                probabilities,
                model.classes_,
            )

            metrics.update({
                "configuration": configuration,
                "experiment": experiment["name"],
                "feature_count": len(features),
            })

            all_results.append(metrics)

            predictions["configuration"] = configuration
            predictions["experiment"] = experiment["name"]

            all_predictions.append(predictions)

            print(
                experiment["name"],
                "| accuracy:", round(metrics["accuracy"], 4),
                "| macro F1:", round(metrics["macro_f1"], 4),
                "| balanced accuracy:",
                round(metrics["balanced_accuracy"], 4),
            )

    results = pd.DataFrame(all_results)

    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    summary = (
        results.groupby("configuration")
        .agg(
            mean_recording_accuracy=("accuracy", "mean"),
            mean_macro_f1=("macro_f1", "mean"),
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            directions=("experiment", "nunique"),
        )
        .reset_index()
    )

    specimen_audit = (
        predictions.groupby(
            ["configuration", "bearing_id", "true_condition"]
        )
        .agg(
            recordings=("recording_id", "nunique"),
            correct=(
                "predicted_condition",
                lambda x: (
                    x == predictions.loc[
                        x.index, "true_condition"
                    ]
                ).sum(),
            ),
        )
        .reset_index()
    )

    print("\n" + "=" * 85)
    print("CONFIGURATION SUMMARY")
    print("=" * 85)

    print(summary.round(4).to_string(index=False))

    print("\n" + "=" * 85)
    print("SPECIMEN-LEVEL PREDICTION AUDIT")
    print("=" * 85)

    print(specimen_audit.to_string(index=False))

    results.to_csv(
        OUTPUT_DIR / "directional_metrics.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "configuration_summary.csv",
        index=False,
    )

    predictions.to_csv(
        OUTPUT_DIR / "recording_predictions.csv",
        index=False,
    )

    specimen_audit.to_csv(
        OUTPUT_DIR / "specimen_prediction_audit.csv",
        index=False,
    )

    print("\nSaved outputs:")

    for path in sorted(OUTPUT_DIR.glob("*.csv")):
        print(path)


if __name__ == "__main__":
    main()
