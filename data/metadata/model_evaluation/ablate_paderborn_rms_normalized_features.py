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
    "rms_normalized_feature_ablation"
)

CLASSES = ["Normal", "Outer-race fault"]

AMPLITUDE = [
    "mean",
    "std",
    "rms",
    "peak_to_peak",
    "absolute_peak",
]

UNCHANGED = [
    "skewness",
    "kurtosis",
    "crest_factor",
    "dominant_frequency",
    "spectral_centroid",
    "spectral_entropy",
]

CONFIGURATIONS = {
    "all_11_normalized": AMPLITUDE + UNCHANGED,

    "amplitude_only": AMPLITUDE,

    "shape_spectral_only": UNCHANGED,

    "normalized_amplitude_without_std_rms": [
        "mean",
        "peak_to_peak",
        "absolute_peak",
    ] + UNCHANGED,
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
        data["bearing_id"].isin(
            ["K001", "K002", "KA04", "KA15"]
        )
        & data["condition"].isin(CLASSES)
    ].copy()

    if data.empty:
        raise ValueError("No eligible data found.")

    if data["recording_id"].isna().any():
        raise ValueError("Missing recording IDs.")

    if data[AMPLITUDE + UNCHANGED].isna().any().any():
        raise ValueError("Missing feature values.")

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
        data[AMPLITUDE + UNCHANGED].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite normalized features.")

    return data.reset_index(drop=True)


def recording_weights(recording_ids):

    counts = pd.Series(recording_ids).value_counts()

    return np.array([
        1.0 / counts[recording_id]
        for recording_id in recording_ids
    ])


def recording_metrics(frame, probabilities, classes):

    results = []

    for recording_id, indices in frame.groupby(
        "recording_id"
    ).groups.items():

        positions = frame.index.get_indexer(indices)

        group = frame.loc[indices]

        mean_probability = probabilities[
            positions
        ].mean(axis=0)

        predicted = classes[np.argmax(mean_probability)]

        results.append({
            "recording_id": recording_id,
            "bearing_id": group["bearing_id"].iloc[0],
            "true_condition": group["condition"].iloc[0],
            "predicted_condition": predicted,
        })

    results = pd.DataFrame(results)

    y_true = results["true_condition"]
    y_pred = results["predicted_condition"]

    metrics = {
        "recordings": len(results),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
    }

    return metrics, results


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()

    print("=" * 85)
    print("PADERBORN RMS-NORMALIZED FEATURE ABLATION")
    print("=" * 85)

    print("Windows:", len(data))
    print("Recordings:", data["recording_id"].nunique())
    print("Features/configurations:", len(CONFIGURATIONS))

    all_results = []
    all_predictions = []

    for configuration, features in CONFIGURATIONS.items():

        print("\n" + "=" * 85)
        print("FEATURE CONFIGURATION:", configuration)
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

            metrics, predictions = recording_metrics(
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

    print("\n" + "=" * 85)
    print("ABLATION SUMMARY")
    print("=" * 85)

    print(summary.round(4).to_string(index=False))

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

    print("\nSaved outputs:")
    for path in sorted(OUTPUT_DIR.glob("*.csv")):
        print(path)


if __name__ == "__main__":
    main()
