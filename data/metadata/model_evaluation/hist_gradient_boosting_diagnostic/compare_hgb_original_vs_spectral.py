from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)


ORIGINAL_FILE = Path(
    "data/processed/paderborn/"
    "paderborn_six_specimens_features.csv"
)

SPECTRAL_FILE = Path(
    "data/metadata/model_evaluation/"
    "hist_gradient_boosting_diagnostic/"
    "spectral_band_energy_features.csv"
)

OUTPUT_DIR = Path(
    "data/metadata/model_evaluation/"
    "hist_gradient_boosting_diagnostic/"
    "original_vs_spectral_comparison"
)

SPECIMENS = ["K001", "K002", "KA04", "KA15"]

CLASSES = ["Normal", "Outer-race fault"]

KEYS = [
    "bearing_id",
    "recording_id",
    "window_number",
]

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

ORIGINAL_FEATURES = AMPLITUDE + UNCHANGED

SPECTRAL_FEATURES = [
    "energy_0_2khz",
    "energy_2_4khz",
    "energy_4_7khz",
    "energy_7_10khz",
    "energy_10khz_to_nyquist",
]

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


def build_model():
    return HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.1,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )


def recording_weights(recording_ids):
    counts = pd.Series(recording_ids).value_counts()

    return np.array([
        1.0 / counts[recording_id]
        for recording_id in recording_ids
    ])


def load_and_validate_data():

    original = pd.read_csv(ORIGINAL_FILE)

    spectral = pd.read_csv(SPECTRAL_FILE)

    original = original[
        original["bearing_id"].isin(SPECIMENS)
        & original["condition"].isin(CLASSES)
    ].copy()

    if original.duplicated(KEYS).any():
        raise ValueError("Duplicate original window keys.")

    if spectral.duplicated(KEYS).any():
        raise ValueError("Duplicate spectral window keys.")

    # Verify exact one-to-one alignment before merging.
    alignment = original[KEYS].merge(
        spectral[KEYS],
        on=KEYS,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    counts = alignment["_merge"].value_counts()

    print("WINDOW ALIGNMENT:")
    print(counts.to_string())

    if not (alignment["_merge"] == "both").all():
        raise ValueError("Original and spectral windows do not match.")

    # Reproduce the original baseline's RMS normalization.
    references = (
        original.groupby("recording_id")["rms"]
        .median()
        .rename("recording_rms_reference")
    )

    if (references <= 0).any():
        raise ValueError("Invalid recording RMS reference.")

    original = original.join(
        references,
        on="recording_id",
        validate="many_to_one",
    )

    for feature in AMPLITUDE:
        original[feature] = (
            original[feature]
            / original["recording_rms_reference"]
        )

    # Attach spectral features using verified window keys.
    data = original.merge(
        spectral[KEYS + SPECTRAL_FEATURES],
        on=KEYS,
        how="inner",
        validate="one_to_one",
        sort=False,
    )

    all_features = ORIGINAL_FEATURES + SPECTRAL_FEATURES

    if data[all_features].isna().any().any():
        raise ValueError("Missing model feature values.")

    if not np.isfinite(
        data[all_features].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite model feature values.")

    # Verify spectral proportions still sum to one.
    band_sums = data[SPECTRAL_FEATURES].sum(axis=1)

    if not np.allclose(
        band_sums,
        1.0,
        atol=1e-10,
    ):
        raise ValueError("Spectral proportions do not sum to one.")

    if data["recording_id"].nunique() != 80:
        raise ValueError("Expected exactly 80 recordings.")

    if len(data) != 3497:
        raise ValueError("Expected exactly 3497 aligned windows.")

    return data.reset_index(drop=True)


def evaluate_recordings(frame, probabilities, classes):

    predictions = []

    for recording_id, group in frame.groupby(
        "recording_id",
        sort=False,
    ):

        positions = frame.index.get_indexer(group.index)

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

    data = load_and_validate_data()

    print("\n" + "=" * 90)
    print("HISTGRADIENTBOOSTING: ORIGINAL VS SPECTRAL FEATURES")
    print("=" * 90)

    print("Aligned windows:", len(data))
    print("Recordings:", data["recording_id"].nunique())
    print("Specimens:", sorted(data["bearing_id"].unique()))

    configurations = {
        "original_11_features": ORIGINAL_FEATURES,
        "spectral_5_features": SPECTRAL_FEATURES,
    }

    all_results = []
    all_predictions = []

    for configuration_name, features in configurations.items():

        print("\n" + "=" * 90)
        print("CONFIGURATION:", configuration_name)
        print("Feature count:", len(features))
        print("=" * 90)

        for experiment in EXPERIMENTS:

            train = data[
                data["bearing_id"].isin(experiment["train"])
            ].copy().reset_index(drop=True)

            test = data[
                data["bearing_id"].isin(experiment["test"])
            ].copy().reset_index(drop=True)

            if set(train["bearing_id"]) & set(test["bearing_id"]):
                raise RuntimeError("Specimen leakage detected.")

            if set(train["condition"]) != set(CLASSES):
                raise RuntimeError("Missing training class.")

            if set(test["condition"]) != set(CLASSES):
                raise RuntimeError("Missing test class.")

            model = build_model()

            weights = recording_weights(
                train["recording_id"].to_numpy()
            )

            model.fit(
                train[features].to_numpy(dtype=float),
                train["condition"].to_numpy(),
                sample_weight=weights,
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
                "configuration": configuration_name,
                "experiment": experiment["name"],
                "feature_count": len(features),
            })

            all_results.append(metrics)

            predictions["configuration"] = configuration_name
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
            mean_accuracy=("accuracy", "mean"),
            mean_macro_f1=("macro_f1", "mean"),
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            directions=("experiment", "nunique"),
        )
        .reset_index()
    )

    specimen_audit = (
        predictions.groupby(
            ["configuration", "experiment", "bearing_id", "true_condition"]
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

    print("\n" + "=" * 90)
    print("COMPARISON SUMMARY")
    print("=" * 90)

    print(summary.round(4).to_string(index=False))

    print("\n" + "=" * 90)
    print("DIRECTIONAL METRICS")
    print("=" * 90)

    print(
        results[
            [
                "configuration",
                "experiment",
                "recordings",
                "accuracy",
                "macro_f1",
                "balanced_accuracy",
            ]
        ].round(4).to_string(index=False)
    )

    print("\n" + "=" * 90)
    print("SPECIMEN-LEVEL AUDIT")
    print("=" * 90)

    print(specimen_audit.to_string(index=False))

    results.to_csv(
        OUTPUT_DIR / "directional_metrics.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "comparison_summary.csv",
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

    print("\nSaved comparison outputs to:")
    print(OUTPUT_DIR)

    print("\nComparison completed successfully.")


if __name__ == "__main__":
    main()
