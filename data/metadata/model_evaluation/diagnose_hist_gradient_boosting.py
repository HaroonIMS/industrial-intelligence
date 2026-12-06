from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier


INPUT_FILE = Path(
    "data/processed/paderborn/"
    "paderborn_six_specimens_features.csv"
)

OUTPUT_DIR = Path(
    "data/metadata/model_evaluation/"
    "hist_gradient_boosting_diagnostic"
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

UNCHANGED = [
    "skewness",
    "kurtosis",
    "crest_factor",
    "dominant_frequency",
    "spectral_centroid",
    "spectral_entropy",
]

FEATURES = AMPLITUDE + UNCHANGED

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


def load_data():

    data = pd.read_csv(INPUT_FILE)

    data = data[
        data["bearing_id"].isin(SPECIMENS)
        & data["condition"].isin(CLASSES)
    ].copy()

    references = (
        data.groupby("recording_id")["rms"]
        .median()
    )

    data["recording_rms_reference"] = (
        data["recording_id"].map(references)
    )

    for feature in AMPLITUDE:
        data[feature] = (
            data[feature] / data["recording_rms_reference"]
        )

    if not np.isfinite(data[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite feature values.")

    return data.reset_index(drop=True)


def recording_weights(recording_ids):

    counts = pd.Series(recording_ids).value_counts()

    return np.array([
        1.0 / counts[recording_id]
        for recording_id in recording_ids
    ])


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_data()

    all_predictions = []

    for experiment in EXPERIMENTS:

        print("\n" + "=" * 80)
        print("EXPERIMENT:", experiment["name"])
        print("=" * 80)

        train = data[
            data["bearing_id"].isin(experiment["train"])
        ].copy()

        test = data[
            data["bearing_id"].isin(experiment["test"])
        ].copy()

        model = HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.1,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=42,
        )

        weights = recording_weights(
            train["recording_id"].to_numpy()
        )

        model.fit(
            train[FEATURES].to_numpy(dtype=float),
            train["condition"].to_numpy(),
            sample_weight=weights,
        )

        window_probabilities = model.predict_proba(
            test[FEATURES].to_numpy(dtype=float)
        )

        classes = model.classes_

        probability_columns = {
            f"window_probability_{condition}":
                window_probabilities[:, index]
            for index, condition in enumerate(classes)
        }

        test = test.reset_index(drop=True)

        for column, values in probability_columns.items():
            test[column] = values

        records = []

        for recording_id, group in test.groupby("recording_id"):

            mean_probabilities = {
                condition: group[
                    f"window_probability_{condition}"
                ].mean()
                for condition in classes
            }

            predicted = max(
                mean_probabilities,
                key=mean_probabilities.get,
            )

            record = {
                "recording_id": recording_id,
                "bearing_id": group["bearing_id"].iloc[0],
                "true_condition": group["condition"].iloc[0],
                "predicted_condition": predicted,
                "experiment": experiment["name"],
            }

            for condition, probability in mean_probabilities.items():
                record[f"mean_probability_{condition}"] = probability

            records.append(record)

        predictions = pd.DataFrame(records)

        print("\nRecording-level probability summary:")

        print(
            predictions.groupby(
                ["bearing_id", "true_condition"]
            )[
                [
                    "mean_probability_Normal",
                    "mean_probability_Outer-race fault",
                ]
            ].agg(["mean", "min", "max"]).round(4).to_string()
        )

        print("\nPredictions:")
        print(
            predictions[
                [
                    "bearing_id",
                    "true_condition",
                    "predicted_condition",
                    "mean_probability_Normal",
                    "mean_probability_Outer-race fault",
                ]
            ].to_string(index=False)
        )

        all_predictions.append(predictions)

    result = pd.concat(all_predictions, ignore_index=True)

    output_file = OUTPUT_DIR / "recording_probabilities.csv"

    result.to_csv(output_file, index=False)

    print("\n" + "=" * 80)
    print("DIAGNOSTIC COMPLETE")
    print("=" * 80)
    print("Saved:", output_file)
    print("Total recordings:", len(result))


if __name__ == "__main__":
    main()
