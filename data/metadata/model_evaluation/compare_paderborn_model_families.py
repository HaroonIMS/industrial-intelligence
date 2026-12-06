from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
)

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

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
    "model_family_comparison"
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

    if data[FEATURES].isna().any().any():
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
        data[FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite feature values.")

    return data.reset_index(drop=True)


def recording_weights(recording_ids):

    counts = pd.Series(recording_ids).value_counts()

    return np.array([
        1.0 / counts[recording_id]
        for recording_id in recording_ids
    ])


def build_models():

    return {
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "extra_trees": ExtraTreesClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=150,
            learning_rate=0.1,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),

        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                class_weight="balanced",
                max_iter=3000,
                random_state=RANDOM_STATE,
            )),
        ]),
    }


def recording_metrics(frame, probabilities, classes):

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

    print("=" * 85)
    print("PADERBORN MODEL FAMILY COMPARISON")
    print("=" * 85)

    print("Windows:", len(data))
    print("Recordings:", data["recording_id"].nunique())
    print("Features:", len(FEATURES))

    all_results = []
    all_predictions = []

    for model_name, model_template in build_models().items():

        print("\n" + "=" * 85)
        print("MODEL:", model_name)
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
                raise RuntimeError("Missing training class.")

            if set(test["condition"]) != set(CLASSES):
                raise RuntimeError("Missing test class.")

            # Build a fresh model for each experiment.
            model = build_models()[model_name]

            weights = recording_weights(
                train["recording_id"].to_numpy()
            )

            if model_name == "logistic_regression":
                model.fit(
                    train[FEATURES].to_numpy(dtype=float),
                    train["condition"].to_numpy(),
                    classifier__sample_weight=weights,
                )
            else:
                model.fit(
                    train[FEATURES].to_numpy(dtype=float),
                    train["condition"].to_numpy(),
                    sample_weight=weights,
                )

            probabilities = model.predict_proba(
                test[FEATURES].to_numpy(dtype=float)
            )

            classes = (
                model.named_steps["classifier"].classes_
                if model_name == "logistic_regression"
                else model.classes_
            )

            metrics, predictions = recording_metrics(
                test,
                probabilities,
                classes,
            )

            metrics.update({
                "model": model_name,
                "experiment": experiment["name"],
                "feature_count": len(FEATURES),
            })

            all_results.append(metrics)

            predictions["model"] = model_name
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
        results.groupby("model")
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
            ["model", "bearing_id", "true_condition"]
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
    print("MODEL COMPARISON SUMMARY")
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
        OUTPUT_DIR / "model_summary.csv",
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
