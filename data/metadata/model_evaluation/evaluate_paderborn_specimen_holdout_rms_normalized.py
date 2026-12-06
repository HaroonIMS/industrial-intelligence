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


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = Path(
    "data/processed/paderborn/"
    "paderborn_six_specimens_features.csv"
)

OUTPUT_DIR = Path(
    "data/metadata/model_evaluation/"
    "two_class_specimen_holdout_rms_normalized"
)

CLASSES = [
    "Normal",
    "Outer-race fault",
]

# These five features contain amplitude information.
AMPLITUDE_FEATURES = [
    "mean",
    "std",
    "rms",
    "peak_to_peak",
    "absolute_peak",
]

# These six features are retained without normalization.
UNCHANGED_FEATURES = [
    "skewness",
    "kurtosis",
    "crest_factor",
    "dominant_frequency",
    "spectral_centroid",
    "spectral_entropy",
]

FEATURES = AMPLITUDE_FEATURES + UNCHANGED_FEATURES

EXPERIMENTS = [
    {
        "name": "K001_KA04_to_K002_KA15",
        "train_specimens": ["K001", "KA04"],
        "test_specimens": ["K002", "KA15"],
    },
    {
        "name": "K002_KA15_to_K001_KA04",
        "train_specimens": ["K002", "KA15"],
        "test_specimens": ["K001", "KA04"],
    },
]

RANDOM_STATE = 42


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():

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
        raise ValueError(f"Missing columns: {missing}")

    data = data[
        data["bearing_id"].isin(
            ["K001", "K002", "KA04", "KA15"]
        )
    ].copy()

    data = data[
        data["condition"].isin(CLASSES)
    ].copy()

    if data.empty:
        raise ValueError("No eligible specimens found.")

    if data[required_columns].isna().any().any():
        raise ValueError("Missing values detected.")

    if not np.isfinite(
        data[FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError("Non-finite feature values detected.")

    consistency = data.groupby("recording_id").agg(
        specimens=("bearing_id", "nunique"),
        labels=("condition", "nunique"),
    )

    if (consistency["specimens"] != 1).any():
        raise ValueError("Recording maps to multiple specimens.")

    if (consistency["labels"] != 1).any():
        raise ValueError("Recording has inconsistent labels.")

    specimen_labels = {
        "K001": "Normal",
        "K002": "Normal",
        "KA04": "Outer-race fault",
        "KA15": "Outer-race fault",
    }

    for specimen, expected_label in specimen_labels.items():

        subset = data[data["bearing_id"] == specimen]

        if subset.empty:
            raise ValueError(f"Missing specimen: {specimen}")

        if subset["condition"].nunique() != 1:
            raise ValueError(
                f"Inconsistent class for {specimen}"
            )

        if subset["condition"].iloc[0] != expected_label:
            raise ValueError(
                f"Unexpected class for {specimen}"
            )

        recording_count = subset["recording_id"].nunique()

        if recording_count != 20:
            raise ValueError(
                f"{specimen} has {recording_count} recordings, "
                "expected 20."
            )

    return data.reset_index(drop=True)


# ============================================================
# RECORDING-LEVEL RMS NORMALIZATION
# ============================================================

def normalize_recordings(data):

    data = data.copy()

    # Each recording gets one reference:
    # the median RMS across its accepted windows.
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

    if not np.isfinite(
        references["median_recording_rms"].to_numpy()
    ).all():
        raise ValueError("Invalid recording RMS reference.")

    if (references["median_recording_rms"] <= 0).any():
        raise ValueError(
            "A recording has a zero or negative RMS reference."
        )

    # Attach each recording's reference to all its windows.
    reference_map = references.set_index(
        "recording_id"
    )["median_recording_rms"]

    data["recording_rms_reference"] = (
        data["recording_id"].map(reference_map)
    )

    if data["recording_rms_reference"].isna().any():
        raise RuntimeError("Some windows lack an RMS reference.")

    # Divide only the five amplitude-dependent features.
    for feature in AMPLITUDE_FEATURES:
        data[feature] = (
            data[feature] / data["recording_rms_reference"]
        )

    if not np.isfinite(
        data[FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite values after normalization."
        )

    # Save a transparent audit of the reference used.
    return data, references


# ============================================================
# EQUAL TOTAL WEIGHT PER TRAINING RECORDING
# ============================================================

def recording_weights(recording_ids):

    counts = pd.Series(recording_ids).value_counts()

    return np.array([
        1.0 / counts[recording_id]
        for recording_id in recording_ids
    ])


# ============================================================
# RECORDING-LEVEL AGGREGATION
# ============================================================

def aggregate_recordings(frame):

    probability_columns = [
        f"probability_{label}" for label in CLASSES
    ]

    rows = []

    for recording_id, group in frame.groupby("recording_id"):

        if group["true_condition"].nunique() != 1:
            raise RuntimeError(
                f"Inconsistent labels: {recording_id}"
            )

        if group["bearing_id"].nunique() != 1:
            raise RuntimeError(
                f"Inconsistent specimens: {recording_id}"
            )

        if group["experiment"].nunique() != 1:
            raise RuntimeError(
                f"Inconsistent experiment: {recording_id}"
            )

        mean_probabilities = group[
            probability_columns
        ].mean().to_numpy()

        rows.append({
            "experiment": group["experiment"].iloc[0],
            "recording_id": recording_id,
            "bearing_id": group["bearing_id"].iloc[0],
            "true_condition": group["true_condition"].iloc[0],
            "predicted_condition": CLASSES[
                np.argmax(mean_probabilities)
            ],
            "windows": len(group),
            "probability_Normal": mean_probabilities[0],
            "probability_Outer-race fault": mean_probabilities[1],
        })

    return pd.DataFrame(rows)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(true_labels, predicted_labels):

    return {
        "recordings": len(true_labels),
        "accuracy": accuracy_score(
            true_labels, predicted_labels
        ),
        "macro_f1": f1_score(
            true_labels,
            predicted_labels,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            true_labels, predicted_labels
        ),
    }


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PADERBORN SPECIMEN HOLDOUT: RECORDING RMS NORMALIZATION")
    print("=" * 80)

    print("\nNormalization method:")
    print("Reference: median window RMS within each recording")
    print("Normalized features:", AMPLITUDE_FEATURES)
    print("Unchanged features:", UNCHANGED_FEATURES)
    print(
        "Note: references use complete recordings and "
        "do not use fault labels."
    )

    data = load_data()

    print("\nOriginal dataset:")
    print("Windows:", len(data))
    print("Recordings:", data["recording_id"].nunique())
    print("Physical specimens:", data["bearing_id"].nunique())

    data, references = normalize_recordings(data)

    print("\nNormalization verification:")
    print("Reference values:", len(references))
    print(
        "Minimum reference RMS:",
        references["median_recording_rms"].min()
    )
    print(
        "Maximum reference RMS:",
        references["median_recording_rms"].max()
    )

    print("\nReference RMS by specimen:")
    print(
        references.groupby("bearing_id")[
            "median_recording_rms"
        ].agg(["count", "median", "min", "max"]).to_string()
    )

    all_window_results = []
    all_recording_results = []
    fold_summaries = []

    for experiment in EXPERIMENTS:

        name = experiment["name"]
        train_specimens = experiment["train_specimens"]
        test_specimens = experiment["test_specimens"]

        print("\n" + "=" * 80)
        print("EXPERIMENT:", name)
        print("=" * 80)

        train = data[
            data["bearing_id"].isin(train_specimens)
        ].copy()

        test = data[
            data["bearing_id"].isin(test_specimens)
        ].copy()

        if set(train["bearing_id"]) & set(test["bearing_id"]):
            raise RuntimeError(
                "Physical specimen leakage detected."
            )

        if set(train["condition"].unique()) != set(CLASSES):
            raise RuntimeError("Training data is missing a class.")

        if set(test["condition"].unique()) != set(CLASSES):
            raise RuntimeError("Testing data is missing a class.")

        X_train = train[FEATURES].to_numpy(dtype=float)
        y_train = train["condition"].to_numpy()

        X_test = test[FEATURES].to_numpy(dtype=float)
        y_test = test["condition"].to_numpy()

        train_recordings = train["recording_id"].nunique()
        test_recordings = test["recording_id"].nunique()

        print("\nTraining specimens:", train_specimens)
        print("Testing specimens:", test_specimens)
        print("Training recordings:", train_recordings)
        print("Testing recordings:", test_recordings)
        print("Training windows:", len(train))
        print("Testing windows:", len(test))

        model = RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        model.fit(
            X_train,
            y_train,
            sample_weight=recording_weights(
                train["recording_id"].to_numpy()
            ),
        )

        probabilities = model.predict_proba(X_test)

        class_indices = {
            label: list(model.classes_).index(label)
            for label in CLASSES
        }

        window_predictions = model.classes_[
            np.argmax(probabilities, axis=1)
        ]

        window_results = pd.DataFrame({
            "experiment": name,
            "recording_id": test["recording_id"].to_numpy(),
            "bearing_id": test["bearing_id"].to_numpy(),
            "true_condition": y_test,
            "predicted_condition": window_predictions,
        })

        for label in CLASSES:
            window_results[f"probability_{label}"] = (
                probabilities[:, class_indices[label]]
            )

        window_results["correct"] = (
            window_results["true_condition"]
            == window_results["predicted_condition"]
        )

        all_window_results.append(window_results)

        recording_frame = pd.DataFrame({
            "experiment": name,
            "recording_id": test["recording_id"].to_numpy(),
            "bearing_id": test["bearing_id"].to_numpy(),
            "true_condition": y_test,
            "probability_Normal": probabilities[
                :, class_indices["Normal"]
            ],
            "probability_Outer-race fault": probabilities[
                :, class_indices["Outer-race fault"]
            ],
        })

        recording_results = aggregate_recordings(
            recording_frame
        )

        recording_results["correct"] = (
            recording_results["true_condition"]
            == recording_results["predicted_condition"]
        )

        all_recording_results.append(recording_results)

        window_metrics = calculate_metrics(
            y_test,
            window_predictions,
        )

        recording_metrics = calculate_metrics(
            recording_results["true_condition"],
            recording_results["predicted_condition"],
        )

        print("\nWindow-level metrics (secondary):")
        for metric, value in window_metrics.items():
            print(
                f"{metric}: {value:.4f}"
                if isinstance(value, float)
                else f"{metric}: {value}"
            )

        print("\nRecording-level metrics (primary):")
        for metric, value in recording_metrics.items():
            print(
                f"{metric}: {value:.4f}"
                if isinstance(value, float)
                else f"{metric}: {value}"
            )

        print("\nPredictions by physical specimen:")
        print(
            recording_results.groupby(
                ["bearing_id", "true_condition", "predicted_condition"]
            ).size().to_string()
        )

        fold_summaries.append({
            "experiment": name,
            "training_specimens": ",".join(train_specimens),
            "testing_specimens": ",".join(test_specimens),
            "training_recordings": train_recordings,
            "testing_recordings": test_recordings,
            "training_windows": len(train),
            "testing_windows": len(test),
            "window_accuracy": window_metrics["accuracy"],
            "window_macro_f1": window_metrics["macro_f1"],
            "recording_accuracy": recording_metrics["accuracy"],
            "recording_macro_f1": recording_metrics["macro_f1"],
            "recording_balanced_accuracy": (
                recording_metrics["balanced_accuracy"]
            ),
        })

    # ========================================================
    # COMBINED OUT-OF-SPECIMEN RESULTS
    # ========================================================

    windows_df = pd.concat(
        all_window_results,
        ignore_index=True,
    )

    recordings_df = pd.concat(
        all_recording_results,
        ignore_index=True,
    )

    if recordings_df["recording_id"].duplicated().any():
        raise RuntimeError(
            "A recording received predictions more than once."
        )

    combined_metrics = calculate_metrics(
        recordings_df["true_condition"],
        recordings_df["predicted_condition"],
    )

    print("\n" + "=" * 80)
    print("COMBINED SPECIMEN-INDEPENDENT RECORDING RESULTS")
    print("=" * 80)

    for metric, value in combined_metrics.items():
        print(
            f"{metric}: {value:.4f}"
            if isinstance(value, float)
            else f"{metric}: {value}"
        )

    matrix = confusion_matrix(
        recordings_df["true_condition"],
        recordings_df["predicted_condition"],
        labels=CLASSES,
    )

    confusion_df = pd.DataFrame(
        matrix,
        index=[f"Actual {label}" for label in CLASSES],
        columns=[f"Predicted {label}" for label in CLASSES],
    )

    print("\nCombined recording-level confusion matrix:")
    print(confusion_df.to_string())

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    windows_df.to_csv(
        OUTPUT_DIR / "window_predictions.csv",
        index=False,
    )

    recordings_df.to_csv(
        OUTPUT_DIR / "recording_predictions.csv",
        index=False,
    )

    pd.DataFrame(fold_summaries).to_csv(
        OUTPUT_DIR / "experiment_metrics.csv",
        index=False,
    )

    confusion_df.to_csv(
        OUTPUT_DIR / "combined_confusion_matrix.csv"
    )

    pd.DataFrame([{
        "evaluation": "combined_specimen_independent_rms_normalized",
        **combined_metrics,
    }]).to_csv(
        OUTPUT_DIR / "combined_metrics.csv",
        index=False,
    )

    references.to_csv(
        OUTPUT_DIR / "normalization_reference.csv",
        index=False,
    )

    print("\nSaved outputs:")
    for path in sorted(OUTPUT_DIR.glob("*.csv")):
        print(path)


if __name__ == "__main__":
    main()
