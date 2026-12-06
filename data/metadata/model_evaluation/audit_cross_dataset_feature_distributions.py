from pathlib import Path

import numpy as np
import pandas as pd


PROCESSED = Path("data/processed")
OUTPUT = PROCESSED / "common_band" / "feature_group_experiment"

CLASSES = [
    "Normal",
    "Inner-race fault",
    "Outer-race fault",
]

FEATURES = [
    "rms",
    "std",
    "kurtosis",
    "crest_factor",
    "dominant_frequency_0_6k",
    "spectral_centroid_0_6k",
    "spectral_entropy_0_6k",
]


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

    merged = original.merge(
        spectral[
            [
                "recording_id",
                "window_number",
                "dominant_frequency_0_6k",
                "spectral_centroid_0_6k",
                "spectral_entropy_0_6k",
            ]
        ],
        on=["recording_id", "window_number"],
        how="inner",
        validate="one_to_one",
    )

    merged = merged[merged["condition"].isin(CLASSES)].copy()
    merged["dataset"] = dataset

    return merged


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("CROSS-DATASET FEATURE DISTRIBUTION AUDIT")
    print("=" * 72)

    data = pd.concat(
        [
            load_dataset("CWRU"),
            load_dataset("Paderborn"),
        ],
        ignore_index=True,
    )

    # First calculate one median per recording.
    # This prevents recordings with more windows from dominating.
    recording_medians = (
        data.groupby(
            ["dataset", "condition", "recording_id"]
        )[FEATURES]
        .median()
        .reset_index()
    )

    rows = []

    for feature in FEATURES:
        for condition in CLASSES:
            summaries = {}

            for dataset in ["CWRU", "Paderborn"]:
                values = recording_medians.loc[
                    (recording_medians["dataset"] == dataset)
                    & (recording_medians["condition"] == condition),
                    feature,
                ].dropna()

                summaries[dataset] = {
                    "count": len(values),
                    "median": values.median(),
                    "q25": values.quantile(0.25),
                    "q75": values.quantile(0.75),
                    "iqr": values.quantile(0.75) - values.quantile(0.25),
                }

            cwru = summaries["CWRU"]
            paderborn = summaries["Paderborn"]

            pooled_iqr = (cwru["iqr"] + paderborn["iqr"]) / 2

            if pooled_iqr > 0:
                shift_score = (
                    abs(cwru["median"] - paderborn["median"])
                    / pooled_iqr
                )
            else:
                shift_score = np.nan

            rows.append({
                "feature": feature,
                "condition": condition,
                "cwru_recordings": cwru["count"],
                "cwru_median": cwru["median"],
                "cwru_q25": cwru["q25"],
                "cwru_q75": cwru["q75"],
                "paderborn_recordings": paderborn["count"],
                "paderborn_median": paderborn["median"],
                "paderborn_q25": paderborn["q25"],
                "paderborn_q75": paderborn["q75"],
                "absolute_median_difference": abs(
                    cwru["median"] - paderborn["median"]
                ),
                "robust_shift_score": shift_score,
            })

    result = pd.DataFrame(rows)

    output_file = OUTPUT / "cross_dataset_feature_distributions.csv"
    result.to_csv(output_file, index=False)

    for feature in FEATURES:
        print(f"\n{'=' * 72}")
        print(f"FEATURE: {feature}")
        print(f"{'=' * 72}")

        subset = result[result["feature"] == feature]

        display = subset[
            [
                "condition",
                "cwru_recordings",
                "cwru_median",
                "cwru_q25",
                "cwru_q75",
                "paderborn_recordings",
                "paderborn_median",
                "paderborn_q25",
                "paderborn_q75",
                "robust_shift_score",
            ]
        ].copy()

        print(
            display.to_string(
                index=False,
                float_format=lambda value: f"{value:.5f}",
            )
        )

    print("\n" + "=" * 72)
    print("LARGEST DISTRIBUTION DIFFERENCES")
    print("=" * 72)

    ranked = result.sort_values(
        "robust_shift_score",
        ascending=False,
    )

    print(
        ranked[
            [
                "feature",
                "condition",
                "cwru_median",
                "paderborn_median",
                "robust_shift_score",
            ]
        ].head(15).to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    print(f"\nSaved audit: {output_file}")
    print("\nAUDIT COMPLETED")


if __name__ == "__main__":
    main()
