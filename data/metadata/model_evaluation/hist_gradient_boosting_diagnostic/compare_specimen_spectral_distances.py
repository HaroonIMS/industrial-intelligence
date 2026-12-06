from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon


BASE = Path(
    "data/metadata/model_evaluation/"
    "hist_gradient_boosting_diagnostic"
)

DATASETS = {
    "five_band": (
        BASE / "spectral_band_energy_features.csv",
        [
            "energy_0_2khz",
            "energy_2_4khz",
            "energy_4_7khz",
            "energy_7_10khz",
            "energy_10khz_to_nyquist",
        ],
    ),
    "fine_band": (
        BASE / "fine_spectral_band_features.csv",
        [
            "energy_0_1000hz",
            "energy_1000_2000hz",
            "energy_2000_3000hz",
            "energy_3000_4000hz",
            "energy_4000_5000hz",
            "energy_5000_6000hz",
            "energy_6000_7000hz",
            "energy_7000_8000hz",
            "energy_8000_9000hz",
            "energy_9000_10000hz",
            "energy_10khz_to_nyquist",
        ],
    ),
}

SPECIMENS = ["K001", "K002", "KA04", "KA15"]


def normalize_distribution(values):
    values = np.asarray(values, dtype=float)

    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid spectral distribution.")

    total = values.sum()

    if total <= 0:
        raise ValueError("Spectral distribution has zero total.")

    return values / total


def distance(a, b):
    return float(jensenshannon(a, b, base=2))


def analyze_dataset(name, path, features):
    print("\n" + "=" * 95)
    print(f"DATASET: {name}")
    print("=" * 95)

    df = pd.read_csv(path)

    required = ["bearing_id", "recording_id"] + features
    missing = [column for column in required if column not in df.columns]

    if missing:
        raise SystemExit(f"Missing columns: {missing}")

    df = df[df["bearing_id"].isin(SPECIMENS)].copy()

    recording_data = (
        df.groupby(["bearing_id", "recording_id"])[features]
        .median()
        .reset_index()
    )

    recording_data[features] = recording_data[features].apply(
        lambda column: column
    )

    distributions = {}

    for specimen in SPECIMENS:
        subset = recording_data[
            recording_data["bearing_id"] == specimen
        ]

        if len(subset) != 20:
            raise ValueError(
                f"{specimen}: expected 20 recordings, found {len(subset)}"
            )

        distributions[specimen] = np.vstack([
            normalize_distribution(row)
            for row in subset[features].to_numpy()
        ])

    print("Recording counts:")
    for specimen in SPECIMENS:
        print(f"  {specimen}: {len(distributions[specimen])}")

    # One representative distribution per specimen.
    centroids = {
        specimen: normalize_distribution(
            np.median(distributions[specimen], axis=0)
        )
        for specimen in SPECIMENS
    }

    print("\nPAIRWISE SPECIMEN-CENTROID DISTANCES")
    print("Jensen-Shannon distance (0 = identical, 1 = maximally different)")

    matrix = pd.DataFrame(
        index=SPECIMENS,
        columns=SPECIMENS,
        dtype=float,
    )

    for a in SPECIMENS:
        for b in SPECIMENS:
            matrix.loc[a, b] = distance(
                centroids[a],
                centroids[b],
            )

    print(matrix.to_string(float_format=lambda x: f"{x:.5f}"))

    print("\nCROSS-SPECIMEN RECORDING DISTANCES")
    print("Median, minimum and maximum across all recording pairs")

    cross_results = []

    for a, b in combinations(SPECIMENS, 2):
        values = [
            distance(x, y)
            for x in distributions[a]
            for y in distributions[b]
        ]

        result = {
            "specimen_a": a,
            "specimen_b": b,
            "median_distance": np.median(values),
            "min_distance": np.min(values),
            "max_distance": np.max(values),
        }

        cross_results.append(result)

        print(
            f"{a:5s} vs {b:5s} | "
            f"median={result['median_distance']:.5f} "
            f"min={result['min_distance']:.5f} "
            f"max={result['max_distance']:.5f}"
        )

    print("\nWITHIN-SPECIMEN RECORDING DISTANCES")
    print("Median distance between different recordings of the same specimen")

    within_results = []

    for specimen in SPECIMENS:
        values = [
            distance(distributions[specimen][i], distributions[specimen][j])
            for i, j in combinations(range(20), 2)
        ]

        result = {
            "specimen": specimen,
            "median_distance": np.median(values),
            "min_distance": np.min(values),
            "max_distance": np.max(values),
        }

        within_results.append(result)

        print(
            f"{specimen:5s} | "
            f"median={result['median_distance']:.5f} "
            f"min={result['min_distance']:.5f} "
            f"max={result['max_distance']:.5f}"
        )

    return matrix, cross_results, within_results


all_cross = []
all_within = []

for name, (path, features) in DATASETS.items():
    matrix, cross, within = analyze_dataset(name, path, features)

    all_cross.extend([
        {"representation": name, **row}
        for row in cross
    ])

    all_within.extend([
        {"representation": name, **row}
        for row in within
    ])

pd.DataFrame(all_cross).to_csv(
    BASE / "specimen_cross_spectral_distances.csv",
    index=False,
)

pd.DataFrame(all_within).to_csv(
    BASE / "specimen_within_spectral_distances.csv",
    index=False,
)

print("\n" + "=" * 95)
print("SPECTRAL DISTANCE ANALYSIS COMPLETED")
print("Saved:")
print("  specimen_cross_spectral_distances.csv")
print("  specimen_within_spectral_distances.csv")
