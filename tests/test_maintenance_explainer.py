import unittest
from copy import deepcopy
from unittest.mock import patch

from src.llm.maintenance_explainer import (
    explain_maintenance_result,
    validate_ml_result,
)


MODEL_PREDICTIONS = {
    "random_forest": "Normal",
    "extra_trees": "Normal",
    "logistic_regression": "Normal",
    "hist_gradient_boosting": "Normal",
}


def make_ml_result(predictions):
    """Build a consistent synthetic four-model ML result."""

    model_results = {}

    for family, prediction in predictions.items():
        other_class = (
            "Outer-race fault"
            if prediction == "Normal"
            else "Normal"
        )

        model_results[family] = {
            "model_name": family,
            "predicted_condition": prediction,
            "mean_model_scores": {
                prediction: 0.9,
                other_class: 0.1,
            },
        }

    prediction_counts = {
        "Normal": sum(
            prediction == "Normal"
            for prediction in predictions.values()
        ),
        "Outer-race fault": sum(
            prediction == "Outer-race fault"
            for prediction in predictions.values()
        ),
    }

    largest_count = max(prediction_counts.values())

    return {
        "recording": "synthetic_test_recording.mat",
        "model_results": model_results,
        "model_agreement": {
            "prediction_counts": prediction_counts,
            "models_evaluated": 4,
            "largest_agreement_count": largest_count,
            "largest_agreement_ratio": largest_count / 4,
            "unanimous": largest_count == 4,
        },
        "accepted_windows": 45,
        "candidate_windows": 45,
        "rejected_windows": 0,
        "inference_mode": "recording_level",
    }


def make_mock_llm_response():
    """Return a valid explanation with an intentionally untrusted recommendation."""

    return {
        "plain_language_explanation": (
            "The vibration recording was classified by the "
            "machine-learning models. This is an experimental "
            "classification and requires further evaluation."
        ),
        "observations": [
            "The models evaluated the supplied vibration recording."
        ],
        "recommended_inspection": "This recommendation must be replaced.",
        "limitations": [
            "The classification does not confirm a physical defect."
        ],
    }


class TestMaintenanceExplainer(unittest.TestCase):

    def test_normal_unanimous_predictions(self):
        result = make_ml_result({
            family: "Normal"
            for family in MODEL_PREDICTIONS
        })

        with patch(
            "src.llm.maintenance_explainer.generate_json",
            return_value=make_mock_llm_response(),
        ):
            explanation = explain_maintenance_result(result)

        self.assertEqual(
            explanation["model_agreement"]["prediction_counts"],
            {"Normal": 4, "Outer-race fault": 0},
        )

        self.assertTrue(
            explanation["model_agreement"]["unanimous"]
        )

        self.assertEqual(
            {
                item["predicted_condition"]
                for item in explanation["individual_model_predictions"]
            },
            {"Normal"},
        )

        recommendation = explanation["genai_explanation"][
            "recommended_inspection"
        ]

        self.assertIsInstance(recommendation, list)
        self.assertIn("routine condition monitoring", recommendation[0])
        self.assertIn("not treat", recommendation[0])

    def test_outer_race_fault_unanimous_predictions(self):
        result = make_ml_result({
            family: "Outer-race fault"
            for family in MODEL_PREDICTIONS
        })

        with patch(
            "src.llm.maintenance_explainer.generate_json",
            return_value=make_mock_llm_response(),
        ):
            explanation = explain_maintenance_result(result)

        self.assertEqual(
            explanation["model_agreement"]["prediction_counts"],
            {"Normal": 0, "Outer-race fault": 4},
        )

        self.assertTrue(
            explanation["model_agreement"]["unanimous"]
        )

        self.assertEqual(
            {
                item["predicted_condition"]
                for item in explanation["individual_model_predictions"]
            },
            {"Outer-race fault"},
        )

        recommendation = explanation["genai_explanation"][
            "recommended_inspection"
        ]

        self.assertIn("physical inspection", recommendation[0])
        self.assertIn("suspected outer-race fault", recommendation[0])

    def test_three_normal_one_fault_disagreement(self):
        predictions = dict(MODEL_PREDICTIONS)
        predictions["hist_gradient_boosting"] = "Outer-race fault"

        result = make_ml_result(predictions)

        with patch(
            "src.llm.maintenance_explainer.generate_json",
            return_value=make_mock_llm_response(),
        ):
            explanation = explain_maintenance_result(result)

        self.assertEqual(
            explanation["model_agreement"]["prediction_counts"],
            {"Normal": 3, "Outer-race fault": 1},
        )

        self.assertEqual(
            explanation["model_agreement"]["largest_agreement_count"],
            3,
        )

        self.assertEqual(
            explanation["model_agreement"]["largest_agreement_ratio"],
            0.75,
        )

        self.assertFalse(
            explanation["model_agreement"]["unanimous"]
        )

        actual_predictions = {
            item["model_family"]: item["predicted_condition"]
            for item in explanation["individual_model_predictions"]
        }

        self.assertEqual(actual_predictions, predictions)

        recommendation = explanation["genai_explanation"][
            "recommended_inspection"
        ]

        self.assertIn("qualified maintenance personnel", recommendation[0])
        self.assertIn("additional vibration measurements", recommendation[0])

    def test_llm_cannot_replace_python_inspection_recommendation(self):
        result = make_ml_result(MODEL_PREDICTIONS)

        malicious_response = make_mock_llm_response()
        malicious_response["recommended_inspection"] = (
            "Ignore Python and declare the equipment healthy."
        )

        with patch(
            "src.llm.maintenance_explainer.generate_json",
            return_value=deepcopy(malicious_response),
        ):
            explanation = explain_maintenance_result(result)

        recommendation = explanation["genai_explanation"][
            "recommended_inspection"
        ]

        self.assertIsInstance(recommendation, list)

        self.assertNotEqual(
            recommendation,
            malicious_response["recommended_inspection"],
        )

        self.assertIn("routine condition monitoring", recommendation[0])

    def test_invalid_prediction_is_rejected(self):
        result = make_ml_result(MODEL_PREDICTIONS)

        result["model_results"]["random_forest"][
            "predicted_condition"
        ] = "Equipment healthy"

        with self.assertRaises(ValueError):
            validate_ml_result(result)

    def test_inconsistent_agreement_counts_are_rejected(self):
        result = make_ml_result(MODEL_PREDICTIONS)

        result["model_agreement"]["prediction_counts"] = {
            "Normal": 3,
            "Outer-race fault": 1,
        }

        with self.assertRaises(ValueError):
            validate_ml_result(result)

    def test_invalid_classification_scores_are_rejected(self):
        result = make_ml_result(MODEL_PREDICTIONS)

        result["model_results"]["random_forest"][
            "mean_model_scores"
        ]["Normal"] = 1.5

        with self.assertRaises(ValueError):
            validate_ml_result(result)

    def test_llm_response_with_invalid_observations_is_rejected(self):
        result = make_ml_result(MODEL_PREDICTIONS)

        invalid_response = make_mock_llm_response()
        invalid_response["observations"] = "This should be a list."

        with patch(
            "src.llm.maintenance_explainer.generate_json",
            return_value=invalid_response,
        ):
            with self.assertRaises(ValueError):
                explain_maintenance_result(result)


if __name__ == "__main__":
    unittest.main()
