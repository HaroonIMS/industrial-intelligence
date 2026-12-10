import unittest
from copy import deepcopy
from unittest.mock import patch

from src.llm.maintenance_explainer import (
    explain_maintenance_result,
    validate_explanation,
    validate_ml_result,
    REQUIRED_KEYS,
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
        "limitations": [
            "The classification does not confirm a physical defect."
        ],
    }


class TestMaintenanceExplainer(unittest.TestCase):

    def test_validator_rejects_affirmative_confirmed_fault_claim(self):
        response = make_mock_llm_response()
        response["plain_language_explanation"] = (
            "The recording demonstrates a confirmed fault."
        )

        with self.assertRaisesRegex(
            ValueError,
            "Unsupported engineering claim detected: confirmed fault",
        ):
            validate_explanation(response, unanimous=True)

    def test_validator_accepts_explicitly_negated_confirmed_fault_claim(self):
        response = make_mock_llm_response()
        response["plain_language_explanation"] = (
            "This classification is not a confirmed fault."
        )

        validated = validate_explanation(
            response,
            unanimous=True,
        )

        self.assertEqual(
            validated["plain_language_explanation"],
            response["plain_language_explanation"],
        )


    def test_validator_rejects_cannot_rule_out_confirmed_fault(self):
        response = make_mock_llm_response()
        response["plain_language_explanation"] = (
            "The available evidence cannot rule out a confirmed fault."
        )

        with self.assertRaisesRegex(
            ValueError,
            "Unsupported engineering claim detected: confirmed fault",
        ):
            validate_explanation(response, unanimous=True)

    def test_validator_rejects_ambiguous_negation_of_confirmed_fault(self):
        response = make_mock_llm_response()
        response["plain_language_explanation"] = (
            "This is not necessarily a confirmed fault."
        )

        with self.assertRaisesRegex(
            ValueError,
            "Unsupported engineering claim detected: confirmed fault",
        ):
            validate_explanation(response, unanimous=True)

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
            with self.assertRaisesRegex(
                ValueError,
                "unexpected or missing fields",
            ):
                explain_maintenance_result(result)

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


    def test_unanimous_explanation_accepts_accurate_agreement(self):
        result = make_ml_result({
            family: "Outer-race fault"
            for family in MODEL_PREDICTIONS
        })

        response = make_mock_llm_response()
        response["plain_language_explanation"] = (
            "All four models returned the same Outer-race fault "
            "classification. This does not confirm a physical defect."
        )
        response["observations"] = [
            "The four models returned the same classification."
        ]

        with patch(
            "src.llm.maintenance_explainer.generate_json",
            return_value=response,
        ):
            explanation = explain_maintenance_result(result)

        self.assertTrue(explanation["model_agreement"]["unanimous"])

    def test_unanimous_explanation_rejects_disagreement_claim(self):
        result = make_ml_result(MODEL_PREDICTIONS)

        response = make_mock_llm_response()
        response["plain_language_explanation"] = (
            "The models disagree about the recording."
        )

        with patch(
            "src.llm.maintenance_explainer.generate_json",
            return_value=response,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "contradicts Python's model-agreement result",
            ):
                explain_maintenance_result(result)

    def test_disagreement_explanation_accepts_accurate_result(self):
        predictions = dict(MODEL_PREDICTIONS)
        predictions["hist_gradient_boosting"] = "Outer-race fault"
        result = make_ml_result(predictions)

        response = make_mock_llm_response()
        response["plain_language_explanation"] = (
            "The models returned different classifications. "
            "This experimental result does not confirm a physical defect."
        )
        response["observations"] = [
            "The models do not all agree on the classification."
        ]

        with patch(
            "src.llm.maintenance_explainer.generate_json",
            return_value=response,
        ):
            explanation = explain_maintenance_result(result)

        self.assertFalse(explanation["model_agreement"]["unanimous"])

    def test_disagreement_explanation_rejects_unanimity_claim(self):
        predictions = dict(MODEL_PREDICTIONS)
        predictions["hist_gradient_boosting"] = "Outer-race fault"
        result = make_ml_result(predictions)

        response = make_mock_llm_response()
        response["plain_language_explanation"] = (
            "The models returned the same classification."
        )

        with patch(
            "src.llm.maintenance_explainer.generate_json",
            return_value=response,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "contradicts Python's model-agreement result",
            ):
                explain_maintenance_result(result)

    def test_explanation_rejects_misleading_prediction_source_claim(self):
        result = make_ml_result(MODEL_PREDICTIONS)

        response = make_mock_llm_response()
        response["plain_language_explanation"] = (
            "The classification is not based on individual predictions."
        )

        with patch(
            "src.llm.maintenance_explainer.generate_json",
            return_value=response,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "misrepresents the source of model agreement",
            ):
                explain_maintenance_result(result)


    def test_misleading_prediction_source_triggers_corrective_retry(self):
        result = make_ml_result(MODEL_PREDICTIONS)

        invalid_response = make_mock_llm_response()
        invalid_response["plain_language_explanation"] = (
            "The classification is not based on individual predictions."
        )

        valid_response = make_mock_llm_response()
        valid_response["plain_language_explanation"] = (
            "The four models independently evaluated the same "
            "recording and returned the same classification. "
            "This does not confirm a physical defect."
        )

        with patch(
            "src.llm.maintenance_explainer.generate_json",
            side_effect=[
                invalid_response,
                valid_response,
            ],
        ) as mock_generate:
            explanation = explain_maintenance_result(result)

        self.assertEqual(mock_generate.call_count, 2)

        retry_prompt = mock_generate.call_args_list[1].kwargs["prompt"]

        self.assertIn(
            "agreement is calculated from the four individual model",
            retry_prompt,
        )

        self.assertIn(
            "Never say that the classification or agreement is not based",
            retry_prompt,
        )

        self.assertEqual(
            explanation["genai_explanation"]["plain_language_explanation"],
            valid_response["plain_language_explanation"],
        )

    def test_persistent_unsupported_claim_uses_validated_python_fallback(self):
        result = make_ml_result(MODEL_PREDICTIONS)

        invalid_response = make_mock_llm_response()
        invalid_response["plain_language_explanation"] = (
            "The recording demonstrates a confirmed fault."
        )

        with patch(
            "src.llm.maintenance_explainer.generate_json",
            return_value=invalid_response,
        ) as mock_generate:
            explanation = explain_maintenance_result(result)

        self.assertEqual(mock_generate.call_count, 2)
        self.assertEqual(
            explanation["explanation_provider"],
            "Deterministic Python fallback",
        )

        fallback = explanation["genai_explanation"]

        self.assertIn(
            "All four models returned the same classification",
            fallback["plain_language_explanation"],
        )
        self.assertTrue(fallback["recommended_inspection"])
        self.assertTrue(fallback["observations"])
        self.assertTrue(fallback["limitations"])

        # The fallback itself must pass the same engineering validator.
        validate_explanation(
            {
                key: fallback[key]
                for key in REQUIRED_KEYS
            },
            unanimous=True,
        )

    def test_invalid_limitation_list_triggers_one_retry(self):
        result = make_ml_result(MODEL_PREDICTIONS)

        invalid_response = make_mock_llm_response()
        invalid_response["limitations"] = []

        valid_response = make_mock_llm_response()

        with patch(
            "src.llm.maintenance_explainer.generate_json",
            side_effect=[
                invalid_response,
                valid_response,
            ],
        ) as mock_generate:
            explanation = explain_maintenance_result(result)

        self.assertEqual(mock_generate.call_count, 2)

        self.assertEqual(
            explanation["genai_explanation"]["limitations"],
            valid_response["limitations"],
        )

    def test_invalid_limitation_list_after_retry_is_rejected(self):
        result = make_ml_result(MODEL_PREDICTIONS)

        invalid_response = make_mock_llm_response()
        invalid_response["limitations"] = []

        with patch(
            "src.llm.maintenance_explainer.generate_json",
            return_value=invalid_response,
        ) as mock_generate:
            with self.assertRaisesRegex(
                ValueError,
                "limitations must contain 1 to 5 items",
            ):
                explain_maintenance_result(result)

        self.assertEqual(mock_generate.call_count, 2)


if __name__ == "__main__":
    unittest.main()
