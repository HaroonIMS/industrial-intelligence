import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.main import app


def make_ml_result():
    return {
        "model_results": {
            "random_forest": {"predicted_condition": "Normal"},
            "extra_trees": {"predicted_condition": "Normal"},
            "logistic_regression": {"predicted_condition": "Normal"},
            "hist_gradient_boosting": {"predicted_condition": "Normal"},
        },
        "model_agreement": {
            "prediction_counts": {"Normal": 4},
        },
        "accepted_windows": 43,
        "candidate_windows": 45,
        "rejected_windows": 2,
        "recording_duration_seconds": 4.0,
        "normalization": "Recording-level median RMS",
    }


def make_explanation(ml_result):
    return {
        "individual_model_predictions": [
            {
                "model_family": family,
                "predicted_condition": result["predicted_condition"],
            }
            for family, result in ml_result["model_results"].items()
        ],
        "model_agreement": {
            "prediction_counts": {"Normal": 4},
            "unanimous": True,
        },
        "genai_explanation": {
            "plain_language_explanation": "All four models predicted normal.",
            "observations": ["The four model predictions agree."],
            "recommended_inspection": ["Continue routine inspection."],
            "limitations": ["Physical inspection is required."],
        },
        "retrieved_knowledge": [],
    }


def make_investigation():
    return {
        "investigation_summary": "No fault was indicated by the models.",
        "supporting_evidence": [],
        "uncertainties": ["The physical condition has not been independently confirmed."],
        "proposed_inspection_steps": ["Continue routine physical inspection."],
        "human_approval_required": True,
    }


class TestAPIHTTPContract(unittest.TestCase):

    def setUp(self):
        self.client = TestClient(app)
        self.ml_result = make_ml_result()
        self.explanation = make_explanation(self.ml_result)

    def tearDown(self):
        self.client.close()

    def test_http_upload_defaults_to_investigation_disabled(self):
        with (
            patch(
                "src.api.main.predict_recording",
                return_value=self.ml_result,
            ),
            patch(
                "src.api.main.explain_maintenance_result",
                return_value=self.explanation,
            ),
            patch(
                "src.api.main.run_maintenance_investigation",
            ) as mock_agent,
        ):
            response = self.client.post(
                "/api/diagnose",
                files={
                    "file": (
                        "http_test.mat",
                        b"test recording",
                        "application/octet-stream",
                    )
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        self.assertNotIn(
            "maintenance_investigation",
            response.json(),
        )
        mock_agent.assert_not_called()

    def test_http_upload_can_enable_investigation(self):
        investigation = make_investigation()

        with (
            patch(
                "src.api.main.predict_recording",
                return_value=self.ml_result,
            ),
            patch(
                "src.api.main.explain_maintenance_result",
                return_value=self.explanation,
            ),
            patch(
                "src.api.main.run_maintenance_investigation",
                return_value=investigation,
            ) as mock_agent,
        ):
            response = self.client.post(
                "/api/diagnose",
                data={"include_investigation": "true"},
                files={
                    "file": (
                        "http_test.mat",
                        b"test recording",
                        "application/octet-stream",
                    )
                },
            )

        self.assertEqual(response.status_code, 200, response.text)
        mock_agent.assert_called_once()
        self.assertEqual(
            response.json()["maintenance_investigation"],
            investigation,
        )


if __name__ == "__main__":
    unittest.main()
