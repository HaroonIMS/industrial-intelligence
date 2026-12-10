import copy
import io
import unittest
from unittest.mock import patch

from fastapi import HTTPException, UploadFile

from src.api.main import diagnose_recording


def make_ml_result():
    return {
        "model_results": {
            "random_forest": {
                "predicted_condition": "Outer-race fault",
            },
            "extra_trees": {
                "predicted_condition": "Outer-race fault",
            },
            "logistic_regression": {
                "predicted_condition": "Outer-race fault",
            },
            "hist_gradient_boosting": {
                "predicted_condition": "Outer-race fault",
            },
        },
        "model_agreement": {
            "prediction_counts": {
                "Outer-race fault": 4,
            },
        },
        "accepted_windows": 43,
        "candidate_windows": 45,
        "rejected_windows": 2,
        "recording_duration_seconds": 4.0,
        "normalization": "Recording-level median RMS",
    }


def make_explanation_result(ml_result):
    predictions = [
        {
            "model_family": family,
            "predicted_condition": result["predicted_condition"],
        }
        for family, result in ml_result["model_results"].items()
    ]

    knowledge = [
        {
            "id": "specimen_independence",
            "topic": "Specimen-independent validation",
            "source": "docs/MODEL_EVALUATION_REPORT.md",
            "section": "Section 8",
            "content": (
                "Specimen-independent evaluation is needed "
                "to assess generalization to unseen bearings."
            ),
        }
    ]

    return {
        "individual_model_predictions": predictions,
        "model_agreement": {
            "prediction_counts": {
                "Outer-race fault": 4,
            },
            "unanimous": True,
        },
        "genai_explanation": {
            "plain_language_explanation": (
                "All four models predicted an outer-race fault."
            ),
            "observations": [
                "The models produced unanimous predictions."
            ],
            "recommended_inspection": [
                "Inspect the bearing for possible outer-race damage."
            ],
            "limitations": [
                "Physical inspection is required."
            ],
        },
        "retrieved_knowledge": knowledge,
    }


def make_investigation_result():
    return {
        "investigation_summary": (
            "The diagnostic result warrants further human inspection."
        ),
        "supporting_evidence": [
            {
                "id": "specimen_independence",
                "topic": "Specimen-independent validation",
                "source": "docs/MODEL_EVALUATION_REPORT.md",
                "section": "Section 8",
                "content": "Evidence from the retrieved maintenance knowledge.",
            }
        ],
        "uncertainties": [
            "The physical condition has not been independently confirmed."
        ],
        "proposed_inspection_steps": [
            "Arrange a qualified physical bearing inspection."
        ],
        "human_approval_required": True,
    }


def make_upload():
    return UploadFile(
        filename="test_recording.mat",
        file=io.BytesIO(b"test MATLAB recording content"),
    )


class TestAPIDiagnosticRAG(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):
        self.ml_result = make_ml_result()
        self.original_ml_result = copy.deepcopy(self.ml_result)
        self.explanation_result = make_explanation_result(self.ml_result)

    async def test_investigation_is_disabled_by_default(self):
        with (
            patch(
                "src.api.main.predict_recording",
                return_value=self.ml_result,
            ) as mock_predict,
            patch(
                "src.api.main.explain_maintenance_result",
                return_value=self.explanation_result,
            ) as mock_explain,
            patch(
                "src.api.main.run_maintenance_investigation",
            ) as mock_investigation,
        ):
            response = await diagnose_recording(
                make_upload(),
                include_investigation=False,
            )

        mock_predict.assert_called_once()
        mock_explain.assert_called_once()
        mock_investigation.assert_not_called()

        self.assertNotIn("maintenance_investigation", response)
        self.assertEqual(
            response["retrieved_knowledge"],
            self.explanation_result["retrieved_knowledge"],
        )
        self.assertEqual(
            response["integrity_checks"],
            {
                "ml_result_integrity_check": "PASSED",
                "deterministic_prediction_check": "PASSED",
                "agreement_integrity_check": "PASSED",
            },
        )
        self.assertFalse(response["llm_can_change_prediction"])
        self.assertEqual(self.ml_result, self.original_ml_result)

    async def test_successful_investigation_is_included_in_response(self):
        investigation_result = make_investigation_result()

        with (
            patch(
                "src.api.main.predict_recording",
                return_value=self.ml_result,
            ),
            patch(
                "src.api.main.explain_maintenance_result",
                return_value=self.explanation_result,
            ),
            patch(
                "src.api.main.run_maintenance_investigation",
                return_value=investigation_result,
            ) as mock_investigation,
        ):
            response = await diagnose_recording(
                make_upload(),
                include_investigation=True,
            )

        mock_investigation.assert_called_once_with(self.ml_result)

        self.assertEqual(
            response["maintenance_investigation"],
            investigation_result,
        )
        self.assertTrue(
            response["maintenance_investigation"]["human_approval_required"]
        )
        self.assertEqual(self.ml_result, self.original_ml_result)

    async def test_investigation_failure_returns_http_502(self):
        with (
            patch(
                "src.api.main.predict_recording",
                return_value=self.ml_result,
            ),
            patch(
                "src.api.main.explain_maintenance_result",
                return_value=self.explanation_result,
            ),
            patch(
                "src.api.main.run_maintenance_investigation",
                side_effect=RuntimeError("Simulated agent failure"),
            ),
        ):
            with self.assertRaises(HTTPException) as context:
                await diagnose_recording(
                    make_upload(),
                    include_investigation=True,
                )

        self.assertEqual(context.exception.status_code, 502)
        self.assertIn(
            "no investigation report is available",
            context.exception.detail,
        )
        self.assertEqual(self.ml_result, self.original_ml_result)

    async def test_agent_cannot_modify_original_ml_result(self):
        def mutate_agent_input(result):
            result["model_results"]["random_forest"][
                "predicted_condition"
            ] = "Normal"
            return make_investigation_result()

        with (
            patch(
                "src.api.main.predict_recording",
                return_value=self.ml_result,
            ),
            patch(
                "src.api.main.explain_maintenance_result",
                return_value=self.explanation_result,
            ),
            patch(
                "src.api.main.run_maintenance_investigation",
                side_effect=mutate_agent_input,
            ) as mock_investigation,
        ):
            response = await diagnose_recording(
                make_upload(),
                include_investigation=True,
            )

        agent_input = mock_investigation.call_args.args[0]

        self.assertIsNot(agent_input, self.ml_result)
        self.assertEqual(
            agent_input["model_results"]["random_forest"][
                "predicted_condition"
            ],
            "Normal",
        )
        self.assertEqual(self.ml_result, self.original_ml_result)
        self.assertEqual(
            response["machine_learning_predictions"][0][
                "predicted_condition"
            ],
            "Outer-race fault",
        )
        self.assertIn("maintenance_investigation", response)


if __name__ == "__main__":
    unittest.main()
