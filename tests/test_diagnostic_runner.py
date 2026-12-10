import contextlib
import io
import json
import sys
import unittest
from unittest.mock import patch

from src.ml import run_paderborn_diagnostic


def make_ml_result():
    predictions = {
        "random_forest": "Normal",
        "extra_trees": "Normal",
        "logistic_regression": "Normal",
        "hist_gradient_boosting": "Outer-race fault",
    }

    model_results = {
        family: {
            "model_name": family,
            "predicted_condition": prediction,
        }
        for family, prediction in predictions.items()
    }

    return {
        "recording": "synthetic_test_recording.mat",
        "model_results": model_results,
        "model_agreement": {
            "prediction_counts": {
                "Normal": 3,
                "Outer-race fault": 1,
            },
        },
    }


def make_explanation_result(ml_result):
    predictions = [
        {
            "model_family": family,
            "model_name": result["model_name"],
            "predicted_condition": result["predicted_condition"],
        }
        for family, result in ml_result["model_results"].items()
    ]

    return {
        "individual_model_predictions": predictions,
        "model_agreement": {
            "prediction_counts": {
                "Normal": 3,
                "Outer-race fault": 1,
            },
            "models_evaluated": 4,
            "largest_agreement_count": 3,
            "largest_agreement_ratio": 0.75,
            "unanimous": False,
        },
        "genai_explanation": {
            "plain_language_explanation": (
                "The models disagree about this vibration recording."
            ),
            "observations": [
                "The classifications are not unanimous."
            ],
            "recommended_inspection": [
                "Arrange physical inspection by qualified personnel."
            ],
            "limitations": [
                "This is an experimental prototype."
            ],
        },
        "retrieved_knowledge": [
            {
                "id": "specimen_independence",
                "topic": "Specimen-independent validation",
                "source": "docs/MODEL_EVALUATION_REPORT.md",
                "section": "Section 8",
                "content": (
                    "Evaluation should use specimens independent "
                    "of the training specimens."
                ),
            }
        ],
    }


class TestDiagnosticRunner(unittest.TestCase):

    def test_runner_produces_report_when_results_match(self):
        ml_result = make_ml_result()
        explanation_result = make_explanation_result(ml_result)

        output = io.StringIO()

        with (
            patch.object(
                sys,
                "argv",
                ["run_paderborn_diagnostic.py", "synthetic.mat"],
            ),
            patch(
                "src.ml.run_paderborn_diagnostic.predict_recording",
                return_value=ml_result,
            ),
            patch(
                "src.ml.run_paderborn_diagnostic.explain_maintenance_result",
                return_value=explanation_result,
            ),
            contextlib.redirect_stdout(output),
        ):
            run_paderborn_diagnostic.main()

        report_text = output.getvalue()

        marker = "STEP 3: FINAL DIAGNOSTIC REPORT"

        self.assertIn(marker, report_text)

        report_section = report_text.split(marker, 1)[1]
        json_start = report_section.index("{")

        report, _ = json.JSONDecoder().raw_decode(
            report_section[json_start:]
        )

        self.assertEqual(
            report["ml_result_integrity_check"],
            "PASSED",
        )
        self.assertEqual(
            report["deterministic_prediction_check"],
            "PASSED",
        )
        self.assertEqual(
            report["agreement_integrity_check"],
            "PASSED",
        )
        self.assertFalse(report["llm_can_change_prediction"])

        self.assertEqual(
            report["retrieved_knowledge"],
            explanation_result["retrieved_knowledge"],
        )

    def test_runner_rejects_modified_prediction_summary(self):
        ml_result = make_ml_result()
        explanation_result = make_explanation_result(ml_result)

        explanation_result["individual_model_predictions"][0][
            "predicted_condition"
        ] = "Outer-race fault"

        with (
            patch.object(
                sys,
                "argv",
                ["run_paderborn_diagnostic.py", "synthetic.mat"],
            ),
            patch(
                "src.ml.run_paderborn_diagnostic.predict_recording",
                return_value=ml_result,
            ),
            patch(
                "src.ml.run_paderborn_diagnostic.explain_maintenance_result",
                return_value=explanation_result,
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Deterministic prediction summary does not match ML output",
            ):
                run_paderborn_diagnostic.main()


if __name__ == "__main__":
    unittest.main()
