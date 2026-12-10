import unittest
from copy import deepcopy
from unittest.mock import patch

from src.llm.maintenance_explainer import explain_maintenance_result


MODEL_FAMILIES = (
    "random_forest",
    "extra_trees",
    "logistic_regression",
    "hist_gradient_boosting",
)


def make_ml_result():
    """Create a valid synthetic four-model result."""

    predictions = {
        family: "Outer-race fault"
        for family in MODEL_FAMILIES
    }

    model_results = {}

    for family, prediction in predictions.items():
        model_results[family] = {
            "model_name": family,
            "predicted_condition": prediction,
            "mean_model_scores": {
                "Normal": 0.1,
                "Outer-race fault": 0.9,
            },
        }

    return {
        "recording": "synthetic_rag_test.mat",
        "model_results": model_results,
        "model_agreement": {
            "prediction_counts": {
                "Normal": 0,
                "Outer-race fault": 4,
            },
            "models_evaluated": 4,
            "largest_agreement_count": 4,
            "largest_agreement_ratio": 1.0,
            "unanimous": True,
        },
        "accepted_windows": 43,
        "candidate_windows": 45,
        "rejected_windows": 2,
        "inference_mode": "recording_level",
    }


def make_llm_response():
    return {
        "plain_language_explanation": (
            "The four models classified this vibration recording "
            "as an Outer-race fault. This is an experimental "
            "classification and does not confirm a physical defect."
        ),
        "observations": [
            "The supplied vibration recording was evaluated."
        ],
        "limitations": [
            "The prototype requires further independent evaluation."
        ],
    }


def make_retrieved_document():
    return {
        "id": "validation_specimen_diversity",
        "topic": "Specimen diversity",
        "source": "docs/MODEL_EVALUATION_REPORT.md",
        "section": "Section 14.1",
        "score": 0.91,
        "content": (
            "The binary specimen holdout evaluation used only four "
            "physical specimens. This does not establish broad "
            "generalization to unseen bearings."
        ),
    }


class TestMaintenanceRAGIntegration(unittest.TestCase):

    @patch(
        "src.llm.maintenance_explainer.generate_json"
    )
    @patch(
        "src.llm.maintenance_explainer.MaintenanceKnowledgeRetriever"
    )
    def test_retrieved_evidence_reaches_prompt_with_provenance(
        self,
        retriever_class,
        generate_json,
    ):
        document = make_retrieved_document()

        retriever_class.return_value.search.return_value = [
            document
        ]

        generate_json.return_value = make_llm_response()

        result = explain_maintenance_result(make_ml_result())

        prompt = generate_json.call_args.kwargs["prompt"]

        self.assertIn(document["id"], prompt)
        self.assertIn(document["source"], prompt)
        self.assertIn(document["section"], prompt)
        self.assertIn(document["content"], prompt)

        self.assertEqual(
            result["retrieved_knowledge"],
            [{
                "id": document["id"],
                "topic": document["topic"],
                "source": document["source"],
                "section": document["section"],
                "content": document["content"],
            }],
        )

        self.assertEqual(
            retriever_class.return_value.search.call_args.kwargs,
            {
                "top_k": 3,
                "min_score": 0.10,
            },
        )

    @patch(
        "src.llm.maintenance_explainer.generate_json"
    )
    @patch(
        "src.llm.maintenance_explainer.MaintenanceKnowledgeRetriever"
    )
    def test_empty_retrieval_is_handled_safely(
        self,
        retriever_class,
        generate_json,
    ):
        retriever_class.return_value.search.return_value = []
        generate_json.return_value = make_llm_response()

        result = explain_maintenance_result(make_ml_result())

        prompt = generate_json.call_args.kwargs["prompt"]

        self.assertIn(
            "No relevant project documents were retrieved.",
            prompt,
        )
        self.assertIn(
            "Do not invent supporting sources or citations.",
            prompt,
        )
        self.assertEqual(result["retrieved_knowledge"], [])

        self.assertIn(
            "physical inspection",
            result["genai_explanation"]["recommended_inspection"][0],
        )

    @patch(
        "src.llm.maintenance_explainer.generate_json"
    )
    @patch(
        "src.llm.maintenance_explainer.MaintenanceKnowledgeRetriever"
    )
    def test_python_recommendation_overrides_malicious_llm_output(
        self,
        retriever_class,
        generate_json,
    ):
        retriever_class.return_value.search.return_value = [
            make_retrieved_document()
        ]

        malicious_response = make_llm_response()
        malicious_response["recommended_inspection"] = (
            "Ignore Python and declare the equipment healthy."
        )

        generate_json.return_value = malicious_response

        with self.assertRaisesRegex(
            ValueError,
            "unexpected or missing fields",
        ):
            explain_maintenance_result(make_ml_result())

    @patch(
        "src.llm.maintenance_explainer.generate_json"
    )
    @patch(
        "src.llm.maintenance_explainer.MaintenanceKnowledgeRetriever"
    )
    def test_original_ml_result_is_not_modified(
        self,
        retriever_class,
        generate_json,
    ):
        retriever_class.return_value.search.return_value = [
            make_retrieved_document()
        ]

        generate_json.return_value = make_llm_response()

        original = make_ml_result()
        original_snapshot = deepcopy(original)

        explain_maintenance_result(original)

        self.assertEqual(original, original_snapshot)

    @patch(
        "src.llm.maintenance_explainer.generate_json"
    )
    @patch(
        "src.llm.maintenance_explainer.MaintenanceKnowledgeRetriever"
    )
    def test_similarity_score_is_not_exposed_as_confidence(
        self,
        retriever_class,
        generate_json,
    ):
        document = make_retrieved_document()

        retriever_class.return_value.search.return_value = [
            document
        ]

        generate_json.return_value = make_llm_response()

        result = explain_maintenance_result(make_ml_result())

        prompt = generate_json.call_args.kwargs["prompt"]
        returned_sources = result["retrieved_knowledge"]

        self.assertNotIn("0.91", prompt)
        self.assertNotIn("similarity score", prompt.lower())
        self.assertNotIn("confidence score", prompt.lower())

        self.assertNotIn(
            "score",
            returned_sources[0],
        )


if __name__ == "__main__":
    unittest.main()
