import argparse
import json

from src.ml.paderborn_inference import predict_recording
from src.llm.maintenance_explainer import (
    explain_maintenance_result,
)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run four-model Paderborn bearing inference "
            "and local GenAI explanation."
        )
    )

    parser.add_argument(
        "recording",
        help="Path to a complete Paderborn MATLAB recording.",
    )

    args = parser.parse_args()

    print("=" * 75)
    print("INDUSTRIAL INTELLIGENCE")
    print("MULTI-MODEL ML + LOCAL GENAI DIAGNOSTIC")
    print("=" * 75)

    print("\nSTEP 1: FOUR-MODEL MACHINE LEARNING INFERENCE")
    print("-" * 75)

    ml_result = predict_recording(args.recording)

    # Preserve the original ML result for integrity verification.
    original_ml_result = json.dumps(
        ml_result,
        sort_keys=True,
    )

    print("\nINDIVIDUAL MODEL PREDICTIONS")

    for family, result in ml_result["model_results"].items():
        print(
            f"{result.get('model_name', family)}: "
            f"{result['predicted_condition']}"
        )

    print("\nMODEL AGREEMENT")
    print(
        json.dumps(
            ml_result["model_agreement"],
            indent=4,
        )
    )

    print("\nSTEP 2: LOCAL OLLAMA EXPLANATION")
    print("-" * 75)

    explanation_result = explain_maintenance_result(ml_result)

    # Confirm that GenAI processing did not modify ML output.
    final_ml_result = json.dumps(
        ml_result,
        sort_keys=True,
    )

    if original_ml_result != final_ml_result:
        raise RuntimeError(
            "ML inference result changed during GenAI explanation."
        )

    # Extract the independently generated Python and LLM sections.
    individual_predictions = (
        explanation_result["individual_model_predictions"]
    )

    model_agreement = explanation_result["model_agreement"]

    genai_explanation = explanation_result["genai_explanation"]
    retrieved_knowledge = explanation_result["retrieved_knowledge"]
    explanation_provider = explanation_result.get(
        "explanation_provider",
        "Local Ollama",
    )

    # Verify that deterministic predictions still match original ML.
    expected_predictions = [
        {
            "model_family": family,
            "predicted_condition": result["predicted_condition"],
        }
        for family, result in ml_result["model_results"].items()
    ]

    reported_predictions = [
        {
            "model_family": item["model_family"],
            "predicted_condition": item["predicted_condition"],
        }
        for item in individual_predictions
    ]

    if reported_predictions != expected_predictions:
        raise RuntimeError(
            "Deterministic prediction summary does not match ML output."
        )

    # Verify agreement summary against the original ML result.
    if (
        model_agreement["prediction_counts"]
        != ml_result["model_agreement"]["prediction_counts"]
    ):
        raise RuntimeError(
            "Reported agreement does not match ML output."
        )

    print("\nSTEP 3: FINAL DIAGNOSTIC REPORT")
    print("-" * 75)

    report = {
        "machine_learning_predictions": individual_predictions,
        "machine_learning_agreement": model_agreement,
        "genai_explanation": genai_explanation,
        "retrieved_knowledge": retrieved_knowledge,
        "prediction_authority": (
            "The four individual machine-learning predictions "
            "are authoritative. Python validates and reports them. "
            "The LLM does not determine or modify predictions."
        ),
        "explanation_provider": explanation_provider,
        "llm_can_change_prediction": False,
        "ml_result_integrity_check": "PASSED",
        "deterministic_prediction_check": "PASSED",
        "agreement_integrity_check": "PASSED",
    }

    print(
        json.dumps(
            report,
            indent=4,
        )
    )

    print("\nIMPORTANT LIMITATIONS")
    print("-" * 75)
    print(
        "This is an experimental predictive-maintenance prototype."
    )
    print(
        "All four models were trained using the selected four specimens."
    )
    print(
        "Inference smoke tests on these specimens are not independent "
        "evaluation."
    )
    print(
        "Model scores are not calibrated failure probabilities."
    )
    print(
        "Model agreement does not establish physical correctness."
    )
    print(
        "The LLM explanation is generated text, not verified "
        "engineering evidence."
    )
    print(
        "Physical inspection is required to confirm a suspected fault."
    )


if __name__ == "__main__":
    main()
