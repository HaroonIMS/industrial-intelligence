import copy
import json
import logging
import os
import tempfile
import time
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)
from starlette.responses import Response
from starlette.concurrency import run_in_threadpool

from src.ml.paderborn_inference import predict_recording
from src.llm.maintenance_explainer import explain_maintenance_result
from src.llm.maintenance_agent import run_maintenance_investigation


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MAX_UPLOAD_SIZE = 100 * 1024 * 1024
CHUNK_SIZE = 1024 * 1024

HTTP_REQUESTS = Counter(
    "industrial_intelligence_http_requests_total",
    "Total HTTP requests handled by the Industrial Intelligence API.",
    ["method", "route", "status_code"],
)

HTTP_REQUEST_DURATION = Histogram(
    "industrial_intelligence_http_request_duration_seconds",
    "HTTP request duration in seconds.",
    ["method", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60),
)

app = FastAPI(
    title="Industrial Intelligence API",
    description=(
        "Experimental multi-model bearing fault classification "
        "with local GenAI explanations."
    ),
    version="1.0.0",
)


@app.middleware("http")
async def record_http_metrics(request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)

    method = request.method
    start_time = time.perf_counter()
    status_code = 500

    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        elapsed = time.perf_counter() - start_time
        matched_route = request.scope.get("route")
        route = getattr(matched_route, "path", "unmatched")

        HTTP_REQUESTS.labels(
            method=method,
            route=route,
            status_code=str(status_code),
        ).inc()

        HTTP_REQUEST_DURATION.labels(
            method=method,
            route=route,
        ).observe(elapsed)


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "Industrial Intelligence",
    }


@app.get("/api/info")
def application_info():
    return {
        "application": "Industrial Intelligence",
        "supported_models": [
            "Random Forest",
            "Extra Trees",
            "Logistic Regression",
            "HistGradientBoosting",
        ],
        "supported_conditions": [
            "Normal",
            "Outer-race fault",
        ],
        "supported_file_format": ".mat",
        "explanation_provider": "Local Ollama",
        "limitations": [
            "Experimental prototype",
            "Only two supported classification classes",
            "Model scores are not calibrated probabilities",
            "Model agreement does not establish physical correctness",
        ],
    }


@app.post("/api/diagnose")
async def diagnose_recording(
    file: UploadFile = File(...),
    include_investigation: bool = Form(False),
):
    filename = Path(file.filename or "").name

    if not filename:
        raise HTTPException(
            status_code=400,
            detail="A recording filename is required.",
        )

    if Path(filename).suffix.lower() != ".mat":
        raise HTTPException(
            status_code=400,
            detail="Only MATLAB .mat recording files are supported.",
        )

    temporary_path = None

    try:
        total_size = 0

        with tempfile.NamedTemporaryFile(
            suffix=".mat",
            prefix="industrial_intelligence_",
            delete=False,
        ) as temporary_file:

            temporary_path = Path(temporary_file.name)

            while True:
                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="Recording exceeds the 100 MB upload limit.",
                    )

                temporary_file.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=400,
                detail="The uploaded recording is empty.",
            )

        logger.info(
            "Starting diagnostic for %s (%s bytes)",
            filename,
            total_size,
        )

        # Run the existing four-model inference pipeline.
        ml_result = await run_in_threadpool(
            predict_recording,
            temporary_path,
        )

        # Preserve the original ML output for integrity verification.
        original_ml_result = json.dumps(
            ml_result,
            sort_keys=True,
        )

        # Run the existing validated GenAI explanation.
        explanation_result = await run_in_threadpool(
            explain_maintenance_result,
            ml_result,
        )

        # Ensure GenAI processing did not modify ML predictions.
        final_ml_result = json.dumps(
            ml_result,
            sort_keys=True,
        )

        if original_ml_result != final_ml_result:
            raise RuntimeError(
                "ML inference result changed during GenAI explanation."
            )

        investigation_result = None

        if include_investigation:
            logger.info(
                "Starting controlled maintenance investigation for %s",
                filename,
            )

            try:
                investigation_result = await run_in_threadpool(
                    run_maintenance_investigation,
                    copy.deepcopy(ml_result),
                )
            except Exception as error:
                logger.exception(
                    "Maintenance investigation failed for %s",
                    filename,
                )
                raise HTTPException(
                    status_code=502,
                    detail=(
                        "Maintenance investigation failed. "
                        "The diagnostic and explanation completed, "
                        "but no investigation report is available."
                    ),
                ) from error

            # Verify that the agent did not modify the original ML output.
            final_ml_result = json.dumps(
                ml_result,
                sort_keys=True,
            )

            if original_ml_result != final_ml_result:
                raise RuntimeError(
                    "ML inference result changed during maintenance investigation."
                )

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

        # Independently verify individual predictions.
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

        # Independently verify model agreement.
        if (
            model_agreement["prediction_counts"]
            != ml_result["model_agreement"]["prediction_counts"]
        ):
            raise RuntimeError(
                "Reported agreement does not match ML output."
            )

        logger.info(
            "Diagnostic completed successfully for %s",
            filename,
        )

        response = {
            "recording": filename,
            "file_size_bytes": total_size,
            "machine_learning_predictions": individual_predictions,
            "machine_learning_agreement": model_agreement,
            "recording_information": {
                "accepted_windows": ml_result["accepted_windows"],
                "candidate_windows": ml_result["candidate_windows"],
                "rejected_windows": ml_result["rejected_windows"],
                "recording_duration_seconds": (
                    ml_result["recording_duration_seconds"]
                ),
                "normalization": ml_result["normalization"],
            },
            "genai_explanation": genai_explanation,
            "retrieved_knowledge": retrieved_knowledge,
            "explanation_provider": explanation_provider,
            "llm_can_change_prediction": False,
            "integrity_checks": {
                "ml_result_integrity_check": "PASSED",
                "deterministic_prediction_check": "PASSED",
                "agreement_integrity_check": "PASSED",
            },
            "limitations": [
                "This is an experimental predictive-maintenance prototype.",
                "The models were trained using four selected specimens.",
                "Inference smoke tests are not independent validation.",
                "Model scores are not calibrated failure probabilities.",
                "Model agreement does not establish physical correctness.",
                "The LLM explanation is generated text, not verified engineering evidence.",
                "Physical inspection is required to confirm a suspected fault.",
            ],
        }

        if investigation_result is not None:
            response["maintenance_investigation"] = investigation_result

        return response

    except HTTPException:
        raise

    except Exception as error:
        logger.exception(
            "Diagnostic failed for uploaded recording %s",
            filename,
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Diagnostic processing failed. Check the backend logs "
                "for details."
            ),
        ) from error

    finally:
        await file.close()

        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
