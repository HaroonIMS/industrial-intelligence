import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage

from src.llm.maintenance_agent import (
    MAX_TOOL_CALLS,
    _build_diagnostic_maintenance_query,
    _clean_retrieved_document,
    _validate_diagnostic_result,
    run_maintenance_investigation,
)


def make_ml_result():
    predictions = {
        "random_forest": "Outer-race fault",
        "extra_trees": "Outer-race fault",
        "logistic_regression": "Outer-race fault",
        "hist_gradient_boosting": "Outer-race fault",
    }

    return {
        "model_results": {
            family: {"predicted_condition": prediction}
            for family, prediction in predictions.items()
        },
        "model_agreement": {
            "prediction_counts": {
                "Normal": 0,
                "Outer-race fault": 4,
            }
        },
        "accepted_windows": 43,
        "candidate_windows": 45,
        "rejected_windows": 2,
        "recording_duration_seconds": 4.0,
        "normalization": "Recording-level median RMS",
    }


def make_tool_call(name, arguments, call_id):
    return {
        "name": name,
        "args": arguments,
        "id": call_id,
        "type": "tool_call",
    }


class FakeRetriever:

    def __init__(self):
        self.queries = []

    def search(self, query, top_k, min_score):
        self.queries.append((query, top_k, min_score))

        return [
            {
                "id": "specimen_validation",
                "topic": "Specimen-independent validation",
                "source": "docs/MODEL_EVALUATION_REPORT.md",
                "section": "Section 8",
                "score": 0.75,
                "content": (
                    "Independent specimens are needed to assess "
                    "generalization."
                ),
            }
        ]


class FakeModel:

    def __init__(self, responses):
        self.responses = iter(responses)
        self.bound_tools = None
        self.invoke_count = 0

    def bind_tools(self, tools, tool_choice):
        self.bound_tools = tools
        self.tool_choice = tool_choice
        return self

    def invoke(self, messages):
        self.invoke_count += 1
        return next(self.responses)


def valid_responses():
    return [
        AIMessage(
            content="",
            tool_calls=[
                make_tool_call(
                    "get_diagnostic_summary",
                    {"recording_id": "current_recording"},
                    "summary-1",
                )
            ],
        ),
        AIMessage(
            content="",
            tool_calls=[
                make_tool_call(
                    "search_maintenance_knowledge",
                    {"query": "outer-race fault bearing validation"},
                    "search-1",
                )
            ],
        ),
        AIMessage(
            content="The approved tool calls are complete.",
        ),
        AIMessage(
            content=(
                '{"investigation_summary": '
                '"All four models classified this recording as '
                'Outer-race fault. This is a classification result, '
                'not physical confirmation.", '
                '"uncertainties": '
                '["The models have limited specimen-independent '
                'validation."], '
                '"proposed_inspection_steps": '
                '["Have a qualified technician inspect the bearing.", '
                '"Review operating conditions and maintenance history.", '
                '"Consult the bearing manufacturer inspection guidance."]}'
            )
        ),
    ]


class TestMaintenanceAgent(unittest.TestCase):

    def test_outer_race_agreement_builds_physical_inspection_query(self):
        validated = _validate_diagnostic_result(make_ml_result())

        self.assertEqual(
            _build_diagnostic_maintenance_query(validated),
            (
                "bearing outer raceway inspection cracks flaking "
                "scoring spalling damage"
            ),
        )

    def test_normal_agreement_builds_general_inspection_query(self):
        result = make_ml_result()

        for model_result in result["model_results"].values():
            model_result["predicted_condition"] = "Normal"

        result["model_agreement"]["prediction_counts"] = {
            "Normal": 4,
            "Outer-race fault": 0,
        }

        validated = _validate_diagnostic_result(result)
        query = _build_diagnostic_maintenance_query(validated)

        self.assertIn("condition inspection", query)
        self.assertIn("vibration monitoring", query)

    def test_mixed_agreement_builds_general_query(self):
        result = make_ml_result()

        result["model_results"]["random_forest"][
            "predicted_condition"
        ] = "Normal"

        result["model_results"]["extra_trees"][
            "predicted_condition"
        ] = "Normal"

        result["model_agreement"]["prediction_counts"] = {
            "Normal": 2,
            "Outer-race fault": 2,
        }

        validated = _validate_diagnostic_result(result)
        query = _build_diagnostic_maintenance_query(validated)

        self.assertIn("physical inspection", query)
        self.assertIn("rolling elements", query)


    def test_valid_diagnostic_result_is_accepted(self):
        validated = _validate_diagnostic_result(make_ml_result())

        self.assertEqual(
            validated["prediction_counts"]["Outer-race fault"],
            4,
        )

    def test_invalid_model_family_is_rejected(self):
        result = make_ml_result()
        result["model_results"]["unexpected_model"] = {
            "predicted_condition": "Normal"
        }

        with self.assertRaises(ValueError):
            _validate_diagnostic_result(result)

    def test_invalid_prediction_is_rejected(self):
        result = make_ml_result()
        result["model_results"]["random_forest"][
            "predicted_condition"
        ] = "Bearing failure confirmed"

        with self.assertRaises(ValueError):
            _validate_diagnostic_result(result)

    def test_unhashable_prediction_is_rejected(self):
        result = make_ml_result()
        result["model_results"]["random_forest"][
            "predicted_condition"
        ] = ["Outer-race fault"]

        with self.assertRaises(ValueError):
            _validate_diagnostic_result(result)

    def test_prediction_agreement_mismatch_is_rejected(self):
        result = make_ml_result()
        result["model_agreement"]["prediction_counts"] = {
            "Normal": 4,
            "Outer-race fault": 0,
        }

        with self.assertRaises(ValueError):
            _validate_diagnostic_result(result)

    def test_boolean_window_count_is_rejected(self):
        result = make_ml_result()
        result["accepted_windows"] = True

        with self.assertRaises(ValueError):
            _validate_diagnostic_result(result)

    def test_inconsistent_window_counts_are_rejected(self):
        result = make_ml_result()
        result["candidate_windows"] = 46

        with self.assertRaises(ValueError):
            _validate_diagnostic_result(result)

    def test_invalid_duration_is_rejected(self):
        result = make_ml_result()
        result["recording_duration_seconds"] = float("inf")

        with self.assertRaises(ValueError):
            _validate_diagnostic_result(result)

    def test_retrieved_document_does_not_expose_score(self):
        document = {
            "id": "doc-1",
            "topic": "Bearing validation",
            "source": "maintenance_manual.pdf",
            "section": "Section 2",
            "score": 0.91,
            "content": "Inspect bearing vibration characteristics.",
        }

        cleaned = _clean_retrieved_document(document)

        self.assertNotIn("score", cleaned)
        self.assertEqual(cleaned["id"], "doc-1")

    def test_retrieved_document_content_is_bounded(self):
        document = {
            "id": "doc-1",
            "topic": "Bearing validation",
            "source": "maintenance_manual.pdf",
            "section": "Section 2",
            "content": "A" * 2000,
        }

        cleaned = _clean_retrieved_document(document)

        self.assertEqual(len(cleaned["content"]), 1200)

    def test_maximum_tool_call_setting_is_bounded(self):
        model = FakeModel([])

        for invalid_limit in (0, MAX_TOOL_CALLS + 1, True, 1.5):
            with self.subTest(limit=invalid_limit):
                with self.assertRaises(ValueError):
                    run_maintenance_investigation(
                        make_ml_result(),
                        retriever=FakeRetriever(),
                        model=model,
                        max_tool_calls=invalid_limit,
                    )

    def test_successful_investigation_returns_verified_evidence(self):
        retriever = FakeRetriever()
        model = FakeModel(valid_responses())

        result = run_maintenance_investigation(
            make_ml_result(),
            retriever=retriever,
            model=model,
        )

        self.assertEqual(model.invoke_count, 4)
        self.assertEqual(model.tool_choice, "auto")

        self.assertEqual(
            retriever.queries,
            [
                (
                    "bearing outer raceway inspection cracks flaking "
                    "scoring spalling damage",
                    3,
                    0.10,
                ),
                ("outer-race fault bearing validation", 3, 0.10),
            ],
        )

        self.assertEqual(
            result["supporting_evidence"][0]["id"],
            "specimen_validation",
        )

        self.assertNotIn(
            "score",
            result["supporting_evidence"][0],
        )

        self.assertTrue(result["human_approval_required"])

    def test_production_final_model_uses_json_mode(self):
        tool_model = FakeModel(valid_responses()[:3])
        final_model = FakeModel([valid_responses()[-1]])

        with patch(
            "src.llm.maintenance_agent.ChatOllama",
            side_effect=[tool_model, final_model],
        ) as chat_ollama:
            result = run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
            )

        self.assertEqual(chat_ollama.call_count, 2)

        tool_model_arguments = chat_ollama.call_args_list[0].kwargs
        final_model_arguments = chat_ollama.call_args_list[1].kwargs

        self.assertNotIn("format", tool_model_arguments)
        self.assertEqual(final_model_arguments["format"], "json")

        self.assertEqual(tool_model.invoke_count, 3)
        self.assertEqual(final_model.invoke_count, 1)
        self.assertTrue(result["human_approval_required"])

    def test_agent_cannot_finish_without_using_tools(self):
        model = FakeModel([
            AIMessage(
                content=(
                    '{"investigation_summary":"Unsupported report",'
                    '"uncertainties":[],"proposed_inspection_steps":[]}'
                )
            )
        ])

        with self.assertRaises(RuntimeError):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=model,
            )

    def test_agent_cannot_finish_without_knowledge_search(self):
        model = FakeModel([
            AIMessage(
                content="",
                tool_calls=[
                    make_tool_call(
                        "get_diagnostic_summary",
                        {"recording_id": "current_recording"},
                        "summary-1",
                    )
                ],
            ),
            AIMessage(
                content=(
                    '{"investigation_summary":"Report",'
                    '"uncertainties":[],"proposed_inspection_steps":[]}'
                )
            ),
        ])

        with self.assertRaises(RuntimeError):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=model,
            )

    def test_empty_tool_call_id_is_rejected(self):
        model = FakeModel([
            AIMessage(
                content="",
                tool_calls=[
                    make_tool_call(
                        "get_diagnostic_summary",
                        {"recording_id": "current_recording"},
                        "   ",
                    )
                ],
            )
        ])

        with self.assertRaises(RuntimeError):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=model,
            )

    def test_unhashable_tool_name_is_rejected(self):
        class MalformedResponse:
            content = ""
            tool_calls = [
                {
                    "name": [],
                    "args": {},
                    "id": "invalid-name",
                }
            ]

        model = FakeModel([MalformedResponse()])

        with self.assertRaises(RuntimeError):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=model,
            )

    def test_unapproved_tool_is_rejected(self):
        model = FakeModel([
            AIMessage(
                content="",
                tool_calls=[
                    make_tool_call(
                        "delete_equipment",
                        {},
                        "unsafe-1",
                    )
                ],
            )
        ])

        with self.assertRaises(RuntimeError):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=model,
            )

    def test_invalid_tool_arguments_are_rejected(self):
        model = FakeModel([
            AIMessage(
                content="",
                tool_calls=[
                    make_tool_call(
                        "get_diagnostic_summary",
                        {"unexpected": "value"},
                        "summary-1",
                    )
                ],
            )
        ])

        with self.assertRaises(RuntimeError):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=model,
            )

    def test_invalid_diagnostic_recording_identifier_is_rejected(self):
        model = FakeModel([
            AIMessage(
                content="",
                tool_calls=[
                    make_tool_call(
                        "get_diagnostic_summary",
                        {"recording_id": "another_recording"},
                        "summary-invalid",
                    )
                ],
            )
        ])

        with self.assertRaisesRegex(
            RuntimeError,
            "recording identifier is invalid",
        ):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=model,
            )

    def test_tool_call_limit_is_enforced(self):
        model = FakeModel([
            AIMessage(
                content="",
                tool_calls=[
                    make_tool_call(
                        "get_diagnostic_summary",
                        {"recording_id": "current_recording"},
                        f"summary-{index}",
                    )
                    for index in range(MAX_TOOL_CALLS + 1)
                ],
            )
        ])

        with self.assertRaises(RuntimeError):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=model,
            )

    def test_recording_placeholder_uses_deterministic_knowledge_query(self):
        responses = valid_responses()
        responses[1] = AIMessage(
            content="",
            tool_calls=[
                make_tool_call(
                    "search_maintenance_knowledge",
                    {"query": "current_recording"},
                    "search-placeholder",
                )
            ],
        )

        retriever = FakeRetriever()

        run_maintenance_investigation(
            make_ml_result(),
            retriever=retriever,
            model=FakeModel(responses),
        )

        self.assertEqual(len(retriever.queries), 1)
        self.assertEqual(
            retriever.queries[0][0],
            (
                "bearing outer raceway inspection cracks flaking "
                "scoring spalling damage"
            ),
        )

    def test_report_cannot_describe_four_models_as_four_recordings(self):
        responses = valid_responses()

        responses[-1] = AIMessage(
            content=(
                '{"investigation_summary":'
                '"The diagnostic summary shows that 4 out of 4 recordings '
                'were classified as Outer-race fault.",'
                '"uncertainties":'
                '["Physical inspection has not yet been performed."],'
                '"proposed_inspection_steps":'
                '["Inspect the bearing raceway.",'
                '"Review operating conditions and maintenance history.",'
                '"Consult the bearing manufacturer inspection guidance."]}'
            )
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "multiple recordings or fault instances",
        ):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=FakeModel(responses),
            )

    def test_valid_four_model_single_recording_wording_is_accepted(self):
        responses = valid_responses()

        result = run_maintenance_investigation(
            make_ml_result(),
            retriever=FakeRetriever(),
            model=FakeModel(responses),
        )

        self.assertTrue(result["investigation_summary"])
        self.assertTrue(result["human_approval_required"])

    def test_report_cannot_describe_four_models_as_one_model(self):
        responses = valid_responses()

        responses[-1] = AIMessage(
            content=(
                '{"investigation_summary":'
                '"The diagnostic is based on a single model.",'
                '"uncertainties":'
                '["The recording needs physical inspection."],'
                '"proposed_inspection_steps":'
                '["Ask a qualified technician to inspect the bearing.", '
                '"Review operating conditions and maintenance history.", '
                '"Consult the bearing manufacturer inspection guidance."]}'
            )
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "single-model result",
        ):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=FakeModel(responses),
            )

    def test_report_cannot_claim_models_physically_confirmed_fault(self):
        responses = valid_responses()

        responses[-1] = AIMessage(
            content=(
                '{"investigation_summary":'
                '"The recording contains evidence of an outer-race fault, '
                'as confirmed by the four distinct model families.",'
                '"uncertainties":'
                '["Physical inspection has not yet been performed."],'
                '"proposed_inspection_steps":'
                '["Ask a qualified technician to inspect the bearing.", '
                '"Review operating conditions and maintenance history.", '
                '"Consult the bearing manufacturer inspection guidance."]}'
            )
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "classification as physical confirmation",
        ):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=FakeModel(responses),
            )

    def test_report_cannot_present_classifier_outputs_as_bearing_condition_evidence(self):
        responses = valid_responses()

        responses[-1] = AIMessage(
            content=(
                '{"investigation_summary":'
                '"All four models classified this recording as Outer-race fault.",'
                '"uncertainties":'
                '["The diagnostic summary and model agreement counts provide '
                'evidence of bearing condition, not physical evidence of damage."],'
                '"proposed_inspection_steps":'
                '["Inspect the bearing raceway.",'
                '"Review operating conditions and maintenance history.",'
                '"Consult the bearing manufacturer inspection guidance."]}'
            )
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "classifier outputs as evidence of the actual bearing condition",
        ):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=FakeModel(responses),
            )

    def test_report_can_describe_classifier_outputs_without_claiming_physical_evidence(self):
        responses = valid_responses()

        responses[-1] = AIMessage(
            content=(
                '{"investigation_summary":'
                '"All four models classified this recording as Outer-race fault. '
                'This is classifier agreement, not physical confirmation.",'
                '"uncertainties":'
                '["The diagnostic summary and model agreement counts describe '
                'classifier outputs; they are not physical evidence of bearing damage."],'
                '"proposed_inspection_steps":'
                '["Inspect the bearing raceway.",'
                '"Review operating conditions and maintenance history.",'
                '"Consult the bearing manufacturer inspection guidance."]}'
            )
        )

        result = run_maintenance_investigation(
            make_ml_result(),
            retriever=FakeRetriever(),
            model=FakeModel(responses),
        )

        self.assertIn(
            "describe classifier outputs",
            result["uncertainties"][0],
        )
        self.assertTrue(result["human_approval_required"])

    def test_report_cannot_claim_high_model_confidence(self):
        responses = valid_responses()

        responses[-1] = AIMessage(
            content=(
                '{"investigation_summary":'
                '"The four models show high model confidence in an outer-race classification.",'
                '"uncertainties":'
                '["Physical inspection has not yet been performed."],'
                '"proposed_inspection_steps":'
                '["Ask a qualified technician to inspect the bearing.", '
                '"Review operating conditions and maintenance history.", '
                '"Consult the bearing manufacturer inspection guidance."]}'
            )
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "unsupported confidence or probability claim",
        ):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=FakeModel(responses),
            )

    def test_report_cannot_describe_different_confidence_levels(self):
        responses = valid_responses()

        responses[-1] = AIMessage(
            content=(
                '{"investigation_summary":'
                '"All four models classified this recording as Outer-race fault.",'
                '"uncertainties":'
                '["The four model families may have different levels of confidence in their predictions."],'
                '"proposed_inspection_steps":'
                '["Inspect the bearing raceway.",'
                '"Review operating conditions and maintenance history.",'
                '"Consult the bearing manufacturer inspection guidance."]}'
            )
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "unsupported confidence or probability claim",
        ):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=FakeModel(responses),
            )

    def test_report_cannot_describe_a_models_confidence(self):
        responses = valid_responses()

        responses[-1] = AIMessage(
            content=(
                '{"investigation_summary":'
                '"All four models classified this recording as Outer-race fault.",'
                '"uncertainties":'
                '["The classification does not provide evidence of physical damage, '
                'only a model confidence in the classification."],'
                '"proposed_inspection_steps":'
                '["Inspect the bearing raceway.",'
                '"Review operating conditions and maintenance history.",'
                '"Consult the bearing manufacturer inspection guidance."]}'
            )
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "unsupported confidence or probability claim",
        ):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=FakeModel(responses),
            )

    def test_report_rejects_fewer_than_three_inspection_steps(self):
        responses = valid_responses()
        responses[-1] = AIMessage(
            content=(
                '{"investigation_summary":"Classifier agreement only.",'
                '"uncertainties":["Physical inspection has not been performed."],'
                '"proposed_inspection_steps":'
                '["Inspect the bearing raceway.",'
                '"Review operating conditions."]}'
            )
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "invalid item count: proposed_inspection_steps",
        ):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=FakeModel(responses),
            )

    def test_report_rejects_inspection_step_over_250_characters(self):
        responses = valid_responses()
        long_step = "Inspect the bearing " + ("carefully " * 30)

        import json

        responses[-1] = AIMessage(
            content=json.dumps({
                "investigation_summary": "Classifier agreement only.",
                "uncertainties": [
                    "Physical inspection has not been performed."
                ],
                "proposed_inspection_steps": [
                    long_step,
                    "Review operating conditions.",
                    "Consult manufacturer guidance.",
                ],
            })
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "invalid item: proposed_inspection_steps",
        ):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=FakeModel(responses),
            )

    def test_report_can_explicitly_deny_probability_of_damage(self):
        responses = valid_responses()

        responses[-1] = AIMessage(
            content=(
                '{"investigation_summary":'
                '"All four model families classified this recording as '
                'Outer-race fault. This is not a probability of damage.",'
                '"uncertainties":'
                '["The classification is not physical confirmation of damage."],'
                '"proposed_inspection_steps":'
                '["Inspect the bearing raceway.",'
                '"Review operating conditions and maintenance history.",'
                '"Consult the bearing manufacturer inspection guidance."]}'
            )
        )

        result = run_maintenance_investigation(
            make_ml_result(),
            retriever=FakeRetriever(),
            model=FakeModel(responses),
        )

        self.assertIn(
            "not a probability",
            result["investigation_summary"],
        )
        self.assertTrue(result["human_approval_required"])

    def test_report_cannot_claim_likelihood_of_fault_from_agreement(self):
        responses = valid_responses()

        responses[-1] = AIMessage(
            content=(
                '{"investigation_summary":'
                '"Agreement among the models indicates the likelihood of damage.",'
                '"uncertainties":'
                '["Physical inspection has not yet been performed."],'
                '"proposed_inspection_steps":'
                '["Ask a qualified technician to inspect the bearing.", '
                '"Review operating conditions and maintenance history.", '
                '"Consult the bearing manufacturer inspection guidance."]}'
            )
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "unsupported confidence or probability claim",
        ):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=FakeModel(responses),
            )

    def test_invalid_final_report_structure_is_rejected(self):
        model = FakeModel([
            AIMessage(
                content="",
                tool_calls=[
                    make_tool_call(
                        "get_diagnostic_summary",
                        {"recording_id": "current_recording"},
                        "summary-1",
                    )
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    make_tool_call(
                        "search_maintenance_knowledge",
                        {"query": "bearing inspection"},
                        "search-1",
                    )
                ],
            ),
            AIMessage(content="The approved tool calls are complete."),
            AIMessage(
                content='{"investigation_summary":"Missing fields"}'
            ),
        ])

        with self.assertRaises(RuntimeError):
            run_maintenance_investigation(
                make_ml_result(),
                retriever=FakeRetriever(),
                model=model,
            )


if __name__ == "__main__":
    unittest.main()
