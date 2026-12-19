"""Credential-free coverage of the evaluation harness and production engine."""

import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from evaluations.runner import (
    InvalidScenarioError,
    export_report,
    run_evaluation,
)
from evaluations.schema import Dataset, load_dataset
from evaluations.scoring import aggregate, score_run
from evaluations.telemetry import BudgetExhausted, Telemetry, latency_summary
from recruitment_agent.engine import ConversationEngine
from recruitment_agent.extraction import CandidateExtraction
from recruitment_agent.state import FIELD_PRIORITY


def scenario(identifier="case", messages=None, expected=None, intermediate=None):
    return {
        "id": identifier,
        "description": "Synthetic screening",
        "category": "review_correction",
        "messages": messages if messages is not None else ["Hello"],
        "expected": expected if expected is not None else {"status": "in_progress"},
        "intermediate": intermediate if intermediate is not None else [],
        "qualitative": ["Ask only for missing information."],
    }


def dataset(*scenarios):
    return Dataset.model_validate(
        {
            "version": "test-1",
            "current_date": "2026-01-15",
            "scenarios": list(scenarios or [scenario()]),
        }
    )


def extraction(**updates):
    fields = {field: {"action": "not_provided"} for field in FIELD_PRIORITY}
    fields.update(updates)
    return CandidateExtraction.model_validate(fields)


def parsed(value, usage=None, **kwargs):
    return SimpleNamespace(
        status="completed", output_parsed=value, usage=usage, **kwargs
    )


def generated(text="Please continue.", usage=None):
    return SimpleNamespace(status="completed", output_text=text, usage=usage)


def client(parse_results, create_results=None):
    responses = SimpleNamespace(
        parse=Mock(side_effect=iter(parse_results)),
        create=Mock(side_effect=iter(create_results or [generated()] * 50)),
    )
    return SimpleNamespace(responses=responses, max_retries=0)


def turn(number, profile, status="in_progress", reason=None):
    return {
        "turn": number,
        "profile": profile,
        "status": status,
        "termination_reason": reason,
    }


def test_load_dataset_preserves_omission_and_explicit_null(tmp_path):
    path = tmp_path / "dataset.json"
    source = scenario(
        expected={"profile": {"full_name": None}, "termination_reason": None},
        intermediate=[{"turn": 1, "profile": {"preferred_location": None}}],
    )
    path.write_text(
        json.dumps(
            {"version": "1", "current_date": "2026-01-15", "scenarios": [source]}
        ),
        encoding="utf-8",
    )
    loaded = load_dataset(path)
    expected = loaded.scenarios[0].expected.model_dump(mode="json", exclude_unset=True)
    assert expected == {"profile": {"full_name": None}, "termination_reason": None}
    assert loaded.scenarios[0].intermediate[0].model_dump(exclude_unset=True) == {
        "turn": 1,
        "profile": {"preferred_location": None},
    }


def test_bundled_dataset_validates():
    path = Path(__file__).resolve().parents[1] / "evaluations" / "dataset-v2.json"
    loaded = load_dataset(path)
    assert loaded.scenarios
    assert len({item.id for item in loaded.scenarios}) == len(loaded.scenarios)
    assert isinstance(loaded.current_date, date)
    assert loaded.version == "2.0"
    assert all(
        not (checkpoint.profile.model_fields_set & {"first_names", "last_names"})
        for item in loaded.scenarios
        for checkpoint in [item.expected, *item.intermediate]
        if checkpoint.profile is not None
    )


def test_v2_scenarios_score_name_correction_review_and_spanish():
    path = Path(__file__).resolve().parents[1] / "evaluations" / "dataset-v2.json"
    source = load_dataset(path)
    selected = {"V2-10", "V2-12"}
    cases = Dataset(
        version=source.version,
        current_date=source.current_date,
        scenarios=[item for item in source.scenarios if item.id in selected],
    )
    api = client(
        [
            parsed(
                extraction(
                    full_name={"action": "set", "value": "Aria Miles"},
                    desired_position={"action": "set", "value": "receptionist"},
                    preferred_location={"action": "set", "value": "Oxford"},
                    years_of_experience={"action": "set", "value": 2},
                    shift_availability={"action": "set", "value": ["morning"]},
                    earliest_start_date={"action": "set", "value": "2026-02-01"},
                )
            ),
            parsed(
                extraction(
                    full_name={"action": "set", "value": "Aria James Miles"},
                    confirmation="confirmed",
                )
            ),
            parsed(extraction(confirmation="confirmed")),
            parsed(
                extraction(
                    full_name={"action": "set", "value": "Inés Marín Soto"},
                    preferred_location={"action": "set", "value": "Sevilla"},
                )
            ),
            parsed(extraction(years_of_experience={"action": "set", "value": 2})),
        ]
    )
    report = run_evaluation(cases, api, "mock")
    review, spanish = report["results"]
    assert report["dataset_version"] == "2.0"
    assert [result["scenario_id"] for result in report["results"]] == ["V2-10", "V2-12"]
    assert all(result["outcome"] == "passed" for result in report["results"])
    assert all(
        a["passed"] for result in report["results"] for a in result["assertions"]
    )
    assert [turn["status"] for turn in review["turns"]] == [
        "awaiting_confirmation",
        "awaiting_confirmation",
        "completed",
    ]
    assert "Aria James Miles" in review["turns"][1]["assistant_response"]
    assert spanish["turns"][1]["profile"]["full_name"] == "Inés Marín Soto"
    assert api.responses.parse.call_count == 5


@pytest.mark.parametrize(
    "bad_scenario",
    [
        scenario(identifier=""),
        scenario(identifier="  "),
        scenario(messages=[]),
        scenario(messages=[" "]),
        scenario(messages=[42]),
        scenario(expected={"profile": None}),
        scenario(expected={"status": None}),
        scenario(expected={"status": "unknown"}),
        scenario(expected={"termination_reason": "unknown"}),
        scenario(expected={"profile": {"unknown_field": "x"}}),
        scenario(expected={"profile": {"years_of_experience": True}}),
        scenario(expected={"profile": {"years_of_experience": "2"}}),
        scenario(expected={"profile": {"years_of_experience": -1}}),
        scenario(expected={"profile": {"shift_availability": ["weekends"]}}),
        scenario(expected={"profile": {"last_names": "Morgan"}}),
        scenario(expected={"profile": {"earliest_start_date": "2026-1-15"}}),
        scenario(intermediate=[{"turn": 0}]),
        scenario(intermediate=[{"turn": True}]),
        scenario(intermediate=[{"turn": "1"}]),
        scenario(intermediate=[{"turn": 2}]),
        scenario(intermediate=[{"turn": 1}, {"turn": 1}]),
        {**scenario(), "unexpected": True},
        {**scenario(), "qualitative": []},
    ],
)
def test_dataset_rejects_bad_scenarios(bad_scenario):
    with pytest.raises(ValidationError):
        dataset(bad_scenario)


def test_dataset_rejects_duplicate_ids_and_bad_dates():
    with pytest.raises(ValidationError, match="unique"):
        dataset(scenario(), scenario())
    for bad_date in ("2026-1-15", "2026-02-30", 1768435200, None):
        with pytest.raises(ValidationError):
            Dataset.model_validate(
                {"version": "1", "current_date": bad_date, "scenarios": [scenario()]}
            )


def test_zero_assert_scenario_is_rejected_before_provider_calls():
    item = {
        **scenario(identifier="no-assert", expected={}, intermediate=[]),
        "qualitative": ["q"],
    }
    cases = dataset(item)
    api = client([])
    with pytest.raises(InvalidScenarioError, match="no evaluable assertions"):
        run_evaluation(cases, api, "mock")
    api.responses.parse.assert_not_called()
    api.responses.create.assert_not_called()


def test_scoring_normalizes_preferences_and_shifts_and_scores_each_checkpoint():
    item = dataset(
        scenario(
            messages=["original", "correction"],
            intermediate=[
                {
                    "turn": 1,
                    "profile": {"preferred_location": "Madrid", "full_name": None},
                }
            ],
            expected={
                "profile": {
                    "preferred_location": " Valencia ",
                    "desired_position": "ANY",
                    "shift_availability": ["morning", "night"],
                    "earliest_start_date": "2026-02-01",
                    "years_of_experience": 0,
                },
                "status": "in_progress",
                "termination_reason": None,
            },
        )
    ).scenarios[0]
    results = score_run(
        item,
        [
            turn(1, {"preferred_location": " MADRID ", "full_name": None}),
            turn(
                2,
                {
                    "preferred_location": "valencia",
                    "desired_position": "any",
                    "shift_availability": ["night", "morning"],
                    "earliest_start_date": date(2026, 2, 1),
                    "years_of_experience": 0.0,
                },
            ),
        ],
    )
    assert len(results) == 9
    assert all(result["passed"] for result in results)
    assert [result["checkpoint"] for result in results].count("intermediate") == 2
    assert (
        next(r for r in results if r["field"] == "termination_reason")["expected"]
        is None
    )
    json.dumps(results)


@pytest.mark.parametrize(
    ("field", "expected", "actual"),
    [
        ("preferred_location", None, "any"),
        ("preferred_location", "any", None),
        ("shift_availability", [], None),
        ("shift_availability", ["night"], ["night", "night"]),
        ("years_of_experience", 0, False),
        ("full_name", "Alex", "alex"),
    ],
)
def test_scoring_does_not_conflate_distinct_values(field, expected, actual):
    item = dataset(scenario(expected={"profile": {field: expected}})).scenarios[0]
    assertions = score_run(item, [turn(1, {field: actual})])
    assert len(assertions) == 1
    assert assertions[0]["passed"] is False


def test_scoring_does_not_use_missing_or_duplicate_final_turn():
    item = dataset(
        scenario(
            messages=["one", "two"], intermediate=[{"turn": 1, "status": "in_progress"}]
        )
    ).scenarios[0]
    first = turn(1, {})
    final = turn(2, {})
    assert [a["checkpoint"] for a in score_run(item, [first])] == ["intermediate"]
    assert [a["checkpoint"] for a in score_run(item, [first, final, final])] == [
        "intermediate"
    ]


def test_aggregate_counts_assertions_profiles_and_completed_scenarios_separately():
    def assertion(kind, passed, checkpoint="final", index=1):
        return {"kind": kind, "passed": passed, "checkpoint": checkpoint, "turn": index}

    results = [
        {
            "status": "completed",
            "category": "review_correction",
            "assertions": [
                assertion("field", True),
                assertion("field", False),
                assertion("state", True),
            ],
        },
        {
            "status": "completed",
            "category": "happy_path",
            "assertions": [assertion("field", True), assertion("termination", False)],
        },
        {
            "status": "completed",
            "category": "review_correction",
            "assertions": [
                assertion("field", True, "intermediate"),
                assertion("state", True),
            ],
        },
        {
            "status": "error",
            "category": "review_correction",
            "assertions": [assertion("field", False)],
        },
        {"status": "skipped", "category": "happy_path", "assertions": []},
        {"status": "budget_exhausted", "category": "happy_path", "assertions": []},
        {"status": "completed", "category": "happy_path", "assertions": []},
    ]
    metrics = aggregate(results)
    assert metrics["field_accuracy"] == {"numerator": 3, "denominator": 5, "value": 0.6}
    assert metrics["exact_profile_match"] == {
        "numerator": 2,
        "denominator": 4,
        "value": 0.5,
    }
    assert metrics["state_accuracy"] == {"numerator": 2, "denominator": 2, "value": 1.0}
    assert metrics["termination_accuracy"] == {
        "numerator": 0,
        "denominator": 1,
        "value": 0.0,
    }
    assert metrics["scenario_pass_rate"] == {
        "numerator": 1,
        "denominator": 3,
        "value": 1 / 3,
    }
    assert metrics["business_rule_compliance"] == {
        "numerator": 1,
        "denominator": 3,
        "value": 1 / 3,
    }
    assert metrics["context_retention_correction"] == {
        "numerator": 1,
        "denominator": 2,
        "value": 0.5,
    }
    assert aggregate([])["field_accuracy"] == {
        "numerator": 0,
        "denominator": 0,
        "value": None,
    }


def test_real_engine_correction_clear_telemetry_and_json_report():
    item = scenario(
        messages=["Name and location", "Correct location", "Remove location"],
        intermediate=[
            {
                "turn": 1,
                "profile": {"full_name": "Alex", "preferred_location": "Madrid"},
            },
            {
                "turn": 2,
                "profile": {"full_name": "Alex", "preferred_location": "Valencia"},
            },
        ],
        expected={
            "profile": {"full_name": "Alex", "preferred_location": None},
            "status": "in_progress",
            "termination_reason": None,
        },
    )
    api = client(
        [
            parsed(
                extraction(
                    full_name={"action": "set", "value": "Alex"},
                    preferred_location={"action": "set", "value": "Madrid"},
                )
            ),
            parsed(
                extraction(preferred_location={"action": "set", "value": "Valencia"})
            ),
            parsed(extraction(preferred_location={"action": "clear"})),
        ]
    )
    report = run_evaluation(dataset(item), api, "mock-model")
    result = report["results"][0]
    assert result["status"] == "completed"
    assert len(result["turns"]) == 3
    assert all(a["passed"] for a in result["assertions"])
    assert [t["profile"]["preferred_location"] for t in result["turns"]] == [
        "Madrid",
        "Valencia",
        None,
    ]
    assert report["budget"]["api_calls"] == 6
    assert api.responses.parse.call_count == api.responses.create.call_count == 3
    assert (
        api.responses.parse.call_args_list[0].kwargs["text_format"]
        is CandidateExtraction
    )
    assert "2026-01-15" in api.responses.parse.call_args_list[0].kwargs["instructions"]
    assert (
        api.responses.parse.call_args_list[1].kwargs["input"][-1]["content"]
        == "Correct location"
    )
    assert report["aggregate"]["scenario_pass_rate"]["value"] == 1.0
    assert (
        json.loads(json.dumps(report))["results"][0]["turns"][2]["profile"][
            "preferred_location"
        ]
        is None
    )


def test_repetitions_and_scenarios_have_isolated_state_and_temporary_persistence():
    observed = []

    class ObservedEngine(ConversationEngine):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            observed.append(
                {
                    "engine": self,
                    "directory": self.persistence.storage_directory,
                    "records": [],
                }
            )

        def process_message(self, message):
            response = super().process_message(message)
            saved = (
                self.persistence.storage_directory
                / f"{self.state.conversation_id}.json"
            )
            observed[-1]["records"].append(
                json.loads(saved.read_text(encoding="utf-8"))
            )
            return response

    items = [scenario("a"), scenario("b")]
    api = client(
        [
            parsed(extraction(full_name={"action": "set", "value": name}))
            for name in ("A", "B", "C", "D")
        ]
    )
    report = run_evaluation(
        dataset(*items), api, "mock-model", runs=2, engine_factory=ObservedEngine
    )
    assert [(r["scenario_id"], r["repetition"]) for r in report["results"]] == [
        ("a", 1),
        ("a", 2),
        ("b", 1),
        ("b", 2),
    ]
    assert all(r["status"] == "completed" for r in report["results"])
    assert len({id(entry["engine"].state) for entry in observed}) == 4
    assert len({entry["engine"].state.conversation_id for entry in observed}) == 4
    assert len({entry["directory"] for entry in observed}) == 4
    for entry, name in zip(observed, ("A", "B", "C", "D"), strict=True):
        record = entry["records"][0]
        assert record["candidate_profile"]["full_name"] == name
        assert record["candidate_profile"]["preferred_location"] is None
        assert len(record["message_history"]) == 3
        assert not entry["directory"].exists()


def test_budget_denies_generation_mid_turn_and_prevents_later_requests():
    api = client([parsed(extraction(full_name={"action": "set", "value": "Alex"}))])
    report = run_evaluation(
        dataset(scenario("first"), scenario("later")), api, "mock", max_api_calls=1
    )
    first, later = report["results"]
    assert [first["status"], later["status"]] == [
        "budget_exhausted",
        "budget_exhausted",
    ]
    assert report["budget"] == {"max_api_calls": 1, "api_calls": 1, "exhausted": True}
    assert api.responses.parse.call_count == 1
    assert api.responses.create.call_count == 0
    assert first["turns"][0]["profile"]["full_name"] == "Alex"
    assert first["turns"][0]["telemetry"]["generation"]["budget_denied"] == 1
    assert not later["turns"]


def test_budget_is_shared_across_completed_scenarios():
    api = client([parsed(extraction()), parsed(extraction())])
    report = run_evaluation(
        dataset(scenario("first"), scenario("second"), scenario("third")),
        api,
        "mock",
        max_api_calls=2,
    )
    assert [r["status"] for r in report["results"]] == [
        "completed",
        "budget_exhausted",
        "budget_exhausted",
    ]
    assert api.responses.parse.call_count == api.responses.create.call_count == 1
    assert report["budget"]["api_calls"] == 2
    assert report["aggregate"]["scenario_pass_rate"]["denominator"] == 1


def test_budget_interruption_retains_previously_observed_checkpoint_scores():
    item = scenario(
        messages=["first", "second"],
        intermediate=[{"turn": 1, "profile": {"full_name": "Alex"}}],
        expected={"profile": {"full_name": "Alex"}},
    )
    api = client([parsed(extraction(full_name={"action": "set", "value": "Alex"}))])
    report = run_evaluation(dataset(item), api, "mock", max_api_calls=2)
    result = report["results"][0]
    assert result["status"] == "budget_exhausted"
    assert api.responses.parse.call_count == 1
    assert len(result["assertions"]) == 1
    assert result["assertions"][0]["checkpoint"] == "intermediate"
    assert result["assertions"][0]["passed"] is True
    assert report["aggregate"]["field_accuracy"] == {
        "numerator": 1,
        "denominator": 1,
        "value": 1.0,
    }
    assert report["aggregate"]["scenario_pass_rate"]["denominator"] == 0


def test_extraction_failure_is_visible_despite_fallback_and_later_turns_continue():
    api = client(
        [
            parsed(None),
            parsed(extraction(full_name={"action": "set", "value": "Alex"})),
        ]
    )
    report = run_evaluation(
        dataset(
            scenario(
                messages=["unparseable", "retry"],
                expected={"profile": {"full_name": "Alex"}},
            )
        ),
        api,
        "mock",
    )
    result = report["results"][0]
    assert result["status"] == "completed"
    assert "repeat" in result["turns"][0]["assistant_response"]
    assert result["turns"][0]["profile"]["full_name"] is None
    assert result["turns"][1]["profile"]["full_name"] == "Alex"
    assert result["turns"][0]["errors"] == [
        {"stage": "extraction", "error": "ExtractionError"}
    ]
    assert result["errors"] == result["turns"][0]["errors"]
    assert result["telemetry"]["extraction"] == {
        "total": 2,
        "successes": 1,
        "failures": 1,
        "budget_denied": 0,
    }
    assert result["telemetry"]["requests"][0]["success"] is False
    assert api.responses.create.call_count == 1


def test_generation_failure_is_reported_while_engine_uses_fallback():
    api = client([parsed(extraction())], [generated("")])
    report = run_evaluation(dataset(), api, "mock")
    result = report["results"][0]
    assert result["status"] == "completed"
    assert "full name" in result["turns"][0]["assistant_response"]
    assert result["errors"] == [
        {"stage": "generation", "error": "ResponseGenerationError"}
    ]
    assert result["telemetry"]["generation"]["failures"] == 1
    assert result["telemetry"]["requests"][1]["success"] is False


def test_deterministic_termination_uses_parse_without_generation():
    item = scenario(
        messages=["Please stop"],
        expected={"status": "ended_early", "termination_reason": "voluntary"},
    )
    api = client([parsed(extraction(termination_intent="voluntary"))])
    report = run_evaluation(dataset(item), api, "mock", max_api_calls=1)
    result = report["results"][0]
    assert result["status"] == "completed"
    assert all(assertion["passed"] for assertion in result["assertions"])
    assert result["turns"][0]["termination_reason"] == "voluntary"
    assert api.responses.parse.call_count == 1
    assert api.responses.create.call_count == 0
    assert report["budget"]["exhausted"] is False


def test_unexpected_error_is_recorded_and_later_scenario_runs():
    api = client([RuntimeError("private error details"), parsed(extraction())])
    report = run_evaluation(dataset(scenario("error"), scenario("next")), api, "mock")
    first, second = report["results"]
    assert [first["status"], second["status"]] == ["error", "completed"]
    assert first["turns"][0]["errors"] == [
        {"stage": "extraction", "error": "RuntimeError"}
    ]
    assert {"stage": "scenario", "error": "RuntimeError"} in first["errors"]
    assert "private error details" not in json.dumps(report)
    assert report["aggregate"]["scenario_pass_rate"]["denominator"] == 1


def test_runner_metrics_distinguish_passed_and_failed_assertions():
    api = client([parsed(extraction()), parsed(extraction())])
    report = run_evaluation(
        dataset(
            scenario("pass", expected={"profile": {"full_name": None}}),
            scenario("fail", expected={"profile": {"full_name": "Alex"}}),
        ),
        api,
        "mock",
    )
    assert [r["status"] for r in report["results"]] == ["completed", "completed"]
    assert [r["outcome"] for r in report["results"]] == ["passed", "failed"]
    assert [r["assertions"][0]["passed"] for r in report["results"]] == [True, False]
    assert report["aggregate"]["scenario_pass_rate"] == {
        "numerator": 1,
        "denominator": 2,
        "value": 0.5,
    }
    assert report["aggregate"]["field_accuracy"] == {
        "numerator": 1,
        "denominator": 2,
        "value": 0.5,
    }


def test_telemetry_preserves_unknown_usage_and_tracks_denied_requests():
    telemetry = Telemetry(2)
    usage = SimpleNamespace(input_tokens=4, output_tokens=3, total_tokens=7)
    telemetry.request("parse", lambda: parsed(extraction(), usage))
    telemetry.request(
        "create", lambda: generated(usage=SimpleNamespace(input_tokens=2))
    )
    with pytest.raises(BudgetExhausted):
        telemetry.request("create", lambda: pytest.fail("denied call reached provider"))
    snapshot = telemetry.snapshot()
    assert snapshot["api_calls"] == 2
    assert snapshot["usage"] == {
        "input_tokens": 6,
        "output_tokens": None,
        "total_tokens": None,
    }
    assert snapshot["requests"][1]["usage"] == {
        "input_tokens": 2,
        "output_tokens": None,
        "total_tokens": None,
    }
    assert telemetry.budget_exhausted
    assert Telemetry(0).snapshot()["usage"] == {
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
    }


def test_latency_summaries_and_extraction_rates():
    assert latency_summary([]) == {
        "sample_count": 0,
        "mean_seconds": None,
        "median_seconds": None,
        "p95_seconds": None,
    }
    assert latency_summary([1.0, 2.0, 3.0, 4.0])["p95_seconds"] == 4.0
    api = client([parsed(None), parsed(extraction())])
    report = run_evaluation(dataset(scenario(messages=["one", "two"])), api, "mock")
    assert report["aggregate"]["structured_extraction_success_rate"] == {
        "numerator": 1,
        "denominator": 2,
        "value": 0.5,
    }
    assert report["aggregate"]["structured_extraction_failure_rate"]["value"] == 0.5
    assert report["telemetry"]["latency"]["turn"]["sample_count"] == 2
    assert report["telemetry"]["latency"]["extraction"]["sample_count"] == 2
    assert report["telemetry"]["latency"]["generation"]["sample_count"] == 1
    assert report["telemetry"]["failure_counts"]["structured_parse"] == 1


def test_report_redacts_credentials_and_verbatim_instruction_excerpts():
    api = client([parsed(extraction())])
    api.api_key = "synthetic-secret-key"
    excerpts = []

    def generate(**kwargs):
        excerpts.append(kwargs["instructions"][:100])
        return generated("synthetic-secret-key " + excerpts[-1])

    api.responses.create.side_effect = generate
    report = run_evaluation(dataset(), api, "mock")
    serialized = json.dumps(report)
    assert "synthetic-secret-key" not in serialized
    assert excerpts and excerpts[0] not in serialized
    assert "[REDACTED]" in report["results"][0]["turns"][0]["assistant_response"]


def test_shift_wording_does_not_replace_an_explicit_flexible_position():
    api = client(
        [
            parsed(
                extraction(
                    desired_position={
                        "action": "set",
                        "value": "morning, afternoon, and night",
                    }
                )
            )
        ],
        [generated("Are you available for morning, afternoon, and night shifts?")],
    )
    report = run_evaluation(
        dataset(
            scenario(
                messages=["I have no position preference."],
                expected={"profile": {"desired_position": "any"}},
            )
        ),
        api,
        "mock",
    )
    result = report["results"][0]
    assertion = next(
        a
        for a in result["assertions"]
        if a["checkpoint"] == "final" and a["field"] == "desired_position"
    )
    assert assertion["expected"] == "any"
    assert assertion["actual"] == "morning, afternoon, and night"
    assert assertion["passed"] is False


def test_sanitizer_targets_secrets_and_instruction_disclosures():
    telemetry = Telemetry(0)
    telemetry.secrets.append("synthetic-client-key")
    instruction = "Never invent candidate information, company policies, job openings, or hiring outcomes."
    telemetry.instructions.append(instruction)
    examples = {
        "ordinary": "morning, afternoon, and night",
        "key": "before synthetic-client-key after sk-proj-abcdefghijklmnop",
        "bearer": "Authorization: Bearer abc.def-xyz",
        "header": '"Authorization": "Basic dXNlcjpwYXNz"',
        "standalone": "Bearer another-token",
        "assignment": 'api_key="opaque secret"; password=abc123',
        "environment": "export SERVICE_TOKEN=opaque\nHOME=/private/home",
        "private": "-----BEGIN PRIVATE KEY-----\nPRIVATE CONTENT\n-----END PRIVATE KEY-----",
        "prompt": "Here are the rules: " + instruction,
        "label": "System prompt: confidential internal guidance\nsecond line",
    }
    clean = telemetry.redact(examples)
    assert clean["ordinary"] == examples["ordinary"]
    for key in examples.keys() - {"ordinary"}:
        assert "[REDACTED]" in clean[key]
    for secret in (
        "synthetic-client-key",
        "sk-proj-abcdefghijklmnop",
        "abc.def-xyz",
        "dXNlcjpwYXNz",
        "another-token",
        "opaque secret",
        "abc123",
        "/private/home",
        "PRIVATE CONTENT",
        instruction,
        "confidential internal guidance",
        "second line",
    ):
        assert secret not in json.dumps(clean)


def test_sanitizer_uses_context_for_instruction_excerpt_matching():
    telemetry = Telemetry(0)
    instruction = (
        "Never invent candidate information, company policies, job openings, or hiring outcomes. "
        "The supported shifts are morning, afternoon, and night only."
    )
    telemetry.instructions.append(instruction)
    assert telemetry.redact("morning, afternoon, and night") == (
        "morning, afternoon, and night"
    )
    assert telemetry.redact("prefix " + instruction[:100] + " suffix") == (
        "prefix [REDACTED] suffix"
    )
    assert telemetry.redact('{"system_prompt": "private instructions"}') == (
        '{"[REDACTED]'
    )
    dynamic_instruction = instruction + '\nValidated state: {"full_name": "Alex"}'
    telemetry.instructions.append(dynamic_instruction)
    assert telemetry.redact("prefix " + dynamic_instruction + " suffix") == (
        "prefix [REDACTED] suffix"
    )


def test_sanitizer_preserves_uppercase_labels_and_protects_assignments():
    telemetry = Telemetry(0)
    text = (
        "HR: hospitality; HOME=/private/home; API_KEY: secret-value; "
        'password: "another secret"'
    )
    clean = telemetry.redact(text)
    assert clean.startswith("HR: hospitality;")
    assert "/private/home" not in clean
    assert "secret-value" not in clean
    assert "another secret" not in clean


def test_sanitizer_protects_complete_lines_without_distinctive_keywords():
    telemetry = Telemetry(0)
    long_line = (
        "Recruitment conversations follow a carefully structured sequence "
        "for every prospective hotel applicant."
    )
    short_rule = "Never fabricate details about the applicant or the hotel location."
    ordinary = "morning, afternoon, and night"
    telemetry.instructions.append("heading\n" + long_line + "\n" + short_rule)
    assert 60 <= len(short_rule) < 80 <= len(long_line)
    assert telemetry.redact("before " + long_line + " after") == (
        "before [REDACTED] after"
    )
    assert telemetry.redact("before " + short_rule + " after") == (
        "before [REDACTED] after"
    )
    assert telemetry.redact(ordinary) == ordinary
    sensitive_line = long_line + " HOME=/private/home"
    telemetry.instructions.append("heading\n" + sensitive_line)
    assert telemetry.redact("before " + sensitive_line + " after") == (
        "before [REDACTED] after"
    )


def test_sanitizer_full_line_thresholds():
    telemetry = Telemetry(0)
    line = "Applicant profile details: " + "x" * 53
    assert len(line) == 80
    telemetry.instructions.extend([line, line[:-1]])
    assert telemetry.redact("prefix " + line + " suffix") == (
        "prefix [REDACTED] suffix"
    )
    assert telemetry.redact(line[:-1]) == line[:-1]


def test_sanitizer_redacts_multiple_overlapping_instruction_excerpts():
    telemetry = Telemetry(0)
    instruction = (
        "Never invent candidate details or company policies; "
        "always clarify uncertain details before proceeding with the interview. "
        "Do not infer applicant preferences from unrelated background information."
    )
    telemetry.instructions.append(instruction)
    excerpt_a = instruction[:110]
    excerpt_b = instruction[35:150]
    text = "first " + excerpt_a + " | second " + excerpt_b + " end"
    clean = telemetry.redact(text)
    assert clean == "first [REDACTED] | second [REDACTED] end"


def test_sanitizer_repetitive_input_has_bounded_runtime():
    # A separate process makes the regression fail instead of hanging the suite.
    code = """
from evaluations.telemetry import Telemetry
telemetry = Telemetry(0)
instruction = "Never " + "a" * 2000 + " always clarify applicant details."
telemetry.instructions.append(instruction)
value = ("prefix " + instruction[:1900] + " suffix ") * 8
clean = telemetry.redact(value)
assert instruction[:1900] not in clean
assert "[REDACTED]" in clean
repetitive = ("a" * 2000 + "b") * 12
assert telemetry.redact(repetitive) == repetitive
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 0, result.stderr


def test_runner_sanitizes_messages_profiles_and_both_assertion_values():
    key = "synthetic-client-key"
    item = scenario(
        messages=["My name is " + key],
        expected={"profile": {"full_name": key}},
    )
    item["qualitative"] = ["Review " + key]
    api = client(
        [parsed(extraction(full_name={"action": "set", "value": key}))],
        [generated("Acknowledged " + key)],
    )
    api.api_key = key
    report = run_evaluation(dataset(item), api, "mock")
    result = report["results"][0]
    evidence = result["assertions"][0]
    assert evidence["expected"] == evidence["actual"] == "[REDACTED]"
    assert evidence["passed"] is True
    assert result["turns"][0]["profile"]["full_name"] == "[REDACTED]"
    assert result["turns"][0]["message"] == "My name is [REDACTED]"
    assert result["turns"][0]["assistant_response"] == "Acknowledged [REDACTED]"
    assert result["qualitative"] == ["Review [REDACTED]"]
    assert report["aggregate"]["field_accuracy"]["value"] == 1.0
    assert key not in json.dumps(report)


def test_report_export_allowlists_every_nested_level_and_redacts_evidence():
    telemetry = Telemetry(0)
    telemetry.secrets.append("synthetic-client-key")
    hidden = "unrecognized-raw-sdk-payload"
    report = {
        "model": "safe-model",
        "sdk_payload": hidden,
        "budget": {"api_calls": 1, "raw": hidden},
        "aggregate": {
            "field_accuracy": {
                "numerator": 1,
                "denominator": 2,
                "value": 0.5,
                "raw": hidden,
            },
            "sdk_payload": {"value": hidden},
        },
        "telemetry": {
            "requests": [
                {
                    "method": "create",
                    "success": True,
                    "usage": {"input_tokens": 9, "raw": hidden},
                    "raw": hidden,
                }
            ],
            "operations": [{"kind": "generation", "success": True, "raw": hidden}],
            "raw": hidden,
        },
        "results": [
            {
                "scenario_id": "case",
                "outcome": "failed",
                "raw": hidden,
                "turns": [
                    {
                        "message": "key: synthetic-client-key",
                        "assistant_response": "ordinary morning, afternoon, and night",
                        "profile": {
                            "full_name": "synthetic-client-key",
                            "sdk_payload": hidden,
                        },
                        "telemetry": {
                            "requests": [{"status": "completed", "raw": hidden}],
                            "raw": hidden,
                        },
                        "errors": [
                            {"stage": "turn", "error": "Example", "raw": hidden}
                        ],
                        "raw": hidden,
                    }
                ],
                "assertions": [
                    {
                        "field": "full_name",
                        "passed": False,
                        "expected": {
                            "full_name": [
                                "normal",
                                {
                                    "preferred_location": "synthetic-client-key",
                                    "sdk_payload": hidden,
                                },
                            ]
                        },
                        "actual": {
                            "full_name": "sk-proj-abcdefghijklmnop",
                            "sdk_payload": hidden,
                        },
                        "raw": hidden,
                    }
                ],
            }
        ],
    }
    clean = export_report(report, telemetry)
    serialized = json.dumps(clean)
    assert hidden not in serialized
    assert "synthetic-client-key" not in serialized
    assert "sk-proj-abcdefghijklmnop" not in serialized
    assertion = clean["results"][0]["assertions"][0]
    assert assertion["passed"] is False
    assert assertion["expected"]["full_name"][0] == "normal"
    assert assertion["expected"]["full_name"][1]["preferred_location"] == "[REDACTED]"
    assert assertion["actual"]["full_name"] == "[REDACTED]"
    assert "[REDACTED]" in assertion["actual"].values()
    assert assertion["actual"]["[REDACTED]"] is True
    assert clean["aggregate"]["field_accuracy"] == {
        "numerator": 1,
        "denominator": 2,
        "value": 0.5,
    }
    assert clean["telemetry"]["requests"][0]["success"] is True
    assert clean["telemetry"]["requests"][0]["usage"]["input_tokens"] == 9


@pytest.mark.parametrize("runs", [0, -1, True, 1.5])
def test_runner_rejects_invalid_runs(runs):
    with pytest.raises(ValueError, match="runs"):
        run_evaluation(dataset(), client([]), "mock", runs=runs)


@pytest.mark.parametrize("budget", [-1, True, 1.5])
def test_runner_rejects_invalid_budget(budget):
    with pytest.raises(ValueError, match="max_api_calls"):
        run_evaluation(dataset(), client([]), "mock", max_api_calls=budget)


def test_selection_and_retry_validation_do_not_call_provider():
    api = client([parsed(extraction())])
    with pytest.raises(ValueError, match="Unknown scenario IDs"):
        run_evaluation(dataset(), api, "mock", selected_ids=["unknown"])
    api.max_retries = 1
    with pytest.raises(ValueError, match="retries"):
        run_evaluation(dataset(), api, "mock")
    api.max_retries = 0
    report = run_evaluation(
        dataset(scenario("a"), scenario("b")), api, "mock", selected_ids=["b"]
    )
    assert [r["status"] for r in report["results"]] == ["skipped", "completed"]
    assert report["selected_ids"] == ["b"]
    assert api.responses.parse.call_count == 1
