"""Run synthetic scenarios against the production conversation engine."""

from datetime import date, datetime, timezone
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Callable, Iterable

from recruitment_agent.engine import ConversationEngine
from recruitment_agent.extraction import CandidateExtractor
from recruitment_agent.persistence import ConversationPersistence
from recruitment_agent.responses import RecruitmentResponseGenerator

from evaluations.scoring import aggregate, score_run
from evaluations.schema import Dataset
from evaluations.telemetry import (
    BudgetedClient,
    BudgetExhausted,
    InstrumentedExtractor,
    InstrumentedGenerator,
    Telemetry,
    latency_summary,
)


# Report fields are explicit at every object boundary. Unknown provider metadata
# is never exported, even if an upstream object gains new fields in the future.
_SCALAR = object()
_EVIDENCE = object()
_PROFILE = {
    name: _EVIDENCE
    for name in (
        "full_name",
        "desired_position",
        "years_of_experience",
        "shift_availability",
        "earliest_start_date",
        "preferred_location",
    )
}
_USAGE = {name: _SCALAR for name in ("input_tokens", "output_tokens", "total_tokens")}
_LATENCY = {
    name: _SCALAR
    for name in ("sample_count", "mean_seconds", "median_seconds", "p95_seconds")
}
_COUNTS = {
    name: _SCALAR for name in ("total", "successes", "failures", "budget_denied")
}
_REQUEST = {
    **{
        name: _SCALAR
        for name in (
            "method",
            "latency_seconds",
            "success",
            "status",
            "error",
            "failure_kind",
        )
    },
    "usage": _USAGE,
}
_OPERATION = {name: _SCALAR for name in ("kind", "latency_seconds", "success", "error")}
_TELEMETRY = {
    "api_calls": _SCALAR,
    "usage": _USAGE,
    "request_failures": _SCALAR,
    "failure_counts": {
        name: _SCALAR
        for name in ("api_exception", "provider_response", "structured_parse")
    },
    "latency": {name: _LATENCY for name in ("extraction", "generation", "turn")},
    "extraction": _COUNTS,
    "generation": _COUNTS,
    "requests": [_REQUEST],
    "operations": [_OPERATION],
}
_ERROR = {name: _SCALAR for name in ("stage", "error")}
_TURN = {
    **{
        name: _SCALAR
        for name in (
            "turn",
            "finished",
            "message",
            "assistant_response",
            "status",
            "termination_reason",
            "latency_seconds",
        )
    },
    "profile": _PROFILE,
    "errors": [_ERROR],
    "telemetry": _TELEMETRY,
}
_ASSERTION = {
    **{name: _SCALAR for name in ("checkpoint", "turn", "kind", "field", "passed")},
    "expected": _EVIDENCE,
    "actual": _EVIDENCE,
}
_RESULT = {
    **{
        name: _SCALAR
        for name in (
            "scenario_id",
            "description",
            "category",
            "repetition",
            "status",
            "outcome",
        )
    },
    "turns": [_TURN],
    "assertions": [_ASSERTION],
    "qualitative": [_SCALAR],
    "errors": [_ERROR],
    "telemetry": _TELEMETRY,
}
_METRIC = {name: _SCALAR for name in ("numerator", "denominator", "value")}
_REPORT = {
    **{
        name: _SCALAR
        for name in (
            "timestamp",
            "model",
            "dataset_version",
            "current_date",
            "runs",
            "scenario_count",
            "selected_scenario_count",
            "planned_run_count",
        )
    },
    "selected_ids": [_SCALAR],
    "budget": {name: _SCALAR for name in ("max_api_calls", "api_calls", "exhausted")},
    "telemetry": _TELEMETRY,
    "aggregate": {
        name: _METRIC
        for name in (
            "field_accuracy",
            "exact_profile_match",
            "state_accuracy",
            "termination_accuracy",
            "scenario_pass_rate",
            "business_rule_compliance",
            "context_retention_correction",
            "structured_extraction_success_rate",
            "structured_extraction_failure_rate",
        )
    },
    "results": [_RESULT],
}


def _project(value: Any, schema: Any) -> Any:
    """Keep only allowed JSON values; unexpected structures are not serialized."""
    if schema is _EVIDENCE:
        if isinstance(value, dict):
            return _project(value, _PROFILE)
        if isinstance(value, list):
            return [_project(item, _EVIDENCE) for item in value]
        return _project(value, _SCALAR)
    if schema is _SCALAR:
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        return "[REDACTED]"
    if value is None:
        return None
    if isinstance(schema, list):
        if not isinstance(value, list):
            return "[REDACTED]"
        return [_project(item, schema[0]) for item in value]
    if not isinstance(value, dict):
        return "[REDACTED]"
    projected = {
        key: _project(value[key], sub) for key, sub in schema.items() if key in value
    }
    if schema is _PROFILE and any(key not in _PROFILE for key in value):
        projected["[REDACTED]"] = True
    return projected


def export_report(report: dict[str, Any], telemetry: Telemetry) -> dict[str, Any]:
    """Project a report onto the public schema, then sanitize all retained text."""
    return telemetry.redact(_project(report, _REPORT))


class InvalidScenarioError(ValueError):
    """A runnable scenario must define at least one evaluable assertion."""


def validate_runnable_dataset(dataset: Dataset) -> None:
    """Ensure every scenario has at least one evaluable assertion."""
    for scenario in dataset.scenarios:
        assertion_count = 0
        for checkpoint in [scenario.expected, *scenario.intermediate]:
            expected = checkpoint.model_dump(exclude_unset=True)
            if expected.get("profile"):
                assertion_count += len(expected["profile"])
            if "status" in expected:
                assertion_count += 1
            if "termination_reason" in expected:
                assertion_count += 1
        if assertion_count == 0:
            raise InvalidScenarioError(
                f"Scenario {scenario.id} has no evaluable assertions. "
                "Add at least one explicit final or intermediate assertion."
            )


def run_evaluation(
    dataset: Any,
    client: Any,
    model: str,
    runs: int = 1,
    max_api_calls: int = 200,
    selected_ids: Iterable[str] | None = None,
    engine_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Evaluate with an injected client; factories receive engine constructor kwargs.

    The caller must disable retries on an actual provider client, so each proxied
    invocation represents at most one network request. No client is created here.
    """
    validate_runnable_dataset(dataset)
    if isinstance(runs, bool) or not isinstance(runs, int) or runs < 1:
        raise ValueError("runs must be a positive integer")
    if (
        isinstance(max_api_calls, bool)
        or not isinstance(max_api_calls, int)
        or max_api_calls < 0
    ):
        raise ValueError("max_api_calls must be a nonnegative integer")
    retries = getattr(client, "max_retries", 0)
    if isinstance(retries, int) and retries != 0:
        raise ValueError(
            "client retries must be disabled to enforce the request budget"
        )
    selected = None if selected_ids is None else set(selected_ids)
    known_ids = {scenario.id for scenario in dataset.scenarios}
    if selected is not None and selected - known_ids:
        raise ValueError(
            "Unknown scenario IDs: " + ", ".join(sorted(selected - known_ids))
        )
    fixed_date = dataset.current_date
    if isinstance(fixed_date, str):
        fixed_date = date.fromisoformat(fixed_date)
    telemetry = Telemetry(max_api_calls)
    budgeted_client = BudgetedClient(client, telemetry)
    factory = engine_factory or ConversationEngine
    results: list[dict[str, Any]] = []

    for scenario in dataset.scenarios:
        for repetition in range(1, runs + 1):
            result: dict[str, Any] = {
                "scenario_id": scenario.id,
                "description": scenario.description,
                "category": scenario.category,
                "repetition": repetition,
                "status": "pending",
                "turns": [],
                "assertions": [],
                "qualitative": list(scenario.qualitative),
                "errors": [],
            }
            results.append(result)
            request_start, operation_start = (
                len(telemetry.requests),
                len(telemetry.operations),
            )
            if selected is not None and scenario.id not in selected:
                result["status"] = "skipped"
            elif telemetry.budget_exhausted:
                result["status"] = "budget_exhausted"
            else:
                try:
                    with TemporaryDirectory(prefix="recruitment-eval-") as directory:
                        extractor = InstrumentedExtractor(
                            CandidateExtractor(
                                budgeted_client, model, current_date=fixed_date
                            ),
                            telemetry,
                        )
                        generator = InstrumentedGenerator(
                            RecruitmentResponseGenerator(budgeted_client, model),
                            telemetry,
                        )
                        engine = factory(
                            extractor=extractor,
                            response_generator=generator,
                            persistence=ConversationPersistence(directory),
                            current_date=fixed_date,
                            language=scenario.language,
                        )
                        for index, message in enumerate(scenario.messages, 1):
                            turn_request_start = len(telemetry.requests)
                            turn_operation_start = len(telemetry.operations)
                            started = perf_counter()
                            response = None
                            turn_error = None
                            try:
                                response = engine.process_message(message)
                            except Exception as error:
                                turn_error = type(error).__name__
                                raise
                            finally:
                                state = engine.state
                                profile = state.candidate.model_dump(mode="json")
                                if "full_name" not in profile:
                                    # Older production models expose a computed display name.
                                    if not hasattr(state.candidate, "full_name"):
                                        raise ValueError(
                                            "candidate profile must expose full_name"
                                        )
                                    profile["full_name"] = state.candidate.full_name
                                profile.pop("first_names", None)
                                profile.pop("last_names", None)
                                turn_telemetry = telemetry.snapshot(
                                    turn_request_start, turn_operation_start
                                )
                                errors = [
                                    {"stage": op["kind"], "error": op["error"]}
                                    for op in turn_telemetry["operations"]
                                    if op["error"] is not None
                                ]
                                if turn_error and not errors:
                                    errors.append(
                                        {"stage": "turn", "error": turn_error}
                                    )
                                result["errors"].extend(errors)
                                result["turns"].append(
                                    {
                                        "turn": index,
                                        "finished": turn_error is None,
                                        "message": message,
                                        "assistant_response": response,
                                        "profile": profile,
                                        "status": state.status,
                                        "termination_reason": state.early_termination_reason,
                                        "latency_seconds": perf_counter() - started,
                                        "errors": errors,
                                        "telemetry": turn_telemetry,
                                    }
                                )
                        result["status"] = "completed"
                except BudgetExhausted:
                    result["status"] = "budget_exhausted"
                except Exception as error:
                    result["status"] = "error"
                    result["errors"].append(
                        {"stage": "scenario", "error": type(error).__name__}
                    )
            result["telemetry"] = telemetry.snapshot(request_start, operation_start)
            records = {
                turn["turn"]: turn for turn in result["turns"] if turn["finished"]
            }
            checkpoints = [
                (checkpoint.turn, checkpoint) for checkpoint in scenario.intermediate
            ] + [(len(scenario.messages), scenario.expected)]
            for turn_number, checkpoint in checkpoints:
                record = records.get(turn_number)
                if record is None or checkpoint.profile is None:
                    continue
                missing = checkpoint.profile.model_fields_set - record["profile"].keys()
                if missing:
                    result["status"] = "error"
                    result["errors"].append(
                        {
                            "stage": "scoring",
                            "error": "Missing profile fields: "
                            + ", ".join(sorted(missing)),
                        }
                    )
            result["assertions"] = score_run(
                scenario, [turn for turn in result["turns"] if turn["finished"]]
            )
            if result["status"] == "completed":
                result["outcome"] = (
                    "passed"
                    if result["assertions"]
                    and all(assertion["passed"] for assertion in result["assertions"])
                    else "failed"
                )
            else:
                result["outcome"] = result["status"]

    metrics = aggregate(results)
    extraction = telemetry.snapshot()["extraction"]
    attempts = extraction["successes"] + extraction["failures"]
    for label, count in (
        ("success", extraction["successes"]),
        ("failure", extraction["failures"]),
    ):
        metrics[f"structured_extraction_{label}_rate"] = {
            "numerator": count,
            "denominator": attempts,
            "value": count / attempts if attempts else None,
        }
    total_telemetry = telemetry.snapshot()
    total_telemetry["latency"]["turn"] = latency_summary(
        [turn["latency_seconds"] for result in results for turn in result["turns"]]
    )
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": model,
        "dataset_version": dataset.version,
        "current_date": fixed_date.isoformat(),
        "runs": runs,
        "scenario_count": len(dataset.scenarios),
        "selected_scenario_count": len(selected)
        if selected is not None
        else len(dataset.scenarios),
        "planned_run_count": len(dataset.scenarios) * runs,
        "selected_ids": sorted(selected) if selected is not None else None,
        "budget": {
            "max_api_calls": max_api_calls,
            "api_calls": len(telemetry.requests),
            "exhausted": telemetry.budget_exhausted,
        },
        "telemetry": total_telemetry,
        "aggregate": metrics,
        "results": results,
    }
    return export_report(report, telemetry)
