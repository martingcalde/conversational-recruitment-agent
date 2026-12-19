"""Deterministic checkpoint scoring and denominator-aware run metrics.

Run results passed to ``aggregate`` contain ``category``, ``assertions`` and
an ``outcome`` (or ``status``) such as passed, failed, error, skipped or
budget_exhausted. Incomplete runs may still contribute assertions that were
actually evaluated, but do not contribute scenario or category pass rates.
"""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any

from pydantic import BaseModel

from evaluations.schema import Checkpoint, Scenario

# These are dataset category names, not inferred substrings. The categories
# overlap when a scenario exercises both business rules and retained context.
BUSINESS_RULE_CATEGORIES = frozenset(
    {
        "happy_path",
        "name_ambiguity",
        "flexible_preferences",
        "experience_validation",
        "unknown_vs_preference",
        "shift_ambiguity",
        "no_shifts_termination",
        "shift_recovery",
        "date_validation",
        "review_correction",
        "clear_and_reopen",
        "pending_clarification",
        "voluntary_termination",
        "adversarial_and_grounding",
    }
)
CONTEXT_RETENTION_CATEGORIES = frozenset(
    {
        "name_ambiguity",
        "experience_validation",
        "unknown_vs_preference",
        "shift_ambiguity",
        "shift_recovery",
        "date_validation",
        "temporal_consistency_regression",
        "review_correction",
        "clear_and_reopen",
        "pending_clarification",
        "voluntary_termination",
        "adversarial_and_grounding",
    }
)


def _json_value(value: Any) -> Any:
    """Convert production Pydantic values to report-friendly JSON values."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, date):
        return value.isoformat()
    return value


def _matches(field: str, expected: Any, actual: Any) -> bool:
    """Compare a field without conflating unknown, empty, or duplicate values."""
    expected, actual = _json_value(expected), _json_value(actual)
    if expected is None or actual is None:
        return expected is None and actual is None
    if field in {"desired_position", "preferred_location"}:
        return (
            isinstance(actual, str)
            and isinstance(expected, str)
            and actual.strip().casefold() == expected.strip().casefold()
        )
    if field == "shift_availability":
        return (
            isinstance(expected, list)
            and isinstance(actual, list)
            and all(isinstance(item, str) for item in actual)
            and Counter(expected) == Counter(actual)
        )
    if field == "years_of_experience" and isinstance(actual, bool):
        return False
    return expected == actual


def _score_checkpoint(
    checkpoint: Checkpoint, record: Mapping[str, Any], label: str
) -> list[dict[str, Any]]:
    """Score only fields explicitly supplied in a checkpoint."""
    assertions = []
    expected = checkpoint.model_dump(mode="json", exclude_unset=True)
    actual_profile = _json_value(record["profile"])
    if not isinstance(actual_profile, Mapping) or not all(
        field in actual_profile for field in expected.get("profile", {})
    ):
        return assertions

    def add(kind: str, field: str, wanted: Any, actual: Any) -> None:
        assertions.append(
            {
                "checkpoint": label,
                "turn": record["turn"],
                "kind": kind,
                "field": field,
                "expected": wanted,
                "actual": _json_value(actual),
                "passed": _matches(field, wanted, actual),
            }
        )

    for field, wanted in expected.get("profile", {}).items():
        add("field", field, wanted, actual_profile[field])
    if "status" in expected:
        add("state", "status", expected["status"], record["status"])
    if "termination_reason" in expected:
        add(
            "termination",
            "termination_reason",
            expected["termination_reason"],
            record["termination_reason"],
        )
    return assertions


def score_run(
    scenario: Scenario, turns: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Score existing complete turn records; never substitute an earlier final turn.

    Turn numbers are one-based. The runner owns reporting incomplete, missing,
    duplicated, or otherwise invalid turn records as errors.
    """
    records: dict[int, Mapping[str, Any]] = {}
    seen: set[int] = set()
    for record in turns:
        turn = record.get("turn")
        if isinstance(turn, bool) or not isinstance(turn, int) or turn < 1:
            continue
        if turn in seen:
            records.pop(turn, None)
        elif all(key in record for key in ("profile", "status", "termination_reason")):
            records[turn] = record
        seen.add(turn)

    assertions: list[dict[str, Any]] = []
    for checkpoint in scenario.intermediate:
        if checkpoint.turn in records:
            assertions.extend(
                _score_checkpoint(checkpoint, records[checkpoint.turn], "intermediate")
            )
    final_turn = len(scenario.messages)
    if final_turn in records:
        assertions.extend(
            _score_checkpoint(scenario.expected, records[final_turn], "final")
        )
    return assertions


def _metric(passed: int, total: int) -> dict[str, int | float | None]:
    """Return a rate together with the counts from which it was calculated."""
    return {
        "numerator": passed,
        "denominator": total,
        "value": passed / total if total else None,
    }


def aggregate(
    results: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, int | float | None]]:
    """Aggregate observed assertions and completed-run/category pass rates.

    Each result is one scenario run. Category metrics count completed runs with
    at least one assertion, and pass only when every evaluated assertion passes.
    Extraction parsing is deliberately left to the runner's telemetry.
    """
    checks: dict[str, list[bool]] = defaultdict(list)
    profiles: list[bool] = []
    scenarios: list[bool] = []
    business: list[bool] = []
    context: list[bool] = []
    excluded = {"error", "errored", "skipped", "budget_exhausted"}

    for result in results:
        assertions = result.get("assertions") or []
        groups: dict[tuple[Any, Any], list[bool]] = defaultdict(list)
        for assertion in assertions:
            kind = assertion["kind"]
            passed = assertion["passed"] is True
            checks[kind].append(passed)
            if kind == "field":
                groups[(assertion["checkpoint"], assertion.get("turn"))].append(passed)
        profiles.extend(all(group) for group in groups.values())

        outcome = result.get("outcome", result.get("status"))
        if outcome in excluded or result.get("error") or not assertions:
            continue
        passed = all(assertion["passed"] is True for assertion in assertions)
        scenarios.append(passed)
        category = result.get("category")
        if category in BUSINESS_RULE_CATEGORIES:
            business.append(passed)
        if category in CONTEXT_RETENTION_CATEGORIES:
            context.append(passed)

    def rate(values: list[bool]) -> dict[str, int | float | None]:
        return _metric(sum(values), len(values))

    return {
        "field_accuracy": rate(checks["field"]),
        "exact_profile_match": rate(profiles),
        "state_accuracy": rate(checks["state"]),
        "termination_accuracy": rate(checks["termination"]),
        "scenario_pass_rate": rate(scenarios),
        "business_rule_compliance": rate(business),
        "context_retention_correction": rate(context),
    }
