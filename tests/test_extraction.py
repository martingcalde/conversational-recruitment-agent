"""Tests for mocked structured candidate extraction."""

from datetime import date
from types import SimpleNamespace

import pytest
from openai.lib._pydantic import to_strict_json_schema
from pydantic import ValidationError

from recruitment_agent.extraction import (
    CandidateExtraction,
    CandidateExtractor,
    ExtractionError,
    build_extraction_instructions,
)


class MockResponses:
    """Minimal mock of the OpenAI Responses namespace."""

    def __init__(self, response: object) -> None:
        self._response = response
        self.calls: list[dict[str, object]] = []

    def parse(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        if isinstance(self._response, Exception):
            raise self._response
        return self._response


class MockOpenAI:
    """Injectable mock OpenAI client."""

    def __init__(self, response: object) -> None:
        self.responses = MockResponses(response)


def valid_extraction() -> CandidateExtraction:
    return CandidateExtraction.model_validate(
        {
            "full_name": {"action": "set", "value": "Alex Morgan"},
            "desired_position": {"action": "set", "value": "Receptionist"},
            "years_of_experience": {"action": "set", "value": 2.5},
            "shift_availability": {
                "action": "set",
                "value": ["morning", "afternoon", "night"],
            },
            "earliest_start_date": {
                "action": "set",
                "value": "2026-12-15",
            },
            "preferred_location": {"action": "set", "value": "Barcelona"},
        }
    )


def test_structured_extraction_from_mocked_response() -> None:
    client = MockOpenAI(
        SimpleNamespace(status="completed", output_parsed=valid_extraction())
    )

    result = CandidateExtractor(client, "gpt-4.1-mini").extract(
        "I'm Alex Morgan, interested in reception with 2.5 years of experience.",
        [],
    )

    assert result.full_name.value == "Alex Morgan"
    assert result.years_of_experience.value == 2.5


def test_explicit_correction_is_represented_as_set() -> None:
    extraction = valid_extraction()
    extraction.full_name = extraction.full_name.model_copy(
        update={"action": "set", "value": "Alex Rivera"}
    )
    client = MockOpenAI(SimpleNamespace(status="completed", output_parsed=extraction))

    result = CandidateExtractor(client, "gpt-4.1-mini").extract(
        "Actually, my name is Alex Rivera.",
        [],
    )

    assert result.full_name.action == "set"
    assert result.full_name.value == "Alex Rivera"


def test_invalid_input_is_represented_as_invalid() -> None:
    extraction = valid_extraction()
    extraction.desired_position = extraction.desired_position.model_copy(
        update={
            "action": "invalid",
            "value": None,
            "reason": "The desired position is not clear",
        }
    )
    client = MockOpenAI(SimpleNamespace(status="completed", output_parsed=extraction))

    result = CandidateExtractor(client, "gpt-4.1-mini").extract(
        "I might want to work somewhere in the hotel",
        [],
    )

    assert result.desired_position.action == "invalid"
    assert result.desired_position.reason == "The desired position is not clear"


@pytest.mark.parametrize(
    ("action", "value", "reason"),
    [
        ("set", None, None),
        ("not_provided", "Alex", None),
        ("clear", "Alex", None),
        ("invalid", None, None),
        ("set", "Alex", "unexpected reason"),
        ("not_provided", None, "unexpected reason"),
    ],
)
def test_invalid_action_value_reason_combinations(
    action: str, value: str | None, reason: str | None
) -> None:
    with pytest.raises(ValidationError):
        CandidateExtraction.model_validate(
            {
                "full_name": {"action": action, "value": value, "reason": reason},
                "desired_position": {"action": "not_provided"},
                "years_of_experience": {"action": "not_provided"},
                "shift_availability": {"action": "not_provided"},
                "earliest_start_date": {"action": "not_provided"},
                "preferred_location": {"action": "not_provided"},
            }
        )


def test_current_user_message_is_always_appended_without_mutating_history() -> None:
    client = MockOpenAI(
        SimpleNamespace(status="completed", output_parsed=valid_extraction())
    )
    history = [{"role": "assistant", "content": "What is your name?"}]

    CandidateExtractor(client, "gpt-4.1-mini").extract("My name is Alex.", history)

    assert history == [{"role": "assistant", "content": "What is your name?"}]
    sent_input = client.responses.calls[0]["input"]
    assert sent_input[-1] == {"role": "user", "content": "My name is Alex."}


def test_history_ending_in_user_still_has_current_message_appended() -> None:
    client = MockOpenAI(
        SimpleNamespace(status="completed", output_parsed=valid_extraction())
    )
    history = [{"role": "user", "content": "Earlier answer"}]

    CandidateExtractor(client, "gpt-4.1-mini").extract(
        "My current answer",
        history,
    )

    sent_input = client.responses.calls[0]["input"]
    assert sent_input == [
        {"role": "user", "content": "Earlier answer"},
        {"role": "user", "content": "My current answer"},
    ]


def test_deterministic_current_date_is_in_instructions() -> None:
    instructions = build_extraction_instructions(date(2026, 12, 1))

    assert "The current date is 2026-12-01." in instructions


def test_name_instructions_accept_complete_names_and_clarify_partial_corrections() -> (
    None
):
    instructions = build_extraction_instructions(date(2026, 12, 1))
    assert "full_name" in instructions
    assert "de la Cruz" in instructions
    assert "Madonna" in instructions
    assert "invalid" in instructions
    assert "not_provided" in instructions
    assert "without a complete corrected name" in instructions
    assert "Never\n    split it" in instructions


def test_extractor_uses_injected_current_date() -> None:
    client = MockOpenAI(
        SimpleNamespace(status="completed", output_parsed=valid_extraction())
    )

    CandidateExtractor(
        client,
        "gpt-4.1-mini",
        current_date=date(2026, 1, 15),
    ).extract("What starts next month?", [])

    instructions = client.responses.calls[0]["instructions"]
    assert "The current date is 2026-01-15." in instructions


@pytest.mark.parametrize("status", ["failed", "incomplete", "cancelled", "rejected"])
def test_unsuccessful_responses_raise_extraction_error(status: str) -> None:
    client = MockOpenAI(SimpleNamespace(status=status, output_parsed=None))

    with pytest.raises(ExtractionError):
        CandidateExtractor(client, "gpt-4.1-mini").extract("Hello", [])


def test_refused_response_raises_extraction_error() -> None:
    client = MockOpenAI(
        SimpleNamespace(status="completed", refusal="refused", output_parsed=None)
    )

    with pytest.raises(ExtractionError, match="refused"):
        CandidateExtractor(client, "gpt-4.1-mini").extract("Hello", [])


def test_missing_parsed_output_raises_extraction_error() -> None:
    client = MockOpenAI(SimpleNamespace(status="completed", output_parsed=None))

    with pytest.raises(ExtractionError, match="parsed safely"):
        CandidateExtractor(client, "gpt-4.1-mini").extract("Hello", [])


def test_expected_api_failure_preserves_cause() -> None:
    from openai import OpenAIError

    client = MockOpenAI(OpenAIError("network unavailable"))

    with pytest.raises(ExtractionError, match="OpenAI API") as raised:
        CandidateExtractor(client, "gpt-4.1-mini").extract("Hello", [])

    assert isinstance(raised.value.__cause__, OpenAIError)


def test_action_specific_explicit_empty_shift_availability() -> None:
    extraction = CandidateExtraction.model_validate(
        {
            "full_name": {"action": "not_provided"},
            "desired_position": {"action": "not_provided"},
            "years_of_experience": {"action": "not_provided"},
            "shift_availability": {"action": "set", "value": []},
            "earliest_start_date": {"action": "not_provided"},
            "preferred_location": {"action": "not_provided"},
        }
    )

    assert extraction.shift_availability.action == "set"
    assert extraction.shift_availability.value == []


def test_action_specific_unknown_and_clear_availability() -> None:
    base = {
        "full_name": {"action": "not_provided"},
        "desired_position": {"action": "not_provided"},
        "years_of_experience": {"action": "not_provided"},
        "earliest_start_date": {"action": "not_provided"},
        "preferred_location": {"action": "not_provided"},
    }

    unknown = CandidateExtraction.model_validate(
        {**base, "shift_availability": {"action": "not_provided"}}
    )
    clear = CandidateExtraction.model_validate(
        {**base, "shift_availability": {"action": "clear"}}
    )

    assert unknown.shift_availability.action == "not_provided"
    assert clear.shift_availability.action == "clear"


def test_provider_shaped_set_with_reason_is_rejected() -> None:
    payload = {
        "full_name": {"action": "not_provided"},
        "desired_position": {"action": "not_provided"},
        "years_of_experience": {"action": "not_provided"},
        "shift_availability": {
            "action": "set",
            "value": [],
            "reason": "none of the shifts work",
        },
        "earliest_start_date": {"action": "not_provided"},
        "preferred_location": {"action": "not_provided"},
    }

    with pytest.raises(ValidationError):
        CandidateExtraction.model_validate(payload)


def test_mixed_valid_and_malformed_field_updates_preserve_schema_boundary() -> None:
    payload = {
        "full_name": {"action": "set", "value": "Alex"},
        "desired_position": {"action": "set", "value": "Receptionist"},
        "years_of_experience": {
            "action": "invalid",
            "reason": "Negative experience is invalid",
        },
        "shift_availability": {"action": "set", "value": []},
        "earliest_start_date": {"action": "not_provided"},
        "preferred_location": {"action": "not_provided"},
    }

    extraction = CandidateExtraction.model_validate(payload)

    assert extraction.full_name.value == "Alex"
    assert extraction.desired_position.value == "Receptionist"
    assert extraction.years_of_experience.action == "invalid"


@pytest.mark.parametrize(
    ("supplied", "expected"),
    [
        ("Alex Morgan", "Alex Morgan"),
        ("Ana María José de la Cruz García", "Ana María José de la Cruz García"),
        ("Jean-Pierre Smith-Jones", "Jean-Pierre Smith-Jones"),
        ("Madonna", "Madonna"),
        ("  Ana\tMaría  ", "Ana María"),
    ],
)
def test_mocked_full_name_preserves_spelling_and_normalizes_whitespace(
    supplied: str, expected: str
) -> None:
    payload = valid_extraction().model_dump()
    payload["full_name"] = {"action": "set", "value": supplied}
    parsed = CandidateExtraction.model_validate(payload)
    client = MockOpenAI(SimpleNamespace(status="completed", output_parsed=parsed))

    result = CandidateExtractor(client, "gpt-4.1-mini").extract(
        f"My name is {supplied}.", []
    )
    assert result.full_name.action == "set"
    assert result.full_name.value == expected


def test_partial_correction_and_complete_clarification_are_separate_turns() -> None:
    payload = valid_extraction().model_dump()
    payload["full_name"] = {
        "action": "invalid",
        "reason": "What is your complete corrected name?",
    }
    ambiguous = CandidateExtraction.model_validate(payload)
    client = MockOpenAI(SimpleNamespace(status="completed", output_parsed=ambiguous))
    extractor = CandidateExtractor(client, "gpt-4.1-mini")

    result = extractor.extract("Change my surname to García", [])
    assert result.full_name.action == "invalid"
    assert result.full_name.reason == payload["full_name"]["reason"]

    payload["full_name"] = {"action": "set", "value": "Ana María García"}
    client.responses._response = SimpleNamespace(
        status="completed", output_parsed=CandidateExtraction.model_validate(payload)
    )
    history = [
        {"role": "user", "content": "Change my surname to García"},
        {"role": "assistant", "content": "What is your complete corrected name?"},
    ]
    clarified = extractor.extract("Ana María García", history)
    assert clarified.full_name.value == "Ana María García"
    assert client.responses.calls[-1]["input"][:-1] == history


def test_explicit_name_clear_is_preserved() -> None:
    payload = valid_extraction().model_dump()
    payload["full_name"] = {"action": "clear"}
    client = MockOpenAI(
        SimpleNamespace(
            status="completed",
            output_parsed=CandidateExtraction.model_validate(payload),
        )
    )
    result = CandidateExtractor(client, "gpt-4.1-mini").extract("Remove my name", [])
    assert result.full_name.action == "clear"


@pytest.mark.parametrize(
    "value",
    [
        ["Ana", "María"],
        "   ",
        [],
        123,
    ],
)
def test_name_set_updates_reject_wrong_shapes_and_empty_values(
    value: object,
) -> None:
    payload = valid_extraction().model_dump()
    payload["full_name"] = {"action": "set", "value": value}
    with pytest.raises(ValidationError):
        CandidateExtraction.model_validate(payload)


def test_openai_sdk_strict_schema_includes_name_actions_and_types() -> None:
    client = MockOpenAI(
        SimpleNamespace(status="completed", output_parsed=valid_extraction())
    )
    CandidateExtractor(client, "gpt-4.1-mini").extract("Hello", [])
    response_model = client.responses.calls[0]["text_format"]
    assert response_model is CandidateExtraction
    schema = to_strict_json_schema(response_model)

    def check_objects(node: object) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                properties = node.get("properties", {})
                assert node.get("additionalProperties") is False
                assert set(node.get("required", [])) == set(properties)
            for value in node.values():
                check_objects(value)
        elif isinstance(node, list):
            for item in node:
                check_objects(item)

    check_objects(schema)
    assert "full_name" in schema["properties"]
    assert "first_names" not in schema["properties"]
    assert "last_names" not in schema["properties"]
    assert "first_name" not in schema["properties"]
    assert "middle_names" not in schema["properties"]
    for field, expected_type in (("full_name", "string"),):
        alternatives = schema["properties"][field]["anyOf"]
        definitions = [
            schema["$defs"][item["$ref"].split("/")[-1]] for item in alternatives
        ]
        actions = {item["properties"]["action"]["const"]: item for item in definitions}
        assert set(actions) == {
            "set",
            "clear",
            "not_provided",
            "invalid",
            "optional_uncertainty",
        }
        assert actions["set"]["properties"]["value"]["type"] == expected_type
        assert set(actions["invalid"]["properties"]) == {"action", "reason"}
        assert set(actions["optional_uncertainty"]["properties"]) == {
            "action",
            "reason",
        }
        assert set(actions["clear"]["properties"]) == {"action"}
        assert set(actions["not_provided"]["properties"]) == {"action"}


def test_contextual_extraction_instruction_contract() -> None:
    instructions = build_extraction_instructions(date(2026, 12, 2))
    assert '"okay", "yes", "sure", or "sounds good"' in instructions
    assert "An acknowledgement during collection" in instructions
    assert "Previous employment, qualifications, and job titles" in instructions
    assert "I previously worked as a receptionist for two years" in instructions
    assert (
        "I worked as a receptionist for two years and want to be a concierge"
        in instructions
    )
    assert (
        '"I can work morning shifts on weekends" means set ["morning"]' in instructions
    )
    assert "optional_uncertainty" in instructions
    assert "unclear or conflicting correction" in instructions
    assert "If in doubt use" in instructions


@pytest.mark.parametrize(
    "field",
    [
        "full_name",
        "desired_position",
        "years_of_experience",
        "shift_availability",
        "earliest_start_date",
        "preferred_location",
    ],
)
def test_optional_uncertainty_action_has_explicit_strict_shape(field: str) -> None:
    payload = valid_extraction().model_dump()
    payload[field] = {"action": "optional_uncertainty", "reason": "Consider a change?"}
    result = CandidateExtraction.model_validate(payload)
    assert getattr(result, field).action == "optional_uncertainty"
    assert getattr(result, field).reason == "Consider a change?"
    for bad_update in (
        {"action": "optional_uncertainty"},
        {"action": "optional_uncertainty", "reason": " "},
        {"action": "optional_uncertainty", "reason": "Question", "value": "x"},
    ):
        payload[field] = bad_update
        with pytest.raises(ValidationError):
            CandidateExtraction.model_validate(payload)


@pytest.mark.parametrize(
    ("message", "history", "field", "update", "confirmation"),
    [
        (
            "Yes",
            [
                {
                    "role": "assistant",
                    "content": "Here are your details. Is everything correct?",
                }
            ],
            "desired_position",
            {"action": "not_provided"},
            "confirmed",
        ),
        (
            "Okay",
            [{"role": "assistant", "content": "What job do you want?"}],
            "desired_position",
            {"action": "not_provided"},
            "not_confirmed",
        ),
        (
            "I used to be a chef",
            [],
            "desired_position",
            {"action": "not_provided"},
            "not_confirmed",
        ),
        (
            "I used to be a chef and want to be one again",
            [],
            "desired_position",
            {"action": "set", "value": "chef"},
            "not_confirmed",
        ),
        (
            "I can work morning shifts on weekends",
            [],
            "shift_availability",
            {"action": "set", "value": ["morning"]},
            "not_confirmed",
        ),
        (
            "I can only work weekends",
            [],
            "shift_availability",
            {"action": "invalid", "reason": "Which shift?"},
            "not_confirmed",
        ),
    ],
)
def test_mocked_contextual_extraction_contract(
    message, history, field, update, confirmation
):
    payload = valid_extraction().model_dump()
    payload[field] = update
    payload["confirmation"] = confirmation
    parsed = CandidateExtraction.model_validate(payload)
    client = MockOpenAI(SimpleNamespace(status="completed", output_parsed=parsed))
    result = CandidateExtractor(client, "mock", date(2026, 12, 2)).extract(
        message, history
    )
    assert getattr(result, field).model_dump(mode="json") == update
    assert result.confirmation == confirmation
    assert client.responses.calls[0]["input"] == [
        *history,
        {"role": "user", "content": message},
    ]
