"""Network-free regression tests for the conversation engine lifecycle."""

import json
import socket
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest

from recruitment_agent.engine import (
    COMPLETION_MESSAGE,
    EARLY_MESSAGE,
    INITIAL_GREETING,
    OPTIONAL_MARKER_PREFIX,
    OPTIONAL_MARKER_VALUE,
    SHIFT_CLARIFICATION,
    ConversationEngine,
)
from recruitment_agent.extraction import CandidateExtraction, ExtractionError
from recruitment_agent.localization import t
from recruitment_agent.persistence import ConversationPersistence, PersistedConversation
from recruitment_agent.state import FIELD_PRIORITY, missing_fields
from recruitment_agent.summary import generate_candidate_review


TODAY = date(2026, 12, 2)
GENERATED_RESPONSE = "Mocked response"
FULL_PROFILE = {
    "full_name": "Alex Lee Morgan",
    "desired_position": "Receptionist",
    "years_of_experience": 3.5,
    "shift_availability": ["morning", "afternoon"],
    "earliest_start_date": "2027-01-15",
    "preferred_location": "Madrid",
}


def extraction(
    *,
    confirmation="not_confirmed",
    termination_intent="none",
    detected_language="undetermined",
    **updates,
):
    """Build real, validated extraction models without a provider call."""
    fields = {name: {"action": "not_provided"} for name in FIELD_PRIORITY}
    fields.update(updates)
    return CandidateExtraction.model_validate(
        {
            **fields,
            "confirmation": confirmation,
            "termination_intent": termination_intent,
            "detected_language": detected_language,
        }
    )


def set_value(value):
    return {"action": "set", "value": value}


def full_extraction(**overrides):
    updates = {name: set_value(value) for name, value in FULL_PROFILE.items()}
    updates.update(overrides)
    return extraction(**updates)


@pytest.fixture
def engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ConversationEngine:
    def forbid_network(*args, **kwargs):
        raise AssertionError("Lifecycle tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", forbid_network)
    monkeypatch.setattr(socket, "create_connection", forbid_network)
    extractor = Mock()
    extractor.extract.return_value = extraction()
    generator = Mock()
    generator.generate.return_value = GENERATED_RESPONSE
    return ConversationEngine(
        extractor,
        generator,
        persistence=ConversationPersistence(tmp_path),
        current_date=TODAY,
    )


def send(
    engine: ConversationEngine, message: str, result: CandidateExtraction | Exception
):
    engine.extractor.extract.side_effect = (
        result if isinstance(result, Exception) else None
    )
    if not isinstance(result, Exception):
        engine.extractor.extract.return_value = result
    return engine.process_message(message)


def review(engine: ConversationEngine):
    return send(engine, "Here are all my details", full_extraction())


def complete(engine: ConversationEngine):
    review(engine)
    return send(
        engine, "Yes, the details are correct", extraction(confirmation="confirmed")
    )


def saved(engine: ConversationEngine, tmp_path: Path):
    path = tmp_path / f"{engine.state.conversation_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_initial_greeting_and_extractor_receive_only_prior_history(engine):
    assert engine.state.status == "in_progress"
    assert [(m.role, m.content) for m in engine.state.history] == [
        ("assistant", INITIAL_GREETING)
    ]
    first = extraction(full_name=set_value("Alex"))
    assert send(engine, "I'm Alex", first) == GENERATED_RESPONSE
    engine.extractor.extract.assert_called_once_with(
        "I'm Alex",
        [{"role": "assistant", "content": INITIAL_GREETING}],
        language="en",
    )
    assert engine.state.candidate.full_name == "Alex"

    send(engine, "Hello again", extraction())
    engine.extractor.extract.assert_called_with(
        "Hello again",
        [
            {"role": "assistant", "content": INITIAL_GREETING},
            {"role": "user", "content": "I'm Alex"},
            {"role": "assistant", "content": GENERATED_RESPONSE},
        ],
        language="en",
    )
    assert len(engine.state.history) == 5


def test_full_profile_awaits_confirmation_and_renders_all_details(engine):
    response = review(engine)
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    for detail in (
        "Alex Lee Morgan",
        "Receptionist",
        "3.5",
        "morning, afternoon",
        "January 15, 2027",
        "Madrid",
        "Is everything correct",
    ):
        assert detail in response
    assert engine.state.candidate.earliest_start_date == date(2027, 1, 15)
    assert "Madrid" in engine.state.summary
    engine.response_generator.generate.assert_not_called()


def test_review_uses_canonical_shifts_when_extraction_repeats_supported_values(engine):
    response = send(
        engine,
        "My details",
        full_extraction(
            shift_availability=set_value(
                ["morning", "morning", "afternoon", "morning", "afternoon"]
            )
        ),
    )
    assert engine.state.candidate.shift_availability == ["morning", "afternoon"]
    assert "morning, afternoon" in response
    assert "morning, morning" not in response


def test_ambiguous_acknowledgement_does_not_confirm(engine):
    review(engine)
    response = send(engine, "Okay", extraction())
    assert response == GENERATED_RESPONSE
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert (
        engine.response_generator.generate.call_args.kwargs["status"]
        == "awaiting_confirmation"
    )


def test_explicit_confirmation_completes_once(engine):
    assert complete(engine) == COMPLETION_MESSAGE
    assert engine.state.status == "completed"
    confirmed_at = engine.state.confirmed_at
    assert confirmed_at is not None and confirmed_at.utcoffset().total_seconds() == 0
    engine.response_generator.generate.assert_not_called()
    assert (
        send(engine, "Yes, correct", extraction(confirmation="confirmed"))
        == GENERATED_RESPONSE
    )
    assert engine.state.status == "completed"
    assert engine.state.confirmed_at == confirmed_at


def test_confirmation_button_uses_lifecycle_and_records_history(engine):
    assert engine.confirm_details() == "There are no details awaiting confirmation."
    assert len(engine.state.history) == 1
    review(engine)
    assert engine.confirm_details() == COMPLETION_MESSAGE
    assert engine.state.status == "completed"
    assert [(m.role, m.content) for m in engine.state.history[-2:]] == [
        ("user", "I confirm the details are correct."),
        ("assistant", COMPLETION_MESSAGE),
    ]
    assert engine.extractor.extract.call_count == 1


def test_premature_confirmation_does_not_complete_and_request_changes_is_recorded(
    engine,
):
    send(engine, "Yes", extraction(confirmation="confirmed"))
    assert engine.state.status == "in_progress"
    assert engine.state.confirmed_at is None
    assert engine.request_changes() == "There are no details awaiting confirmation."
    review(engine)
    before = engine.state.candidate.model_dump()
    extractor_calls = engine.extractor.extract.call_count
    assert engine.request_changes() == "What would you like to change?"
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.candidate.model_dump() == before
    assert engine.extractor.extract.call_count == extractor_calls
    assert [(m.role, m.content) for m in engine.state.history[-2:]] == [
        ("user", "I would like to make changes."),
        ("assistant", "What would you like to change?"),
    ]


def test_combined_correction_and_confirmation_requires_fresh_confirmation(engine):
    review(engine)
    response = send(
        engine,
        "Change Madrid to Valencia; yes, that's correct",
        extraction(preferred_location=set_value("Valencia"), confirmation="confirmed"),
    )
    assert "Valencia" in response and "Is everything correct" in response
    assert engine.state.candidate.preferred_location == "Valencia"
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert (
        send(engine, "Yes, correct", extraction(confirmation="confirmed"))
        == COMPLETION_MESSAGE
    )
    assert engine.state.status == "completed"


def test_invalid_correction_and_unresolved_clarification_block_confirmation(engine):
    review(engine)
    invalid = extraction(
        preferred_location={"action": "invalid", "reason": "Which city?"},
        confirmation="confirmed",
    )
    assert send(engine, "Maybe Valencia, yes", invalid) == GENERATED_RESPONSE
    assert engine.state.candidate.preferred_location == "Madrid"
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.pending_clarifications == {"preferred_location": "Which city?"}
    assert (
        send(engine, "Yes", extraction(confirmation="confirmed")) == GENERATED_RESPONSE
    )
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    kwargs = engine.response_generator.generate.call_args.kwargs
    assert kwargs["next_field"] == "preferred_location"
    assert [
        (issue.field, issue.reason) for issue in kwargs["clarification_issues"]
    ] == [("preferred_location", "Which city?")]
    response = send(
        engine, "Valencia", extraction(preferred_location=set_value("Valencia"))
    )
    assert "Valencia" in response
    assert engine.state.pending_clarifications == {}
    assert (
        send(engine, "Yes", extraction(confirmation="confirmed")) == COMPLETION_MESSAGE
    )


def test_past_start_date_is_rejected_against_fixed_current_date(engine):
    review(engine)
    send(
        engine,
        "I can start yesterday",
        extraction(earliest_start_date=set_value("2026-12-01")),
    )
    assert engine.state.candidate.earliest_start_date == date(2027, 1, 15)
    assert engine.state.pending_clarifications == {
        "earliest_start_date": "The start date must be today or later."
    }
    send(engine, "Correct", extraction(confirmation="confirmed"))
    assert engine.state.status == "awaiting_confirmation"
    response = send(
        engine,
        "I can start today",
        extraction(earliest_start_date=set_value("2026-12-02")),
    )
    assert "December 2, 2026" in response
    assert engine.state.pending_clarifications == {}


def test_reviewed_start_date_expiring_before_confirmation_is_blocked(engine):
    review(engine)
    engine.current_date = date(2027, 1, 16)
    send(
        engine,
        "Yes, the reviewed details are correct",
        extraction(confirmation="confirmed"),
    )
    assert engine.state.status == "awaiting_confirmation"
    assert "earliest_start_date" in engine.state.pending_clarifications
    assert (
        engine.response_generator.generate.call_args.kwargs["next_field"]
        == "earliest_start_date"
    )


def test_invalid_issue_supersedes_optional_uncertainty(engine):
    review(engine)
    send(
        engine,
        "Maybe Valencia",
        extraction(
            preferred_location={
                "action": "optional_uncertainty",
                "reason": "Consider Valencia?",
            }
        ),
    )
    send(
        engine,
        "Actually the old value is unclear",
        extraction(preferred_location={"action": "invalid", "reason": "Which city?"}),
    )
    send(engine, "I confirm the reviewed details", extraction(confirmation="confirmed"))
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.pending_clarifications == {"preferred_location": "Which city?"}


def test_clear_reopens_completed_profile_and_requires_new_confirmation(engine):
    complete(engine)
    response = send(
        engine, "Remove my location", extraction(preferred_location={"action": "clear"})
    )
    assert response == GENERATED_RESPONSE
    assert engine.state.status == "in_progress"
    assert engine.state.candidate.preferred_location is None
    assert engine.state.confirmed_at is None
    kwargs = engine.response_generator.generate.call_args.kwargs
    assert "preferred_location" in kwargs["remaining_missing_fields"]
    assert kwargs["next_field"] == "preferred_location"
    response = send(
        engine, "Barcelona", extraction(preferred_location=set_value("Barcelona"))
    )
    assert "Barcelona" in response
    assert engine.state.status == "awaiting_confirmation"
    assert engine.confirm_details() == COMPLETION_MESSAGE


def test_post_completion_question_preserves_confirmation_and_correction_reopens(engine):
    complete(engine)
    confirmed_at = engine.state.confirmed_at
    profile = engine.state.candidate.model_dump()
    assert send(engine, "What location did I give?", extraction()) == GENERATED_RESPONSE
    assert engine.state.status == "completed"
    assert engine.state.confirmed_at == confirmed_at
    assert engine.state.candidate.model_dump() == profile
    response = send(
        engine, "Actually, Seville", extraction(preferred_location=set_value("Seville"))
    )
    assert "Seville" in response and "Is everything correct" in response
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert engine.confirm_details() == COMPLETION_MESSAGE


@pytest.mark.parametrize("start_from_review", [False, True])
def test_voluntary_termination_and_ended_early_protection(
    engine, tmp_path, start_from_review
):
    if start_from_review:
        review(engine)
    else:
        send(engine, "I'm Alex", extraction(full_name=set_value("Alex")))
    before = engine.state.candidate.model_dump()
    assert (
        send(engine, "I want to stop", extraction(termination_intent="voluntary"))
        == EARLY_MESSAGE
    )
    assert engine.state.status == "ended_early"
    assert engine.state.early_termination_reason == "voluntary"
    assert engine.state.confirmed_at is None
    record = saved(engine, tmp_path)
    assert record["schema_version"] == 6
    assert record["status"] == "ended_early"
    assert record["early_termination_reason"] == "voluntary"
    assert record["message_history"][-1]["content"] == EARLY_MESSAGE
    extractor_calls = engine.extractor.extract.call_count
    generator_calls = engine.response_generator.generate.call_count
    response = send(engine, "Change my name", extraction(full_name=set_value("Other")))
    assert "interview has ended" in response
    assert engine.state.candidate.model_dump() == before
    assert engine.state.status == "ended_early"
    assert engine.extractor.extract.call_count == extractor_calls
    assert engine.response_generator.generate.call_count == generator_calls
    assert engine.finish_interview() == "This interview is already finished."


def test_finish_button_ends_without_extraction(engine):
    assert engine.finish_interview() == EARLY_MESSAGE
    assert engine.state.status == "ended_early"
    assert engine.state.early_termination_reason == "voluntary"
    engine.extractor.extract.assert_not_called()
    engine.response_generator.generate.assert_not_called()


def test_initial_no_shifts_prompts_before_explicit_no_shifts_ends(engine):
    initial = extraction(
        shift_availability=set_value([]), termination_intent="no_shifts"
    )
    assert (
        send(engine, "I cannot work any supported shift", initial)
        == SHIFT_CLARIFICATION
    )
    assert engine.state.status == "in_progress"
    assert engine.state.shift_clarification_pending is True
    assert engine.state.early_termination_reason is None
    assert send(engine, "None of those shifts", initial) == EARLY_MESSAGE
    assert engine.state.status == "ended_early"
    assert engine.state.early_termination_reason == "no_supported_shift_availability"
    assert engine.state.shift_clarification_pending is False
    engine.response_generator.generate.assert_not_called()


def test_unrelated_or_failed_extraction_does_not_end_shift_clarification(engine):
    send(engine, "No supported shifts", extraction(shift_availability=set_value([])))
    before = engine.state.candidate.model_dump()
    assert send(engine, "What is the salary?", extraction()) == SHIFT_CLARIFICATION
    response = send(engine, "I don't understand", ExtractionError("offline failure"))
    assert "interpret that response safely" in response
    assert engine.state.status == "in_progress"
    assert engine.state.shift_clarification_pending is True
    assert engine.state.early_termination_reason is None
    assert engine.state.candidate.model_dump() == before
    assert (
        send(
            engine,
            "I can work nights",
            extraction(shift_availability=set_value(["night"])),
        )
        == GENERATED_RESPONSE
    )
    assert engine.state.status == "in_progress"
    assert engine.state.shift_clarification_pending is False
    assert engine.state.candidate.shift_availability == ["night"]


def test_no_shifts_intent_with_rejected_update_does_not_end(engine):
    send(engine, "No shifts", extraction(shift_availability=set_value([])))
    bad = extraction(
        shift_availability=set_value([]),
        termination_intent="no_shifts",
        preferred_location={"action": "invalid", "reason": "Which city?"},
    )
    assert send(engine, "No, but maybe Madrid", bad) == SHIFT_CLARIFICATION
    assert engine.state.status == "in_progress"
    assert engine.state.shift_clarification_pending is True
    assert engine.state.early_termination_reason is None
    assert engine.state.pending_clarifications == {"preferred_location": "Which city?"}


def test_persistence_v6_captures_confirmation_clarification_and_history(
    engine, tmp_path
):
    review(engine)
    send(
        engine,
        "Maybe Valencia",
        extraction(preferred_location={"action": "invalid", "reason": "Which city?"}),
    )
    record = saved(engine, tmp_path)
    assert record["schema_version"] == 6
    assert record["conversation_id"] == engine.state.conversation_id
    assert record["status"] == "awaiting_confirmation"
    assert record["pending_clarifications"] == {"preferred_location": "Which city?"}
    assert record["confirmed_at"] is None
    assert record["early_termination_reason"] is None
    assert record["shift_clarification_pending"] is False
    assert record["candidate_profile"]["preferred_location"] == "Madrid"
    assert record["candidate_profile"]["earliest_start_date"] == "2027-01-15"
    assert record["candidate_summary"] == engine.state.summary
    assert record["message_history"] == [
        {"role": m.role, "content": m.content} for m in engine.state.history
    ]
    assert datetime.fromisoformat(
        record["created_at"]
    ).utcoffset() == timezone.utc.utcoffset(None)
    assert datetime.fromisoformat(
        record["updated_at"]
    ).utcoffset() == timezone.utc.utcoffset(None)
    assert PersistedConversation.model_validate(record).schema_version == 6

    send(engine, "Valencia", extraction(preferred_location=set_value("Valencia")))
    engine.confirm_details()
    record = saved(engine, tmp_path)
    assert record["status"] == "completed"
    assert record["pending_clarifications"] == {}
    assert datetime.fromisoformat(record["confirmed_at"]) == engine.state.confirmed_at
    assert record["candidate_profile"]["preferred_location"] == "Valencia"
    assert record["message_history"][-1]["content"] == COMPLETION_MESSAGE
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_persistence_v6_records_shift_clarification_then_early_end(engine, tmp_path):
    send(engine, "No supported shifts", extraction(shift_availability=set_value([])))
    record = saved(engine, tmp_path)
    assert record["schema_version"] == 6
    assert record["status"] == "in_progress"
    assert record["shift_clarification_pending"] is True
    assert record["candidate_profile"]["shift_availability"] == []
    assert record["early_termination_reason"] is None

    send(engine, "None of those", extraction(termination_intent="no_shifts"))
    record = saved(engine, tmp_path)
    assert record["status"] == "ended_early"
    assert record["shift_clarification_pending"] is False
    assert record["early_termination_reason"] == "no_supported_shift_availability"
    assert record["confirmed_at"] is None
    assert record["message_history"][-1]["content"] == EARLY_MESSAGE
    assert PersistedConversation.model_validate(record).status == "ended_early"


def test_partial_name_correction_requires_complete_clarification(engine, tmp_path):
    reason = "What is your complete corrected name?"
    send(
        engine,
        "Change my surname to García",
        extraction(full_name={"action": "invalid", "reason": reason}),
    )
    assert engine.state.candidate.full_name is None
    assert engine.state.pending_clarifications == {"full_name": reason}
    assert (
        engine.response_generator.generate.call_args.kwargs["next_field"] == "full_name"
    )
    assert saved(engine, tmp_path)["pending_clarifications"] == {"full_name": reason}

    send(
        engine,
        "My name is Ana María de la Cruz García",
        extraction(full_name=set_value("  Ana María\tde la Cruz García  ")),
    )
    assert engine.state.pending_clarifications == {}
    assert engine.state.candidate.full_name == "Ana María de la Cruz García"
    record = saved(engine, tmp_path)
    assert record["schema_version"] == 6
    assert record["candidate_profile"]["full_name"] == "Ana María de la Cruz García"


@pytest.mark.parametrize("corrected", ["Ana María de la Cruz García", "Luz"])
def test_name_correction_in_review_requires_fresh_confirmation(engine, corrected):
    review(engine)
    response = send(
        engine,
        "Please correct my name, and yes that is correct",
        extraction(full_name=set_value(corrected), confirmation="confirmed"),
    )
    assert engine.state.candidate.full_name == corrected
    assert corrected in response
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert engine.confirm_details() == COMPLETION_MESSAGE


def test_clear_name_after_confirmation_reopens_and_preserves_other_fields(engine):
    complete(engine)
    other_value = engine.state.candidate.desired_position
    send(
        engine,
        "Please remove my name",
        extraction(full_name={"action": "clear"}),
    )
    assert engine.state.candidate.full_name is None
    assert engine.state.candidate.desired_position == other_value
    assert engine.state.status == "in_progress"
    assert engine.state.confirmed_at is None
    assert (
        engine.response_generator.generate.call_args.kwargs["next_field"] == "full_name"
    )


def test_ambiguous_correction_preserves_name_and_blocks_confirmation(engine):
    review(engine)
    reason = "Please clarify your complete name"
    send(
        engine,
        "Maybe my surname is de la Cruz, yes",
        extraction(
            full_name={"action": "invalid", "reason": reason}, confirmation="confirmed"
        ),
    )
    assert engine.state.candidate.full_name == "Alex Lee Morgan"
    assert engine.state.pending_clarifications == {"full_name": reason}
    send(engine, "Yes", extraction(confirmation="confirmed"))
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    response = send(
        engine,
        "My full name is Alex Lee de la Cruz",
        extraction(full_name=set_value("Alex Lee de la Cruz")),
    )
    assert "Alex Lee de la Cruz" in response
    assert engine.state.pending_clarifications == {}


def optional(reason="Would you like to change this?"):
    return {"action": "optional_uncertainty", "reason": reason}


@pytest.mark.parametrize("message", ["Yes", "That's right", "Looks good"])
def test_contextual_review_affirmations_complete_with_mocked_intent(engine, message):
    review(engine)
    assert (
        send(engine, message, extraction(confirmation="confirmed"))
        == COMPLETION_MESSAGE
    )
    assert engine.state.status == "completed"


@pytest.mark.parametrize(
    ("review_language", "confirmation_language"), [("en", "es"), ("es", "en")]
)
@pytest.mark.parametrize("confirmation_path", ["conversation", "direct"])
def test_language_switch_accepts_review_in_previous_language(
    engine, tmp_path, review_language, confirmation_language, confirmation_path
):
    engine.state.language = review_language
    shown = review(engine)
    assert shown == generate_candidate_review(engine.state.candidate, review_language)
    profile = engine.state.candidate.model_dump()
    if confirmation_path == "conversation":
        response = send(
            engine,
            "Confirm",
            extraction(
                confirmation="confirmed", detected_language=confirmation_language
            ),
        )
    else:
        send(
            engine,
            "Switch language",
            extraction(detected_language=confirmation_language),
        )
        assert engine.state.status == "awaiting_confirmation"
        assert engine.state.confirmed_at is None
        response = engine.confirm_details()
    assert response == t(confirmation_language, "completion")
    assert engine.state.language == confirmation_language
    assert engine.state.candidate.model_dump() == profile
    assert engine.state.status == "completed"
    assert engine.state.confirmed_at is not None
    assert saved(engine, tmp_path)["language"] == confirmation_language


@pytest.mark.parametrize(
    ("review_language", "new_language"), [("en", "es"), ("es", "en")]
)
def test_language_switch_with_correction_requires_new_localized_review(
    engine, review_language, new_language
):
    engine.state.language = review_language
    original_review = review(engine)
    response = send(
        engine,
        "Correct name and confirm",
        extraction(
            full_name=set_value("Luz"),
            confirmation="confirmed",
            detected_language=new_language,
        ),
    )
    assert response == generate_candidate_review(engine.state.candidate, new_language)
    assert response != original_review
    assert "Luz" in response
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    response = send(
        engine,
        "Confirm",
        extraction(confirmation="confirmed", detected_language=review_language),
    )
    assert response == t(review_language, "completion")
    assert engine.state.status == "completed"


@pytest.mark.parametrize(
    ("initial_language", "new_language"), [("en", "es"), ("es", "en")]
)
def test_language_switch_does_not_bypass_missing_review(
    engine, initial_language, new_language
):
    engine.state.language = initial_language
    send(
        engine,
        "Details with uncertain role",
        full_extraction(
            desired_position={"action": "invalid", "reason": "Which role?"}
        ),
    )
    send(
        engine,
        "Receptionist but uncertain city",
        extraction(
            desired_position=set_value("Receptionist"),
            preferred_location={"action": "invalid", "reason": "Which city?"},
        ),
    )
    assert not missing_fields(engine.state.candidate)
    assert all(
        message.content != generate_candidate_review(engine.state.candidate, language)
        for message in engine.state.history
        for language in ("en", "es")
    )
    engine.state.pending_clarifications.clear()
    response = send(
        engine,
        "Confirm",
        extraction(confirmation="confirmed", detected_language=new_language),
    )
    assert response == generate_candidate_review(engine.state.candidate, new_language)
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert engine.confirm_details() == t(new_language, "completion")


def test_optional_uncertainty_persists_and_explicit_review_acceptance_clears_it(
    engine, tmp_path
):
    review(engine)
    send(
        engine,
        "I might consider another city later, but Madrid is fine for now",
        extraction(preferred_location=optional()),
    )
    marker = OPTIONAL_MARKER_PREFIX + "preferred_location"
    record = saved(engine, tmp_path)
    assert record["schema_version"] == 6
    assert record["pending_clarifications"] == {
        "preferred_location": "Would you like to change this?",
        marker: OPTIONAL_MARKER_VALUE,
    }
    assert (
        PersistedConversation.model_validate(record).pending_clarifications
        == record["pending_clarifications"]
    )
    assert engine.state.candidate.preferred_location == "Madrid"
    send(engine, "Okay", extraction())
    assert marker in engine.state.pending_clarifications
    assert (
        send(
            engine,
            "Yes, the reviewed details are correct",
            extraction(confirmation="confirmed"),
        )
        == COMPLETION_MESSAGE
    )
    assert saved(engine, tmp_path)["pending_clarifications"] == {}
    assert saved(engine, tmp_path)["status"] == "completed"


def test_optional_uncertainty_does_not_downgrade_invalid_correction(engine):
    review(engine)
    send(
        engine,
        "Maybe Valencia",
        extraction(
            preferred_location={"action": "invalid", "reason": "optional maybe"}
        ),
    )
    send(engine, "Perhaps another city", extraction(preferred_location=optional()))
    assert engine.state.pending_clarifications == {
        "preferred_location": "optional maybe"
    }
    send(engine, "Yes, the details are correct", extraction(confirmation="confirmed"))
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None


def test_optional_uncertainty_with_missing_value_remains_blocking(engine):
    send(engine, "Maybe a location", extraction(preferred_location=optional()))
    assert engine.state.pending_clarifications == {
        "preferred_location": "Would you like to change this?"
    }
    send(engine, "Yes", extraction(confirmation="confirmed"))
    assert engine.state.status == "in_progress"
    assert engine.state.candidate.preferred_location is None


def test_new_invalid_or_optional_issue_blocks_confirmation_and_preserves_pending(
    engine,
):
    review(engine)
    send(engine, "Maybe another city", extraction(preferred_location=optional()))
    send(
        engine,
        "Yes, but what about nights?",
        extraction(
            shift_availability={"action": "invalid", "reason": "Which shifts?"},
            confirmation="confirmed",
        ),
    )
    assert engine.state.status == "awaiting_confirmation"
    assert (
        OPTIONAL_MARKER_PREFIX + "preferred_location"
        in engine.state.pending_clarifications
    )
    send(engine, "Yes", extraction(confirmation="confirmed"))
    assert engine.state.status == "awaiting_confirmation"
    assert "preferred_location" in engine.state.pending_clarifications
    assert engine.state.pending_clarifications["shift_availability"] == "Which shifts?"


def test_new_optional_with_confirmation_requires_separate_acceptance(engine):
    review(engine)
    send(
        engine,
        "Maybe another city, but yes",
        extraction(preferred_location=optional(), confirmation="confirmed"),
    )
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert engine.confirm_details() == COMPLETION_MESSAGE


def test_changed_profile_invalidates_optional_and_requires_resolution(engine):
    review(engine)
    send(engine, "Maybe another city", extraction(preferred_location=optional()))
    send(
        engine,
        "Change to nights and yes",
        extraction(shift_availability=set_value(["night"]), confirmation="confirmed"),
    )
    assert engine.state.status == "awaiting_confirmation"
    assert (
        OPTIONAL_MARKER_PREFIX + "preferred_location"
        not in engine.state.pending_clarifications
    )
    send(engine, "Yes", extraction(confirmation="confirmed"))
    assert engine.state.status == "awaiting_confirmation"
    response = send(
        engine,
        "Madrid is my location",
        extraction(preferred_location=set_value("Madrid")),
    )
    assert "night" in response and "Is everything correct" in response
    assert engine.confirm_details() == COMPLETION_MESSAGE


def test_completed_profile_without_review_cannot_be_confirmed(engine):
    updates = {name: set_value(value) for name, value in FULL_PROFILE.items()}
    updates["preferred_location"] = optional()
    send(engine, "Here are my details, perhaps a city", extraction(**updates))
    send(engine, "Madrid", extraction(preferred_location=set_value("Madrid")))
    assert engine.state.status == "awaiting_confirmation"
    assert "Is everything correct" in engine.state.history[-1].content
    assert engine.confirm_details() == COMPLETION_MESSAGE


def test_expired_review_date_cannot_resolve_optional_uncertainty(engine):
    review(engine)
    send(engine, "Maybe a different city", extraction(preferred_location=optional()))
    engine.current_date = date(2027, 1, 16)
    send(engine, "Yes", extraction(confirmation="confirmed"))
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert "preferred_location" in engine.state.pending_clarifications


def test_review_is_required_after_change_with_unresolved_invalid_even_if_reverted(
    engine, tmp_path
):
    review(engine)
    send(
        engine,
        "Nights, but maybe Valencia",
        extraction(
            shift_availability=set_value(["night"]),
            preferred_location={"action": "invalid", "reason": "Which city?"},
        ),
    )
    send(
        engine,
        "Actually mornings and afternoons",
        extraction(shift_availability=set_value(["morning", "afternoon"])),
    )
    response = send(
        engine,
        "Keep Madrid, yes",
        extraction(preferred_location=set_value("Madrid"), confirmation="confirmed"),
    )
    assert "Is everything correct" in response
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert saved(engine, tmp_path)["pending_clarifications"] == {}
    assert engine.confirm_details() == COMPLETION_MESSAGE


def test_no_review_before_complete_profile_with_blocking_issue_is_resolved(engine):
    send(
        engine,
        "Details with uncertain city",
        full_extraction(
            preferred_location={"action": "invalid", "reason": "Which city?"}
        ),
    )
    # Fill the missing field while another ambiguity remains: no review was sent.
    send(
        engine,
        "Madrid but maybe a different role",
        extraction(
            preferred_location=set_value("Madrid"),
            desired_position={"action": "invalid", "reason": "Which role?"},
        ),
    )
    assert engine.state.status == "awaiting_confirmation"
    response = send(
        engine,
        "Keep receptionist, yes",
        extraction(
            desired_position=set_value("Receptionist"), confirmation="confirmed"
        ),
    )
    assert "Is everything correct" in response
    assert engine.state.status == "awaiting_confirmation"
    assert engine.confirm_details() == COMPLETION_MESSAGE


@pytest.mark.parametrize("confirmation_path", ["conversation", "direct"])
def test_unreviewed_complete_profile_requires_review_before_confirmation(
    engine, confirmation_path
):
    # Fill the final missing field while an already populated field is unclear.
    send(
        engine,
        "Details without a city",
        full_extraction(preferred_location={"action": "not_provided"}),
    )
    response = send(
        engine,
        "Madrid, but my role may be wrong",
        extraction(
            preferred_location=set_value("Madrid"),
            desired_position={"action": "invalid", "reason": "Which role?"},
        ),
    )
    profile = engine.state.candidate.model_dump()
    review_text = generate_candidate_review(engine.state.candidate)
    assert not missing_fields(engine.state.candidate)
    assert engine.state.status == "awaiting_confirmation"
    assert response == GENERATED_RESPONSE
    assert all(m.content != review_text for m in engine.state.history)

    if confirmation_path == "conversation":
        response = send(engine, "Yes", extraction(confirmation="confirmed"))
    else:
        response = engine.confirm_details()
    assert response == GENERATED_RESPONSE
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert engine.state.candidate.model_dump() == profile

    response = send(
        engine,
        "Keep receptionist, and yes",
        extraction(
            desired_position=set_value("Receptionist"), confirmation="confirmed"
        ),
    )
    assert engine.state.candidate.model_dump() == profile
    assert response == review_text
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert engine.state.pending_clarifications == {}
    assert send(engine, "That's right", extraction(confirmation="confirmed")) == (
        COMPLETION_MESSAGE
    )


@pytest.mark.parametrize("confirmation_path", ["conversation", "direct"])
def test_unreviewed_complete_profile_without_pending_issue_is_reviewed_first(
    engine, confirmation_path
):
    send(
        engine,
        "Details without a city",
        full_extraction(preferred_location={"action": "not_provided"}),
    )
    send(
        engine,
        "Madrid, but the role is unclear",
        extraction(
            preferred_location=set_value("Madrid"),
            desired_position={"action": "invalid", "reason": "Which role?"},
        ),
    )
    # Exercise the review gate independently of the clarification gate.
    engine.state.pending_clarifications.clear()
    expected = generate_candidate_review(engine.state.candidate)
    if confirmation_path == "conversation":
        response = send(engine, "Yes", extraction(confirmation="confirmed"))
    else:
        response = engine.confirm_details()
    assert response == expected
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert engine.confirm_details() == COMPLETION_MESSAGE


@pytest.mark.parametrize("action", ["optional_uncertainty", "invalid"])
def test_post_completion_uncertainty_preserves_completed_status_and_issue(
    engine, action
):
    complete(engine)
    confirmed_at = engine.state.confirmed_at
    profile = engine.state.candidate.model_dump()
    send(
        engine,
        "Perhaps my location is wrong",
        extraction(preferred_location={"action": action, "reason": "Which city?"}),
    )
    assert engine.state.status == "completed"
    assert engine.state.confirmed_at == confirmed_at
    assert engine.state.candidate.model_dump() == profile
    assert engine.state.pending_clarifications == {"preferred_location": "Which city?"}
    assert engine.response_generator.generate.call_args.kwargs["next_field"] == (
        "preferred_location"
    )
    send(engine, "Yes", extraction(confirmation="confirmed"))
    assert engine.state.status == "completed"
    assert engine.state.confirmed_at == confirmed_at
    assert engine.state.pending_clarifications == {"preferred_location": "Which city?"}


def test_optional_markers_round_trip_and_multiple_fields_resolve(engine, tmp_path):
    review(engine)
    send(
        engine,
        "I might consider another city or role later",
        extraction(preferred_location=optional(), desired_position=optional()),
    )
    record = PersistedConversation.model_validate(saved(engine, tmp_path))
    engine.state.pending_clarifications = dict(record.pending_clarifications)
    assert engine.confirm_details() == COMPLETION_MESSAGE
    assert saved(engine, tmp_path)["pending_clarifications"] == {}


def test_past_start_date_and_legacy_clarification_cannot_be_accepted(engine):
    review(engine)
    send(
        engine,
        "I could start yesterday",
        extraction(earliest_start_date=set_value("2026-12-01")),
    )
    send(
        engine,
        "Maybe a different date",
        extraction(earliest_start_date=optional("optional")),
    )
    assert engine.state.pending_clarifications == {
        "earliest_start_date": "The start date must be today or later."
    }
    assert engine.confirm_details() == GENERATED_RESPONSE
    assert engine.state.status == "awaiting_confirmation"


def test_optional_without_review_and_valid_existing_value_is_still_blocking(engine):
    send(
        engine,
        "My job is receptionist",
        extraction(desired_position=set_value("Receptionist")),
    )
    send(engine, "Maybe another job", extraction(desired_position=optional()))
    assert engine.state.pending_clarifications == {
        "desired_position": "Would you like to change this?"
    }
    send(engine, "Yes", extraction(confirmation="confirmed"))
    assert engine.state.status == "in_progress"
