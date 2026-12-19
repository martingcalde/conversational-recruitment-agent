"""Tests for deterministic conversation state transitions."""

from datetime import date

from recruitment_agent.domain import CandidateProfile
from recruitment_agent.extraction import CandidateExtraction
from recruitment_agent.state import (
    ConversationState,
    apply_extraction,
    calculate_status,
    missing_fields,
)


def extraction(**overrides: object) -> CandidateExtraction:
    values: dict[str, object] = {
        "full_name": {"action": "not_provided"},
        "desired_position": {"action": "not_provided"},
        "years_of_experience": {"action": "not_provided"},
        "shift_availability": {"action": "not_provided"},
        "earliest_start_date": {"action": "not_provided"},
        "preferred_location": {"action": "not_provided"},
    }
    values.update(overrides)
    return CandidateExtraction.model_validate(values)


def complete_profile() -> CandidateProfile:
    return CandidateProfile(
        full_name="Alex Morgan",
        desired_position="Receptionist",
        years_of_experience=0,
        shift_availability=["morning"],
        earliest_start_date=date(2026, 12, 15),
        preferred_location="Barcelona",
    )


def test_initial_conversation_state() -> None:
    state = ConversationState()

    assert state.conversation_id
    assert state.candidate.model_dump()
    assert state.history == []
    assert state.status == "in_progress"


def test_single_and_multiple_field_updates() -> None:
    state = ConversationState()

    result = apply_extraction(
        state,
        extraction(
            full_name={"action": "set", "value": "Alex Morgan"},
            desired_position={"action": "set", "value": "Receptionist"},
        ),
    )

    assert state.candidate.full_name == "Alex Morgan"
    assert state.candidate.desired_position == "Receptionist"
    assert len(result.applied_updates) == 6


def test_correction_replaces_existing_value() -> None:
    state = ConversationState(candidate=CandidateProfile(full_name="Alex Morgan"))

    result = apply_extraction(
        state,
        extraction(full_name={"action": "set", "value": "Alex Rivera"}),
    )

    assert state.candidate.full_name == "Alex Rivera"
    correction = next(
        update for update in result.applied_updates if update.field == "full_name"
    )
    assert correction.action == "corrected"


def test_clear_operation_removes_existing_value() -> None:
    state = ConversationState(candidate=CandidateProfile(full_name="Alex"))

    apply_extraction(state, extraction(full_name={"action": "clear"}))

    assert state.candidate.full_name is None


def test_invalid_update_preserves_existing_value() -> None:
    state = ConversationState(candidate=CandidateProfile(full_name="Alex"))

    result = apply_extraction(
        state,
        extraction(
            full_name={
                "action": "invalid",
                "reason": "Name is ambiguous",
            }
        ),
    )

    assert state.candidate.full_name == "Alex"
    assert len(result.clarification_issues) == 1


def test_valid_updates_survive_other_rejected_update() -> None:
    state = ConversationState()

    result = apply_extraction(
        state,
        extraction(
            full_name={"action": "set", "value": "Alex Morgan"},
            years_of_experience={
                "action": "invalid",
                "reason": "Experience cannot be negative",
            },
        ),
    )

    assert state.candidate.full_name == "Alex Morgan"
    assert state.candidate.years_of_experience is None
    assert len(result.rejected_updates) == 1


def test_zero_experience_is_collected() -> None:
    state = ConversationState()

    apply_extraction(
        state,
        extraction(years_of_experience={"action": "set", "value": 0}),
    )

    assert state.candidate.years_of_experience == 0
    assert "years_of_experience" not in missing_fields(state.candidate)


def test_unknown_and_empty_shift_availability_are_distinct() -> None:
    unknown = ConversationState()
    explicit_none = ConversationState()

    result = apply_extraction(
        explicit_none,
        extraction(shift_availability={"action": "set", "value": []}),
    )

    assert unknown.candidate.shift_availability is None
    assert explicit_none.candidate.shift_availability == []
    assert explicit_none.status == "in_progress"
    assert explicit_none.history == []
    assert result.next_field == "shift_availability"
    assert result.clarification_issues[0].field == "shift_availability"


def test_missing_fields_and_completion() -> None:
    state = ConversationState()

    assert missing_fields(state.candidate)[0] == "full_name"
    state.candidate = complete_profile()

    assert missing_fields(state.candidate) == []
    assert calculate_status(state.candidate) == "awaiting_confirmation"


def test_clear_reopens_completed_conversation() -> None:
    state = ConversationState(candidate=complete_profile())
    state.status = "completed"

    apply_extraction(state, extraction(full_name={"action": "clear"}))

    assert state.status == "in_progress"
    assert "full_name" in missing_fields(state.candidate)


def test_past_start_date_is_rejected_without_overwriting_previous_value() -> None:
    state = ConversationState(
        candidate=CandidateProfile(earliest_start_date=date(2026, 2, 1))
    )

    result = apply_extraction(
        state,
        extraction(earliest_start_date={"action": "set", "value": "2026-01-31"}),
        current_date=date(2026, 2, 1),
    )

    assert state.candidate.earliest_start_date == date(2026, 2, 1)
    assert result.clarification_issues[0].field == "earliest_start_date"
    assert result.next_field == "earliest_start_date"


def test_future_start_date_is_accepted_on_injected_current_date() -> None:
    state = ConversationState()

    apply_extraction(
        state,
        extraction(earliest_start_date={"action": "set", "value": "2026-02-02"}),
        current_date=date(2026, 2, 1),
    )

    assert state.candidate.earliest_start_date == date(2026, 2, 2)


def test_single_name_satisfies_name_requirement() -> None:
    assert "full_name" in missing_fields(CandidateProfile())
    assert "full_name" not in missing_fields(CandidateProfile(full_name="Alex"))


def test_compound_name_can_be_normalized_corrected_and_cleared() -> None:
    state = ConversationState()
    apply_extraction(
        state,
        extraction(
            full_name={
                "action": "set",
                "value": "  Ana María José Luis\tde la Cruz García  ",
            },
        ),
    )
    assert state.candidate.full_name == "Ana María José Luis de la Cruz García"

    apply_extraction(
        state,
        extraction(
            full_name={"action": "set", "value": "Ana María Pérez"},
        ),
    )
    assert state.candidate.full_name == "Ana María Pérez"
    apply_extraction(state, extraction(full_name={"action": "clear"}))
    assert state.candidate.full_name is None


def test_ambiguous_name_correction_preserves_name_and_applies_other_update() -> None:
    state = ConversationState(candidate=CandidateProfile(full_name="Ana García"))
    result = apply_extraction(
        state,
        extraction(
            desired_position={"action": "set", "value": "Chef"},
            full_name={"action": "invalid", "reason": "What is your full name?"},
        ),
    )
    assert state.candidate.full_name == "Ana García"
    assert state.candidate.desired_position == "Chef"
    assert result.next_field == "full_name"
    assert [(issue.field, issue.reason) for issue in result.clarification_issues] == [
        ("full_name", "What is your full name?")
    ]


def test_invalid_experience_preserves_prior_value_and_other_updates() -> None:
    state = ConversationState(candidate=CandidateProfile(years_of_experience=4))
    result = apply_extraction(
        state,
        extraction(
            years_of_experience={"action": "invalid", "reason": "Above 100 years"},
            desired_position={"action": "set", "value": "any"},
        ),
    )
    assert state.candidate.years_of_experience == 4
    assert state.candidate.desired_position == "any"
    assert result.next_field == "years_of_experience"


def test_shift_clarification_precedes_other_issues_and_remains_until_fixed() -> None:
    state = ConversationState(candidate=CandidateProfile(shift_availability=[]))
    result = apply_extraction(
        state,
        extraction(full_name={"action": "invalid", "reason": "Unclear name"}),
    )
    assert result.next_field == "shift_availability"
    assert result.clarification_issues[0].field == "shift_availability"
    result = apply_extraction(
        state, extraction(shift_availability={"action": "set", "value": ["night"]})
    )
    assert result.next_field == "full_name"


def test_duplicate_shift_updates_are_canonicalized_without_rejection() -> None:
    state = ConversationState()
    result = apply_extraction(
        state,
        extraction(
            shift_availability={
                "action": "set",
                "value": ["morning", "morning", "night", "morning"],
            }
        ),
    )
    assert state.candidate.shift_availability == ["morning", "night"]
    assert result.rejected_updates == []


def test_today_start_date_is_accepted() -> None:
    state = ConversationState()
    apply_extraction(
        state,
        extraction(earliest_start_date={"action": "set", "value": "2026-02-01"}),
        current_date=date(2026, 2, 1),
    )
    assert state.candidate.earliest_start_date == date(2026, 2, 1)
