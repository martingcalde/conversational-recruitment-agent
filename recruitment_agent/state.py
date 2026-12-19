"""Deterministic conversation state for Test Hotels screening."""

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import ValidationError

from recruitment_agent.domain import CandidateProfile
from recruitment_agent.extraction import CandidateExtraction
from recruitment_agent.localization import Language, t, validate_language

ConversationStatus = Literal[
    "in_progress", "awaiting_confirmation", "completed", "ended_early"
]
CandidateField = Literal[
    "full_name",
    "desired_position",
    "years_of_experience",
    "shift_availability",
    "earliest_start_date",
    "preferred_location",
]

FIELD_PRIORITY: tuple[CandidateField, ...] = (
    "full_name",
    "desired_position",
    "years_of_experience",
    "shift_availability",
    "earliest_start_date",
    "preferred_location",
)


@dataclass
class ConversationMessage:
    """SDK-independent conversation message."""

    role: Literal["user", "assistant"]
    content: str


@dataclass
class FieldIssue:
    """A clarification or validation issue for one candidate field."""

    field: CandidateField
    reason: str


@dataclass
class FieldUpdate:
    """The deterministic result of processing one extraction field."""

    field: CandidateField
    action: Literal[
        "preserved", "applied", "corrected", "cleared", "rejected", "invalid"
    ]
    previous_value: object = None
    new_value: object = None


@dataclass
class TurnResult:
    """Structured state transition result for one user turn."""

    applied_updates: list[FieldUpdate] = field(default_factory=list)
    rejected_updates: list[FieldUpdate] = field(default_factory=list)
    clarification_issues: list[FieldIssue] = field(default_factory=list)
    missing_fields: list[CandidateField] = field(default_factory=list)
    next_field: CandidateField | None = None


@dataclass
class ConversationState:
    """Authoritative in-memory conversation state."""

    conversation_id: str = field(default_factory=lambda: str(uuid4()))
    candidate: CandidateProfile = field(default_factory=CandidateProfile)
    history: list[ConversationMessage] = field(default_factory=list)
    status: ConversationStatus = "in_progress"
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    last_updated_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    summary: str = ""
    confirmed_at: datetime | None = None
    early_termination_reason: str | None = None
    shift_clarification_pending: bool = False
    pending_clarifications: dict[str, str] = field(default_factory=dict)
    language: Language = "en"

    def __post_init__(self) -> None:
        self.language = validate_language(self.language)


def is_missing(profile: CandidateProfile, field_name: CandidateField) -> bool:
    """Determine whether a required field has collected information."""
    value = getattr(profile, field_name)
    if field_name == "shift_availability":
        return value is None or value == []
    return value is None


def missing_fields(profile: CandidateProfile) -> list[CandidateField]:
    """Return missing fields in deterministic interview priority."""
    return [
        field_name for field_name in FIELD_PRIORITY if is_missing(profile, field_name)
    ]


def calculate_status(profile: CandidateProfile) -> ConversationStatus:
    """Calculate collection completion independently of hiring suitability."""
    return "awaiting_confirmation" if not missing_fields(profile) else "in_progress"


def apply_extraction(
    state: ConversationState,
    extraction: CandidateExtraction,
    current_date: date | None = None,
) -> TurnResult:
    """Apply extraction updates through the validated candidate profile boundary."""
    today = current_date or date.today()
    prior_candidate = state.candidate.model_dump()
    prior_status = state.status
    applied_updates: list[FieldUpdate] = []
    rejected_updates: list[FieldUpdate] = []
    clarification_issues: list[FieldIssue] = []

    ordered_fields = list(FIELD_PRIORITY)
    for field_name in ordered_fields:
        update = getattr(extraction, field_name)
        previous_value = getattr(state.candidate, field_name)

        if update.action == "not_provided":
            applied_updates.append(
                FieldUpdate(field_name, "preserved", previous_value, previous_value)
            )
            continue

        if update.action in {"invalid", "optional_uncertainty"}:
            reason = getattr(update, "reason", None) or t(
                state.language, "issue_unclear"
            )
            clarification_issues.append(FieldIssue(field_name, reason))
            rejected_updates.append(
                FieldUpdate(field_name, "invalid", previous_value, previous_value)
            )
            continue

        if update.action == "clear":
            candidate_data = state.candidate.model_dump()
            candidate_data[field_name] = None
            try:
                updated_profile = CandidateProfile.model_validate(candidate_data)
            except ValidationError:
                rejected_updates.append(
                    FieldUpdate(field_name, "rejected", previous_value, previous_value)
                )
                clarification_issues.append(
                    FieldIssue(field_name, t(state.language, "issue_clear"))
                )
                continue

            state.candidate = updated_profile
            applied_updates.append(
                FieldUpdate(field_name, "cleared", previous_value, None)
            )
            continue

        candidate_data = state.candidate.model_dump()
        candidate_data[field_name] = getattr(update, "value")
        try:
            updated_profile = CandidateProfile.model_validate(candidate_data)
        except ValidationError:
            rejected_updates.append(
                FieldUpdate(field_name, "rejected", previous_value, update.value)
            )
            clarification_issues.append(
                FieldIssue(field_name, t(state.language, "issue_invalid"))
            )
            continue

        if (
            field_name == "earliest_start_date"
            and updated_profile.earliest_start_date is not None
            and updated_profile.earliest_start_date < today
        ):
            rejected_updates.append(
                FieldUpdate(field_name, "rejected", previous_value, update.value)
            )
            clarification_issues.append(
                FieldIssue(field_name, t(state.language, "issue_date"))
            )
            continue

        state.candidate = updated_profile
        new_value = getattr(updated_profile, field_name)
        action = (
            "corrected"
            if previous_value is not None and previous_value != new_value
            else "applied"
        )
        applied_updates.append(
            FieldUpdate(field_name, action, previous_value, new_value)
        )

    missing = missing_fields(state.candidate)
    if prior_status != "ended_early":
        if missing:
            state.status = "in_progress"
        elif (
            prior_status == "completed"
            and state.candidate.model_dump() == prior_candidate
        ):
            state.status = "completed"
        else:
            state.status = "awaiting_confirmation"
        if state.candidate.model_dump() != prior_candidate:
            state.confirmed_at = None

    if state.candidate.shift_availability == [] and not any(
        issue.field == "shift_availability" for issue in clarification_issues
    ):
        clarification_issues.append(
            FieldIssue(
                "shift_availability",
                t(state.language, "issue_shifts"),
            )
        )

    # A clarification or explicit no-shift response takes precedence over other
    # missing fields so that the candidate can resolve it before unrelated asks.
    priority_issue = next(
        (
            issue
            for issue in clarification_issues
            if issue.field == "shift_availability"
        ),
        None,
    )
    if priority_issue:
        clarification_issues.remove(priority_issue)
        clarification_issues.insert(0, priority_issue)
    next_field = (
        priority_issue.field
        if priority_issue
        else clarification_issues[0].field
        if clarification_issues
        else "shift_availability"
        if state.candidate.shift_availability == []
        else missing[0]
        if missing
        else None
    )

    return TurnResult(
        applied_updates=applied_updates,
        rejected_updates=rejected_updates,
        clarification_issues=clarification_issues,
        missing_fields=missing,
        next_field=next_field,
    )
