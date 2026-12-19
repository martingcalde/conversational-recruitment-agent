"""Simple orchestration for Test Hotels recruitment conversations."""

import logging
from datetime import date, datetime, timezone

from recruitment_agent.extraction import (
    CandidateExtraction,
    CandidateExtractor,
    ExtractionError,
)
from recruitment_agent.localization import Language, t, validate_language
from recruitment_agent.persistence import ConversationPersistence, PersistenceError
from recruitment_agent.responses import (
    RecruitmentResponseGenerator,
    ResponseGenerationError,
)
from recruitment_agent.state import (
    FIELD_PRIORITY,
    ConversationState,
    ConversationMessage,
    FieldIssue,
    apply_extraction,
    is_missing,
    missing_fields,
)
from recruitment_agent.summary import (
    generate_candidate_review,
    generate_candidate_summary,
)


logger = logging.getLogger(__name__)

INITIAL_GREETING = t("en", "greeting")
SHIFT_CLARIFICATION = t("en", "shift_clarification")
COMPLETION_MESSAGE = t("en", "completion")
EARLY_MESSAGE = t("en", "early_end")

# Schema v4 stores clarification strings. Reserved keys carry a typed marker
# separately from the candidate-facing reason; legacy entries remain blocking.
OPTIONAL_MARKER_PREFIX = "__optional_uncertainty__:"
OPTIONAL_MARKER_VALUE = "reviewed_optional_uncertainty_v1"
REVIEW_REQUIRED_MARKER = "__review_required__"


class ConversationEngine:
    """Coordinate extraction, deterministic validation, and response generation."""

    def __init__(
        self,
        extractor: CandidateExtractor,
        response_generator: RecruitmentResponseGenerator,
        persistence: ConversationPersistence | None = None,
        current_date: date | None = None,
        language: Language = "en",
    ) -> None:
        self.extractor = extractor
        self.response_generator = response_generator
        self.persistence = persistence
        self.current_date = current_date
        self.state = ConversationState(language=validate_language(language))
        self.state.history.append(
            ConversationMessage("assistant", t(self.state.language, "greeting"))
        )

    def _record(self, message: str, response: str) -> str:
        self.state.history.append(ConversationMessage("user", message))
        self.state.history.append(ConversationMessage("assistant", response))
        self.save()
        return response

    def process_message(self, user_message: str) -> str:
        """Process one turn and return a safe candidate-facing response."""
        if self.state.status == "ended_early":
            return self._record(
                user_message,
                t(self.state.language, "already_ended"),
            )
        history = [
            {"role": message.role, "content": message.content}
            for message in self.state.history
        ]

        try:
            extraction = self.extractor.extract(
                user_message,
                history,
                language=self.state.language,
            )
        except ExtractionError:
            fallback = t(self.state.language, "extraction_fallback")
            return self._record(user_message, fallback)

        if extraction.detected_language == "unsupported":
            return self._record(
                user_message, t(self.state.language, "unsupported_language")
            )
        if extraction.detected_language in ("en", "es"):
            self.state.language = extraction.detected_language

        return self._apply_turn(user_message, history, extraction)

    def _apply_turn(
        self,
        user_message: str,
        history: list[dict[str, str]],
        extraction: CandidateExtraction,
    ) -> str:
        previous_status = self.state.status
        was_clarifying_shifts = self.state.shift_clarification_pending
        before = self.state.candidate.model_dump()
        reviewed = (
            REVIEW_REQUIRED_MARKER not in self.state.pending_clarifications
            and not missing_fields(self.state.candidate)
            and any(
                message.role == "assistant"
                and message.content
                in (
                    generate_candidate_review(self.state.candidate, "en"),
                    generate_candidate_review(self.state.candidate, "es"),
                )
                for message in self.state.history
            )
        )
        turn = apply_extraction(self.state, extraction, current_date=self.current_date)
        changed = before != self.state.candidate.model_dump()
        if changed:
            if previous_status in {"awaiting_confirmation", "completed"}:
                self.state.pending_clarifications[REVIEW_REQUIRED_MARKER] = "1"
            # A change invalidates the association with the old review.
            for field_name in FIELD_PRIORITY:
                self.state.pending_clarifications.pop(
                    OPTIONAL_MARKER_PREFIX + field_name, None
                )
        for update in turn.applied_updates:
            if update.action in {"applied", "corrected", "cleared"}:
                self.state.pending_clarifications.pop(update.field, None)
                self.state.pending_clarifications.pop(
                    OPTIONAL_MARKER_PREFIX + update.field, None
                )
        for issue in turn.clarification_issues:
            if (
                issue.field != "shift_availability"
                or self.state.candidate.shift_availability != []
            ):
                marker = OPTIONAL_MARKER_PREFIX + issue.field
                optional = (
                    getattr(extraction, issue.field).action == "optional_uncertainty"
                )
                was_blocking = (
                    issue.field in self.state.pending_clarifications
                    and self.state.pending_clarifications.get(marker)
                    != OPTIONAL_MARKER_VALUE
                )
                if optional and was_blocking:
                    # A later optional statement cannot downgrade an invalid issue.
                    issue.reason = self.state.pending_clarifications[issue.field]
                elif (
                    optional
                    and previous_status == "awaiting_confirmation"
                    and reviewed
                    and not changed
                    and not is_missing(self.state.candidate, issue.field)
                    and (
                        issue.field != "earliest_start_date"
                        or (
                            self.state.candidate.earliest_start_date is not None
                            and self.state.candidate.earliest_start_date
                            >= (self.current_date or date.today())
                        )
                    )
                ):
                    self.state.pending_clarifications[marker] = OPTIONAL_MARKER_VALUE
                else:
                    self.state.pending_clarifications.pop(marker, None)
                self.state.pending_clarifications[issue.field] = issue.reason
        start_date = self.state.candidate.earliest_start_date
        if start_date is not None and start_date < (self.current_date or date.today()):
            reason = t(self.state.language, "issue_date")
            self.state.pending_clarifications["earliest_start_date"] = reason
            self.state.pending_clarifications.pop(
                OPTIONAL_MARKER_PREFIX + "earliest_start_date", None
            )
            if not any(
                issue.field == "earliest_start_date"
                for issue in turn.clarification_issues
            ):
                turn.clarification_issues.append(
                    FieldIssue("earliest_start_date", reason)
                )
        # Confirmation accepts the reviewed values, but never silently resolves
        # an invalid, missing, changed, or expired value or a new issue.
        pending = self.state.pending_clarifications
        can_accept_optional = (
            previous_status == "awaiting_confirmation"
            and reviewed
            and extraction.confirmation == "confirmed"
            and extraction.termination_intent == "none"
            and not changed
            and not turn.missing_fields
            and not turn.rejected_updates
            and not turn.clarification_issues
            and self.state.candidate.earliest_start_date is not None
            and self.state.candidate.earliest_start_date
            >= (self.current_date or date.today())
            and all(
                pending.get(OPTIONAL_MARKER_PREFIX + name) == OPTIONAL_MARKER_VALUE
                for name in pending
                if name != REVIEW_REQUIRED_MARKER
                and not name.startswith(OPTIONAL_MARKER_PREFIX)
            )
        )
        if can_accept_optional:
            for field_name in FIELD_PRIORITY:
                marker = OPTIONAL_MARKER_PREFIX + field_name
                if (
                    pending.get(marker) == OPTIONAL_MARKER_VALUE
                    and field_name in pending
                ):
                    pending.pop(field_name)
                    pending.pop(marker)
        for field_name, reason in self.state.pending_clarifications.items():
            if field_name == REVIEW_REQUIRED_MARKER or field_name.startswith(
                OPTIONAL_MARKER_PREFIX
            ):
                continue
            if not any(
                issue.field == field_name for issue in turn.clarification_issues
            ):
                turn.clarification_issues.append(FieldIssue(field_name, reason))
        if turn.clarification_issues:
            turn.next_field = turn.clarification_issues[0].field
        if changed:
            self.state.confirmed_at = None
        self.state.summary = generate_candidate_summary(
            self.state.candidate, self.state.language
        )

        if (
            extraction.termination_intent == "voluntary"
            and previous_status != "completed"
        ):
            self.state.status = "ended_early"
            self.state.early_termination_reason = "voluntary"
            return self._record(user_message, t(self.state.language, "early_end"))

        if (
            was_clarifying_shifts
            and extraction.termination_intent == "no_shifts"
            and self.state.candidate.shift_availability == []
            and not turn.rejected_updates
        ):
            self.state.status = "ended_early"
            self.state.early_termination_reason = "no_supported_shift_availability"
            self.state.shift_clarification_pending = False
            return self._record(user_message, t(self.state.language, "early_end"))

        if self.state.candidate.shift_availability == []:
            self.state.status = "in_progress"
            self.state.shift_clarification_pending = True
            return self._record(
                user_message, t(self.state.language, "shift_clarification")
            )
        self.state.shift_clarification_pending = False

        if turn.missing_fields:
            self.state.status = "in_progress"
        elif previous_status == "completed" and not changed:
            self.state.status = "completed"
        else:
            self.state.status = "awaiting_confirmation"

        if turn.clarification_issues:
            pass  # Clarification takes precedence over review and confirmation.
        elif (
            previous_status == "awaiting_confirmation"
            and self.state.status == "awaiting_confirmation"
            and reviewed
            and extraction.confirmation == "confirmed"
            and not changed
            and not turn.rejected_updates
            and self.state.candidate.earliest_start_date is not None
            and self.state.candidate.earliest_start_date
            >= (self.current_date or date.today())
        ):
            self.state.status = "completed"
            self.state.confirmed_at = datetime.now(timezone.utc)
            return self._record(user_message, t(self.state.language, "completion"))
        elif self.state.status == "awaiting_confirmation" and (
            changed or previous_status != "awaiting_confirmation" or not reviewed
        ):
            self.state.pending_clarifications.pop(REVIEW_REQUIRED_MARKER, None)
            return self._record(
                user_message,
                generate_candidate_review(self.state.candidate, self.state.language),
            )

        try:
            response = self.response_generator.generate(
                history=history,
                current_user_message=user_message,
                candidate=self.state.candidate,
                applied_updates=turn.applied_updates,
                clarification_issues=turn.clarification_issues,
                remaining_missing_fields=[str(field) for field in turn.missing_fields],
                next_field=turn.next_field,
                status=self.state.status,
                language=self.state.language,
            )
        except ResponseGenerationError:
            if turn.clarification_issues:
                first_issue = turn.clarification_issues[0]
                # Provider-written or earlier reasons may be in another language.
                reason = t(self.state.language, "issue_unclear")
                response = t(
                    self.state.language,
                    "clarify_fallback",
                    field=t(self.state.language, f"field.{first_issue.field}"),
                    reason=reason,
                )
            elif turn.next_field:
                response = t(
                    self.state.language,
                    "ask_field_fallback",
                    field=t(self.state.language, f"field.{turn.next_field}"),
                )
            else:
                response = t(self.state.language, "complete_fallback")

        return self._record(user_message, response)

    def _empty_update(self, **intent: str) -> CandidateExtraction:
        data = {field: {"action": "not_provided"} for field in FIELD_PRIORITY}
        return CandidateExtraction.model_validate({**data, **intent})

    def confirm_details(self) -> str:
        """Handle an explicit confirmation button through the same transition rules."""
        if self.state.status != "awaiting_confirmation":
            return t(self.state.language, "no_confirmation")
        history = [{"role": m.role, "content": m.content} for m in self.state.history]
        return self._apply_turn(
            t(self.state.language, "confirm_user"),
            history,
            self._empty_update(confirmation="confirmed"),
        )

    def request_changes(self) -> str:
        """Request a candidate-directed correction without changing the profile."""
        if self.state.status != "awaiting_confirmation":
            return t(self.state.language, "no_confirmation")
        return self._record(
            t(self.state.language, "changes_user"),
            t(self.state.language, "changes_question"),
        )

    def finish_interview(self) -> str:
        """End an incomplete interview after an explicit UI or CLI request."""
        if self.state.status not in {"in_progress", "awaiting_confirmation"}:
            return t(self.state.language, "already_finished")
        history = [{"role": m.role, "content": m.content} for m in self.state.history]
        return self._apply_turn(
            t(self.state.language, "finish_user"),
            history,
            self._empty_update(termination_intent="voluntary"),
        )

    def save(self) -> None:
        """Persist current state without exposing candidate data in logs."""
        if self.persistence is None:
            return
        self.state.summary = generate_candidate_summary(
            self.state.candidate, self.state.language
        )
        try:
            self.persistence.save(self.state)
        except PersistenceError:
            logger.warning(
                "Conversation persistence failed for conversation_id=%s",
                self.state.conversation_id,
            )
