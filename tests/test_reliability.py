"""Reliability regressions for action-specific extraction and completion handling."""

from datetime import date

from recruitment_agent.engine import ConversationEngine
from recruitment_agent.extraction import CandidateExtraction, ExtractionError
from recruitment_agent.responses import ResponseGenerationError


class MockExtractor:
    def __init__(self, extraction: CandidateExtraction | Exception) -> None:
        self.extraction = extraction

    def extract(
        self,
        message: str,
        history: list[dict[str, str]],
        *,
        language: str = "en",
    ) -> CandidateExtraction:
        if isinstance(self.extraction, Exception):
            raise self.extraction
        return self.extraction


class CountingGenerator:
    calls = 0

    def generate(self, **kwargs: object) -> str:
        CountingGenerator.calls += 1
        return "unexpected response"


class FailingGenerator:
    def generate(self, **kwargs: object) -> str:
        raise ResponseGenerationError("generation failed")


def empty_extraction() -> CandidateExtraction:
    return CandidateExtraction.model_validate(
        {
            "full_name": {"action": "not_provided"},
            "desired_position": {"action": "not_provided"},
            "years_of_experience": {"action": "not_provided"},
            "shift_availability": {"action": "not_provided"},
            "earliest_start_date": {"action": "not_provided"},
            "preferred_location": {"action": "not_provided"},
        }
    )


def complete_extraction() -> CandidateExtraction:
    return CandidateExtraction.model_validate(
        {
            "full_name": {"action": "set", "value": "Alex Morgan"},
            "desired_position": {"action": "set", "value": "Receptionist"},
            "years_of_experience": {"action": "set", "value": 3.5},
            "shift_availability": {"action": "set", "value": ["morning", "afternoon"]},
            "earliest_start_date": {"action": "set", "value": "2027-01-15"},
            "preferred_location": {"action": "set", "value": "Madrid"},
        }
    )


def test_completed_transition_uses_deterministic_close(tmp_path) -> None:
    CountingGenerator.calls = 0
    generator = CountingGenerator()
    from recruitment_agent.persistence import ConversationPersistence

    engine = ConversationEngine(
        MockExtractor(complete_extraction()),
        generator,
        persistence=ConversationPersistence(tmp_path),
    )

    response = engine.process_message("The final details are complete.")

    assert engine.state.status == "awaiting_confirmation"
    assert "Is everything correct" in response
    assert CountingGenerator.calls == 0


def test_clarification_issue_precedes_completed_close() -> None:
    extraction = complete_extraction()
    extraction.full_name = extraction.full_name.model_copy(
        update={"action": "invalid", "reason": "Name is ambiguous"}
    )

    engine = ConversationEngine(MockExtractor(extraction), FailingGenerator())

    engine.state.status = "completed"
    response = engine.process_message("I am Alex or maybe Morgan")

    assert (
        response
        == "Please clarify your full name: The provided information is unclear."
    )
    assert engine.state.pending_clarifications["full_name"] == "Name is ambiguous"


def test_clear_reopens_completed_interview() -> None:
    extraction = complete_extraction()
    extraction.preferred_location = extraction.preferred_location.model_copy(
        update={"action": "clear"}
    )
    engine = ConversationEngine(MockExtractor(extraction), CountingGenerator())

    engine.state.candidate.full_name = "Alex Morgan"
    engine.state.candidate.desired_position = "Receptionist"
    engine.state.candidate.years_of_experience = 3.5
    engine.state.candidate.shift_availability = ["morning", "afternoon"]
    engine.state.candidate.earliest_start_date = date(2027, 1, 15)
    engine.state.candidate.preferred_location = "Madrid"
    engine.state.status = "completed"

    engine.process_message("Please remove my preferred location")

    assert engine.state.status == "in_progress"
    assert engine.state.candidate.preferred_location is None


def test_post_completion_question_uses_normal_response_generation() -> None:
    CountingGenerator.calls = 0
    extraction = empty_extraction()
    engine = ConversationEngine(MockExtractor(extraction), CountingGenerator())
    engine.state.status = "completed"

    response = engine.process_message("What was my preferred location?")

    assert response == "unexpected response"
    assert CountingGenerator.calls == 1


def test_extraction_failure_preserves_validated_profile() -> None:
    engine = ConversationEngine(
        MockExtractor(ExtractionError("failed")),
        CountingGenerator(),
    )
    engine.state.candidate.full_name = "Alex"

    response = engine.process_message("My name is different")

    assert engine.state.candidate.full_name == "Alex"
    assert "interpret that response safely" in response


def test_clarification_failure_precedes_completion_fallback() -> None:
    extraction = complete_extraction()
    extraction.full_name = extraction.full_name.model_copy(
        update={"action": "invalid", "reason": "Name is ambiguous"}
    )
    engine = ConversationEngine(MockExtractor(extraction), FailingGenerator())

    engine.state.status = "completed"
    response = engine.process_message("I am Alex or maybe Morgan")

    assert (
        response
        == "Please clarify your full name: The provided information is unclear."
    )
    assert engine.state.pending_clarifications["full_name"] == "Name is ambiguous"
