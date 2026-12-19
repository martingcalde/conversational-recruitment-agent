"""Tests for conversation orchestration and failure handling."""

from recruitment_agent.engine import INITIAL_GREETING, ConversationEngine
from recruitment_agent.extraction import CandidateExtraction, ExtractionError


class MockExtractor:
    def __init__(self, extraction: CandidateExtraction | Exception) -> None:
        self.extraction = extraction
        self.history: list[dict[str, str]] = []
        self.message = ""

    def extract(
        self,
        message: str,
        history: list[dict[str, str]],
        *,
        language: str = "en",
    ) -> CandidateExtraction:
        self.message = message
        self.history = history
        if isinstance(self.extraction, Exception):
            raise self.extraction
        return self.extraction


class MockGenerator:
    def __init__(self, response: str | Exception) -> None:
        self.response = response

    def generate(self, **kwargs: object) -> str:
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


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


def test_history_contains_only_preceding_messages_and_current_is_last() -> None:
    extractor = MockExtractor(empty_extraction())
    engine = ConversationEngine(extractor, MockGenerator("What is your name?"))

    engine.process_message("Hello")

    assert extractor.history == [{"role": "assistant", "content": INITIAL_GREETING}]
    assert extractor.message == "Hello"


def test_extraction_failure_does_not_mutate_profile() -> None:
    extractor = MockExtractor(ExtractionError("failed"))
    engine = ConversationEngine(extractor, MockGenerator("unused"))

    response = engine.process_message("My name is Alex")

    assert "interpret that response safely" in response
    assert engine.state.candidate.full_name is None


def test_response_failure_preserves_validated_updates() -> None:
    extraction = empty_extraction()
    extraction.full_name = extraction.full_name.model_copy(
        update={"action": "set", "value": "Alex"}
    )
    extractor = MockExtractor(extraction)

    from recruitment_agent.responses import ResponseGenerationError

    engine = ConversationEngine(
        extractor,
        MockGenerator(ResponseGenerationError("failed")),
    )

    response = engine.process_message("My name is Alex")

    assert engine.state.candidate.full_name == "Alex"
    assert "position" in response


def test_engine_integration_with_persistence(tmp_path) -> None:
    from recruitment_agent.persistence import ConversationPersistence

    extraction = empty_extraction()
    extraction.full_name = extraction.full_name.model_copy(
        update={"action": "set", "value": "Alex"}
    )
    engine = ConversationEngine(
        MockExtractor(extraction),
        MockGenerator("Thank you, Alex. What position interests you?"),
        persistence=ConversationPersistence(tmp_path),
    )

    engine.process_message("I'm Alex")

    assert len(list(tmp_path.glob("*.json"))) == 1
    assert engine.state.candidate.full_name == "Alex"


def test_end_to_end_mocked_conversation() -> None:
    extraction = empty_extraction()
    extraction.full_name = extraction.full_name.model_copy(
        update={"action": "set", "value": "Alex"}
    )
    extractor = MockExtractor(extraction)
    generator = MockGenerator("Thank you, Alex. What position interests you?")
    engine = ConversationEngine(extractor, generator)

    response = engine.process_message("I'm Alex")

    assert response == "Thank you, Alex. What position interests you?"
    assert len(engine.state.history) == 3
    assert engine.state.history[0].content == INITIAL_GREETING
    assert engine.state.history[1].role == "user"
    assert engine.state.history[2].role == "assistant"
