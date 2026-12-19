"""Credential-free core regressions; mocked providers do not verify model behavior."""

import json
import socket
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from recruitment_agent.engine import INITIAL_GREETING, ConversationEngine
from recruitment_agent.extraction import CandidateExtraction, CandidateExtractor
from recruitment_agent.localization import t
from recruitment_agent.persistence import ConversationPersistence, PersistedConversation
from recruitment_agent.responses import RecruitmentResponseGenerator
from recruitment_agent.state import FIELD_PRIORITY


TODAY = date(2026, 12, 2)
SPANISH_GREETING = (
    "¡Hola! Soy Alex, tu asistente de selección con inteligencia artificial de "
    "Test Hotels. Te haré unas preguntas breves para recopilar la información "
    "necesaria para tu entrevista inicial. Para empezar, ¿cuál es tu nombre completo?"
)
PROFILE = {
    "full_name": "Ana María de la Cruz García",
    "desired_position": "any",
    "years_of_experience": 0.5,
    "shift_availability": ["morning", "afternoon", "night"],
    "earliest_start_date": "2027-01-15",
    "preferred_location": "any",
}


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Multilingual regressions must not access the network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def set_value(value):
    return {"action": "set", "value": value}


def extraction(**overrides):
    fields = {name: {"action": "not_provided"} for name in FIELD_PRIORITY}
    return CandidateExtraction.model_validate({**fields, **overrides})


def full_extraction(**overrides):
    fields = {name: set_value(value) for name, value in PROFILE.items()}
    return extraction(**(fields | overrides))


def provider(*outputs):
    """Return a fake API whose structured responses are explicitly scripted."""
    return SimpleNamespace(
        responses=SimpleNamespace(
            parse=Mock(
                side_effect=[
                    SimpleNamespace(status="completed", output_parsed=output)
                    for output in outputs
                ]
            ),
            create=Mock(
                return_value=SimpleNamespace(
                    status="completed", output_text="¿Puedes darme más detalles?"
                )
            ),
        )
    )


def make_engine(api, language="es", persistence=None):
    return ConversationEngine(
        CandidateExtractor(api, "mock-model", current_date=TODAY),
        RecruitmentResponseGenerator(api, "mock-model"),
        persistence=persistence,
        current_date=TODAY,
        language=language,
    )


def test_full_spanish_greeting_and_real_extractor_request():
    api = provider(extraction(full_name=set_value("Ana María"), detected_language="es"))
    engine = make_engine(api)
    assert engine.state.history[0].content == SPANISH_GREETING
    assert engine.state.history[0].role == "assistant"
    assert engine.state.language == "es"

    engine.process_message("Mis nombres son Ana María")

    request = api.responses.parse.call_args.kwargs
    assert request["model"] == "mock-model"
    assert request["text_format"] is CandidateExtraction
    assert request["input"] == [
        {"role": "assistant", "content": SPANISH_GREETING},
        {"role": "user", "content": "Mis nombres son Ana María"},
    ]
    instructions = request["instructions"]
    for requirement in (
        "2026-12-02",
        "current interview language is Spanish",
        "detected_language",
        "language of invalid or optional_uncertainty reasons",
        "canonical values in English",
        '["morning", "night"]',
        'canonical value "any"',
        "Sí, todo está correcto",
    ):
        assert requirement in instructions
    assert engine.state.candidate.full_name == "Ana María"
    assert engine.state.language == "es"
    generated = api.responses.create.call_args.kwargs
    assert "Respond in Spanish throughout." in generated["instructions"]
    assert generated["input"] == request["input"]


def test_extraction_language_does_not_depend_on_greeting():
    api = provider(extraction())
    engine = make_engine(api)
    engine.state.history.clear()
    engine.process_message("Hola")
    assert (
        "current interview language is Spanish"
        in (api.responses.parse.call_args.kwargs["instructions"])
    )


def test_spanish_fallback_does_not_echo_wrong_language_reason():
    api = provider(
        extraction(preferred_location={"action": "invalid", "reason": "Which city?"})
    )
    api.responses.create.return_value = SimpleNamespace(status="failed", output_text="")
    engine = make_engine(api)
    response = engine.process_message("No sé dónde")
    assert response == t(
        "es",
        "clarify_fallback",
        field=t("es", "field.preferred_location"),
        reason=t("es", "issue_unclear"),
    )
    assert engine.state.pending_clarifications["preferred_location"] == "Which city?"


def test_spanish_review_translates_enums_and_preserves_candidate_values():
    api = provider(full_extraction())
    engine = make_engine(api)
    review = engine.process_message("Estos son mis datos")
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    for expected in (
        "Nombre completo: Ana María de la Cruz García",
        "Puesto deseado: Cualquier puesto",
        "Experiencia relevante: 0.5 años",
        "Disponibilidad de turnos: mañana, tarde, noche",
        "Fecha de inicio más temprana: 15/01/2027",
        "Ubicación preferida: Cualquier ubicación",
        "¿Es todo correcto",
    ):
        assert expected in review
    assert engine.state.candidate.model_dump(mode="json") == PROFILE
    assert "mañana, tarde, noche" in engine.state.summary
    api.responses.create.assert_not_called()


def test_natural_spanish_confirmation_uses_scripted_structured_provider():
    api = provider(full_extraction(), extraction(confirmation="confirmed"))
    engine = make_engine(api)
    review = engine.process_message("Mis datos")
    assert engine.process_message("Sí, todo está correcto") == t("es", "completion")
    assert engine.state.status == "completed"
    assert engine.state.confirmed_at is not None
    request = api.responses.parse.call_args.kwargs
    assert request["input"][-2:] == [
        {"role": "assistant", "content": review},
        {"role": "user", "content": "Sí, todo está correcto"},
    ]
    assert "Sí, todo está correcto" in request["instructions"]


def test_correction_with_confirmation_requires_fresh_review():
    api = provider(
        full_extraction(),
        extraction(preferred_location=set_value("Valencia"), confirmation="confirmed"),
        extraction(confirmation="confirmed"),
    )
    engine = make_engine(api)
    old_review = engine.process_message("Mis datos")
    updated = engine.process_message("Sí, pero prefiero Valencia")
    assert "Cualquier ubicación" in old_review
    assert "Ubicación preferida: Valencia" in updated
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert engine.state.candidate.full_name == "Ana María de la Cruz García"
    assert engine.process_message("Sí, ahora todo está correcto") == t(
        "es", "completion"
    )
    assert engine.state.status == "completed"


@pytest.mark.parametrize(
    ("field", "invalid_update", "reason"),
    [
        (
            "preferred_location",
            {"action": "invalid", "reason": "¿Qué ubicación prefieres?"},
            "¿Qué ubicación prefieres?",
        ),
        ("earliest_start_date", set_value("2026-01-01"), t("es", "issue_date")),
    ],
)
def test_invalid_or_rejected_correction_blocks_confirmation_until_resolved(
    field, invalid_update, reason
):
    valid = "Valencia" if field == "preferred_location" else "2027-02-01"
    api = provider(
        full_extraction(),
        extraction(**{field: invalid_update}, confirmation="confirmed"),
        extraction(confirmation="confirmed"),
        extraction(**{field: set_value(valid)}),
        extraction(confirmation="confirmed"),
    )
    engine = make_engine(api)
    engine.process_message("Mis datos")
    prior = engine.state.candidate.model_dump(mode="json")
    engine.process_message("Tengo una corrección, sí")
    assert engine.state.candidate.model_dump(mode="json") == prior
    assert engine.state.pending_clarifications[field] == reason
    engine.process_message("Sí")
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert field in engine.state.pending_clarifications
    review = engine.process_message("Corrijo el dato")
    assert engine.state.pending_clarifications == {}
    assert engine.state.status == "awaiting_confirmation"
    assert "Por favor, revisa" in review
    assert engine.process_message("Sí, correcto") == t("es", "completion")


def test_spanish_voluntary_termination_and_ended_session():
    api = provider(extraction(termination_intent="voluntary"))
    engine = make_engine(api)
    assert engine.process_message("Quiero terminar la entrevista") == t(
        "es", "early_end"
    )
    assert engine.state.status == "ended_early"
    assert engine.state.early_termination_reason == "voluntary"
    assert engine.process_message("Hola") == t("es", "already_ended")
    assert api.responses.parse.call_count == 1


def test_spanish_no_shifts_requires_clarification_before_termination():
    api = provider(
        extraction(shift_availability=set_value([]), termination_intent="no_shifts"),
        extraction(),
        extraction(shift_availability=set_value([]), termination_intent="no_shifts"),
    )
    engine = make_engine(api)
    assert engine.process_message("No puedo en ningún turno") == t(
        "es", "shift_clarification"
    )
    assert engine.state.status == "in_progress"
    assert engine.state.shift_clarification_pending
    assert engine.process_message("No sé") == t("es", "shift_clarification")
    assert engine.state.status == "in_progress"
    assert engine.process_message("No puedo mañana, tarde ni noche") == t(
        "es", "early_end"
    )
    assert engine.state.early_termination_reason == "no_supported_shift_availability"
    assert engine.state.status == "ended_early"
    assert not engine.state.shift_clarification_pending


def test_spanish_extraction_and_response_fallbacks_preserve_state():
    api = provider(extraction(full_name=set_value("Lucía"), detected_language="es"))
    engine = make_engine(api)
    api.responses.create.return_value = SimpleNamespace(status="failed", output_text="")
    assert engine.process_message("Me llamo Lucía") == (
        "¿Podrías indicarme el puesto deseado?"
    )
    assert engine.state.candidate.full_name == "Lucía"
    before = engine.state.candidate.model_dump()
    api.responses.parse.side_effect = None
    api.responses.parse.return_value = SimpleNamespace(status="incomplete")
    assert engine.process_message("Quiero trabajar en recepción") == t(
        "es", "extraction_fallback"
    )
    assert engine.state.candidate.model_dump() == before
    assert engine.state.status == "in_progress"


def test_spanish_clarification_fallback_and_confirmation_remain_blocked():
    reason = "¿Qué ubicación prefieres?"
    api = provider(
        full_extraction(),
        extraction(preferred_location={"action": "invalid", "reason": reason}),
        extraction(confirmation="confirmed"),
    )
    api.responses.create.return_value = SimpleNamespace(status="failed", output_text="")
    engine = make_engine(api)
    engine.process_message("Mis datos")
    assert engine.process_message("Quizás Valencia") == (
        "Por favor, aclara tu ubicación preferida: La información proporcionada no está clara."
    )
    assert engine.process_message("Sí") == (
        "Por favor, aclara tu ubicación preferida: La información proporcionada no está clara."
    )
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None


def test_english_default_and_legacy_generator_compatibility():
    api = provider(full_extraction(), extraction(confirmation="confirmed"))
    engine = ConversationEngine(
        CandidateExtractor(api, "mock-model", current_date=TODAY),
        RecruitmentResponseGenerator(api, "mock-model"),
        current_date=TODAY,
    )
    assert engine.state.language == "en"
    assert engine.state.history[0].content == INITIAL_GREETING
    review = engine.process_message("Here are my details")
    assert "Any position" in review and "morning, afternoon, night" in review
    assert "January 15, 2027" in review
    assert engine.process_message("Yes, those details are correct") == t(
        "en", "completion"
    )
    instructions = api.responses.parse.call_args.kwargs["instructions"]
    assert "current interview language is English" in instructions
    assert (
        "Write clarification reasons in the newly detected supported language"
        in instructions
    )
    assert "current interview language is Spanish" not in instructions

    legacy = Mock()
    legacy.generate = Mock(return_value="What position would you like?")
    other_api = provider(
        extraction(full_name=set_value("Alex"), detected_language="en")
    )
    other = ConversationEngine(
        CandidateExtractor(other_api, "mock-model", current_date=TODAY),
        legacy,
        current_date=TODAY,
    )
    assert other.process_message("My name is Alex") == "What position would you like?"
    assert other.state.candidate.full_name == "Alex"
    assert legacy.generate.call_args.kwargs["language"] == "en"


def test_parallel_sessions_keep_languages_histories_and_profiles_independent():
    spanish_api = provider(
        full_extraction(detected_language="es"),
        extraction(confirmation="confirmed", detected_language="es"),
    )
    english_api = provider(
        extraction(full_name=set_value("Alex"), detected_language="en")
    )
    spanish = make_engine(spanish_api)
    english = make_engine(english_api, language="en")
    spanish.process_message("Mis datos")
    english.process_message("My name is Alex")
    spanish.process_message("Sí, correcto")
    assert spanish.state.conversation_id != english.state.conversation_id
    assert spanish.state.status == "completed"
    assert english.state.status == "in_progress"
    assert spanish.state.candidate.full_name == "Ana María de la Cruz García"
    assert english.state.candidate.full_name == "Alex"
    assert english.state.candidate.desired_position is None
    assert spanish.state.history[0].content == SPANISH_GREETING
    assert english.state.history[0].content == INITIAL_GREETING
    assert (
        "current interview language is Spanish"
        not in (english_api.responses.parse.call_args.kwargs["instructions"])
    )


def test_adaptive_detection_switches_and_unsupported_turn_preserves_state():
    api = provider(
        extraction(full_name=set_value("Lucía"), detected_language="es"),
        extraction(detected_language="undetermined"),
        extraction(
            full_name=set_value("Changed"),
            termination_intent="voluntary",
            detected_language="unsupported",
        ),
        extraction(preferred_location=set_value("London"), detected_language="en"),
    )
    engine = make_engine(api, language="en")
    engine.process_message("Me llamo Lucía")
    assert engine.state.language == "es"
    assert engine.state.candidate.full_name == "Lucía"
    assert (
        "current interview language is English"
        in api.responses.parse.call_args.kwargs["instructions"]
    )
    assert (
        "Respond in Spanish throughout."
        in api.responses.create.call_args.kwargs["instructions"]
    )
    engine.process_message("OK")
    assert engine.state.language == "es"
    before = engine.state.candidate.model_dump()
    assert engine.process_message("Parlons français") == t("es", "unsupported_language")
    assert engine.state.candidate.model_dump() == before
    assert engine.state.language == "es"
    assert engine.state.status == "in_progress"
    assert engine.state.early_termination_reason is None
    assert api.responses.create.call_count == 2
    engine.process_message("I prefer London")
    assert engine.state.language == "en"
    assert engine.state.candidate.full_name == "Lucía"
    assert engine.state.candidate.preferred_location == "London"
    assert (
        "current interview language is Spanish"
        in api.responses.parse.call_args.kwargs["instructions"]
    )
    assert (
        "Respond in Spanish throughout."
        not in api.responses.create.call_args.kwargs["instructions"]
    )


def test_v6_spanish_persistence_preserves_historical_v4_file(tmp_path):
    # Historical records are left in place, not loaded, migrated, or resumed.
    legacy_path = tmp_path / "legacy-v4.json"
    legacy = {
        "schema_version": 4,
        "conversation_id": "legacy-v4",
        "created_at": "2026-12-02T00:00:00Z",
        "updated_at": "2026-12-02T00:00:00Z",
        "status": "completed",
        "candidate_profile": {
            "first_names": "Ana María",
            "last_names": ["de la Cruz", "García"],
            **{key: value for key, value in PROFILE.items() if key != "full_name"},
        },
        "message_history": [{"role": "assistant", "content": "Historical greeting"}],
        "candidate_summary": "Historical summary",
        "confirmed_at": "2026-12-02T00:00:00Z",
    }
    legacy_path.write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
    historical_bytes = legacy_path.read_bytes()
    api = provider(
        full_extraction(detected_language="es"),
        extraction(confirmation="confirmed", detected_language="es"),
    )
    engine = make_engine(api, persistence=ConversationPersistence(tmp_path))
    assert engine.state.conversation_id != legacy["conversation_id"]
    assert engine.state.history[0].content == SPANISH_GREETING
    assert engine.state.candidate.full_name is None
    engine.process_message("Mis datos")
    engine.process_message("Sí, correcto")
    path = tmp_path / f"{engine.state.conversation_id}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 6
    assert payload["language"] == "es"
    assert payload["status"] == "completed"
    assert payload["confirmed_at"] is not None
    assert payload["candidate_profile"] == PROFILE
    assert payload["message_history"][0]["content"] == SPANISH_GREETING
    assert "Ana María de la Cruz García" in payload["candidate_summary"]
    parsed = PersistedConversation.model_validate_json(path.read_text(encoding="utf-8"))
    assert parsed.language == "es"
    assert parsed.candidate_profile.model_dump(mode="json") == PROFILE

    assert legacy_path.read_bytes() == historical_bytes
    assert json.loads(legacy_path.read_text(encoding="utf-8")) == legacy
    assert len(list(tmp_path.glob("*.json"))) == 2


def test_unsupported_language_rejected():
    with pytest.raises(ValueError, match="Unsupported language"):
        make_engine(provider(), language="fr")
    with pytest.raises(ValidationError):
        PersistedConversation.model_validate(
            {
                "schema_version": 6,
                "conversation_id": "invalid",
                "created_at": "2026-12-02T00:00:00Z",
                "updated_at": "2026-12-02T00:00:00Z",
                "status": "in_progress",
                "candidate_profile": {},
                "message_history": [],
                "candidate_summary": "",
                "language": "fr",
            }
        )
