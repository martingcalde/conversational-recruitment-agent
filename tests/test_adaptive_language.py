"""Adaptive-language engine regressions with scripted, offline model outputs.

These tests exercise orchestration, not the model's ability to detect language.
"""

import json
import socket
from datetime import date
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from recruitment_agent.engine import ConversationEngine
from recruitment_agent.extraction import CandidateExtraction, CandidateExtractor
from recruitment_agent.localization import t
from recruitment_agent.persistence import ConversationPersistence, PersistedConversation
from recruitment_agent.responses import RecruitmentResponseGenerator
from recruitment_agent.state import FIELD_PRIORITY
from recruitment_agent.summary import generate_candidate_review


TODAY = date(2026, 12, 2)
PROFILE = {
    "full_name": "Ana María de la Cruz García",
    "desired_position": "any",
    "years_of_experience": 0.5,
    "shift_availability": ["morning", "night"],
    "earliest_start_date": "2027-01-15",
    "preferred_location": "any",
}


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Adaptive-language tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)


def set_value(value):
    return {"action": "set", "value": value}


def extraction(**updates):
    fields = {field: {"action": "not_provided"} for field in FIELD_PRIORITY}
    return CandidateExtraction.model_validate({**fields, **updates})


def full_extraction(**updates):
    return extraction(
        **({key: set_value(value) for key, value in PROFILE.items()} | updates)
    )


def make_engine(*outputs, language="en", persistence=None):
    """Use the real engine and adapters, with only provider calls scripted."""
    client = SimpleNamespace(
        responses=SimpleNamespace(
            parse=Mock(
                side_effect=[
                    SimpleNamespace(status="completed", output_parsed=output)
                    if isinstance(output, CandidateExtraction)
                    else output
                    for output in outputs
                ]
            ),
            create=Mock(
                return_value=SimpleNamespace(
                    status="completed", output_text="Scripted response"
                )
            ),
        )
    )
    engine = ConversationEngine(
        CandidateExtractor(client, "offline-model", current_date=TODAY),
        RecruitmentResponseGenerator(client, "offline-model"),
        persistence=persistence,
        current_date=TODAY,
        language=language,
    )
    return engine, client


@pytest.mark.parametrize(
    ("initial", "detected", "message", "old_language", "new_language"),
    [
        ("en", "es", "Me llamo Lucía", "English", "Spanish"),
        ("es", "en", "My name is Lucía", "Spanish", "English"),
    ],
)
def test_scripted_detection_switches_language_before_generation(
    initial, detected, message, old_language, new_language
):
    engine, client = make_engine(
        extraction(detected_language=detected, full_name=set_value("Lucía")),
        extraction(detected_language="undetermined"),
        language=initial,
    )
    greeting = engine.state.history[0].content
    assert engine.process_message(message) == "Scripted response"
    assert engine.state.language == detected
    assert engine.state.candidate.full_name == "Lucía"
    first_parse = client.responses.parse.call_args.kwargs
    assert (
        f"current interview language is {old_language}" in first_parse["instructions"]
    )
    first_generation = client.responses.create.call_args.kwargs
    assert ("Respond in Spanish throughout." in first_generation["instructions"]) == (
        detected == "es"
    )
    engine.process_message("OK")
    second_parse = client.responses.parse.call_args.kwargs
    assert (
        f"current interview language is {new_language}" in second_parse["instructions"]
    )
    assert second_parse["input"][0] == {"role": "assistant", "content": greeting}
    assert second_parse["input"][-2:] == [
        {"role": "assistant", "content": "Scripted response"},
        {"role": "user", "content": "OK"},
    ]
    assert engine.state.language == detected


@pytest.mark.parametrize("language", ["en", "es"])
@pytest.mark.parametrize("message", ["Ana", "2", "2027-01-15", "OK"])
def test_undetermined_neutral_input_preserves_language(language, message):
    engine, _ = make_engine(
        extraction(detected_language="undetermined"), language=language
    )
    engine.process_message(message)
    assert engine.state.language == language


@pytest.mark.parametrize(
    ("initial", "message", "requested"),
    [("en", "Please switch to Spanish", "es"), ("es", "Por favor, habla inglés", "en")],
)
def test_explicit_switch_uses_scripted_requested_language(initial, message, requested):
    engine, client = make_engine(
        extraction(detected_language=requested), language=initial
    )
    engine.process_message(message)
    assert engine.state.language == requested
    instructions = client.responses.parse.call_args.kwargs["instructions"]
    assert (
        "explicit request to switch to English or Spanish takes precedence"
        in " ".join(instructions.split())
    )
    assert (
        "Respond in Spanish throughout."
        in client.responses.create.call_args.kwargs["instructions"]
    ) == (requested == "es")


@pytest.mark.parametrize("language", ["en", "es"])
def test_unsupported_language_cannot_apply_updates_or_lifecycle_intents(language):
    engine, client = make_engine(
        full_extraction(detected_language=language),
        extraction(
            detected_language="unsupported",
            full_name=set_value("Intruder"),
            confirmation="confirmed",
            termination_intent="voluntary",
        ),
        language=language,
    )
    review = engine.process_message("Here are my details")
    before = engine.state.candidate.model_dump(mode="json")
    pending = dict(engine.state.pending_clarifications)
    assert engine.process_message("Parlons français") == t(
        language, "unsupported_language"
    )
    assert engine.state.language == language
    assert engine.state.candidate.model_dump(mode="json") == before
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert engine.state.early_termination_reason is None
    assert engine.state.pending_clarifications == pending
    assert engine.state.history[-3].content == review
    assert engine.state.history[-2].content == "Parlons français"
    client.responses.create.assert_not_called()


def test_switches_are_isolated_between_sessions():
    first, first_client = make_engine(
        extraction(detected_language="es", full_name=set_value("Lucía")),
        extraction(detected_language="undetermined"),
    )
    second, second_client = make_engine(
        extraction(detected_language="en", full_name=set_value("Alex")),
        language="es",
    )
    first.process_message("Me llamo Lucía")
    second.process_message("My name is Alex")
    first.process_message("OK")
    assert first.state.conversation_id != second.state.conversation_id
    assert (first.state.language, second.state.language) == ("es", "en")
    assert (first.state.candidate.full_name, second.state.candidate.full_name) == (
        "Lucía",
        "Alex",
    )
    assert all("My name is Alex" != message.content for message in first.state.history)
    assert all("Me llamo Lucía" != message.content for message in second.state.history)
    assert (
        "current interview language is Spanish"
        in (first_client.responses.parse.call_args.kwargs["instructions"])
    )
    assert (
        "current interview language is Spanish"
        in (second_client.responses.parse.call_args.kwargs["instructions"])
    )


def test_v6_persistence_preserves_original_history_through_switches(tmp_path):
    engine, _ = make_engine(
        extraction(detected_language="es", full_name=set_value("Ana María")),
        extraction(detected_language="en", preferred_location=set_value("London")),
        persistence=ConversationPersistence(tmp_path),
    )
    original_greeting = engine.state.history[0].content
    engine.process_message("Me llamo Ana María")
    earlier_history = [
        (message.role, message.content) for message in engine.state.history
    ]
    engine.process_message("I prefer London")
    path = tmp_path / f"{engine.state.conversation_id}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 6
    assert payload["language"] == "en"
    assert payload["candidate_profile"]["full_name"] == "Ana María"
    assert payload["candidate_profile"]["preferred_location"] == "London"
    assert [(m["role"], m["content"]) for m in payload["message_history"]] == [
        (message.role, message.content) for message in engine.state.history
    ]
    assert [
        (m["role"], m["content"]) for m in payload["message_history"][:3]
    ] == earlier_history
    assert payload["message_history"][0]["content"] == original_greeting
    restored = PersistedConversation.model_validate_json(
        path.read_text(encoding="utf-8")
    )
    assert restored.schema_version == 6
    assert restored.language == "en"
    assert [m.content for m in restored.message_history] == [
        m.content for m in engine.state.history
    ]


@pytest.mark.parametrize(
    ("review_language", "confirmation_language", "confirmation"),
    [("en", "es", "Sí, todo correcto"), ("es", "en", "Yes, everything is correct")],
)
def test_review_can_be_confirmed_after_switching_languages(
    review_language, confirmation_language, confirmation
):
    engine, client = make_engine(
        full_extraction(detected_language=review_language),
        extraction(detected_language=confirmation_language, confirmation="confirmed"),
        language=review_language,
    )
    review = engine.process_message("Candidate details")
    assert review == generate_candidate_review(engine.state.candidate, review_language)
    assert engine.state.status == "awaiting_confirmation"
    assert engine.process_message(confirmation) == t(
        confirmation_language, "completion"
    )
    assert engine.state.language == confirmation_language
    assert engine.state.status == "completed"
    assert engine.state.confirmed_at is not None
    assert engine.state.history[-3].content == review
    client.responses.create.assert_not_called()


@pytest.mark.parametrize(("initial", "switched"), [("en", "es"), ("es", "en")])
def test_changed_values_with_confirmation_need_fresh_review(initial, switched):
    engine, _ = make_engine(
        full_extraction(detected_language=initial),
        extraction(
            detected_language=switched,
            preferred_location=set_value("Valencia"),
            confirmation="confirmed",
        ),
        extraction(detected_language="undetermined", confirmation="confirmed"),
        language=initial,
    )
    old_review = engine.process_message("My details")
    new_review = engine.process_message("Yes, but change the location to Valencia")
    assert old_review != new_review
    assert new_review == generate_candidate_review(engine.state.candidate, switched)
    assert "Valencia" in new_review
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert engine.process_message("Yes") == t(switched, "completion")
    assert engine.state.status == "completed"


@pytest.mark.parametrize(("initial", "switched"), [("en", "es"), ("es", "en")])
def test_blocking_issue_survives_language_switch_and_confirmation(initial, switched):
    engine, client = make_engine(
        full_extraction(detected_language=initial),
        extraction(
            preferred_location={"action": "invalid", "reason": "Unclear location"}
        ),
        extraction(detected_language=switched, confirmation="confirmed"),
        extraction(
            detected_language="undetermined", preferred_location=set_value("Madrid")
        ),
        extraction(detected_language="undetermined", confirmation="confirmed"),
        language=initial,
    )
    engine.process_message("My details")
    engine.process_message("My location needs clarification")
    assert (
        engine.state.pending_clarifications["preferred_location"] == "Unclear location"
    )
    engine.process_message("Yes, switch language")
    assert engine.state.language == switched
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert (
        engine.state.pending_clarifications["preferred_location"] == "Unclear location"
    )
    assert (
        client.responses.create.call_args.kwargs["input"][-1]["content"]
        == "Yes, switch language"
    )
    review = engine.process_message("Madrid")
    assert "preferred_location" not in engine.state.pending_clarifications
    assert review == generate_candidate_review(engine.state.candidate, switched)
    assert engine.state.confirmed_at is None
    assert engine.process_message("Yes") == t(switched, "completion")


def test_pending_clarification_fallback_uses_new_language():
    engine, client = make_engine(
        full_extraction(detected_language="es"),
        extraction(preferred_location={"action": "invalid", "reason": "¿Qué ciudad?"}),
        extraction(detected_language="en", confirmation="confirmed"),
        language="es",
    )
    engine.process_message("Mis datos")
    engine.process_message("No estoy segura de la ciudad")
    client.responses.create.return_value = SimpleNamespace(
        status="failed", output_text=""
    )
    reply = engine.process_message("Yes, please speak English")
    assert reply == t(
        "en",
        "clarify_fallback",
        field=t("en", "field.preferred_location"),
        reason=t("en", "issue_unclear"),
    )
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert engine.state.pending_clarifications["preferred_location"] == "¿Qué ciudad?"


def test_no_shifts_clarification_survives_switch_before_early_termination():
    engine, client = make_engine(
        extraction(
            detected_language="en",
            shift_availability=set_value([]),
            termination_intent="no_shifts",
        ),
        extraction(detected_language="es"),
        extraction(
            detected_language="undetermined",
            shift_availability=set_value([]),
            termination_intent="no_shifts",
        ),
    )
    assert engine.process_message("I cannot work any shift") == t(
        "en", "shift_clarification"
    )
    assert engine.state.shift_clarification_pending
    assert engine.process_message("Hablemos español") == t("es", "shift_clarification")
    assert engine.state.status == "in_progress"
    assert engine.state.shift_clarification_pending
    assert engine.process_message("Ninguno") == t("es", "early_end")
    assert engine.state.status == "ended_early"
    assert engine.state.early_termination_reason == "no_supported_shift_availability"
    assert not engine.state.shift_clarification_pending
    assert engine.process_message("Hello") == t("es", "already_ended")
    assert client.responses.parse.call_count == 3


@pytest.mark.parametrize(("initial", "switched"), [("en", "es"), ("es", "en")])
def test_extraction_and_generation_fallbacks_use_current_language(initial, switched):
    engine, client = make_engine(
        extraction(detected_language=switched, full_name=set_value("Lucía")),
        SimpleNamespace(status="incomplete"),
        language=initial,
    )
    client.responses.create.return_value = SimpleNamespace(
        status="failed", output_text=""
    )
    assert engine.process_message("Lucía") == t(
        switched, "ask_field_fallback", field=t(switched, "field.desired_position")
    )
    before = engine.state.candidate.model_dump(mode="json")
    assert engine.process_message("Another message") == t(
        switched, "extraction_fallback"
    )
    assert engine.state.language == switched
    assert engine.state.candidate.model_dump(mode="json") == before
    assert engine.state.status == "in_progress"
    assert client.responses.create.call_count == 1


def test_name_correction_and_clear_across_switches_require_new_review():
    engine, _ = make_engine(
        full_extraction(detected_language="en"),
        extraction(
            detected_language="es",
            full_name=set_value("Luz García"),
            confirmation="confirmed",
        ),
        extraction(
            detected_language="en",
            full_name={"action": "clear"},
            confirmation="confirmed",
        ),
        extraction(
            detected_language="es",
            full_name=set_value("Luz García"),
            confirmation="confirmed",
        ),
        extraction(detected_language="en", confirmation="confirmed"),
    )
    first_review = engine.process_message("My details")
    corrected_review = engine.process_message("Mi nombre completo es Luz García")
    assert PROFILE["full_name"] in first_review
    assert "Luz García" in corrected_review
    assert PROFILE["full_name"] not in corrected_review
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    engine.process_message("Please remove my name")
    assert engine.state.language == "en"
    assert engine.state.candidate.full_name is None
    assert engine.state.status == "in_progress"
    assert engine.state.confirmed_at is None
    renewed_review = engine.process_message("Me llamo Luz García")
    assert renewed_review == generate_candidate_review(engine.state.candidate, "es")
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert engine.process_message("Yes, correct") == t("en", "completion")
    assert engine.state.candidate.full_name == "Luz García"
