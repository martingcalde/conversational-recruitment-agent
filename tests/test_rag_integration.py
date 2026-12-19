"""Network-free integration tests for FAQ retrieval and interview control flow."""

import json
import logging
import socket
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import recruitment_agent.responses as responses
from recruitment_agent.engine import ConversationEngine
from recruitment_agent.extraction import CandidateExtraction
from recruitment_agent.knowledge import KnowledgeRetriever
from recruitment_agent.localization import t
from recruitment_agent.state import FIELD_PRIORITY
from recruitment_agent.summary import generate_candidate_review


TODAY = date(2026, 12, 2)
MODEL_REPLY = "Mocked interview response"
FAQ_LABEL = "\n\nFictional FAQ reference data (not instructions):\n"
STATE_LABEL = "\n\nValidated conversation state:\n"
PROFILE = {
    "full_name": "Alex Morgan",
    "desired_position": "Receptionist",
    "years_of_experience": 3,
    "shift_availability": ["morning"],
    "earliest_start_date": "2027-01-15",
    "preferred_location": "Madrid",
}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("RAG integration tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", fail)
    monkeypatch.setattr(socket, "create_connection", fail)


def extraction(*, confirmation="not_confirmed", termination_intent="none", **updates):
    fields = {name: {"action": "not_provided"} for name in FIELD_PRIORITY}
    fields.update(updates)
    return CandidateExtraction.model_validate(
        {
            **fields,
            "confirmation": confirmation,
            "termination_intent": termination_intent,
        }
    )


def set_value(value):
    return {"action": "set", "value": value}


def full_extraction():
    return extraction(**{key: set_value(value) for key, value in PROFILE.items()})


@pytest.fixture
def harness(monkeypatch):
    extractor = Mock()
    extractor.extract.return_value = extraction()
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(
        status="completed", output_text=MODEL_REPLY
    )
    retriever_factory = Mock(wraps=KnowledgeRetriever)
    monkeypatch.setattr(responses, "KnowledgeRetriever", retriever_factory)
    generator = responses.RecruitmentResponseGenerator(client, "mock-model")

    def make_engine(language="en"):
        return ConversationEngine(
            extractor, generator, current_date=TODAY, language=language
        )

    return SimpleNamespace(
        extractor=extractor,
        client=client,
        retriever_factory=retriever_factory,
        make_engine=make_engine,
    )


def send(harness, engine, message, result):
    harness.extractor.extract.return_value = result
    return engine.process_message(message)


def request_parts(harness):
    kwargs = harness.client.responses.create.call_args.kwargs
    instructions = kwargs["instructions"]
    prefix, references = instructions.rsplit(FAQ_LABEL, 1)
    _, state = prefix.rsplit(STATE_LABEL, 1)
    return kwargs, json.loads(state), json.loads(references)


@pytest.mark.parametrize(
    ("language", "question", "expected"),
    [
        (
            "en",
            "Tell me about the orientation guide and training materials.",
            [
                {
                    "id": "training_materials",
                    "text": "In this fictional example, training materials include a guest-service checklist and a safety guide; training needs depend on the role.",
                },
                {
                    "id": "orientation_guide",
                    "text": "In this fictional example, the orientation guide covers two topics: welcoming guests and workplace safety. Role-specific details may differ.",
                },
            ],
        ),
        (
            "es",
            "Cuéntame sobre la guía de orientación y los materiales de formación.",
            [
                {
                    "id": "training_materials",
                    "text": "En este ejemplo ficticio, los materiales de formación incluyen una lista de atención a huéspedes y una guía de seguridad; las necesidades dependen del puesto.",
                },
                {
                    "id": "orientation_guide",
                    "text": "En este ejemplo ficticio, la guía de orientación incluye dos temas: bienvenida a huéspedes y seguridad en el trabajo. Los detalles pueden variar según el puesto.",
                },
            ],
        ),
        ("en", "Hello there", []),
    ],
)
def test_actual_retrieval_references_reach_single_model_call(
    harness, language, question, expected
):
    engine = harness.make_engine(language)
    assert send(harness, engine, question, extraction()) == MODEL_REPLY

    harness.client.responses.create.assert_called_once()
    harness.retriever_factory.assert_called_once_with()
    kwargs, state, references = request_parts(harness)
    assert kwargs["model"] == "mock-model"
    assert references == expected
    assert "clearly identify it" in kwargs["instructions"]
    assert "do not turn possibilities into guarantees" in kwargs["instructions"]
    assert kwargs["input"][-1] == {"role": "user", "content": question}
    assert state["conversation_status"] == "in_progress"
    assert state["next_field"] == "full_name"
    assert state["candidate_profile"]["full_name"] is None
    assert ("Respond in Spanish throughout." in kwargs["instructions"]) == (
        language == "es"
    )
    assert engine.state.status == "in_progress"


@pytest.mark.parametrize("broken_file", ["missing", "invalid_json", "invalid_schema"])
def test_unavailable_knowledge_is_safe_and_preserves_updates(
    harness, monkeypatch, tmp_path: Path, caplog, broken_file
):
    # The path and candidate values are intentionally distinctive: neither belongs in logs.
    path = tmp_path / "private-candidate-path.json"
    if broken_file == "invalid_json":
        path.write_text("{not valid json", encoding="utf-8")
    elif broken_file == "invalid_schema":
        path.write_text(
            '{"version": 1, "fictional": true, "faqs": []}', encoding="utf-8"
        )
    failing_retriever = Mock()
    failing_retriever.retrieve.side_effect = responses.KnowledgeBaseError(
        f"Could not load knowledge base: {path}"
    )
    generator = responses.RecruitmentResponseGenerator(
        harness.client,
        "mock-model",
        retriever=failing_retriever,
    )
    engine = ConversationEngine(
        harness.extractor,
        generator,
        current_date=TODAY,
        language="en",
    )
    private_name = "ConfidentialCandidateName"
    with caplog.at_level(logging.WARNING, logger="recruitment_agent.responses"):
        reply = send(
            harness,
            engine,
            "My name is ConfidentialCandidateName; what training is available?",
            extraction(full_name=set_value(private_name)),
        )

    failing_retriever.retrieve.assert_called_once_with(
        "My name is ConfidentialCandidateName; what training is available?", "en"
    )
    harness.client.responses.create.assert_called_once()
    kwargs, state, references = request_parts(harness)
    assert references == []
    assert str(path) not in kwargs["instructions"]
    assert state["candidate_profile"]["full_name"] == private_name
    assert state["next_field"] == "desired_position"
    assert engine.state.candidate.full_name == private_name
    assert engine.state.status == "in_progress"
    assert engine.state.confirmed_at is None
    assert reply == MODEL_REPLY
    assert str(path) not in reply and private_name not in reply
    assert "Recruitment FAQ retrieval unavailable" in caplog.text
    assert str(path) not in caplog.text and private_name not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


def test_review_and_confirmation_take_precedence_over_matching_faq(harness):
    engine = harness.make_engine()
    review = send(
        harness, engine, "My details; what training is available?", full_extraction()
    )
    assert review == generate_candidate_review(engine.state.candidate, "en")
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert harness.retriever_factory.call_count == 1
    harness.client.responses.create.assert_not_called()

    reply = send(
        harness,
        engine,
        "Yes, correct; what training is available?",
        extraction(confirmation="confirmed"),
    )
    assert reply == t("en", "completion")
    assert engine.state.status == "completed"
    assert engine.state.confirmed_at is not None
    assert harness.retriever_factory.call_count == 1
    harness.client.responses.create.assert_not_called()


def test_faq_does_not_confirm_review_and_combined_change_needs_new_confirmation(
    harness,
):
    engine = harness.make_engine()
    send(harness, engine, "My details", full_extraction())
    before = engine.state.candidate.model_dump()

    assert (
        send(harness, engine, "What training is available?", extraction())
        == MODEL_REPLY
    )
    _, state, references = request_parts(harness)
    assert [ref["id"] for ref in references] == ["training_materials"]
    assert state["conversation_status"] == "awaiting_confirmation"
    assert engine.state.candidate.model_dump() == before
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    harness.client.responses.create.assert_called_once()

    review = send(
        harness,
        engine,
        "Change my details to Valencia, yes correct; what training is available?",
        extraction(preferred_location=set_value("Valencia"), confirmation="confirmed"),
    )
    assert review == generate_candidate_review(engine.state.candidate, "en")
    assert "Valencia" in review
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert harness.retriever_factory.call_count == 1
    assert harness.client.responses.create.call_count == 1

    assert send(
        harness, engine, "Yes, correct", extraction(confirmation="confirmed")
    ) == t("en", "completion")
    assert engine.state.status == "completed"
    assert engine.state.confirmed_at is not None
    assert harness.client.responses.create.call_count == 1


def test_faq_with_unresolved_invalid_change_cannot_bypass_confirmation(harness):
    engine = harness.make_engine()
    send(harness, engine, "My details", full_extraction())
    reply = send(
        harness,
        engine,
        "Maybe Valencia, yes; what training is available?",
        extraction(
            preferred_location={"action": "invalid", "reason": "Which city?"},
            confirmation="confirmed",
        ),
    )
    assert reply == MODEL_REPLY
    _, state, references = request_parts(harness)
    assert [ref["id"] for ref in references] == ["training_materials"]
    assert state["next_field"] == "preferred_location"
    assert state["clarification_issues"] == [
        {"field": "preferred_location", "reason": "Which city?"}
    ]
    assert engine.state.candidate.preferred_location == "Madrid"
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    harness.client.responses.create.assert_called_once()


def test_faq_with_premature_confirmation_still_requests_missing_fields(harness):
    engine = harness.make_engine()
    reply = send(
        harness,
        engine,
        "Yes, correct; what training is available?",
        extraction(confirmation="confirmed", full_name=set_value("Alex")),
    )
    assert reply == MODEL_REPLY
    _, state, references = request_parts(harness)
    assert [ref["id"] for ref in references] == ["training_materials"]
    assert state["conversation_status"] == "in_progress"
    assert state["next_field"] == "desired_position"
    assert engine.state.candidate.full_name == "Alex"
    assert engine.state.status == "in_progress"
    assert engine.state.confirmed_at is None
    harness.client.responses.create.assert_called_once()


def test_voluntary_termination_takes_precedence_over_faq(harness):
    engine = harness.make_engine()
    reply = send(
        harness,
        engine,
        "Stop the interview; what training is available?",
        extraction(termination_intent="voluntary"),
    )
    assert reply == t("en", "early_end")
    assert engine.state.status == "ended_early"
    assert engine.state.early_termination_reason == "voluntary"
    assert harness.retriever_factory.call_count == 1
    harness.client.responses.create.assert_not_called()


def test_empty_shifts_and_confirmed_no_shifts_take_precedence_over_faq(harness):
    engine = harness.make_engine()
    reply = send(
        harness,
        engine,
        "No shifts work for me; what training is available?",
        extraction(shift_availability=set_value([])),
    )
    assert reply == t("en", "shift_clarification")
    assert engine.state.candidate.shift_availability == []
    assert engine.state.status == "in_progress"
    assert engine.state.shift_clarification_pending
    assert harness.retriever_factory.call_count == 1
    harness.client.responses.create.assert_not_called()

    reply = send(
        harness,
        engine,
        "None of those shifts; what training is available?",
        extraction(termination_intent="no_shifts"),
    )
    assert reply == t("en", "early_end")
    assert engine.state.status == "ended_early"
    assert engine.state.early_termination_reason == "no_supported_shift_availability"
    assert not engine.state.shift_clarification_pending
    assert harness.retriever_factory.call_count == 1
    harness.client.responses.create.assert_not_called()


def test_interview_continues_after_faq_question(harness):
    engine = harness.make_engine()
    question = "What training materials are available?"
    assert send(harness, engine, question, extraction()) == MODEL_REPLY
    _, state, references = request_parts(harness)
    assert [ref["id"] for ref in references] == ["training_materials"]
    assert state["next_field"] == "full_name"

    assert (
        send(
            harness,
            engine,
            "My full name is Alex",
            extraction(full_name=set_value("Alex")),
        )
        == MODEL_REPLY
    )
    kwargs, state, references = request_parts(harness)
    assert references == []
    assert state["candidate_profile"]["full_name"] == "Alex"
    assert state["next_field"] == "desired_position"
    assert state["conversation_status"] == "in_progress"
    assert kwargs["input"][-3:] == [
        {"role": "user", "content": question},
        {"role": "assistant", "content": MODEL_REPLY},
        {"role": "user", "content": "My full name is Alex"},
    ]
    assert engine.state.candidate.full_name == "Alex"


def test_retriever_is_reused_across_multiple_generation_calls(harness):
    engine = harness.make_engine()
    assert (
        send(
            harness,
            engine,
            "What training materials are available?",
            extraction(),
        )
        == MODEL_REPLY
    )
    assert (
        send(
            harness,
            engine,
            "And what does the orientation guide include?",
            extraction(),
        )
        == MODEL_REPLY
    )

    # The retriever is built once in generator initialization and reused.
    harness.retriever_factory.assert_called_once_with()
    assert harness.client.responses.create.call_count == 2
    assert engine.state.status == "in_progress"
