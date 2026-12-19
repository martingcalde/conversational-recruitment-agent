"""Offline multilingual coverage for the CLI and Streamlit interfaces."""

import socket
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import app
import main as cli
import openai
import recruitment_agent.audio as audio_module
import recruitment_agent.engine as engine_module
from recruitment_agent.audio import SpeechSynthesizer, Transcriber
from recruitment_agent.engine import ConversationEngine
from recruitment_agent.extraction import CandidateExtraction
from recruitment_agent.localization import t
from recruitment_agent.state import FIELD_PRIORITY


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Multilingual UI tests must not access the network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def extraction(**updates):
    fields = {name: {"action": "not_provided"} for name in FIELD_PRIORITY}
    return CandidateExtraction.model_validate(fields | updates)


def make_engine(language="en"):
    extractor = Mock()
    extractor.extract.return_value = extraction()
    generator = Mock()
    generator.generate.return_value = (
        "¿Cuál es tu apellido?" if language == "es" else "What is your surname?"
    )
    return ConversationEngine(
        extractor, generator, current_date=date(2026, 12, 2), language=language
    )


@pytest.fixture
def offline_ui(monkeypatch):
    created = []

    def create_engine(**kwargs):
        engine = make_engine(kwargs["language"])
        created.append(engine)
        return engine

    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key")
    monkeypatch.setattr(openai, "OpenAI", lambda **kwargs: object())
    monkeypatch.setattr(engine_module, "ConversationEngine", create_engine)
    return created


def start_app(language):
    test = AppTest.from_file(str(Path(app.__file__))).run()
    assert not test.exception
    test.selectbox[0].set_value(language).run()
    assert not test.exception
    button(test, t(language, "ui.new_conversation")).click().run()
    assert not test.exception
    return test


def button(test, label):
    return next(item for item in test.button if item.label == label)


@pytest.mark.parametrize("action", ["confirm", "change", "confirmar", "cambiar"])
def test_spanish_cli_language_and_confirmation_actions(monkeypatch, capsys, action):
    engine = make_engine("es")
    values = {
        "full_name": "Ana García",
        "desired_position": "Recepcionista",
        "years_of_experience": 2,
        "shift_availability": ["morning", "night"],
        "earliest_start_date": "2099-01-15",
        "preferred_location": "Madrid",
    }
    engine.extractor.extract.return_value = extraction(
        **{key: {"action": "set", "value": value} for key, value in values.items()}
    )
    constructor = Mock(return_value=engine)
    monkeypatch.setattr(cli, "create_client", lambda: object())
    monkeypatch.setattr(cli, "CandidateExtractor", lambda *args: object())
    monkeypatch.setattr(cli, "RecruitmentResponseGenerator", lambda *args: object())
    monkeypatch.setattr(cli, "ConversationPersistence", lambda: object())
    monkeypatch.setattr(cli, "ConversationEngine", constructor)
    commands = iter(["Mis datos", action, "salir"])
    prompts = []

    def read_input(prompt):
        prompts.append(prompt)
        return next(commands)

    monkeypatch.setattr("builtins.input", read_input)
    cli.main("es")

    constructor.assert_called_once()
    assert constructor.call_args.kwargs["language"] == "es"
    output = capsys.readouterr().out
    assert "Asistente: ¡Hola!" in output
    assert "Escribe 'salir'" in output
    assert "Escribe 'confirmar' para confirmar" in output
    assert "Disponibilidad de turnos: mañana, noche" in output
    assert prompts == ["Tú: "] * 3
    if action in {"confirm", "confirmar"}:
        assert "Asistente: Gracias por confirmar tus datos." in output
        assert engine.state.status == "completed"
        assert (
            engine.state.history[-2].content == "Confirmo que los datos son correctos."
        )
    else:
        assert "Asistente: ¿Qué te gustaría cambiar?" in output
        assert engine.state.status == "ended_early"
        assert any(
            m.content == "Me gustaría hacer cambios." for m in engine.state.history
        )
        assert "Asistente: Gracias por tu tiempo." in output


def test_new_conversation_returns_to_start_selector(offline_ui):
    test = start_app("es")
    spanish = test.session_state.engine
    assert spanish is offline_ui[0]
    assert spanish.state.language == "es"
    assert test.title[0].value == "Entrevista de selección de Test Hotels"
    assert not test.selectbox
    assert test.chat_message[0].markdown[0].value.startswith("¡Hola!")
    assert test.chat_input[0].placeholder == "O escribe una respuesta"

    button(test, "Iniciar nueva conversación").click().run()
    assert not test.exception
    assert len(offline_ui) == 1
    assert not test.chat_message
    assert test.selectbox
    test.selectbox[0].set_value("en").run()
    button(test, t("en", "ui.new_conversation")).click().run()
    assert not test.exception
    english = test.session_state.engine
    assert english is offline_ui[1] and english is not spanish
    assert english.state.language == "en"
    assert english.state.conversation_id != spanish.state.conversation_id
    assert test.title[0].value == "Test Hotels Recruitment Screening"
    assert test.chat_message[0].markdown[0].value.startswith("Hello!")
    assert english.state.candidate.full_name is None
    assert not test.selectbox
    assert len(english.state.history) == len(spanish.state.history) == 1


def test_spanish_profile_and_actions_render_in_selected_language(offline_ui):
    test = start_app("es")
    engine = test.session_state.engine
    engine.state.candidate.full_name = "Ana García"
    engine.state.candidate.shift_availability = ["morning", "afternoon", "night"]
    engine.state.status = "awaiting_confirmation"
    test.run()

    assert not test.exception
    assert test.sidebar.header[0].value == "Perfil del candidato"
    fields = {item.label: item.value for item in test.text_input}
    assert fields["Nombre completo"] == "Ana García"
    assert fields["Tu disponibilidad de turnos"] == "mañana, tarde, noche"
    assert engine.state.candidate.shift_availability == [
        "morning",
        "afternoon",
        "night",
    ]
    assert test.metric[0].label == "Estado de la entrevista"
    assert test.metric[0].value == "Pendiente de confirmación"
    assert {"Confirmar datos", "Solicitar cambios", "Terminar entrevista"} <= {
        item.label for item in test.button
    }
    button(test, "Solicitar cambios").click().run()
    assert not test.exception
    assert engine.state.history[-2].content == "Me gustaría hacer cambios."
    assert engine.state.history[-1].content == "¿Qué te gustaría cambiar?"
    assert test.metric[0].value == "Pendiente de confirmación"
    button(test, "Terminar entrevista").click().run()
    assert not test.exception
    assert test.warning[0].value.startswith("¿Terminar la entrevista ahora?")
    button(test, "Sí, terminar entrevista").click().run()
    assert not test.exception
    assert engine.state.status == "ended_early"
    assert engine.state.history[-1].content == t("es", "early_end")


def test_spanish_confirm_button_completes_reviewed_session(offline_ui):
    test = start_app("es")
    engine = test.session_state.engine
    values = {
        "full_name": "Ana García",
        "desired_position": "Recepcionista",
        "years_of_experience": 2,
        "shift_availability": ["morning"],
        "earliest_start_date": "2099-01-15",
        "preferred_location": "Madrid",
    }
    engine.extractor.extract.return_value = extraction(
        **{key: {"action": "set", "value": value} for key, value in values.items()}
    )
    test.chat_input[0].set_value("Mis datos").run()
    assert not test.exception
    assert engine.state.status == "awaiting_confirmation"
    assert "Por favor, revisa" in engine.state.history[-1].content
    button(test, "Confirmar datos").click().run()
    assert not test.exception
    assert engine.state.status == "completed"
    assert engine.state.confirmed_at is not None
    assert engine.state.history[-2].content == "Confirmo que los datos son correctos."
    assert engine.state.history[-1].content == t("es", "completion")
    assert test.metric[0].value == "Completada"


def test_spanish_recording_uses_automatic_language_and_synthesizes_response(
    monkeypatch,
):
    engine = make_engine("es")
    engine.extractor.extract.return_value = extraction(
        full_name={"action": "set", "value": "Lucía"}
    )
    client = SimpleNamespace(
        audio=SimpleNamespace(
            transcriptions=SimpleNamespace(
                create=Mock(return_value=SimpleNamespace(text="  Me llamo Lucía  "))
            ),
            speech=SimpleNamespace(
                create=Mock(return_value=SimpleNamespace(content=b"mp3"))
            ),
        )
    )
    transcriber = Transcriber(client, model="test-transcriber")
    synthesizer = SpeechSynthesizer(client, model="test-tts", voice="test-voice")
    session = SimpleNamespace(
        engine=engine,
        failed_audio_key=None,
        audio_widget_generation=0,
        pending_audio=None,
        synthesis_error=None,
    )
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state=session))
    monkeypatch.setattr(
        app, "create_audio_components", lambda: (transcriber, synthesizer)
    )

    assert app.process_recording(b"wav-data")
    transcription = client.audio.transcriptions.create.call_args.kwargs
    assert "language" not in transcription
    assert transcription["model"] == "test-transcriber"
    assert transcription["file"][0] == "recording.wav"
    assert transcription["file"][1].getvalue() == b"wav-data"
    assert engine.state.candidate.full_name == "Lucía"
    assert engine.state.history[-2].content == "Me llamo Lucía"
    assert engine.state.history[-1].content == "¿Cuál es tu apellido?"
    client.audio.speech.create.assert_called_once_with(
        model="test-tts",
        voice="test-voice",
        input="¿Cuál es tu apellido?",
        response_format="mp3",
    )
    assert session.pending_audio == b"mp3"
    assert session.failed_audio_key is None
    assert session.audio_widget_generation == 1


def test_text_language_detection_updates_active_ui_on_rerun(offline_ui):
    test = start_app("en")
    engine = test.session_state.engine
    engine.extractor.extract.return_value = extraction(
        full_name={"action": "set", "value": "Lucía García"},
        detected_language="es",
    )
    engine.response_generator.generate.return_value = "¿Qué puesto deseas?"

    test.chat_input[0].set_value("Me llamo Lucía García").run()

    assert not test.exception
    assert engine.state.language == "es"
    assert test.title[0].value == t("es", "ui.title")
    assert test.chat_input[0].placeholder == t("es", "ui.chat_input")
    assert not test.selectbox
    fields = {item.label: item.value for item in test.text_input}
    assert fields["Nombre completo"] == "Lucía García"
    assert [m.content for m in engine.state.history[1:]] == [
        "Me llamo Lucía García",
        "¿Qué puesto deseas?",
    ]
    test.run()
    assert not test.exception
    assert len(test.chat_message) == len(engine.state.history) == 3
    assert engine.extractor.extract.call_count == 1

    engine.extractor.extract.return_value = extraction(detected_language="en")
    engine.response_generator.generate.return_value = "What position do you want?"
    test.chat_input[0].set_value("Please continue in English").run()
    assert not test.exception
    assert engine.state.language == "en"
    assert test.title[0].value == t("en", "ui.title")
    assert test.chat_input[0].placeholder == t("en", "ui.chat_input")
    assert len(test.chat_message) == len(engine.state.history) == 5
    assert engine.extractor.extract.call_count == 2


def test_voice_transcript_switches_ui_once_and_isolates_other_session(
    offline_ui, monkeypatch
):
    voice_ui = start_app("en")
    other_ui = start_app("en")
    engine = voice_ui.session_state.engine
    other = other_ui.session_state.engine
    engine.extractor.extract.return_value = extraction(
        full_name={"action": "set", "value": "Lucía García"},
        detected_language="es",
    )
    engine.response_generator.generate.return_value = "¿Qué puesto deseas?"
    transcriber = Mock()
    transcriber.transcribe.return_value = "Me llamo Lucía García"
    synthesizer = Mock()
    synthesizer.synthesize.return_value = b"mp3"
    monkeypatch.setattr(audio_module, "Transcriber", Mock(return_value=transcriber))
    monkeypatch.setattr(
        audio_module, "SpeechSynthesizer", Mock(return_value=synthesizer)
    )
    recordings = [SimpleNamespace(getvalue=lambda: b"wav-data")]
    monkeypatch.setattr(
        st,
        "audio_input",
        lambda *args, **kwargs: recordings.pop() if recordings else None,
    )

    voice_ui.run()

    assert not voice_ui.exception
    transcriber.transcribe.assert_called_once_with(b"wav-data", "recording.wav")
    synthesizer.synthesize.assert_called_once_with("¿Qué puesto deseas?")
    assert engine.state.language == "es"
    assert engine.state.candidate.full_name == "Lucía García"
    assert voice_ui.title[0].value == t("es", "ui.title")
    assert voice_ui.chat_input[0].placeholder == t("es", "ui.chat_input")
    assert not voice_ui.selectbox
    assert [m.content for m in engine.state.history[1:]] == [
        "Me llamo Lucía García",
        "¿Qué puesto deseas?",
    ]
    voice_ui.run()
    assert not voice_ui.exception
    assert len(voice_ui.chat_message) == len(engine.state.history) == 3
    assert engine.extractor.extract.call_count == 1
    transcriber.transcribe.assert_called_once()
    synthesizer.synthesize.assert_called_once()

    other_ui.run()
    assert not other_ui.exception
    assert other_ui.session_state.engine is other
    assert other.state.language == "en"
    assert other.state.candidate.full_name is None
    assert len(other.state.history) == len(other_ui.chat_message) == 1
    assert other_ui.title[0].value == t("en", "ui.title")


def test_streamlit_sessions_have_independent_languages_and_state(offline_ui):
    spanish_ui = start_app("es")
    english_ui = start_app("en")
    spanish = spanish_ui.session_state.engine
    english = english_ui.session_state.engine
    spanish.extractor.extract.return_value = extraction(
        full_name={"action": "set", "value": "Ana"}, detected_language="en"
    )
    english.extractor.extract.return_value = extraction(
        full_name={"action": "set", "value": "Alex"}
    )

    spanish_ui.chat_input[0].set_value("My name is Ana").run()
    english_ui.chat_input[0].set_value("My name is Alex").run()
    assert not spanish_ui.exception and not english_ui.exception
    assert spanish.state.conversation_id != english.state.conversation_id
    assert spanish.state.language == "en" and english.state.language == "en"
    assert spanish.state.candidate.full_name == "Ana"
    assert english.state.candidate.full_name == "Alex"
    assert spanish_ui.title[0].value == t("en", "ui.title")
    assert [m.content for m in spanish.state.history[1:]] == [
        "My name is Ana",
        "¿Cuál es tu apellido?",
    ]
    assert [m.content for m in english.state.history[1:]] == [
        "My name is Alex",
        "What is your surname?",
    ]

    button(spanish_ui, "Start new conversation").click().run()
    assert not spanish_ui.exception
    assert spanish_ui.selectbox
    spanish_ui.selectbox[0].set_value("en").run()
    button(spanish_ui, t("en", "ui.new_conversation")).click().run()
    assert spanish_ui.session_state.engine is not spanish
    assert spanish_ui.session_state.engine.state.language == "en"
    english_ui.run()
    assert not english_ui.exception
    assert english_ui.session_state.engine is english
    assert english.state.candidate.full_name == "Alex"
    assert len(english.state.history) == 3
    assert len(spanish.state.history) == 3


def test_initial_language_normalizes_canonical_codes_and_localized_labels():
    assert app.normalize_initial_language("en") == "en"
    assert app.normalize_initial_language("English") == "en"
    assert app.normalize_initial_language("Inglés") == "en"
    assert app.normalize_initial_language("es") == "es"
    assert app.normalize_initial_language("Español") == "es"
