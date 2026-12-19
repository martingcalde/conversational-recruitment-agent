"""No-network interface tests against the Part 12B engine contract."""

from pathlib import Path
from datetime import date
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

import app
import main as cli
from recruitment_agent.audio import AudioProcessingError
from recruitment_agent.domain import CandidateProfile
from recruitment_agent.engine import COMPLETION_MESSAGE, ConversationEngine
from recruitment_agent.extraction import CandidateExtraction
from recruitment_agent.state import FIELD_PRIORITY, ConversationMessage
from recruitment_agent.summary import generate_candidate_review


class FakeEngine:
    def __init__(self, status="in_progress"):
        self.state = SimpleNamespace(
            candidate=CandidateProfile(),
            history=[ConversationMessage("assistant", "Engine greeting")],
            status=status,
        )
        self.calls = []

    def process_message(self, message):
        self.calls.append(("process_message", message))
        self.state.history.extend(
            [
                ConversationMessage("user", message),
                ConversationMessage("assistant", "Reply"),
            ]
        )
        return "Reply"

    def confirm_details(self):
        self.calls.append(("confirm_details",))
        self.state.status = "completed"
        self.state.history.append(ConversationMessage("assistant", "Confirmed"))
        return "Confirmed"

    def request_changes(self):
        self.calls.append(("request_changes",))
        self.state.status = "in_progress"
        self.state.history.append(
            ConversationMessage("assistant", "What should change?")
        )
        return "What should change?"

    def finish_interview(self):
        self.calls.append(("finish_interview",))
        self.state.status = "ended_early"
        self.state.history.append(ConversationMessage("assistant", "Finished early"))
        return "Finished early"

    def save(self):
        self.calls.append(("save",))


def streamlit_app(engine):
    test = AppTest.from_file(str(Path(app.__file__)))
    test.session_state.engine = engine
    return test.run()


def button(test, label):
    return next(item for item in test.button if item.label == label)


def real_unreviewed_engine(monkeypatch):
    def forbid_network(*args, **kwargs):
        raise AssertionError("Interface tests must not use the network")

    monkeypatch.setattr(socket.socket, "connect", forbid_network)
    monkeypatch.setattr(socket, "create_connection", forbid_network)

    def result(**updates):
        fields = {name: {"action": "not_provided"} for name in FIELD_PRIORITY}
        return CandidateExtraction.model_validate({**fields, **updates})

    extractor = Mock()
    generator = Mock()
    generator.generate.return_value = "Please clarify the role."
    engine = ConversationEngine(extractor, generator, current_date=date(2026, 12, 2))
    values = {
        "full_name": "Alex Morgan",
        "desired_position": "Receptionist",
        "years_of_experience": 3,
        "shift_availability": ["morning"],
        "earliest_start_date": "2027-01-15",
    }
    extractor.extract.return_value = result(
        **{name: {"action": "set", "value": value} for name, value in values.items()}
    )
    engine.process_message("Details without a city")
    extractor.extract.return_value = result(
        preferred_location={"action": "set", "value": "Madrid"},
        desired_position={"action": "invalid", "reason": "Which role?"},
    )
    engine.process_message("Madrid, but the role is unclear")
    extractor.extract.return_value = result(
        desired_position={"action": "set", "value": "Receptionist"}
    )
    assert engine.state.status == "awaiting_confirmation"
    assert generate_candidate_review(engine.state.candidate) not in [
        m.content for m in engine.state.history
    ]
    return engine


def test_streamlit_confirm_enforces_real_engine_review_gate(monkeypatch):
    engine = real_unreviewed_engine(monkeypatch)
    review_text = generate_candidate_review(engine.state.candidate)
    test = streamlit_app(engine)
    button(test, "Confirm details").click().run()
    assert not test.exception
    assert engine.state.status == "awaiting_confirmation"
    assert engine.state.confirmed_at is None
    assert engine.state.history[-1].content != review_text
    test.chat_input[0].set_value("Keep receptionist").run()
    assert not test.exception
    assert engine.state.history[-1].content == review_text
    assert engine.state.status == "awaiting_confirmation"
    button(test, "Confirm details").click().run()
    assert not test.exception
    assert engine.state.history[-1].content == COMPLETION_MESSAGE
    assert engine.state.status == "completed"


def test_cli_confirm_enforces_real_engine_review_gate(monkeypatch, capsys):
    engine = real_unreviewed_engine(monkeypatch)
    review_text = generate_candidate_review(engine.state.candidate)
    monkeypatch.setattr(cli, "create_client", lambda: object())
    monkeypatch.setattr(cli, "CandidateExtractor", lambda *args: object())
    monkeypatch.setattr(cli, "RecruitmentResponseGenerator", lambda *args: object())
    monkeypatch.setattr(cli, "ConversationPersistence", lambda: object())
    monkeypatch.setattr(cli, "ConversationEngine", lambda **kwargs: engine)
    commands = iter(["confirm", "Keep receptionist", "confirm", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))

    cli.main()

    output = capsys.readouterr().out
    assert output.index("Please clarify the role.") < output.index(review_text)
    assert output.index(review_text) < output.index(COMPLETION_MESSAGE)
    assert engine.state.status == "completed"
    assert [m.content for m in engine.state.history[-6:]] == [
        "I confirm the details are correct.",
        "Please clarify the role.",
        "Keep receptionist",
        review_text,
        "I confirm the details are correct.",
        COMPLETION_MESSAGE,
    ]


def test_history_is_authoritative_and_greeting_is_not_duplicated():
    engine = FakeEngine()
    test = streamlit_app(engine)
    assert not test.exception
    assert [item.value for item in test.chat_message[0].markdown] == ["Engine greeting"]
    assert len(test.chat_message) == 1
    assert test.metric[0].value == "In progress"
    assert any("0 of 6 required" in item.value for item in test.caption)

    test.chat_input[0].set_value("Hello").run()
    assert not test.exception
    assert engine.calls == [("process_message", "Hello")]
    assert [m.content for m in engine.state.history] == [
        "Engine greeting",
        "Hello",
        "Reply",
    ]
    assert len(test.chat_message) == 3
    test.run()
    assert len(test.chat_message) == 3
    assert engine.calls == [("process_message", "Hello")]


@pytest.mark.parametrize(
    ("label", "method", "status"),
    [
        ("Confirm details", "confirm_details", "completed"),
        ("Request changes", "request_changes", "in_progress"),
    ],
)
def test_confirmation_buttons_call_engine(label, method, status):
    engine = FakeEngine("awaiting_confirmation")
    test = streamlit_app(engine)
    button(test, label).click().run()
    assert not test.exception
    assert engine.calls == [(method,)]
    assert engine.state.status == status
    assert len(test.chat_message) == 2


@pytest.mark.parametrize("status", ["in_progress", "awaiting_confirmation"])
def test_finish_requires_separate_confirmation_and_can_be_cancelled(status):
    engine = FakeEngine(status)
    test = streamlit_app(engine)
    button(test, "Finish interview").click().run()
    assert not engine.calls
    button(test, "Continue interview").click().run()
    assert not engine.calls
    button(test, "Finish interview").click().run()
    button(test, "Yes, finish interview").click().run()
    assert not test.exception
    assert engine.calls == [("finish_interview",)]
    assert engine.state.status == "ended_early"
    assert not test.chat_input
    assert not any(b.label == "Finish interview" for b in test.button)


def test_profile_display_distinguishes_values():
    assert app.format_profile_value(None) == "Unknown"
    assert app.format_profile_value("any") == "Any (no preference)"
    assert app.format_profile_value([]) == "None specified ([])"
    assert app.format_profile_value(0) == "0"
    assert app.format_profile_value(["morning", "evening"]) == "morning, evening"


@pytest.mark.parametrize(
    ("name", "expected", "collected"),
    [
        ({}, "Unknown", 0),
        ({"full_name": "Juan Carlos"}, "Juan Carlos", 1),
        ({"full_name": "de la Fuente García"}, "de la Fuente García", 1),
        (
            {"full_name": "Juan Carlos de la Fuente García"},
            "Juan Carlos de la Fuente García",
            1,
        ),
        ({"full_name": "any"}, "any", 1),
    ],
)
def test_profile_displays_full_name(name, expected, collected):
    engine = FakeEngine()
    engine.state.candidate = CandidateProfile.model_validate(name)
    test = streamlit_app(engine)
    assert not test.exception
    fields = {item.label: item.value for item in test.text_input}
    assert fields["Full name"] == expected
    assert "Given name(s)" not in fields
    assert "Surname(s)" not in fields
    assert len(fields) == 6
    assert any(f"{collected} of 6 required" in item.value for item in test.caption)


def test_new_conversation_replaces_engine_and_rotates_audio_key(monkeypatch):
    class Session(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__

    original = FakeEngine()
    original.process_message("Existing answer")
    session = Session(
        engine=original,
        audio_widget_generation=4,
        failed_audio_key="old",
        pending_audio=b"old playback",
        confirm_finish=True,
    )
    new_engine = FakeEngine()
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state=session))
    monkeypatch.setattr(app, "create_engine", lambda: new_engine)
    app.reset_conversation()
    assert session.engine is new_engine
    assert len(original.state.history) == 3
    assert len(new_engine.state.history) == 1
    assert session.audio_widget_generation == 5
    assert session.failed_audio_key is None
    assert session.pending_audio is None
    assert not session.confirm_finish


def test_audio_failure_retry_rotation_and_identical_new_recording(monkeypatch):
    engine = FakeEngine()
    session = SimpleNamespace(
        engine=engine,
        failed_audio_key=None,
        audio_widget_generation=0,
        pending_audio=None,
        synthesis_error=None,
    )
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state=session))
    attempts = []

    class Transcriber:
        def transcribe(self, audio, filename):
            attempts.append((audio, filename))
            if len(attempts) == 1:
                raise AudioProcessingError("offline")
            return "Voice transcript"

    class Synthesizer:
        def synthesize(self, text):
            return b"playback"

    monkeypatch.setattr(
        app, "create_audio_components", lambda: (Transcriber(), Synthesizer())
    )
    assert not app.process_recording(b"recording")
    assert not app.process_recording(b"recording")  # unrelated rerun
    assert len(attempts) == 1
    assert session.audio_widget_generation == 0
    assert not engine.calls
    assert app.process_recording(b"recording", retry=True)
    assert session.audio_widget_generation == 1
    assert session.pending_audio == b"playback"
    assert engine.state.history[1].content == "Voice transcript"
    assert app.process_recording(b"recording")  # same bytes, new widget
    assert session.audio_widget_generation == 2
    assert len(engine.calls) == 2


def test_synthesis_failure_keeps_transcript(monkeypatch):
    engine = FakeEngine()
    session = SimpleNamespace(
        engine=engine,
        failed_audio_key=None,
        audio_widget_generation=0,
        pending_audio=None,
        synthesis_error=None,
    )
    monkeypatch.setattr(app, "st", SimpleNamespace(session_state=session))

    class Transcriber:
        def transcribe(self, audio, filename):
            return "Transcript"

    class Synthesizer:
        def synthesize(self, text):
            raise AudioProcessingError("offline")

    monkeypatch.setattr(
        app, "create_audio_components", lambda: (Transcriber(), Synthesizer())
    )
    assert app.process_recording(b"recording")
    assert engine.state.history[1].content == "Transcript"
    assert session.synthesis_error
    assert session.pending_audio is None
    assert session.audio_widget_generation == 1


@pytest.mark.parametrize("command", ["exit", "quit", "bye"])
@pytest.mark.parametrize("status", ["in_progress", "awaiting_confirmation"])
def test_cli_exit_finishes_incomplete_interview(monkeypatch, capsys, command, status):
    engine = FakeEngine(status)
    monkeypatch.setattr(cli, "create_client", lambda: object())
    monkeypatch.setattr(cli, "CandidateExtractor", lambda *args: object())
    monkeypatch.setattr(cli, "RecruitmentResponseGenerator", lambda *args: object())
    monkeypatch.setattr(cli, "ConversationPersistence", lambda: object())
    monkeypatch.setattr(cli, "ConversationEngine", lambda **kwargs: engine)
    monkeypatch.setattr("builtins.input", lambda prompt: command)
    cli.main()
    assert engine.calls == [("finish_interview",)]
    output = capsys.readouterr().out
    assert output.count("Engine greeting") == 1
    assert "Finished early" in output


@pytest.mark.parametrize("exception", [EOFError, KeyboardInterrupt])
def test_cli_interruption_saves_without_finishing(monkeypatch, exception):
    engine = FakeEngine()
    monkeypatch.setattr(cli, "create_client", lambda: object())
    monkeypatch.setattr(cli, "CandidateExtractor", lambda *args: object())
    monkeypatch.setattr(cli, "RecruitmentResponseGenerator", lambda *args: object())
    monkeypatch.setattr(cli, "ConversationPersistence", lambda: object())
    monkeypatch.setattr(cli, "ConversationEngine", lambda **kwargs: engine)

    def interrupt(prompt):
        raise exception

    monkeypatch.setattr("builtins.input", interrupt)
    cli.main()
    assert engine.calls == [("save",)]


@pytest.mark.parametrize(
    ("command", "method"),
    [("confirm", "confirm_details"), ("change", "request_changes")],
)
def test_cli_confirmation_commands(monkeypatch, command, method):
    engine = FakeEngine("awaiting_confirmation")
    monkeypatch.setattr(cli, "create_client", lambda: object())
    monkeypatch.setattr(cli, "CandidateExtractor", lambda *args: object())
    monkeypatch.setattr(cli, "RecruitmentResponseGenerator", lambda *args: object())
    monkeypatch.setattr(cli, "ConversationPersistence", lambda: object())
    monkeypatch.setattr(cli, "ConversationEngine", lambda **kwargs: engine)
    commands = iter([command, "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))
    cli.main()
    assert engine.calls == [
        (method,),
        ("save",) if command == "confirm" else ("finish_interview",),
    ]


def test_cli_accepts_questions_and_corrections_after_completion(monkeypatch):
    engine = FakeEngine("completed")
    monkeypatch.setattr(cli, "create_client", lambda: object())
    monkeypatch.setattr(cli, "CandidateExtractor", lambda *args: object())
    monkeypatch.setattr(cli, "RecruitmentResponseGenerator", lambda *args: object())
    monkeypatch.setattr(cli, "ConversationPersistence", lambda: object())
    monkeypatch.setattr(cli, "ConversationEngine", lambda **kwargs: engine)
    commands = iter(["What location did I give?", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))

    cli.main()

    assert engine.calls == [("process_message", "What location did I give?"), ("save",)]
