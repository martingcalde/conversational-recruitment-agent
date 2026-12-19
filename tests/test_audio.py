"""Mocked tests for voice transcription and synthesis components."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from openai import OpenAIError

from recruitment_agent.audio import (
    AudioProcessingError,
    SpeechSynthesizer,
    Transcriber,
)


class MockTranscriptions:
    def __init__(self, response: object) -> None:
        self.response = response

    def create(self, **kwargs: object) -> object:
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class MockAudio:
    def __init__(self, transcription: object = None, speech: object = None) -> None:
        self.transcriptions = MockTranscriptions(transcription)
        self.speech = SimpleNamespace(create=self._create_speech)
        self._speech = speech

    def _create_speech(self, **kwargs: object) -> object:
        if isinstance(self._speech, Exception):
            raise self._speech
        return self._speech


class MockClient:
    def __init__(self, audio: MockAudio) -> None:
        self.audio = audio


def test_successful_transcription() -> None:
    client = MockClient(
        MockAudio(transcription=SimpleNamespace(text="  Alex Morgan  "))
    )

    text = Transcriber(client, model="test-transcribe").transcribe(  # type: ignore[arg-type]
        b"wav-data", "recording.wav"
    )

    assert text == "Alex Morgan"


@pytest.mark.parametrize("language", [None, "en", "es"])
def test_transcription_never_sends_language_hint(language) -> None:
    create = Mock(return_value=SimpleNamespace(text="Hola"))
    client = SimpleNamespace(
        audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create))
    )
    transcriber = Transcriber(client, model="test-transcribe")
    kwargs = {} if language is None else {"language": language}

    assert transcriber.transcribe(b"wav-data", "recording.wav", **kwargs) == "Hola"
    create.assert_called_once()
    request = create.call_args.kwargs
    assert set(request) == {"model", "file"}
    assert request["model"] == "test-transcribe"
    assert request["file"][0] == "recording.wav"
    assert request["file"][1].getvalue() == b"wav-data"
    assert request["file"][2] == "audio/wav"


def test_empty_audio_is_rejected() -> None:
    client = MockClient(MockAudio())

    with pytest.raises(AudioProcessingError, match="No audio"):
        Transcriber(client).transcribe(b"")  # type: ignore[arg-type]


def test_unsupported_audio_is_rejected() -> None:
    client = MockClient(MockAudio())

    with pytest.raises(AudioProcessingError, match="not supported"):
        Transcriber(client).transcribe(b"audio", "recording.txt")  # type: ignore[arg-type]


def test_empty_transcription_is_rejected() -> None:
    client = MockClient(MockAudio(transcription=SimpleNamespace(text="  ")))

    with pytest.raises(AudioProcessingError, match="readable speech"):
        Transcriber(client).transcribe(b"wav-data", "recording.wav")  # type: ignore[arg-type]


def test_transcription_api_failure() -> None:
    client = MockClient(MockAudio(transcription=OpenAIError("api unavailable")))

    with pytest.raises(AudioProcessingError, match="transcription failed") as raised:
        Transcriber(client).transcribe(b"wav-data", "recording.wav")  # type: ignore[arg-type]

    assert isinstance(raised.value.__cause__, OpenAIError)


def test_successful_speech_synthesis() -> None:
    client = MockClient(MockAudio(speech=SimpleNamespace(content=b"mp3-data")))

    audio = SpeechSynthesizer(  # type: ignore[arg-type]
        client, model="test-tts", voice="alloy"
    ).synthesize("Thank you for your answer.")

    assert audio == b"mp3-data"


def test_empty_synthesis_text_is_rejected() -> None:
    client = MockClient(MockAudio())

    with pytest.raises(AudioProcessingError, match="no assistant text"):
        SpeechSynthesizer(client).synthesize("   ")  # type: ignore[arg-type]


def test_speech_synthesis_failure() -> None:
    client = MockClient(MockAudio(speech=OpenAIError("api unavailable")))

    with pytest.raises(AudioProcessingError, match="could not be generated") as raised:
        SpeechSynthesizer(client).synthesize("Hello")  # type: ignore[arg-type]

    assert isinstance(raised.value.__cause__, OpenAIError)


def test_empty_synthesis_response_is_rejected() -> None:
    client = MockClient(MockAudio(speech=SimpleNamespace(content=b"")))

    with pytest.raises(AudioProcessingError, match="speech was empty"):
        SpeechSynthesizer(client).synthesize("Hello")  # type: ignore[arg-type]


def test_audio_failures_preserve_conversation_state() -> None:
    from recruitment_agent.domain import CandidateProfile

    profile = CandidateProfile(full_name="Alex")
    profile_before = profile.model_dump()

    with pytest.raises(AudioProcessingError):
        Transcriber(MockClient(MockAudio())).transcribe(b"")

    assert profile.model_dump() == profile_before
    assert profile.full_name == "Alex"


def test_transcribed_text_uses_conversation_engine() -> None:
    class MockConversationEngine:
        def __init__(self) -> None:
            self.messages: list[str] = []

        def process_message(self, message: str) -> str:
            self.messages.append(message)
            return "Thank you."

    engine = MockConversationEngine()
    client = MockClient(
        MockAudio(transcription=SimpleNamespace(text="My name is Alex"))
    )
    transcription = Transcriber(client).transcribe(b"wav-data", "recording.wav")

    response = engine.process_message(transcription)

    assert engine.messages == ["My name is Alex"]
    assert response == "Thank you."
