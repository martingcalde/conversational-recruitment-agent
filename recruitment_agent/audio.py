"""OpenAI speech-to-text and text-to-speech components."""

import os
from io import BytesIO

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

from recruitment_agent.localization import Language, validate_language


class AudioProcessingError(Exception):
    """Raised when transcription or speech synthesis cannot be completed."""


class Transcriber:
    """Convert recorded audio bytes into text."""

    def __init__(self, client: OpenAI, model: str | None = None) -> None:
        load_dotenv()
        self._client = client
        self._model = (
            model
            or os.getenv("OPENAI_TRANSCRIPTION_MODEL", "gpt-4o-mini-transcribe").strip()
        )

    def transcribe(
        self, audio: bytes, filename: str = "recording.wav", language: Language = "en"
    ) -> str:
        """Transcribe audio with automatic language detection and return trimmed text.

        The language argument remains accepted for compatibility but is not sent as
        a hint, so callers can switch languages during a conversation.
        """
        validate_language(language)
        if not audio:
            raise AudioProcessingError("No audio was recorded.")

        supported_suffixes = {".wav", ".mp3", ".m4a", ".mp4", ".mpeg", ".mpga", ".webm"}
        suffix = os.path.splitext(filename)[1].lower()
        if suffix not in supported_suffixes:
            raise AudioProcessingError("This audio format is not supported.")

        mime_types = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".m4a": "audio/mp4",
            ".mp4": "audio/mp4",
            ".mpeg": "audio/mpeg",
            ".mpga": "audio/mpeg",
            ".webm": "audio/webm",
        }
        try:
            audio_file = (filename, BytesIO(audio), mime_types[suffix])
            response = self._client.audio.transcriptions.create(
                model=self._model, file=audio_file
            )
        except OpenAIError as error:
            raise AudioProcessingError("Speech transcription failed.") from error

        text = getattr(response, "text", "")
        if isinstance(text, str):
            text = text.strip()
        else:
            text = ""
        if not text:
            raise AudioProcessingError("The recording did not contain readable speech.")
        return text


class SpeechSynthesizer:
    """Convert assistant text into playable MP3 audio."""

    def __init__(
        self,
        client: OpenAI,
        model: str | None = None,
        voice: str | None = None,
    ) -> None:
        load_dotenv()
        self._client = client
        self._model = model or os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts").strip()
        self._voice = voice or os.getenv("OPENAI_TTS_VOICE", "alloy").strip()

    def synthesize(self, text: str) -> bytes:
        """Synthesize non-empty assistant text and return MP3 bytes."""
        if not text.strip():
            raise AudioProcessingError("There is no assistant text to speak.")

        try:
            response = self._client.audio.speech.create(
                model=self._model,
                voice=self._voice,
                input=text,
                response_format="mp3",
            )
            audio = response.content
        except OpenAIError as error:
            raise AudioProcessingError(
                "Assistant speech could not be generated."
            ) from error

        if not audio:
            raise AudioProcessingError("Assistant speech was empty.")
        return audio
