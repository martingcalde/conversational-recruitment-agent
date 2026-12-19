"""Render the Test Hotels Streamlit screening interface."""

import hashlib
import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

from recruitment_agent.audio import AudioProcessingError, SpeechSynthesizer, Transcriber
from recruitment_agent.domain import CandidateProfile
from recruitment_agent.engine import ConversationEngine
from recruitment_agent.extraction import CandidateExtractor
from recruitment_agent.localization import Language, t
from recruitment_agent.persistence import ConversationPersistence
from recruitment_agent.responses import RecruitmentResponseGenerator
from recruitment_agent.state import missing_fields


DEFAULT_OPENAI_TIMEOUT_SECONDS = 30.0
DEFAULT_OPENAI_MAX_RETRIES = 1


def normalize_initial_language(value: object) -> Language:
    """Convert canonical codes or localized selectbox labels to a canonical code."""
    if not isinstance(value, str):
        return "en"
    normalized = value.strip().casefold()
    if normalized in {"en", "english", "ingles", "inglés"}:
        return "en"
    if normalized in {"es", "spanish", "espanol", "español"}:
        return "es"
    return "en"


def create_engine(language: Language = "en") -> ConversationEngine:
    """Create an independent engine for this Streamlit session."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OpenAI configuration is missing.")

    timeout_seconds = float(
        os.getenv("OPENAI_TIMEOUT_SECONDS", str(DEFAULT_OPENAI_TIMEOUT_SECONDS))
    )
    max_retries = int(os.getenv("OPENAI_MAX_RETRIES", str(DEFAULT_OPENAI_MAX_RETRIES)))
    client = OpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=max_retries)
    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip()
    return ConversationEngine(
        extractor=CandidateExtractor(client, model),
        response_generator=RecruitmentResponseGenerator(client, model),
        persistence=ConversationPersistence(),
        language=language,
    )


def create_audio_components() -> tuple[Transcriber, SpeechSynthesizer]:
    """Create session-local transcription and synthesis components."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OpenAI configuration is missing.")
    timeout_seconds = float(
        os.getenv("OPENAI_TIMEOUT_SECONDS", str(DEFAULT_OPENAI_TIMEOUT_SECONDS))
    )
    max_retries = int(os.getenv("OPENAI_MAX_RETRIES", str(DEFAULT_OPENAI_MAX_RETRIES)))
    client = OpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=max_retries)
    return Transcriber(client), SpeechSynthesizer(client)


def reset_conversation(language: Language = "en") -> None:
    """Start a new independent conversation in this browser session."""
    language = normalize_initial_language(language)
    st.session_state.engine = (
        create_engine() if language == "en" else create_engine(language)
    )
    st.session_state.pending_audio = None
    st.session_state.synthesis_error = None
    st.session_state.failed_audio_key = None
    st.session_state.audio_widget_generation = (
        st.session_state.get("audio_widget_generation", 0) + 1
    )
    st.session_state.confirm_finish = False


def process_text(message: str, play_audio: bool = False) -> None:
    """Send text through the conversation engine exactly once per submitted turn."""
    if not message.strip():
        return

    engine: ConversationEngine = st.session_state.engine
    assistant_response = engine.process_message(message)

    if play_audio:
        try:
            _, synthesizer = create_audio_components()
            audio = synthesizer.synthesize(assistant_response)
            st.session_state.pending_audio = audio
            st.session_state.synthesis_error = None
        except (RuntimeError, AudioProcessingError):
            st.session_state.pending_audio = None
            language = getattr(engine.state, "language", "en")
            st.session_state.synthesis_error = t(language, "ui.playback_error")


def format_profile_value(value: object, language: Language = "en") -> str:
    """Distinguish unknown, unrestricted and explicitly empty values."""
    if value is None:
        return t(language, "ui.unknown")
    if value == "any":
        return t(language, "ui.any")
    if isinstance(value, list):
        return (
            ", ".join(str(item) for item in value)
            if value
            else t(language, "ui.none_specified")
        )
    return str(value)


def process_recording(recorded_bytes: bytes, *, retry: bool = False) -> bool:
    """Process a recording once, or explicitly retry a failed transcription."""
    audio_key = hashlib.sha256(recorded_bytes).hexdigest()
    if audio_key == st.session_state.failed_audio_key and not retry:
        return False

    # Mark the attempt before calling external components so reruns cannot repeat it.
    st.session_state.failed_audio_key = audio_key
    try:
        transcriber, _ = create_audio_components()
        transcription = transcriber.transcribe(recorded_bytes, "recording.wav")
    except (RuntimeError, AudioProcessingError):
        return False

    process_text(transcription, play_audio=True)
    st.session_state.failed_audio_key = None
    st.session_state.audio_widget_generation += 1
    return True


def main() -> None:
    """Render the Test Hotels Streamlit screening interface."""
    engine = st.session_state.get("engine")
    raw_language = (
        getattr(engine.state, "language", "en")
        if engine is not None
        else st.session_state.get("new_conversation_language", "en")
    )
    language = normalize_initial_language(raw_language)
    st.set_page_config(page_title=t(language, "ui.title"), page_icon="🏨")

    if "engine" not in st.session_state:
        selected_language = st.selectbox(
            t(language, "ui.language"),
            ("en", "es"),
            format_func=lambda value: t(language, f"ui.language.{value}"),
            key="new_conversation_language",
        )
        language = normalize_initial_language(selected_language)
        st.title(t(language, "ui.title"))
        st.caption(t(language, "ui.voice_disclosure"))
        if st.button(t(language, "ui.new_conversation"), type="primary"):
            try:
                reset_conversation(language)
            except RuntimeError:
                st.error(t(language, "ui.config_error"))
                st.stop()
            st.rerun()
        return

    if "pending_audio" not in st.session_state:
        st.session_state.pending_audio = None
    if "synthesis_error" not in st.session_state:
        st.session_state.synthesis_error = None
    if "failed_audio_key" not in st.session_state:
        st.session_state.failed_audio_key = None
    if "audio_widget_generation" not in st.session_state:
        st.session_state.audio_widget_generation = 0
    if "confirm_finish" not in st.session_state:
        st.session_state.confirm_finish = False

    engine: ConversationEngine = st.session_state.engine
    language = getattr(engine.state, "language", "en")
    st.title(t(language, "ui.title"))
    st.caption(t(language, "ui.voice_disclosure"))

    with st.sidebar:
        st.caption(
            f"{t(language, 'ui.language')}: {t(language, f'ui.language.{language}')}"
        )
        st.header(t(language, "ui.candidate_profile"))
        profile = engine.state.candidate
        profile_data = profile.model_dump(mode="json")
        name = profile_data["full_name"]
        st.text_input(
            t(language, "ui.full_name"),
            value=name or t(language, "ui.unknown"),
            disabled=True,
        )
        for field_name, value in profile_data.items():
            if field_name == "full_name":
                continue
            label = (
                field_name.replace("_", " ").title()
                if language == "en"
                else t(language, f"field.{field_name}").capitalize()
            )
            if field_name == "shift_availability" and isinstance(value, list):
                value = [t(language, f"shift.{shift}") for shift in value]
            st.text_input(
                label, value=format_profile_value(value, language), disabled=True
            )

        status = t(language, f"ui.status.{engine.state.status}")
        st.metric(t(language, "ui.interview_status"), status)

        missing = len(missing_fields(profile))
        required = len(missing_fields(CandidateProfile()))
        st.progress((required - missing) / required if required else 1.0)
        st.caption(
            t(language, "ui.progress", collected=required - missing, required=required)
        )

        if st.button(t(language, "ui.new_conversation"), type="primary"):
            del st.session_state.engine
            st.rerun()

    for message in engine.state.history:
        with st.chat_message(message.role):
            st.write(message.content)

    if st.session_state.pending_audio:
        st.audio(st.session_state.pending_audio, format="audio/mp3")
        st.session_state.pending_audio = None

    if st.session_state.synthesis_error:
        st.warning(t(language, "ui.playback_error"))

    if engine.state.status == "awaiting_confirmation":
        if st.button(t(language, "ui.confirm_details"), type="primary"):
            engine.confirm_details()
            st.session_state.confirm_finish = False
            st.rerun()
        if st.button(t(language, "ui.request_changes")):
            engine.request_changes()
            st.session_state.confirm_finish = False
            st.rerun()

    if engine.state.status == "ended_early":
        return

    if engine.state.status in {"in_progress", "awaiting_confirmation"}:
        if not st.session_state.confirm_finish:
            if st.button(t(language, "ui.finish_interview")):
                st.session_state.confirm_finish = True
                st.rerun()
        else:
            st.warning(t(language, "ui.finish_warning"))
            if st.button(t(language, "ui.finish_yes")):
                engine.finish_interview()
                st.session_state.confirm_finish = False
                st.rerun()
            if st.button(t(language, "ui.continue_interview")):
                st.session_state.confirm_finish = False
                st.rerun()

    recorded_audio = st.audio_input(
        t(language, "ui.record"),
        key=f"candidate_audio_{st.session_state.audio_widget_generation}",
    )
    text = st.chat_input(t(language, "ui.chat_input"))

    if text:
        process_text(text, play_audio=False)
        st.rerun()

    if recorded_audio is not None:
        recorded_bytes = recorded_audio.getvalue()
        if process_recording(recorded_bytes):
            st.rerun()
        st.error(t(language, "ui.transcription_error"))
        if st.button(t(language, "ui.retry_transcription")):
            if process_recording(recorded_bytes, retry=True):
                st.rerun()


if __name__ == "__main__":
    main()
