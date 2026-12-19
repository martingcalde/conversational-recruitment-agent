"""Command-line recruitment assistant for Test Hotels."""

import argparse
import os

from dotenv import load_dotenv
from openai import OpenAI

from recruitment_agent.engine import ConversationEngine
from recruitment_agent.extraction import CandidateExtractor
from recruitment_agent.localization import Language, t
from recruitment_agent.responses import RecruitmentResponseGenerator
from recruitment_agent.persistence import ConversationPersistence


DEFAULT_OPENAI_TIMEOUT_SECONDS = 30.0
DEFAULT_OPENAI_MAX_RETRIES = 1


def create_client() -> OpenAI:
    """Load configuration and create an OpenAI client."""
    load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY. Copy .env.example to .env and set your API key."
        )

    timeout_seconds = float(
        os.getenv("OPENAI_TIMEOUT_SECONDS", str(DEFAULT_OPENAI_TIMEOUT_SECONDS))
    )
    max_retries = int(os.getenv("OPENAI_MAX_RETRIES", str(DEFAULT_OPENAI_MAX_RETRIES)))
    return OpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=max_retries)


def main(language: Language = "en") -> None:
    """Run the interactive recruitment assistant in the terminal."""
    try:
        client = create_client()
    except RuntimeError as error:
        detail = str(error) if language == "en" else t(language, "ui.config_error")
        print(t(language, "cli.config_error", error=detail))
        return

    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini").strip() or "gpt-4.1-mini"
    engine = ConversationEngine(
        extractor=CandidateExtractor(client, model),
        response_generator=RecruitmentResponseGenerator(client, model),
        persistence=ConversationPersistence(),
        language=language,
    )

    language = getattr(engine.state, "language", language)
    for message in engine.state.history:
        if message.role == "assistant":
            print(t(language, "cli.assistant", message=message.content))
    print(t(language, "cli.exit_help"))

    try:
        while True:
            language = getattr(engine.state, "language", language)
            if engine.state.status == "awaiting_confirmation":
                print(t(language, "cli.confirm_help"))
            user_message = input(t(language, "cli.user_prompt")).strip()

            if not user_message:
                continue

            command = user_message.lower()
            if command in {"exit", "quit", "bye", "salir"}:
                if engine.state.status in {"in_progress", "awaiting_confirmation"}:
                    print(
                        t(language, "cli.assistant", message=engine.finish_interview())
                    )
                else:
                    engine.save()
                break

            if engine.state.status == "awaiting_confirmation" and command in {
                "confirm",
                "change",
                "confirmar",
                "cambiar",
            }:
                response = (
                    engine.confirm_details()
                    if command in {"confirm", "confirmar"}
                    else engine.request_changes()
                )
                print(t(language, "cli.assistant", message=response))
                continue

            if engine.state.status == "ended_early":
                print(t(language, "cli.ended"))
                continue

            response = engine.process_message(user_message)
            language = getattr(engine.state, "language", language)
            print(t(language, "cli.assistant", message=response))
    except (EOFError, KeyboardInterrupt):
        language = getattr(engine.state, "language", language)
        print(f"\n{t(language, 'cli.goodbye')}")
        engine.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=("en", "es"), default="en")
    args = parser.parse_args()
    main(args.language)
