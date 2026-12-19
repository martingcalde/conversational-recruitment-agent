"""JSON persistence for Test Hotels conversation state."""

from datetime import datetime, timezone
import os
from pathlib import Path
import re
import tempfile

from pydantic import BaseModel, ConfigDict, Field

from recruitment_agent.domain import CandidateProfile
from recruitment_agent.localization import Language
from recruitment_agent.state import ConversationStatus, ConversationState

SCHEMA_VERSION = 6
_CONVERSATION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


class PersistedMessage(BaseModel):
    """Persisted SDK-independent conversation message."""

    role: str
    content: str


class PersistedConversation(BaseModel):
    """Versioned, serializable representation of a conversation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=SCHEMA_VERSION, ge=1)
    conversation_id: str
    created_at: datetime
    updated_at: datetime
    status: ConversationStatus
    candidate_profile: CandidateProfile
    message_history: list[PersistedMessage]
    candidate_summary: str
    confirmed_at: datetime | None = None
    early_termination_reason: str | None = None
    shift_clarification_pending: bool = False
    pending_clarifications: dict[str, str] = Field(default_factory=dict)
    language: Language = "en"


class PersistenceError(Exception):
    """Raised when conversation state cannot be serialized or stored."""


def utc_now() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def validate_conversation_id(conversation_id: str) -> None:
    """Validate an identifier before it is used as a filename."""
    if not _CONVERSATION_ID_PATTERN.fullmatch(conversation_id):
        raise PersistenceError("Invalid conversation identifier.")


class ConversationPersistence:
    """Save one versioned JSON file per conversation with atomic replacement."""

    def __init__(self, storage_directory: str | Path = "data/conversations") -> None:
        self.storage_directory = Path(storage_directory)

    def save(self, state: ConversationState) -> None:
        """Serialize and atomically save the current conversation state."""
        validate_conversation_id(state.conversation_id)

        now = utc_now()
        state.last_updated_at = now
        record = PersistedConversation(
            schema_version=SCHEMA_VERSION,
            conversation_id=state.conversation_id,
            created_at=state.created_at,
            updated_at=now,
            status=state.status,
            candidate_profile=state.candidate,
            message_history=[
                PersistedMessage(role=message.role, content=message.content)
                for message in state.history
            ],
            candidate_summary=state.summary,
            confirmed_at=state.confirmed_at,
            early_termination_reason=state.early_termination_reason,
            shift_clarification_pending=state.shift_clarification_pending,
            pending_clarifications=state.pending_clarifications,
            language=state.language,
        )

        try:
            self.storage_directory.mkdir(parents=True, exist_ok=True)
            serialized = record.model_dump_json(indent=2)
        except (OSError, TypeError, ValueError) as error:
            raise PersistenceError(
                "Conversation could not be serialized or prepared."
            ) from error

        destination = self.storage_directory / f"{state.conversation_id}.json"
        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.storage_directory,
                prefix=f".{state.conversation_id}-",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(serialized)
                temporary.flush()
                os.fsync(temporary.fileno())

            os.replace(temporary_path, destination)
        except OSError as error:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise PersistenceError("Conversation could not be saved safely.") from error
