"""Tests for versioned JSON conversation persistence."""

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from recruitment_agent.domain import CandidateProfile
from recruitment_agent.persistence import (
    ConversationPersistence,
    PersistenceError,
    PersistedConversation,
)
from recruitment_agent.state import ConversationMessage, ConversationState


def test_complete_and_incomplete_conversation_serialization(tmp_path: Path) -> None:
    state = ConversationState(
        conversation_id="conversation-1",
        candidate=CandidateProfile(full_name="Alex Morgan"),
        history=[ConversationMessage("user", "My name is Alex")],
        summary="Candidate information collected: Full name: Alex Morgan.",
    )

    ConversationPersistence(tmp_path).save(state)

    loaded = json.loads((tmp_path / "conversation-1.json").read_text())
    assert loaded["schema_version"] == 6
    assert loaded["conversation_id"] == "conversation-1"
    assert loaded["candidate_profile"]["full_name"] == "Alex Morgan"
    assert "first_names" not in loaded["candidate_profile"]
    assert "last_names" not in loaded["candidate_profile"]
    assert loaded["candidate_profile"]["preferred_location"] is None
    assert loaded["message_history"][0]["role"] == "user"


def test_date_and_timestamp_serialization(tmp_path: Path) -> None:
    created = datetime(2026, 12, 1, 10, 30, tzinfo=timezone.utc)
    state = ConversationState(
        conversation_id="conversation-date",
        candidate=CandidateProfile(
            earliest_start_date="2026-12-15",
        ),
        created_at=created,
        summary="Candidate information collected.",
    )

    ConversationPersistence(tmp_path).save(state)

    loaded = json.loads((tmp_path / "conversation-date.json").read_text())
    assert loaded["created_at"].startswith("2026-12-01T10:30:00")
    assert loaded["updated_at"]
    assert loaded["candidate_profile"]["earliest_start_date"] == "2026-12-15"


def test_separate_files_for_different_conversation_ids(tmp_path: Path) -> None:
    persistence = ConversationPersistence(tmp_path)

    first = ConversationState(conversation_id="first")
    second = ConversationState(conversation_id="second")
    persistence.save(first)
    persistence.save(second)

    assert (tmp_path / "first.json").is_file()
    assert (tmp_path / "second.json").is_file()


def test_repeated_save_updates_same_file(tmp_path: Path) -> None:
    persistence = ConversationPersistence(tmp_path)
    state = ConversationState(conversation_id="repeat")

    persistence.save(state)
    state.history.append(ConversationMessage("user", "My name is Alex"))
    state.candidate = CandidateProfile(full_name="Alex Morgan")
    state.summary = "Candidate information collected: Full name: Alex Morgan."
    persistence.save(state)

    files = list(tmp_path.glob("repeat.json"))
    assert len(files) == 1
    loaded = json.loads(files[0].read_text())
    assert len(loaded["message_history"]) == 1
    assert loaded["candidate_profile"]["full_name"] == "Alex Morgan"


def test_invalid_conversation_id_is_rejected(tmp_path: Path) -> None:
    state = ConversationState(conversation_id="../../private")

    with pytest.raises(PersistenceError, match="Invalid conversation"):
        ConversationPersistence(tmp_path).save(state)


def test_filesystem_failure_is_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    persistence = ConversationPersistence(tmp_path)
    state = ConversationState(conversation_id="failure")

    def fail_replace(source: object, destination: object) -> None:
        raise OSError("disk failure")

    monkeypatch.setattr("recruitment_agent.persistence.os.replace", fail_replace)

    with pytest.raises(PersistenceError, match="saved safely"):
        persistence.save(state)


def test_existing_file_preserved_when_atomic_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    persistence = ConversationPersistence(tmp_path)
    state = ConversationState(conversation_id="preserved")
    persistence.save(state)
    destination = tmp_path / "preserved.json"
    original = destination.read_bytes()

    def fail_replace(source: object, destination: object) -> None:
        raise OSError("disk failure")

    monkeypatch.setattr("recruitment_agent.persistence.os.replace", fail_replace)

    state.candidate = CandidateProfile(full_name="Alex")
    state.summary = "Candidate information collected: Full name: Alex."
    with pytest.raises(PersistenceError):
        persistence.save(state)

    assert destination.read_bytes() == original


def test_persisted_record_model_accepts_timestamps_and_dates() -> None:
    record = PersistedConversation.model_validate(
        {
            "schema_version": 2,
            "conversation_id": "valid-id",
            "created_at": "2026-12-01T10:30:00Z",
            "updated_at": "2026-12-01T10:31:00Z",
            "status": "in_progress",
            "candidate_profile": {"years_of_experience": 0, "shift_availability": []},
            "message_history": [],
            "candidate_summary": "Incomplete profile.",
        }
    )

    assert record.created_at.tzinfo is not None
    assert record.candidate_profile.years_of_experience == 0
    assert record.candidate_profile.shift_availability == []


def test_new_record_does_not_change_existing_version_one_file(tmp_path: Path) -> None:
    old_file = tmp_path / "old.json"
    old_contents = '{"schema_version": 1, "candidate_profile": {"name": "Alex"}}'
    old_file.write_text(old_contents)

    ConversationPersistence(tmp_path).save(ConversationState(conversation_id="new"))

    assert old_file.read_text() == old_contents
    assert json.loads((tmp_path / "new.json").read_text())["schema_version"] == 6


def test_new_record_preserves_historical_v5_split_name_file(tmp_path: Path) -> None:
    old_file = tmp_path / "historical.json"
    original = b'{"schema_version": 5, "candidate_profile": {"first_names": "Alex", "last_names": ["Morgan"]}}\n'
    old_file.write_bytes(original)

    ConversationPersistence(tmp_path).save(
        ConversationState(
            conversation_id="new", candidate=CandidateProfile(full_name="Luz")
        )
    )

    assert old_file.read_bytes() == original
    assert json.loads((tmp_path / "new.json").read_text())["schema_version"] == 6


@pytest.mark.parametrize(
    ("supplied", "expected"),
    [
        ("  Ana María José\tde la Cruz García  ", "Ana María José de la Cruz García"),
        ("Luz", "Luz"),
        (None, None),
    ],
)
def test_v6_name_representation_round_trips(
    tmp_path: Path, supplied: str | None, expected: str | None
) -> None:
    state = ConversationState(
        conversation_id="names",
        candidate=CandidateProfile(full_name=supplied),
        pending_clarifications={"full_name": "Please clarify your full name"},
    )
    ConversationPersistence(tmp_path).save(state)

    payload = json.loads((tmp_path / "names.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == 6
    assert payload["candidate_profile"]["full_name"] == expected
    assert "first_names" not in payload["candidate_profile"]
    assert "last_names" not in payload["candidate_profile"]
    assert "first_name" not in payload["candidate_profile"]
    assert "middle_names" not in payload["candidate_profile"]
    record = PersistedConversation.model_validate(payload)
    assert record.candidate_profile.full_name == expected
    assert record.pending_clarifications == state.pending_clarifications
