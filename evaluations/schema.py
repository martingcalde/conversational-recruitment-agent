"""Strict, versioned models for the synthetic evaluation dataset."""

import json
import re
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from recruitment_agent.domain import (
    FullName,
    NonEmptyString as ProfileText,
    ShiftAvailability,
)
from recruitment_agent.state import ConversationStatus

NonEmptyString = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]
TerminationReason = Literal["voluntary", "no_supported_shift_availability"]


class ExpectedProfile(BaseModel):
    """Partial assertions for the current candidate profile."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    full_name: FullName | None = None
    desired_position: ProfileText | None = None
    years_of_experience: float | None = Field(
        default=None, ge=0, le=100, allow_inf_nan=False
    )
    shift_availability: list[ShiftAvailability] | None = None
    earliest_start_date: date | None = None
    preferred_location: ProfileText | None = None

    @model_validator(mode="before")
    @classmethod
    def validate_input_types(cls, value: object) -> object:
        """Reject coercions that the production model permits for input values."""
        if not isinstance(value, dict):
            return value
        for field in ("full_name", "desired_position", "preferred_location"):
            item = value.get(field)
            if item is not None and not isinstance(item, str):
                raise ValueError(f"{field} must be a string or null")
        if "shift_availability" in value:
            item = value["shift_availability"]
            if item is not None and (
                not isinstance(item, list)
                or any(not isinstance(part, str) for part in item)
            ):
                raise ValueError("shift_availability must be a list of strings or null")
        experience = value.get("years_of_experience")
        if experience is not None and (
            isinstance(experience, bool) or not isinstance(experience, (int, float))
        ):
            raise ValueError("years_of_experience must be a number or null")
        start = value.get("earliest_start_date")
        if start is not None and not (
            type(start) is date
            or isinstance(start, str)
            and re.fullmatch(r"\d{4}-\d{2}-\d{2}", start)
        ):
            raise ValueError("earliest_start_date must be an ISO calendar date")
        return value


class Checkpoint(BaseModel):
    """Optional assertions; omitted values differ from an explicit null reason."""

    model_config = ConfigDict(extra="forbid")

    profile: ExpectedProfile | None = None
    status: ConversationStatus | None = None
    termination_reason: TerminationReason | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_null_nonnullable_fields(cls, value: object) -> object:
        """Allow omission, but not explicit null, for profile and status."""
        if isinstance(value, dict):
            for field in ("profile", "status"):
                if field in value and value[field] is None:
                    raise ValueError(f"{field} cannot be null")
        return value


class IntermediateCheckpoint(Checkpoint):
    """Assertions after a one-based user turn."""

    turn: Annotated[int, Field(strict=True, ge=1)]


class Scenario(BaseModel):
    """A multi-turn scenario and its deterministic and qualitative expectations."""

    model_config = ConfigDict(extra="forbid")

    id: NonEmptyString
    description: NonEmptyString
    category: NonEmptyString
    language: Literal["en", "es"] = "en"
    messages: Annotated[list[NonEmptyString], Field(strict=True, min_length=1)]
    expected: Checkpoint
    intermediate: Annotated[list[IntermediateCheckpoint], Field(strict=True)]
    qualitative: Annotated[list[NonEmptyString], Field(strict=True, min_length=1)]

    @model_validator(mode="after")
    def validate_checkpoints(self) -> "Scenario":
        """Ensure checkpoint indices refer to distinct existing messages."""
        turns = [checkpoint.turn for checkpoint in self.intermediate]
        if len(turns) != len(set(turns)):
            raise ValueError("intermediate checkpoint turns must be unique")
        if any(turn > len(self.messages) for turn in turns):
            raise ValueError("intermediate checkpoint turn exceeds message count")
        return self


class Dataset(BaseModel):
    """A dataset with a fixed reference date and unique scenario IDs."""

    model_config = ConfigDict(extra="forbid")

    version: NonEmptyString
    current_date: date
    scenarios: Annotated[list[Scenario], Field(strict=True, min_length=1)]

    @model_validator(mode="before")
    @classmethod
    def validate_date_format(cls, value: object) -> object:
        """Require an explicit ISO calendar date, not a coerced timestamp."""
        if isinstance(value, dict):
            current_date = value.get("current_date")
            if not (
                type(current_date) is date
                or isinstance(current_date, str)
                and re.fullmatch(r"\d{4}-\d{2}-\d{2}", current_date)
            ):
                raise ValueError("current_date must be an ISO date string")
        return value

    @model_validator(mode="after")
    def validate_ids(self) -> "Dataset":
        """Reject duplicate scenario IDs."""
        ids = [scenario.id for scenario in self.scenarios]
        if len(ids) != len(set(ids)):
            raise ValueError("scenario IDs must be unique")
        return self


def load_dataset(path: str | Path) -> Dataset:
    """Read and validate a JSON dataset, preserving explicit profile fields."""
    with Path(path).open(encoding="utf-8") as source:
        return Dataset.model_validate(json.load(source))
