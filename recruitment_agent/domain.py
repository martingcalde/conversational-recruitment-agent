"""Domain models for Test Hotels candidate screening."""

from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints

ShiftAvailability = Literal["morning", "afternoon", "night"]
FlexiblePreference = Literal["any"]
NonEmptyString = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1),
]


def normalize_name_whitespace(value: object) -> object:
    """Normalize whitespace without changing name spelling or splitting components."""
    return " ".join(value.split()) if isinstance(value, str) else value


def canonicalize_shift_availability(value: object) -> object:
    """Deduplicate supported shifts while preserving first occurrence order."""
    if not isinstance(value, list):
        return value
    seen: set[object] = set()
    canonical: list[object] = []
    for item in value:
        if item in seen:
            continue
        seen.add(item)
        canonical.append(item)
    return canonical


FullName = Annotated[NonEmptyString, BeforeValidator(normalize_name_whitespace)]
CanonicalShiftList = Annotated[
    list[ShiftAvailability],
    BeforeValidator(canonicalize_shift_availability),
]


class CandidateProfile(BaseModel):
    """Progressively collected candidate information."""

    model_config = ConfigDict(validate_assignment=True)

    full_name: FullName | None = None
    desired_position: NonEmptyString | FlexiblePreference | None = None
    years_of_experience: float | None = Field(
        default=None,
        ge=0,
        le=100,
        allow_inf_nan=False,
    )
    shift_availability: CanonicalShiftList | None = None
    earliest_start_date: date | None = None
    preferred_location: NonEmptyString | FlexiblePreference | None = None
