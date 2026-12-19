"""Tests for the Test Hotels candidate domain model."""

from datetime import date

import pytest
from pydantic import ValidationError

from recruitment_agent.domain import CandidateProfile


def test_initial_profile_is_empty() -> None:
    profile = CandidateProfile()

    assert profile.model_dump() == {
        "full_name": None,
        "desired_position": None,
        "years_of_experience": None,
        "shift_availability": None,
        "earliest_start_date": None,
        "preferred_location": None,
    }


def test_valid_candidate_information() -> None:
    profile = CandidateProfile(
        full_name="  Alex James  Morgan\tLee  ",
        desired_position=" Front Desk Agent ",
        years_of_experience=2.5,
        shift_availability=["morning", "afternoon"],
        earliest_start_date=date(2026, 12, 15),
        preferred_location=" Barcelona ",
    )

    assert profile.full_name == "Alex James Morgan Lee"
    assert profile.desired_position == "Front Desk Agent"
    assert profile.preferred_location == "Barcelona"
    assert profile.years_of_experience == 2.5
    assert profile.shift_availability == ["morning", "afternoon"]


@pytest.mark.parametrize(
    "field",
    ["full_name", "desired_position", "preferred_location"],
)
@pytest.mark.parametrize("value", ["", "   "])
def test_empty_and_whitespace_strings_are_invalid(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        CandidateProfile(**{field: value})


def test_negative_years_of_experience_is_invalid() -> None:
    with pytest.raises(ValidationError):
        CandidateProfile(years_of_experience=-1)


def test_experience_above_100_is_invalid() -> None:
    with pytest.raises(ValidationError):
        CandidateProfile(years_of_experience=100.1)


@pytest.mark.parametrize("value", [0, 0.5, 100])
def test_experience_bounds_are_inclusive(value: float) -> None:
    assert CandidateProfile(years_of_experience=value).years_of_experience == value


@pytest.mark.parametrize("value", [[], ["Ana", "María"], 123])
def test_full_name_must_be_a_string(value: object) -> None:
    with pytest.raises(ValidationError):
        CandidateProfile(full_name=value)


@pytest.mark.parametrize("field", ["desired_position", "preferred_location"])
def test_any_is_valid_for_flexible_preferences(field: str) -> None:
    assert getattr(CandidateProfile(**{field: "any"}), field) == "any"


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_non_finite_years_of_experience_is_invalid(value: float) -> None:
    with pytest.raises(ValidationError):
        CandidateProfile(years_of_experience=value)


@pytest.mark.parametrize("invalid_date", ["12/15/2026", "2026-02-30", "tomorrow"])
def test_invalid_start_date_is_rejected(invalid_date: str) -> None:
    with pytest.raises(ValidationError):
        CandidateProfile(earliest_start_date=invalid_date)


def test_unsupported_shift_is_rejected() -> None:
    with pytest.raises(ValidationError):
        CandidateProfile(shift_availability=["overnight"])


def test_empty_shift_list_is_distinct_from_unknown_availability() -> None:
    unknown = CandidateProfile()
    none_available = CandidateProfile(shift_availability=[])

    assert unknown.shift_availability is None
    assert none_available.shift_availability == []


def test_shift_availability_is_deduplicated_in_first_occurrence_order() -> None:
    profile = CandidateProfile(
        shift_availability=["morning", "morning", "night", "morning", "night"]
    )
    assert profile.shift_availability == ["morning", "night"]


def test_shift_availability_assignment_is_canonicalized() -> None:
    profile = CandidateProfile(shift_availability=["morning"])
    profile.shift_availability = ["night", "night", "morning", "night"]
    assert profile.shift_availability == ["night", "morning"]


def test_assignment_validation_is_enabled() -> None:
    profile = CandidateProfile(full_name="Alex")

    with pytest.raises(ValidationError):
        profile.full_name = "   "

    with pytest.raises(ValidationError):
        profile.years_of_experience = float("inf")


@pytest.mark.parametrize(
    ("supplied", "expected"),
    [
        ("Alex Morgan", "Alex Morgan"),
        ("Ana María José de la Cruz García", "Ana María José de la Cruz García"),
        ("Jean-Pierre Smith-Jones", "Jean-Pierre Smith-Jones"),
        ("Madonna", "Madonna"),
        ("  Ana\tMaría\n de la Cruz  ", "Ana María de la Cruz"),
    ],
)
def test_full_name_preserves_spelling_and_normalizes_whitespace(
    supplied: str, expected: str
) -> None:
    profile = CandidateProfile(full_name=supplied)
    assert profile.full_name == expected
    assert profile.model_dump()["full_name"] == expected
    profile.full_name = "  Luz\tMaría  "
    assert profile.full_name == "Luz María"
