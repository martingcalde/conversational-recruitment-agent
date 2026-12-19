"""Tests for deterministic candidate interview summaries."""

from datetime import date

import pytest

from recruitment_agent.domain import CandidateProfile
from recruitment_agent.summary import (
    generate_candidate_review,
    generate_candidate_summary,
)


def test_empty_summary() -> None:
    summary = generate_candidate_summary(CandidateProfile())

    assert "no information collected" in summary


def test_summary_omits_unknown_name_when_other_information_is_present() -> None:
    summary = generate_candidate_summary(CandidateProfile(desired_position="Chef"))

    assert summary == "Candidate information collected: Desired position: Chef."


def test_complete_summary() -> None:
    profile = CandidateProfile(
        full_name="Alex James de la Cruz Morgan",
        desired_position="Receptionist",
        years_of_experience=2.5,
        shift_availability=["morning", "night"],
        earliest_start_date=date(2026, 12, 15),
        preferred_location="Barcelona",
    )

    summary = generate_candidate_summary(profile)

    assert summary.count("Full name: Alex James de la Cruz Morgan") == 1
    assert "Given name(s):" not in summary
    assert "Surname(s):" not in summary
    assert "Middle name" not in summary
    assert "Receptionist" in summary
    assert "2.5" in summary
    assert "morning, night" in summary
    assert "2026-12-15" in summary
    assert "Barcelona" in summary


def test_zero_experience_and_empty_shift_list_are_distinguished() -> None:
    profile = CandidateProfile(years_of_experience=0, shift_availability=[])

    summary = generate_candidate_summary(profile)

    assert "0" in summary
    assert "explicitly none" in summary


def test_correction_and_clear_change_summary() -> None:
    profile = CandidateProfile(full_name="Alex", preferred_location="Madrid")
    summary = generate_candidate_summary(profile)

    profile.full_name = "Alex Rivera"
    profile.preferred_location = None
    updated_summary = generate_candidate_summary(profile)

    assert "Alex" in summary
    assert "Madrid" in summary
    assert "Alex Rivera" in updated_summary
    assert "Madrid" not in updated_summary


def test_any_preferences_are_rendered_as_no_preference() -> None:
    summary = generate_candidate_summary(
        CandidateProfile(desired_position="any", preferred_location="any")
    )

    assert "any position" in summary
    assert "any location" in summary


def test_review_renders_complete_combined_name() -> None:
    profile = CandidateProfile(
        full_name="Ana María José de la Cruz García",
        desired_position="Receptionist",
        years_of_experience=0,
        shift_availability=["morning"],
        earliest_start_date=date(2027, 1, 15),
        preferred_location="Madrid",
    )

    review = generate_candidate_review(profile)
    assert review.count("Full name: Ana María José de la Cruz García") == 1
    assert "Given name(s):" not in review
    assert "Surname(s):" not in review
    assert "Is everything correct" in review


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Ana María", "Ana María"),
        ("Luz", "Luz"),
        ("  de la\tCruz  ", "de la Cruz"),
    ],
)
def test_name_summary_preserves_single_and_compound_names(
    name: str,
    expected: str,
) -> None:
    profile = CandidateProfile(full_name=name)
    summary = generate_candidate_summary(profile)
    assert summary == f"Candidate information collected: Full name: {expected}."
    with pytest.raises(ValueError):
        generate_candidate_review(profile)
