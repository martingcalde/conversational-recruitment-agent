"""Deterministic interview summaries derived only from CandidateProfile."""

from recruitment_agent.domain import CandidateProfile
from recruitment_agent.localization import Language, t, validate_language


def format_candidate_name(profile: CandidateProfile) -> str | None:
    """Return the candidate's full name as provided, if known."""
    return profile.full_name


def generate_candidate_review(
    profile: CandidateProfile, language: Language = "en"
) -> str:
    """Render a deterministic review from a sufficient validated profile."""
    validate_language(language)
    if (
        profile.full_name is None
        or profile.desired_position is None
        or profile.years_of_experience is None
        or not profile.shift_availability
        or profile.earliest_start_date is None
        or profile.preferred_location is None
    ):
        raise ValueError("A complete candidate profile is required for review.")
    position = (
        t(language, "review.any_position")
        if profile.desired_position == "any"
        else profile.desired_position
    )
    location = (
        t(language, "review.any_location")
        if profile.preferred_location == "any"
        else profile.preferred_location
    )
    shifts = ", ".join(
        t(language, f"shift.{shift}") for shift in profile.shift_availability
    )
    start = (
        profile.earliest_start_date.strftime("%B %d, %Y").replace(" 0", " ")
        if language == "en"
        else profile.earliest_start_date.strftime("%d/%m/%Y")
    )
    return t(
        language,
        "review",
        name=format_candidate_name(profile),
        position=position,
        experience=f"{profile.years_of_experience:g}",
        shifts=shifts,
        start=start,
        location=location,
    )


def generate_candidate_summary(
    profile: CandidateProfile, language: Language = "en"
) -> str:
    """Return a concise human-readable summary without suitability judgments."""
    validate_language(language)
    sections: list[str] = []

    name = format_candidate_name(profile)
    if name is not None:
        sections.append(t(language, "summary.name", value=name))
    if profile.desired_position is not None:
        label = (
            t(language, "summary.any_position")
            if profile.desired_position == "any"
            else profile.desired_position
        )
        sections.append(t(language, "summary.position", value=label))
    if profile.years_of_experience is not None:
        sections.append(
            t(language, "summary.experience", value=f"{profile.years_of_experience:g}")
        )
    if profile.shift_availability is not None:
        if profile.shift_availability:
            sections.append(
                t(
                    language,
                    "summary.shifts",
                    value=", ".join(
                        t(language, f"shift.{shift}")
                        for shift in profile.shift_availability
                    ),
                )
            )
        else:
            sections.append(
                t(language, "summary.shifts", value=t(language, "summary.no_shifts"))
            )
    if profile.earliest_start_date is not None:
        sections.append(
            t(language, "summary.start", value=profile.earliest_start_date.isoformat())
        )
    if profile.preferred_location is not None:
        label = (
            t(language, "summary.any_location")
            if profile.preferred_location == "any"
            else profile.preferred_location
        )
        sections.append(t(language, "summary.location", value=label))

    if not sections:
        return t(language, "summary.empty")
    return t(language, "summary.complete", sections="; ".join(sections))
