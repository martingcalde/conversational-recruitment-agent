"""LLM-based structured extraction for Test Hotels candidate information."""

from datetime import date
from typing import Literal, Union

from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from recruitment_agent.domain import (
    FlexiblePreference,
    FullName,
    NonEmptyString,
    ShiftAvailability,
)
from recruitment_agent.localization import Language, validate_language


class SetTextUpdate(BaseModel):
    """Set a validated textual candidate value."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["set"]
    value: NonEmptyString


class SetFullNameUpdate(BaseModel):
    """Set a candidate's complete name as provided, without splitting it."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["set"]
    value: FullName


class SetFlexibleTextUpdate(BaseModel):
    """Set candidate-provided text or an explicit no-preference value."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["set"]
    value: NonEmptyString | FlexiblePreference


class SetExperienceUpdate(BaseModel):
    """Set validated years of experience."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["set"]
    value: float = Field(ge=0, le=100, allow_inf_nan=False)


class SetShiftUpdate(BaseModel):
    """Set validated shift availability, including an explicitly empty list."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["set"]
    value: list[ShiftAvailability]


class SetDateUpdate(BaseModel):
    """Set a validated earliest start date."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["set"]
    value: date


class ClearUpdate(BaseModel):
    """Explicitly remove a previously collected candidate value."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["clear"]


class NotProvidedUpdate(BaseModel):
    """No information about this field was provided in the current turn."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["not_provided"]


class InvalidUpdate(BaseModel):
    """Information requires clarification because it cannot be accepted."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["invalid"]
    reason: NonEmptyString


class OptionalUncertaintyUpdate(BaseModel):
    """An optional, undecided change to an already reviewed value."""

    model_config = ConfigDict(extra="forbid")
    action: Literal["optional_uncertainty"]
    reason: NonEmptyString


TextFieldUpdate = Union[
    SetTextUpdate,
    ClearUpdate,
    NotProvidedUpdate,
    InvalidUpdate,
    OptionalUncertaintyUpdate,
]
FullNameFieldUpdate = Union[
    SetFullNameUpdate,
    ClearUpdate,
    NotProvidedUpdate,
    InvalidUpdate,
    OptionalUncertaintyUpdate,
]
FlexibleTextFieldUpdate = Union[
    SetFlexibleTextUpdate,
    ClearUpdate,
    NotProvidedUpdate,
    InvalidUpdate,
    OptionalUncertaintyUpdate,
]
ExperienceFieldUpdate = Union[
    SetExperienceUpdate,
    ClearUpdate,
    NotProvidedUpdate,
    InvalidUpdate,
    OptionalUncertaintyUpdate,
]
ShiftFieldUpdate = Union[
    SetShiftUpdate,
    ClearUpdate,
    NotProvidedUpdate,
    InvalidUpdate,
    OptionalUncertaintyUpdate,
]
DateFieldUpdate = Union[
    SetDateUpdate,
    ClearUpdate,
    NotProvidedUpdate,
    InvalidUpdate,
    OptionalUncertaintyUpdate,
]


class CandidateExtraction(BaseModel):
    """Separate extraction schema with explicit action-specific update contracts."""

    full_name: FullNameFieldUpdate
    desired_position: FlexibleTextFieldUpdate
    years_of_experience: ExperienceFieldUpdate
    shift_availability: ShiftFieldUpdate
    earliest_start_date: DateFieldUpdate
    preferred_location: FlexibleTextFieldUpdate
    detected_language: Literal["en", "es", "undetermined", "unsupported"] = (
        "undetermined"
    )
    confirmation: Literal["confirmed", "not_confirmed"] = "not_confirmed"
    termination_intent: Literal["none", "voluntary", "no_shifts"] = "none"


class ExtractionError(Exception):
    """Raised when structured extraction cannot be completed safely."""


def build_extraction_instructions(current_date: date, language: Language = "en") -> str:
    """Build extraction instructions with an injected date and explicit actions."""
    validate_language(language)
    instructions = f"""
Extract information only from the latest user message.
Use conversation history solely to interpret the current message.
Interpret candidate messages in English or Spanish regardless of the interview
language. Preserve candidate-provided names and free-text values as supplied.
Never fabricate information, name components, job openings, or hotel locations.
Do not assume that candidate names follow one fixed naming convention.

Detect the language of the latest meaningful user text and report it in
detected_language: "en", "es", "undetermined", or "unsupported". An explicit
request to switch to English or Spanish takes precedence over the language used
to make the request; an explicit request for another language is unsupported.
For a clearly identifiable message in a language other than English or Spanish,
use unsupported. Neutral or ambiguous input, including names, numbers, dates,
short acknowledgements that are shared between languages, and unclear mixed
language, is undetermined: do not infer a change from history or proper names.
Use history only to interpret the current message, not as evidence of its language.
Write clarification reasons in the newly detected supported language, or in the
current interview language when detection is undetermined or unsupported.

The current date is {current_date.isoformat()}.
Relative dates may be normalized only when the supplied current date makes the
meaning unambiguous. Explicit durations may be normalized when unambiguous,
such as six months to 0.5 years of experience.

For every field, use exactly one action:
- set: provide a valid value. Set cannot contain a reason.
- clear: the candidate explicitly requests removal of a previously collected value.
  It has no value or reason.
- not_provided: the candidate supplied no information about this field in the
  latest message. It has no value or reason.
- invalid: the supplied value is unsupported, ambiguous, contradictory, or
  requires clarification. Provide a concise non-empty reason and no value.
- optional_uncertainty: the candidate is only considering an optional change to
    a specific existing value already presented in the review, without asserting
    that value is wrong or requesting a correction. Provide a concise non-empty
    reason and no value. Do not use for a missing value, an invalid value, a past
    start date, an unclear or conflicting correction, or uncertainty about what
    the reviewed value actually is; use invalid for those cases. If in doubt use
    invalid. Never use this action merely because a reason contains certain words.

Name rules:
- full_name is one string containing the candidate's name as supplied. Preserve
    spelling, accents, order, and all words, normalizing whitespace only. Never
    split it into given names or surnames or infer additional name components.
- Accept a single name or multiple names as a complete name, including a direct
    answer to the name question. Do not demand a surname or a particular format.
- If a partial correction does not specify the complete corrected name, use
    invalid to request the full corrected name rather than guessing or losing
    stored name components. Use clear only for explicit removal.
Examples:
- "My name is Ana María de la Cruz García": set full_name to
    "Ana María de la Cruz García".
- "My name is Madonna": set full_name to "Madonna".
- "Change my surname to García" without a complete corrected name: use invalid
    for full_name and ask for the complete corrected name.

Shift availability rules:
- unknown availability means no information was provided: use not_provided.
- explicit no supported-shift availability means use set with an empty list [].
- explicit removal of previously collected availability means use clear.
- unsupported or ambiguous availability means use invalid with a concise reason.
- Extract an explicitly available supported shift even when the candidate also
    mentions days or weekends, provided the day context does not contradict or
    make that shift uncertain. Do not infer availability for other shifts or days.
Examples:
- "I have no availability" is not necessarily explicit no availability; clarify
  if it is ambiguous.
- "I cannot work any morning, afternoon, or night shift" means set [].
- "Please remove my shift availability" means clear.
- "I can only work weekends" means invalid.
- "I can work morning shifts on weekends" means set ["morning"].

Supported shifts are exactly morning, afternoon, and night.
If the candidate explicitly has no position or location preference, set the
corresponding value to the canonical string "any". Never use "any" for omitted
information; use not_provided instead.
Years of experience must be finite and between 0 and 100 inclusive. Preserve
zero and fractional values. Values outside this range are invalid and require
clarification.
Reject earliest start dates earlier than the current date using invalid with a
concise reason. Immediate availability is the supplied current date. Accept
unambiguous relative dates only.
Never assume that a previous job is the candidate's desired position.
Previous employment, qualifications, and job titles in work history are not a
future preference. Only set desired_position for an expressed future role or
intent; an explicit lack of preference is "any", but no preference mentioned is
not_provided. Examples:
- "I previously worked as a receptionist for two years": set experience to 2;
    desired_position is not_provided.
- "I want to work as a receptionist": set desired_position to Receptionist.
- "I worked as a receptionist for two years and want to be a concierge": set
    experience to 2 and desired_position to Concierge.

Lifecycle interpretation (the backend alone decides whether an action is allowed):
- confirmation is confirmed only when the latest message explicitly confirms that
    the reviewed candidate details are correct or accepts them as presented.
    Interpret natural direct answers in context: after a review asking whether
    everything is correct, "okay", "yes", "sure", or "sounds good" can confirm
    the reviewed details when a direct, contextually clear acceptance of the review.
    An acknowledgement during collection, a question, agreement to answer, an
    unrelated message, or an ambiguous response is not confirmation. Do not infer
    confirmation from prior messages. After an optional uncertain change, only an
    explicit confirmation that the previously reviewed details are correct accepts
    the unchanged values; a vague acknowledgement of the clarification does not.
- termination_intent is voluntary only for an explicit request to stop or end
    the interview, not a question or ambiguous acknowledgement.
- termination_intent is no_shifts only when the candidate explicitly states that
    none of morning, afternoon, and night can work, including a direct unambiguous
    answer to a preceding question asking about all three. Mere silence, a question,
    ambiguous no, or unrelated input is none. Still set shift_availability to []
    when the candidate clearly expresses this.
- Otherwise use not_confirmed and none. Interpret only the latest user message;
    use earlier assistant messages to resolve direct answers without inventing intent.
""".strip()
    if language == "es":
        spanish_instructions = """

The current interview language is Spanish. Interpret Spanish messages in context,
including accented and unaccented forms. Follow detected_language when choosing
the language of invalid or optional_uncertainty reasons, as instructed above.
Keep schema actions and canonical values in English.
Spanish examples (apply the same safety and lifecycle rules above):
- "Sí, todo está correcto" after the review confirms it; "sí" during collection
    or an ambiguous acknowledgement is not confirmation.
- "Me llamo Ana María de la Cruz García" sets full_name to
    "Ana María de la Cruz García"; "Me llamo Luz" sets full_name to "Luz".
- "Puedo trabajar por la mañana y por la noche" sets shift_availability to
    ["morning", "night"]; "tarde" maps to "afternoon". "No puedo trabajar
    ni por la mañana, ni por la tarde, ni por la noche" sets [] and no_shifts.
    "Solo los fines de semana" is invalid unless a supported shift is specified.
- "Cualquier puesto" or "cualquier ubicación" means the canonical value "any".
""".strip("\n")
        instructions += "\n\n" + spanish_instructions
    else:
        instructions += "\n\nThe current interview language is English."
    return instructions


class CandidateExtractor:
    """Extract candidate updates without mutating a candidate profile."""

    def __init__(
        self,
        client: OpenAI,
        model: str,
        current_date: date | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._current_date = current_date

    def extract(
        self,
        message: str,
        history: list[dict[str, str]],
        language: Language = "en",
    ) -> CandidateExtraction:
        """Extract the current message using only preceding conversation history.

        history contains only messages preceding message. The original history is not
        mutated; a copy is extended with the current user message.
        """
        context = [*history]
        context.append({"role": "user", "content": message})
        validate_language(language)

        try:
            response = self._client.responses.parse(
                model=self._model,
                instructions=build_extraction_instructions(
                    self._current_date or date.today(), language
                ),
                input=context,
                text_format=CandidateExtraction,
            )
        except OpenAIError as error:
            raise ExtractionError("OpenAI API extraction failed.") from error
        except ValidationError as error:
            raise ExtractionError(
                "The extraction response failed Pydantic validation."
            ) from error

        unsuccessful_statuses = {
            "failed",
            "incomplete",
            "cancelled",
            "rejected",
        }
        if getattr(response, "status", None) in unsuccessful_statuses:
            raise ExtractionError("The extraction response was incomplete or refused.")
        if getattr(response, "refusal", None):
            raise ExtractionError("The extraction response was refused.")

        output = getattr(response, "output_parsed", None)
        if not isinstance(output, CandidateExtraction):
            raise ExtractionError("The extraction response could not be parsed safely.")
        return output
