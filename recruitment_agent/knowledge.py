"""Standalone lexical retrieval of fictional, approved recruitment FAQ text.

This module does not alter interview state or enforce business rules. Retrieval
is lexical, not semantic: a match indicates a phrase overlap, not that an FAQ
necessarily answers the whole message. Callers remain responsible for context
and for respecting the interview's authoritative business rules.
"""

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Language = Literal["en", "es"]
DEFAULT_KNOWLEDGE_PATH = (
    Path(__file__).resolve().parent.parent / "knowledge_base" / "recruitment_faq.json"
)


class KnowledgeBaseError(Exception):
    """The knowledge file could not be read or does not match the schema."""


@dataclass(frozen=True, slots=True)
class KnowledgeMatch:
    """A matching FAQ and its approved text in the requested language.

    Matched phrases are normalized and may come from either language.
    """

    id: str
    text: str
    matched_phrases: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Entry:
    id: str
    phrases: tuple[str, ...]
    en: str
    es: str


def _normalize(text: str) -> str:
    """Fold case and accents and treat punctuation as word separators."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    without_accents = "".join(
        char for char in decomposed if not unicodedata.category(char).startswith("M")
    )
    return " ".join(
        "".join(char if char.isalnum() else " " for char in without_accents).split()
    )


def _nonempty_string(value: object, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise KnowledgeBaseError(
            f"Invalid knowledge base: {location} must be a nonempty string"
        )
    return value.strip()


def _load_entries(path: Path) -> tuple[_Entry, ...]:
    try:
        with path.open(encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise KnowledgeBaseError(f"Could not load knowledge base: {path}") from error

    if not isinstance(data, dict):
        raise KnowledgeBaseError("Invalid knowledge base: root must be an object")
    if type(data.get("version")) is not int or data["version"] != 1:
        raise KnowledgeBaseError("Invalid knowledge base: unsupported version")
    if data.get("fictional") is not True:
        raise KnowledgeBaseError("Invalid knowledge base: fictional must be true")
    faqs = data.get("faqs")
    if not isinstance(faqs, list) or not faqs:
        raise KnowledgeBaseError("Invalid knowledge base: faqs must be a nonempty list")

    entries: list[_Entry] = []
    ids: set[str] = set()
    for index, faq in enumerate(faqs):
        location = f"faqs[{index}]"
        if not isinstance(faq, dict):
            raise KnowledgeBaseError(
                f"Invalid knowledge base: {location} must be an object"
            )
        faq_id = _nonempty_string(faq.get("id"), f"{location}.id")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", faq_id) or faq_id in ids:
            raise KnowledgeBaseError(
                f"Invalid knowledge base: invalid or duplicate id {faq_id!r}"
            )
        ids.add(faq_id)
        keywords = faq.get("keywords")
        approved = faq.get("approved_text")
        if not isinstance(keywords, dict) or not isinstance(approved, dict):
            raise KnowledgeBaseError(
                f"Invalid knowledge base: {location} needs keywords and approved_text objects"
            )

        phrases: set[str] = set()
        texts: dict[str, str] = {}
        for language in ("en", "es"):
            words = keywords.get(language)
            if not isinstance(words, list) or not words:
                raise KnowledgeBaseError(
                    f"Invalid knowledge base: {location}.keywords.{language} must be a nonempty list"
                )
            for word in words:
                phrase = _normalize(
                    _nonempty_string(word, f"{location}.keywords.{language}")
                )
                if not phrase:
                    raise KnowledgeBaseError(
                        f"Invalid knowledge base: {location} has a keyword without words"
                    )
                phrases.add(phrase)
            texts[language] = _nonempty_string(
                approved.get(language), f"{location}.approved_text.{language}"
            )
        entries.append(_Entry(faq_id, tuple(sorted(phrases)), texts["en"], texts["es"]))
    return tuple(entries)


class KnowledgeRetriever:
    """Load a version-1 fictional FAQ snapshot and retrieve up to two matches.

    Both English and Spanish keywords are always searched, independently of the
    requested answer language. A phrase must match at word boundaries after
    normalization. Results are ordered by the most specific matched phrase
    (word count, then character count), then by number of distinct matched
    phrases, then by FAQ ID. A new instance reloads the file; existing instances
    retain their own immutable snapshots.
    """

    def __init__(self, path: str | Path = DEFAULT_KNOWLEDGE_PATH) -> None:
        self._entries = _load_entries(Path(path))

    def retrieve(self, query: str, language: Language = "en") -> list[KnowledgeMatch]:
        """Return ranked matches with approved text, or an empty list if none.

        Unsupported languages raise ValueError; non-string queries raise
        TypeError. Loading and schema failures raise KnowledgeBaseError.
        """
        if language not in ("en", "es"):
            raise ValueError(f"Unsupported language: {language!r}")
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        normalized = _normalize(query)
        ranked: list[tuple[tuple[int, int, int, str], KnowledgeMatch]] = []
        for entry in self._entries:
            matched = tuple(
                phrase
                for phrase in entry.phrases
                if re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", normalized)
            )
            if not matched:
                continue
            words, length = max(
                (len(phrase.split()), len(phrase)) for phrase in matched
            )
            match = KnowledgeMatch(
                id=entry.id,
                text=entry.es if language == "es" else entry.en,
                matched_phrases=matched,
            )
            ranked.append(((-words, -length, -len(matched), entry.id), match))
        ranked.sort(key=lambda result: result[0])
        return [match for _, match in ranked[:2]]
