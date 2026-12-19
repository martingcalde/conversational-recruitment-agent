"""Offline tests for the standalone recruitment FAQ retriever."""

import json
import socket
from pathlib import Path

import pytest

from recruitment_agent.knowledge import (
    KnowledgeBaseError,
    KnowledgeMatch,
    KnowledgeRetriever,
)


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(*args: object, **kwargs: object) -> None:
        raise AssertionError("Knowledge retriever tests must not access the network")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


def faq(faq_id: str, en: list[str], es: list[str]) -> dict:
    return {
        "id": faq_id,
        "keywords": {"en": en, "es": es},
        "approved_text": {"en": f"English {faq_id}", "es": f"Español {faq_id}"},
    }


def write_kb(tmp_path: Path, data: object) -> Path:
    path = tmp_path / "faq.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def kb(*entries: dict) -> dict:
    return {"version": 1, "fictional": True, "faqs": list(entries)}


@pytest.mark.parametrize(
    ("query", "language", "expected"),
    [
        (
            "Tell me about the orientation guide.",
            "en",
            KnowledgeMatch(
                id="orientation_guide",
                text=(
                    "In this fictional example, the orientation guide covers two topics: "
                    "welcoming guests and workplace safety. Role-specific details may differ."
                ),
                matched_phrases=("orientation guide",),
            ),
        ),
        (
            "¿Dónde están los hoteles?",
            "es",
            KnowledgeMatch(
                id="hotel_locations",
                text=(
                    "En este ejemplo ficticio, las ubicaciones de los hoteles incluyen "
                    "Madrid y Barcelona. Esto no garantiza que haya vacantes en ninguna "
                    "de las dos ciudades."
                ),
                matched_phrases=("donde estan los hoteles",),
            ),
        ),
        (
            "Which cities does Test Hotels operate in?",
            "en",
            KnowledgeMatch(
                id="hotel_locations",
                text=(
                    "In this fictional example, hotel locations include Madrid and Barcelona. "
                    "This does not guarantee that there are openings in either location."
                ),
                matched_phrases=(
                    "which cities",
                    "which cities does test hotels operate in",
                ),
            ),
        ),
    ],
)
def test_default_knowledge_base_retrieves_relevant_faqs(
    query: str, language: str, expected: KnowledgeMatch
) -> None:
    assert KnowledgeRetriever().retrieve(query, language) == [expected]


@pytest.mark.parametrize(
    "query",
    [
        "¿GUÍA DE ORIENTACIÓN?",
        "guia de orientacion",
        "GUI\u0301A---DE...ORIENTACIO\u0301N!!!",
    ],
)
def test_normalization_of_accents_case_and_punctuation(query: str) -> None:
    matches = KnowledgeRetriever().retrieve(query, "es")

    assert [match.id for match in matches] == ["orientation_guide"]
    assert matches[0].matched_phrases == ("guia de orientacion",)


@pytest.mark.parametrize("query", ["", "...?!", "What is the weather on Mars?"])
def test_irrelevant_queries_return_no_matches(query: str) -> None:
    assert KnowledgeRetriever().retrieve(query) == []


@pytest.mark.parametrize(
    ("query", "language", "expected_text"),
    [
        ("shift options", "en", "English shifts"),
        ("shift options", "es", "Español shifts"),
        ("opciones de turnos", "en", "English shifts"),
        ("opciones de turnos", "es", "Español shifts"),
    ],
)
def test_keywords_are_searched_in_both_languages_independently_of_answer_language(
    tmp_path: Path, query: str, language: str, expected_text: str
) -> None:
    path = write_kb(
        tmp_path, kb(faq("shifts", ["shift options"], ["opciones de turnos"]))
    )

    matches = KnowledgeRetriever(path).retrieve(query, language)

    assert len(matches) == 1
    assert matches[0].id == "shifts"
    assert matches[0].text == expected_text


def test_ranking_ties_are_broken_by_id_and_limited_to_two(tmp_path: Path) -> None:
    path = write_kb(
        tmp_path,
        kb(
            faq("zulu", ["shared phrase"], ["frase común"]),
            faq("bravo", ["shared phrase"], ["frase común"]),
            faq("alpha", ["shared phrase"], ["frase común"]),
        ),
    )
    retriever = KnowledgeRetriever(path)

    expected = [
        KnowledgeMatch("alpha", "English alpha", ("shared phrase",)),
        KnowledgeMatch("bravo", "English bravo", ("shared phrase",)),
    ]
    assert retriever.retrieve("shared phrase") == expected
    assert retriever.retrieve("shared phrase") == expected


@pytest.mark.parametrize(
    ("entries", "query", "expected_ids"),
    [
        (
            [
                faq("a_single", ["extraordinary"], ["uno"]),
                faq("z_two", ["a b"], ["dos"]),
            ],
            "extraordinary a b",
            ["z_two", "a_single"],
        ),
        (
            [faq("a_short", ["cat"], ["uno"]), faq("z_long", ["elephant"], ["dos"])],
            "cat elephant",
            ["z_long", "a_short"],
        ),
        (
            [
                faq("a_one", ["common"], ["uno"]),
                faq("z_two", ["common", "extra"], ["dos"]),
            ],
            "common extra",
            ["z_two", "a_one"],
        ),
    ],
    ids=["word-count", "phrase-length", "distinct-match-count"],
)
def test_ranking_prioritizes_specificity_and_distinct_matches(
    tmp_path: Path, entries: list[dict], query: str, expected_ids: list[str]
) -> None:
    retriever = KnowledgeRetriever(write_kb(tmp_path, kb(*entries)))

    assert [match.id for match in retriever.retrieve(query)] == expected_ids


@pytest.mark.parametrize(
    ("query", "matches"),
    [
        ("art", True),
        ("The ART!", True),
        ("art-work", True),
        ("partial", False),
        ("artist", False),
        ("cart", False),
        ("art2", False),
        ("2art", False),
    ],
)
def test_keyword_matches_only_at_word_boundaries(
    tmp_path: Path, query: str, matches: bool
) -> None:
    retriever = KnowledgeRetriever(
        write_kb(tmp_path, kb(faq("art", ["art"], ["arte"])))
    )

    assert bool(retriever.retrieve(query)) is matches


def test_multiword_phrase_requires_complete_words(tmp_path: Path) -> None:
    retriever = KnowledgeRetriever(
        write_kb(tmp_path, kb(faq("guide", ["training guide"], ["guía práctica"])))
    )

    assert retriever.retrieve("a TRAINING---GUIDE!")[0].matched_phrases == (
        "training guide",
    )
    assert retriever.retrieve("retraining guides") == []


def test_missing_file_raises_knowledge_base_error(tmp_path: Path) -> None:
    with pytest.raises(KnowledgeBaseError, match="Could not load knowledge base"):
        KnowledgeRetriever(tmp_path / "missing.json")


@pytest.mark.parametrize("content", [b'{"version":', b"\xff"])
def test_malformed_json_or_invalid_utf8_raises_knowledge_base_error(
    tmp_path: Path, content: bytes
) -> None:
    path = tmp_path / "invalid.json"
    path.write_bytes(content)

    with pytest.raises(KnowledgeBaseError, match="Could not load knowledge base"):
        KnowledgeRetriever(path)


@pytest.mark.parametrize(
    "data",
    [
        [],
        {},
        {"version": True, "fictional": True, "faqs": [faq("a", ["a"], ["b"])]},
        {"version": 2, "fictional": True, "faqs": [faq("a", ["a"], ["b"])]},
        {"version": 1, "fictional": False, "faqs": [faq("a", ["a"], ["b"])]},
        {"version": 1, "fictional": True, "faqs": []},
        kb("not an object"),
        kb(faq("duplicate", ["a"], ["b"]), faq("duplicate", ["c"], ["d"])),
        kb(faq("Invalid ID", ["a"], ["b"])),
        kb(
            {
                "keywords": {"en": ["a"], "es": ["b"]},
                "approved_text": {"en": "a", "es": "b"},
            }
        ),
        kb({"id": "a", "approved_text": {"en": "a", "es": "b"}}),
        kb({"id": "a", "keywords": {"en": ["a"], "es": ["b"]}}),
        kb(
            {
                "id": "a",
                "keywords": {"en": ["a"]},
                "approved_text": {"en": "a", "es": "b"},
            }
        ),
        kb(
            {
                "id": "a",
                "keywords": {"en": ["a"], "es": ["b"]},
                "approved_text": {"en": "a"},
            }
        ),
        kb(faq("a", [], ["b"])),
        kb(faq("a", ["!!!"], ["b"])),
        kb(
            {
                "id": "a",
                "keywords": {"en": ["a"], "es": ["b"]},
                "approved_text": {"en": " ", "es": "b"},
            }
        ),
    ],
    ids=[
        "root-not-object",
        "missing-root-fields",
        "boolean-version",
        "unsupported-version",
        "not-fictional",
        "empty-faqs",
        "faq-not-object",
        "duplicate-id",
        "invalid-id",
        "missing-id",
        "missing-keywords",
        "missing-approved-text",
        "missing-es-keywords",
        "missing-es-text",
        "empty-keywords",
        "punctuation-only-keyword",
        "empty-text",
    ],
)
def test_invalid_schema_raises_knowledge_base_error(
    tmp_path: Path, data: object
) -> None:
    with pytest.raises(KnowledgeBaseError, match="Invalid knowledge base"):
        KnowledgeRetriever(write_kb(tmp_path, data))


def test_invalid_retrieval_arguments_are_rejected() -> None:
    retriever = KnowledgeRetriever()
    with pytest.raises(ValueError, match="Unsupported language"):
        retriever.retrieve("training", "fr")
    with pytest.raises(TypeError, match="query must be a string"):
        retriever.retrieve(None)
