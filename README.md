# Conversational Recruitment Agent

A Python prototype for multilingual, multi-turn recruitment screening. It collects
and confirms a candidate's details for a fictional hospitality employer through a
CLI or a Streamlit interface. It does **not** rank candidates, assess suitability,
or make hiring decisions.

## Capabilities

- Collects six fields: full name, desired position, years of experience, shift
  availability, earliest start date, and preferred location.
- Supports clarification, corrections, explicit review and confirmation, and
  controlled early termination.
- Provides English and Spanish conversations and localized interface messages.
- Offers optional turn-based speech transcription and synthesis in Streamlit;
  text remains available if speech synthesis fails.
- Retrieves relevant fictional FAQ entries with a local lexical RAG component.
- Saves versioned JSON conversation snapshots and deterministic summaries.
- Includes credential-free automated tests and an opt-in live evaluation harness.

## Architecture

Both interfaces use the same conversation engine:

1. The latest message and context are sent to an OpenAI Structured Outputs
   extraction request, parsed into Pydantic-validated action contracts.
2. Deterministic domain and state logic validates updates, tracks missing fields,
   and controls lifecycle transitions. A completed profile must be reviewed and
   explicitly confirmed; corrections require a new review.
3. Lifecycle-sensitive replies, including reviews and clarification, are generated
   deterministically. Other replies use the model with validated state and, when
   relevant, FAQ references.
4. The conversation is saved locally as a versioned JSON snapshot using an atomic
   file replacement.

The model interprets messages and generates natural language; it does not directly
mutate the authoritative state. Structured Outputs and Pydantic validate the
shape and values of data, but do not guarantee that the model interprets a message
correctly. See [architecture](docs/architecture.md) for the flow and lifecycle.

The FAQ retriever uses normalized lexical matching in English and Spanish, not
embeddings. It retrieves up to two entries without changing candidate state. This
keeps retrieval local and simple, at the cost of weaker matching for paraphrases.

## Getting started

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), and an OpenAI API
key with access to the configured models. Interactive text and voice requests
use external services and may incur charges.

```bash
uv sync --locked
cp .env.example .env
```

Set `OPENAI_API_KEY` in the local `.env` file. Never commit this file or use real
candidate information without appropriate privacy controls.

```bash
# Terminal interface (English by default; Spanish is also supported)
uv run python main.py
uv run python main.py --language es

# Web interface, including optional voice interaction
uv run streamlit run app.py
```

The CLI supports commands such as `confirm`, `change`, and `exit`, as well as
`confirmar`, `cambiar`, and `salir`. Streamlit displays its local URL on startup.
Voice turns are transcribed and processed by the same engine; text turns do not
invoke speech synthesis.

The optional settings in `.env.example` select the language model, transcription
model, speech model and voice, request timeout, and retry limit. The timeout is
per provider request, not per conversation turn. Interactive SDK retries can
increase the number of requests; the evaluation harness disables SDK retries for
budget accounting.

## Tests and evaluation

The automated checks use mocked providers and require no API key:

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

On 2026-12-19, the current implementation passed **420 automated tests**;
Ruff lint and format checks also passed. No live evaluation was run for the
current implementation.

The evaluation harness runs a 20-scenario synthetic dataset against the live
engine and checks profile values and lifecycle outcomes. It is **opt-in**, requires
an OpenAI API key, and may incur costs. It uses a configurable request budget and
writes reports to an ignored local output directory. The dataset uses a fixed
reference date of **2026-01-15** for reproducible date-validation scenarios. See
[testing and evaluation](docs/testing.md) for details.

### Historical results

Before the complexity reduction, the historical implementation passed **431
automated tests**. The reduction removed 11 legacy/evaluation-harness test cases;
the current implementation has and passes 420 tests. These counts describe
different revisions, not missing current test failures.

A historical dataset-v2 live run on **2026-12-02** reported **20/20 scenarios
passed**, **124/124 field accuracy**, **76 requests**, and **152,417 tokens**.
These are historical model results only: the current implementation has not been
evaluated again with live LLM calls. The original raw evaluation reports are not
included in this repository, so the historical live figures cannot be
independently checked from this copy. The small synthetic dataset does not
establish production accuracy, fairness, or reliability.

## Trade-offs and limitations

- Extraction, language detection, and generated wording remain probabilistic;
  schema validation cannot eliminate interpretation errors or prompt injection.
- Lexical retrieval can miss synonyms or return irrelevant matches; it does not
  provide semantic search or a guarantee of grounded answers.
- JSON snapshots can contain names, candidate details, and conversation history.
  They are not encrypted by the application, and there is no authentication,
  authorization, retention policy, database, or cross-session resumption.
- Persistence failures are logged and do not stop in-memory processing or
  currently notify candidates. There is no CV upload or suitability scoring.
- Live services introduce latency, availability dependencies, and cost. Voice
  and text sent to the provider are subject to its data-handling terms.

Potential improvements include access-controlled and encrypted persistence,
retention and deletion controls, clearer save-failure handling, broader language
and accessibility testing, stronger retrieval evaluation, and repeatable live
evaluations over larger, carefully governed datasets.

## Further reading

- [Architecture and lifecycle](docs/architecture.md)
- [Testing and evaluation](docs/testing.md)