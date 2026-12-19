# Testing

The project separates deterministic tests from live provider evaluation.

## Offline tests

Run all credential-free tests with:

```bash
uv run pytest -q
```

The suite covers domain validation, extraction schemas, state transitions, lifecycle behavior, localization, persistence, audio adapters, FAQ retrieval and interface behavior.

The current implementation passes **420 automated tests**. Before the historical
complexity reduction, the earlier implementation passed **431 tests**; 11 legacy
evaluation-harness cases were removed as part of that reduction. These counts
refer to different revisions, not failing or missing current tests.

## Static checks

```bash
uv run ruff check .
uv run ruff format --check .
git diff --check
```

## Live evaluation harness

Live evaluations are opt-in, require an OpenAI API key, and may incur provider
costs:

```bash
uv run python -m evaluations --scenario V2-01 --max-api-calls 20
```

The default dataset is `evaluations/dataset-v2.json`. It has a fixed reference date
of **2026-01-15** for reproducible date-validation scenarios. Reports are written
to the ignored `evaluations/output/` directory. The harness attempts to redact
secrets and instruction excerpts, but redaction is not a guarantee of privacy.
Review reports manually before sharing and do not use real candidate data in
scenarios.

Live evaluation is useful for checking model-dependent extraction and response behavior. It does not replace deterministic tests.

### Historical live results

A historical dataset-v2 live run on **2026-12-02** reported **20/20 scenarios
passed**, **124/124 field accuracy**, **76 requests**, and **152,417 tokens**.
These are results from the historical implementation only; the current
implementation has not been evaluated again with live LLM calls. The original raw
reports are not included in this repository, so these metrics cannot be
independently verified from this copy. A small synthetic scenario set does not
establish production accuracy, fairness, or reliability.

## Test policy

- Mock provider calls for regular regression tests.
- Assert candidate state and lifecycle transitions in deterministic code.
- Treat provider extraction and generated wording as probabilistic.
- Keep live evaluation scenarios synthetic and do not infer broader quality from small samples.
