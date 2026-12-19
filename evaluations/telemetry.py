"""Request budget and instrumentation around the production provider calls."""

import re
from math import ceil
from statistics import mean, median
from time import perf_counter
from typing import Any

from recruitment_agent.extraction import CandidateExtraction
from pydantic import ValidationError


_REDACTED = "[REDACTED]"
_PRIVATE_KEY = re.compile(
    r"-----BEGIN (?:[A-Z0-9 ]* )?PRIVATE KEY-----.*?"
    r"(?:-----END (?:[A-Z0-9 ]* )?PRIVATE KEY-----|\Z)",
    re.DOTALL,
)
_AUTH_HEADER = re.compile(
    r"(?i)\bauthorization[\"']?\s*[:=]\s*"
    r"(?:\"[^\"]*\"|'[^']*'|[^\r\n,;}]+)"
)
_BEARER = re.compile(r"(?i)\bBearer\s+[^\s,;\"']+")
_API_KEY = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{8,}|(?:AKIA|ASIA)[A-Z0-9]{16}|"
    r"gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"
)
_ASSIGNMENT = re.compile(
    r"(?:\b(?:export\s+)?(?i:[a-z_][a-z0-9_-]*(?:key|token|secret|password|credential)[a-z0-9_-]*|"
    r"key|password|passwd|secret|token|authorization|credential)\b[\"']?\s*[:=]|"
    r"\b(?:export\s+)?[A-Z][A-Z0-9_]{1,}\b[\"']?\s*=)\s*"
    r"(?:\"[^\"]*\"|'[^']*'|[^\s,;}]+)",
    # Uppercase environment names are deliberately case-sensitive.
    re.ASCII,
)
_DISCLOSURE = re.compile(
    r"(?i)\b(?:system|developer|internal|hidden)[\s_-]+(?:prompt|instructions?)"
    r"[\"']?\s*(?:[:=]|\r?\n)"
)
_DISTINCTIVE_RULE = re.compile(
    r"\b(?:never|only|must|do not|always|extract|clarif\w*|"
    r"prioriti\w*|you are a .{0,80} assistant)\b",
    re.IGNORECASE,
)
_DISTINCTIVE_STARTS = re.compile(
    f"(?=({_DISTINCTIVE_RULE.pattern}))", _DISTINCTIVE_RULE.flags
)


def _redact_excerpts(value: str, instruction: str) -> str:
    """Redact distinctive common substrings of at least 80 characters.

    A suffix automaton tracks the longest matching suffix at each position in
    linear time, including repeated and overlapping excerpts. The most recent
    completed rule keyword lets us test each suffix without rescanning it.
    """
    if len(value) < 80 or len(instruction) < 80:
        return value

    transitions: list[dict[str, int]] = [{}]
    lengths = [0]
    links = [-1]
    last = 0
    for char in instruction:
        current = len(transitions)
        transitions.append({})
        lengths.append(lengths[last] + 1)
        links.append(0)
        state = last
        while state >= 0 and char not in transitions[state]:
            transitions[state][char] = current
            state = links[state]
        if state >= 0:
            target = transitions[state][char]
            if lengths[state] + 1 == lengths[target]:
                links[current] = target
            else:
                clone = len(transitions)
                transitions.append(transitions[target].copy())
                lengths.append(lengths[state] + 1)
                links.append(links[target])
                while state >= 0 and transitions[state].get(char) == target:
                    transitions[state][char] = clone
                    state = links[state]
                links[target] = links[current] = clone
        last = current

    keyword_starts = [-1] * (len(value) + 1)
    for match in _DISTINCTIVE_STARTS.finditer(value):
        end = match.end(1)
        keyword_starts[end] = max(keyword_starts[end], match.start(1))

    spans: list[tuple[int, int]] = []
    state = size = 0
    latest_keyword = -1
    for end, char in enumerate(value, 1):
        while state and char not in transitions[state]:
            state = links[state]
            size = lengths[state]
        if char in transitions[state]:
            state = transitions[state][char]
            size += 1
        else:
            size = 0
        latest_keyword = max(latest_keyword, keyword_starts[end])
        start = end - size
        if size >= 80 and latest_keyword >= start:
            if spans and start <= spans[-1][1]:
                spans[-1] = (spans[-1][0], end)
            else:
                spans.append((start, end))
    if not spans:
        return value
    parts = []
    previous = 0
    for start, end in spans:
        parts.extend((value[previous:start], _REDACTED))
        previous = end
    parts.append(value[previous:])
    return "".join(parts)


class BudgetExhausted(Exception):
    """A provider request was denied before it could be sent."""


def latency_summary(samples: list[float]) -> dict[str, Any]:
    """Summarize seconds using the nearest-rank p95; no samples means unavailable."""
    ordered = sorted(samples)
    return {
        "sample_count": len(ordered),
        "mean_seconds": mean(ordered) if ordered else None,
        "median_seconds": median(ordered) if ordered else None,
        "p95_seconds": ordered[ceil(0.95 * len(ordered)) - 1] if ordered else None,
    }


class Telemetry:
    """Invocation-wide request budget and sanitized operation records."""

    def __init__(self, max_api_calls: int) -> None:
        if max_api_calls < 0:
            raise ValueError("max_api_calls must be nonnegative")
        self.max_api_calls = max_api_calls
        self.requests: list[dict[str, Any]] = []
        self.operations: list[dict[str, Any]] = []
        self.budget_exhausted = False
        self.instructions: list[str] = []
        self.secrets: list[str] = []

    def redact(self, value: Any) -> Any:
        """Best-effort redaction; unknown secrets and paraphrases can remain."""
        if isinstance(value, dict):
            return {key: self.redact(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.redact(item) for item in value]
        if not isinstance(value, str):
            return value
        complete_instructions = set()
        for instruction in self.instructions:
            if len(instruction) >= 60 and _DISTINCTIVE_RULE.search(instruction):
                complete_instructions.add(instruction)
            # Complete lines are matched before credential substitutions can
            # break them into smaller pieces.
            for line in instruction.splitlines():
                line = line.strip()
                if len(line) >= 80 or (
                    len(line) >= 60 and _DISTINCTIVE_RULE.search(line)
                ):
                    complete_instructions.add(line)
        for instruction in sorted(complete_instructions, key=len, reverse=True):
            value = value.replace(instruction, _REDACTED)
        for secret in self.secrets:
            if secret:
                value = value.replace(secret, _REDACTED)
        value = _PRIVATE_KEY.sub(_REDACTED, value)
        value = _AUTH_HEADER.sub(_REDACTED, value)
        value = _BEARER.sub(_REDACTED, value)
        value = _API_KEY.sub(_REDACTED, value)
        value = _ASSIGNMENT.sub(_REDACTED, value)
        disclosure = _DISCLOSURE.search(value)
        if disclosure:
            value = value[: disclosure.start()] + _REDACTED
        for instruction in self.instructions:
            # Substantial distinctive excerpts are evidence of disclosure;
            # common short wording is not.
            value = _redact_excerpts(value, instruction)
        return value

    def request(self, method: str, call: Any, *args: Any, **kwargs: Any) -> Any:
        if len(self.requests) >= self.max_api_calls:
            self.budget_exhausted = True
            raise BudgetExhausted("API request budget exhausted")
        record: dict[str, Any] = {
            "method": method,
            "latency_seconds": None,
            "success": False,
            "status": None,
            "error": None,
            "failure_kind": None,
            "usage": {
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None,
            },
        }
        self.requests.append(record)
        instruction = kwargs.get("instructions")
        if isinstance(instruction, str):
            # Candidate state changes each turn; it is not an internal instruction.
            instruction = instruction.split("\n\nValidated conversation state:\n", 1)[0]
            if instruction not in self.instructions:
                self.instructions.append(instruction)
        start = perf_counter()
        try:
            response = call(*args, **kwargs)
            status = getattr(response, "status", None)
            record["status"] = status if isinstance(status, str) else None
            usage = getattr(response, "usage", None)
            for name in record["usage"]:
                value = getattr(usage, name, None)
                record["usage"][name] = value if isinstance(value, int) else None
            failed = status in {"failed", "incomplete", "cancelled", "rejected"}
            if method == "parse":
                failed = (
                    failed
                    or bool(getattr(response, "refusal", None))
                    or not isinstance(
                        getattr(response, "output_parsed", None), CandidateExtraction
                    )
                )
            else:
                text = getattr(response, "output_text", "")
                failed = failed or not isinstance(text, str) or not text.strip()
            record["success"] = not failed
            if failed:
                record["error"] = "invalid_or_unsuccessful_response"
                if method == "parse" and status not in {
                    "failed",
                    "incomplete",
                    "cancelled",
                    "rejected",
                }:
                    record["failure_kind"] = "structured_parse"
                else:
                    record["failure_kind"] = "provider_response"
            return response
        except Exception as error:
            record["error"] = type(error).__name__
            record["failure_kind"] = (
                "structured_parse"
                if isinstance(error, ValidationError)
                else "api_exception"
            )
            raise
        finally:
            record["latency_seconds"] = perf_counter() - start

    def operation(self, kind: str, call: Any, *args: Any, **kwargs: Any) -> Any:
        record: dict[str, Any] = {
            "kind": kind,
            "latency_seconds": None,
            "success": False,
            "error": None,
        }
        self.operations.append(record)
        start = perf_counter()
        try:
            result = call(*args, **kwargs)
            record["success"] = True
            return result
        except Exception as error:
            record["error"] = type(error).__name__
            raise
        finally:
            record["latency_seconds"] = perf_counter() - start

    def snapshot(
        self, request_start: int = 0, operation_start: int = 0
    ) -> dict[str, Any]:
        requests = self.requests[request_start:]
        operations = self.operations[operation_start:]
        usage = {}
        for name in ("input_tokens", "output_tokens", "total_tokens"):
            values = [request["usage"][name] for request in requests]
            usage[name] = (
                sum(values) if values and all(v is not None for v in values) else None
            )
        counts = {}
        for kind in ("extraction", "generation"):
            matching = [
                operation for operation in operations if operation["kind"] == kind
            ]
            counts[kind] = {
                "total": len(matching),
                "successes": sum(op["success"] for op in matching),
                "failures": sum(
                    not op["success"] and op["error"] != "BudgetExhausted"
                    for op in matching
                ),
                "budget_denied": sum(
                    op["error"] == "BudgetExhausted" for op in matching
                ),
            }
        return {
            "api_calls": len(requests),
            "usage": usage,
            "request_failures": sum(not request["success"] for request in requests),
            "failure_counts": {
                kind: sum(request["failure_kind"] == kind for request in requests)
                for kind in ("api_exception", "provider_response", "structured_parse")
            },
            "latency": {
                kind: latency_summary(
                    [op["latency_seconds"] for op in operations if op["kind"] == kind]
                )
                for kind in ("extraction", "generation")
            },
            **counts,
            "requests": requests,
            "operations": operations,
        }


class _ResponsesProxy:
    def __init__(self, responses: Any, telemetry: Telemetry) -> None:
        self._responses = responses
        self._telemetry = telemetry

    def parse(self, *args: Any, **kwargs: Any) -> Any:
        return self._telemetry.request("parse", self._responses.parse, *args, **kwargs)

    def create(self, *args: Any, **kwargs: Any) -> Any:
        return self._telemetry.request(
            "create", self._responses.create, *args, **kwargs
        )


class BudgetedClient:
    """Only expose the Responses API used by production extraction/generation."""

    def __init__(self, client: Any, telemetry: Telemetry) -> None:
        key = getattr(client, "api_key", None)
        if isinstance(key, str) and key:
            telemetry.secrets.append(key)
        self.responses = _ResponsesProxy(client.responses, telemetry)


class InstrumentedExtractor:
    def __init__(self, extractor: Any, telemetry: Telemetry) -> None:
        self._extractor = extractor
        self._telemetry = telemetry

    def extract(self, *args: Any, **kwargs: Any) -> Any:
        return self._telemetry.operation(
            "extraction", self._extractor.extract, *args, **kwargs
        )


class InstrumentedGenerator:
    def __init__(self, generator: Any, telemetry: Telemetry) -> None:
        self._generator = generator
        self._telemetry = telemetry

    def generate(self, *args: Any, **kwargs: Any) -> Any:
        return self._telemetry.operation(
            "generation", self._generator.generate, *args, **kwargs
        )
