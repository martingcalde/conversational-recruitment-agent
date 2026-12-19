"""Explicit, opt-in CLI for live evaluation."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from dotenv import load_dotenv
from openai import OpenAI

from evaluations.runner import (
    InvalidScenarioError,
    run_evaluation,
    validate_runnable_dataset,
)
from evaluations.schema import load_dataset


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a positive integer") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _nonnegative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a nonnegative integer") from error
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run opt-in live OpenAI evaluations.")
    parser.add_argument(
        "--scenario",
        action="append",
        dest="scenarios",
        help="Scenario ID; repeat to select multiple.",
    )
    parser.add_argument("--runs", type=_positive_int, default=1)
    parser.add_argument("--max-api-calls", type=_nonnegative_int, default=200)
    parser.add_argument(
        "--dataset", type=Path, default=Path(__file__).with_name("dataset-v2.json")
    )
    args = parser.parse_args(argv)
    load_dotenv()
    try:
        dataset = load_dataset(args.dataset)
        validate_runnable_dataset(dataset)
        known_ids = {scenario.id for scenario in dataset.scenarios}
        unknown = set(args.scenarios or ()) - known_ids
        if unknown:
            parser.error("unknown scenario IDs: " + ", ".join(sorted(unknown)))
        model = os.environ.get("OPENAI_MODEL") or "gpt-4.1-mini"
        client = OpenAI(max_retries=0)
        try:
            report = run_evaluation(
                dataset, client, model, args.runs, args.max_api_calls, args.scenarios
            )
        finally:
            client.close()
        output = Path(__file__).parent / "output"
        output.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        destination = output / f"evaluation-{stamp}-{uuid4().hex}.json"
        with destination.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
            file.write("\n")
    except InvalidScenarioError as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        # Provider exception text can contain sensitive request or credential data.
        print(f"Evaluation failed: {type(error).__name__}", file=sys.stderr)
        return 1
    counts = {
        name: sum(result["outcome"] == name for result in report["results"])
        for name in ("passed", "failed", "error", "budget_exhausted", "skipped")
    }
    print("Evaluation: " + ", ".join(f"{key}={value}" for key, value in counts.items()))
    print(
        f"Timestamp: {report['timestamp']} | Model: {report['model']} | "
        f"Dataset: {report['dataset_version']} | Runs: {report['runs']}"
    )
    print(
        f"API calls: {report['budget']['api_calls']}/{report['budget']['max_api_calls']}"
    )
    for name, metric in report["aggregate"].items():
        value = metric["value"]
        formatted = f"{value:.1%}" if value is not None else "unavailable"
        print(f"{name}: {formatted} ({metric['numerator']}/{metric['denominator']})")
    for kind, summary in report["telemetry"]["latency"].items():
        if summary["sample_count"]:
            print(
                f"{kind} latency (s): mean={summary['mean_seconds']:.3f}, "
                f"median={summary['median_seconds']:.3f}, "
                f"p95={summary['p95_seconds']:.3f} (n={summary['sample_count']})"
            )
        else:
            print(f"{kind} latency: unavailable (n=0)")
    print(f"Tokens: {report['telemetry']['usage']}")
    for result in report["results"]:
        print(
            f"{result['scenario_id']} run {result['repetition']}: {result['outcome']}"
        )
        for assertion in result["assertions"]:
            if not assertion["passed"]:
                print(
                    f"  turn {assertion['turn']} {assertion['field']}: "
                    f"expected {assertion['expected']!r}, actual {assertion['actual']!r}"
                )
    print(f"Report: {destination}")
    return 1 if counts["failed"] or counts["error"] or counts["budget_exhausted"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
