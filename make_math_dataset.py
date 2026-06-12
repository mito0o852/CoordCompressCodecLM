"""Generate a synthetic arithmetic corpus for coordinate-LM experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
from typing import Iterable


TRAIN_TEMPLATES = [
    "What is {a} {symbol} {b}?",
    "Compute exactly: {a} {symbol} {b}.",
    "Return only the integer: {a} {symbol} {b}.",
    "A counter starts at {a} and changes by {signed_b}. What is the final value?",
    "Solve the arithmetic expression {a} {symbol} {b}.",
    "In exact arithmetic, calculate {a} {word} {b}.",
]

HELDOUT_STYLE_TEMPLATES = [
    "A warehouse had {a} boxes and changed by {signed_b}. How many boxes now?",
    "Solve this arithmetic problem and give only the number: {a} {symbol} {b} =",
    "The value begins at {a}. Apply {signed_b}. What value remains?",
]


def operation_name(op: str) -> str:
    """Return a stable text label for an arithmetic operation."""

    return {
        "+": "addition",
        "-": "subtraction",
        "*": "multiplication",
        "/": "division",
    }[op]


def operation_word(op: str) -> str:
    """Return the word form used in prompt templates."""

    return {
        "+": "plus",
        "-": "minus",
        "*": "times",
        "/": "divided by",
    }[op]


def answer_for(a: int, b: int, op: str) -> int:
    """Compute the exact integer answer for one generated problem."""

    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return a // b
    raise ValueError(f"unknown operation: {op}")


def sample_problem(
    rng: random.Random,
    *,
    max_value: int,
    max_factor: int,
    operations: tuple[str, ...],
    allow_negative: bool,
) -> tuple[int, int, str, int]:
    """Sample one arithmetic problem with an integer result."""

    op = rng.choice(operations)
    if op in {"+", "-"}:
        a = rng.randint(0, max_value)
        b = rng.randint(0, max_value)
        answer = answer_for(a, b, op)
        if op == "-" and not allow_negative and answer < 0:
            a, b = max(a, b), min(a, b)
            answer = answer_for(a, b, op)
        return a, b, op, answer
    if op == "*":
        a = rng.randint(0, max_factor)
        b = rng.randint(0, max_factor)
        return a, b, op, answer_for(a, b, op)
    if op == "/":
        b = rng.randint(1, max_factor)
        answer = rng.randint(0, max_factor)
        a = answer * b
        return a, b, op, answer
    raise ValueError(f"unknown operation: {op}")


def render_prompt(template: str, a: int, b: int, op: str) -> str:
    """Fill one arithmetic prompt template."""

    signed_b = f"+{b}" if op == "+" else f"-{b}" if op == "-" else f"{op}{b}"
    return template.format(
        a=a,
        b=b,
        symbol=op,
        word=operation_word(op),
        signed_b=signed_b,
    )


def render_record(prompt: str, a: int, b: int, op: str, answer: int) -> str:
    """Render the model-facing training text for one arithmetic item."""

    return (
        "<record>\n"
        "<domain> arithmetic\n"
        "<task> solve\n"
        f"<operation> {operation_name(op)}\n"
        f"<a> {a}\n"
        f"<b> {b}\n"
        f"<prompt> {prompt}\n"
        f"<scratch> {a} {op} {b} = {answer}\n"
        f"<final> {answer}\n"
        "</record>"
    )


def generate_rows(
    *,
    count: int,
    seed: int,
    max_value: int,
    max_factor: int,
    operations: tuple[str, ...],
    allow_negative: bool,
    heldout_style_fraction: float,
) -> list[dict[str, object]]:
    """Generate deterministic synthetic arithmetic examples."""

    rng = random.Random(seed)
    rows: list[dict[str, object]] = []
    seen: set[tuple[int, int, str, str]] = set()
    attempts = 0
    while len(rows) < count and attempts < count * 100:
        attempts += 1
        a, b, op, answer = sample_problem(
            rng,
            max_value=max_value,
            max_factor=max_factor,
            operations=operations,
            allow_negative=allow_negative,
        )
        templates = (
            HELDOUT_STYLE_TEMPLATES
            if rng.random() < heldout_style_fraction
            else TRAIN_TEMPLATES
        )
        template = rng.choice(templates)
        key = (a, b, op, template)
        if key in seen:
            continue
        seen.add(key)
        prompt = render_prompt(template, a, b, op)
        rows.append(
            {
                "prompt": prompt,
                "answer": answer,
                "a": a,
                "b": b,
                "op": op,
                "operation": operation_name(op),
                "template": template,
                "text": render_record(prompt, a, b, op, answer),
            }
        )
    if len(rows) != count:
        raise RuntimeError(f"generated only {len(rows):,} of {count:,} rows")
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, object]]) -> None:
    """Write rows as UTF-8 JSONL."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    """Generate a JSONL corpus suitable for ``prepare.py``."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/math_synthetic/math_20000.jsonl"))
    parser.add_argument("--count", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-value", type=int, default=999)
    parser.add_argument("--max-factor", type=int, default=99)
    parser.add_argument("--operations", nargs="+", default=["+", "-", "*", "/"])
    parser.add_argument("--allow-negative", action="store_true")
    parser.add_argument("--heldout-style-fraction", type=float, default=0.2)
    args = parser.parse_args()

    operations = tuple(args.operations)
    unknown = set(operations) - {"+", "-", "*", "/"}
    if unknown:
        raise ValueError(f"unsupported operations: {sorted(unknown)}")
    if not 0.0 <= args.heldout_style_fraction <= 1.0:
        raise ValueError("heldout-style-fraction must be between 0 and 1")

    rows = generate_rows(
        count=args.count,
        seed=args.seed,
        max_value=args.max_value,
        max_factor=args.max_factor,
        operations=operations,
        allow_negative=args.allow_negative,
        heldout_style_fraction=args.heldout_style_fraction,
    )
    write_jsonl(args.output, rows)
    bytes_written = args.output.stat().st_size
    print(f"wrote {len(rows):,} rows to {args.output}")
    print(f"size: {bytes_written / 1_000_000:.2f} MB")
    print(f"first prompt: {rows[0]['prompt']}")


if __name__ == "__main__":
    main()

