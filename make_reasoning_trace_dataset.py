"""Generate synthetic reasoning traces for coordinate-LM experiments.

The corpus is designed for one narrow question: can recursive coordinate
tokens shorten a model's internal reasoning stream while preserving exact
decodability back to ordinary text?

Each generated row contains a problem, a step-by-step trace, a final answer,
and a model-facing ``text`` field suitable for ``prepare.py``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Iterable


@dataclass(frozen=True)
class ReasoningItem:
    """One synthetic reasoning problem before JSON serialization.

    Args:
        domain: Stable category label used in the rendered record.
        problem: User-facing math question.
        trace: Step-by-step reasoning text.
        final_answer: Exact answer string expected at ``<final>``.
        metadata: Small structured values that make later analysis easier.
    """

    domain: str
    problem: str
    trace: str
    final_answer: str
    metadata: dict[str, int | str]


def render_record(item: ReasoningItem) -> str:
    """Render one item as the text consumed by the LM corpus preparer.

    Args:
        item: Reasoning example to render.

    Returns:
        A tagged text record with an explicit reasoning trace and final answer.
        The tags make decoding and evaluation deterministic.
    """

    return (
        "<record>\n"
        f"<domain> {item.domain}\n"
        "<task> compressed_reasoning_trace\n"
        f"<problem> {item.problem}\n"
        "<trace>\n"
        f"{item.trace}\n"
        f"<final> {item.final_answer}\n"
        "</record>"
    )


def addition_decomposition(rng: random.Random, max_value: int) -> ReasoningItem:
    """Create a two-number addition problem with decomposed-place reasoning."""

    a = rng.randint(10, max_value)
    b = rng.randint(10, max_value)
    a_tens, a_ones = divmod(a, 10)
    b_tens, b_ones = divmod(b, 10)
    tens_sum = (a_tens + b_tens) * 10
    ones_sum = a_ones + b_ones
    answer = a + b
    problem = f"Compute {a} + {b} and explain the steps."
    trace = (
        f"Break {a} into {a_tens * 10} and {a_ones}.\n"
        f"Break {b} into {b_tens * 10} and {b_ones}.\n"
        f"Add the tens: {a_tens * 10} + {b_tens * 10} = {tens_sum}.\n"
        f"Add the ones: {a_ones} + {b_ones} = {ones_sum}.\n"
        f"Combine the parts: {tens_sum} + {ones_sum} = {answer}."
    )
    return ReasoningItem(
        domain="synthetic_arithmetic",
        problem=problem,
        trace=trace,
        final_answer=str(answer),
        metadata={"kind": "addition_decomposition", "a": a, "b": b},
    )


def subtraction_decomposition(rng: random.Random, max_value: int) -> ReasoningItem:
    """Create a subtraction problem with borrow-aware reasoning."""

    a = rng.randint(20, max_value)
    b = rng.randint(10, a)
    answer = a - b
    problem = f"Compute {a} - {b} and explain the steps."
    if a % 10 >= b % 10:
        ones = (a % 10) - (b % 10)
        tens = (a // 10 - b // 10) * 10
        trace = (
            f"Subtract the ones: {a % 10} - {b % 10} = {ones}.\n"
            f"Subtract the tens: {(a // 10) * 10} - {(b // 10) * 10} = {tens}.\n"
            f"Combine the parts: {tens} + {ones} = {answer}."
        )
    else:
        borrowed = a - 10
        ones = (a % 10 + 10) - (b % 10)
        tens = (borrowed // 10 - b // 10) * 10
        trace = (
            f"The ones need a borrow because {a % 10} is less than {b % 10}.\n"
            f"Borrow one ten: the ones become {a % 10 + 10}.\n"
            f"Subtract the ones: {a % 10 + 10} - {b % 10} = {ones}.\n"
            f"Subtract the remaining tens: {(borrowed // 10) * 10} - {(b // 10) * 10} = {tens}.\n"
            f"Combine the parts: {tens} + {ones} = {answer}."
        )
    return ReasoningItem(
        domain="synthetic_arithmetic",
        problem=problem,
        trace=trace,
        final_answer=str(answer),
        metadata={"kind": "subtraction_decomposition", "a": a, "b": b},
    )


def multiplication_decomposition(rng: random.Random, max_factor: int) -> ReasoningItem:
    """Create a multiplication problem with distributive reasoning."""

    a = rng.randint(11, max_factor)
    b = rng.randint(2, 12)
    tens, ones = divmod(a, 10)
    partial_tens = tens * 10 * b
    partial_ones = ones * b
    answer = a * b
    problem = f"Compute {a} times {b} and explain the steps."
    trace = (
        f"Break {a} into {tens * 10} and {ones}.\n"
        f"Multiply the tens part: {tens * 10} * {b} = {partial_tens}.\n"
        f"Multiply the ones part: {ones} * {b} = {partial_ones}.\n"
        f"Add the partial products: {partial_tens} + {partial_ones} = {answer}."
    )
    return ReasoningItem(
        domain="synthetic_arithmetic",
        problem=problem,
        trace=trace,
        final_answer=str(answer),
        metadata={"kind": "multiplication_decomposition", "a": a, "b": b},
    )


def word_problem(rng: random.Random, max_value: int) -> ReasoningItem:
    """Create a compact word problem with a causal reasoning trace."""

    start = rng.randint(5, max_value)
    gained = rng.randint(1, max_value // 3)
    lost = rng.randint(1, min(start + gained, max_value // 3))
    after_gain = start + gained
    answer = after_gain - lost
    object_name = rng.choice(["stickers", "marbles", "cards", "shells"])
    person = rng.choice(["Mina", "Omar", "Lina", "Sam"])
    problem = (
        f"{person} has {start} {object_name}, gets {gained} more, "
        f"and gives away {lost}. How many {object_name} remain?"
    )
    trace = (
        f"Start with {start} {object_name}.\n"
        f"Add the gained amount: {start} + {gained} = {after_gain}.\n"
        f"Subtract the amount given away: {after_gain} - {lost} = {answer}.\n"
        f"So {person} has {answer} {object_name} remaining."
    )
    return ReasoningItem(
        domain="synthetic_word_arithmetic",
        problem=problem,
        trace=trace,
        final_answer=str(answer),
        metadata={
            "kind": "word_problem",
            "start": start,
            "gained": gained,
            "lost": lost,
        },
    )


GENERATORS = [
    addition_decomposition,
    subtraction_decomposition,
    multiplication_decomposition,
    word_problem,
]


def generate_rows(
    *,
    count: int,
    seed: int,
    max_value: int,
    max_factor: int,
) -> list[dict[str, object]]:
    """Generate deterministic synthetic reasoning rows.

    Args:
        count: Number of rows to generate.
        seed: Random seed.
        max_value: Largest value used in addition, subtraction, and word tasks.
        max_factor: Largest multi-digit factor used in multiplication tasks.

    Returns:
        JSON-serializable rows with ``text`` as the training document.
    """

    rng = random.Random(seed)
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    attempts = 0
    while len(rows) < count and attempts < count * 100:
        attempts += 1
        generator = rng.choice(GENERATORS)
        if generator is multiplication_decomposition:
            item = generator(rng, max_factor)
        else:
            item = generator(rng, max_value)
        if item.problem in seen:
            continue
        seen.add(item.problem)
        rows.append(
            {
                "problem": item.problem,
                "trace": item.trace,
                "final_answer": item.final_answer,
                "domain": item.domain,
                "metadata": item.metadata,
                "text": render_record(item),
            }
        )
    if len(rows) != count:
        raise RuntimeError(f"generated only {len(rows):,} of {count:,} rows")
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict[str, object]]) -> None:
    """Write rows as UTF-8 JSONL.

    Args:
        path: Destination file.
        rows: JSON-serializable records to write.
    """

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    """CLI entry point for generating a reasoning-trace corpus."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/reasoning_traces/reasoning_traces_20000.jsonl"),
    )
    parser.add_argument("--count", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=52)
    parser.add_argument("--max-value", type=int, default=999)
    parser.add_argument("--max-factor", type=int, default=99)
    args = parser.parse_args()

    rows = generate_rows(
        count=args.count,
        seed=args.seed,
        max_value=args.max_value,
        max_factor=args.max_factor,
    )
    write_jsonl(args.output, rows)
    bytes_written = args.output.stat().st_size
    print(f"wrote {len(rows):,} rows to {args.output}")
    print(f"size: {bytes_written / 1_000_000:.2f} MB")
    print(f"first problem: {rows[0]['problem']}")
    print("first rendered record:")
    print(rows[0]["text"])


if __name__ == "__main__":
    main()
