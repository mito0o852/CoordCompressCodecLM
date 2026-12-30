"""Metrics that compare compressed and ordinary language-model streams."""

from __future__ import annotations

from collections import Counter
import math
from typing import Sequence


def bits_per_original_byte(
    nats_per_token: float,
    target_tokens: int,
    original_bytes: int,
) -> float:
    """Convert token cross-entropy into bits per original UTF-8 byte.

    This score combines sequence length and prediction difficulty for the
    chosen tokenization. It does not sum over alternative tokenizations or
    charge for model weights, a tokenizer or a serialized stream.

    ``BPB = nats/token * target tokens / original bytes / ln(2)``.
    """

    if original_bytes <= 0:
        raise ValueError("original_bytes must be positive")
    return nats_per_token * target_tokens / original_bytes / math.log(2)


def token_reduction(before: int, after: int) -> tuple[float, float]:
    """Return ``(ratio, saving_percent)`` for two token counts."""

    if before <= 0:
        raise ValueError("before token count must be positive")
    ratio = after / before
    return ratio, (1.0 - ratio) * 100.0


def repeated_ngram_ratio(text: str, *, order: int = 2) -> float:
    """Measure repeated word n-grams in generated decoded text."""

    words = text.split()
    if len(words) < order:
        return 0.0
    ngrams = [
        tuple(words[index : index + order])
        for index in range(len(words) - order + 1)
    ]
    counts = Counter(ngrams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(ngrams)
