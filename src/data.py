"""Document loading and deterministic corpus cleanup."""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
from typing import Sequence


def clean_document(text: str, *, max_chars: int = 0) -> str:
    """Normalize one document while preserving its textual content.

    Args:
        text: Input document.
        max_chars: Optional maximum character count. Truncation occurs at the
            last available space when possible.

    Returns:
        A stripped document with normalized newlines and one trailing newline.
        Empty documents return an empty string.
    """

    value = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    value = re.sub(r"\n{3,}", "\n\n", value)
    if max_chars > 0 and len(value) > max_chars:
        clipped = value[:max_chars]
        value = clipped.rsplit(" ", 1)[0].strip() or clipped.strip()
    return value + "\n" if value else ""


def load_documents(
    paths: Sequence[str | Path],
    *,
    text_field: str = "text",
    max_chars: int = 0,
) -> list[str]:
    """Load text, JSON, or JSONL documents from local files.

    Args:
        paths: Input files. Plain-text files are split on blank lines. JSONL
            expects one object per line. JSON accepts a list of strings or
            objects containing ``text_field``.
        text_field: Object field containing document text.
        max_chars: Optional per-document character limit.

    Returns:
        Cleaned non-empty documents in input order.
    """

    documents: list[str] = []
    for raw_path in paths:
        path = Path(raw_path)
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            records = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            values = [
                record if isinstance(record, str) else record[text_field]
                for record in records
            ]
        elif suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                raise ValueError(f"JSON corpus must contain a list: {path}")
            values = [
                record if isinstance(record, str) else record[text_field]
                for record in payload
            ]
        else:
            text = path.read_text(encoding="utf-8")
            paragraphs = re.split(r"\n\s*\n", text)
            values = (
                text.splitlines()
                if len(paragraphs) == 1 and text.count("\n") >= 2
                else paragraphs
            )
        documents.extend(
            cleaned
            for value in values
            if (cleaned := clean_document(str(value), max_chars=max_chars))
        )
    if len(documents) < 3:
        raise ValueError("at least three non-empty documents are required")
    return documents


def load_huggingface_documents(
    dataset_name: str,
    *,
    split: str,
    text_field: str,
    limit: int,
    max_chars: int = 0,
) -> list[str]:
    """Load documents from Hugging Face ``datasets`` when installed.

    The import is lazy so local-file experiments do not require the optional
    dependency.
    """

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Hugging Face loading requires `pip install -e .[datasets]`"
        ) from exc
    dataset = load_dataset(dataset_name, split=f"{split}[:{limit}]")
    documents = [
        clean_document(str(row[text_field]), max_chars=max_chars)
        for row in dataset
    ]
    return [document for document in documents if document]


def split_documents(
    documents: Sequence[str],
    *,
    train_ratio: float,
    selection_ratio: float,
    seed: int,
) -> tuple[list[str], list[str], list[str]]:
    """Create train-build, train-selection, and validation partitions.

    The selection partition belongs to training data but is withheld from
    coordinate candidate discovery. This lets the builder reject coordinates
    that appear only in the discovery partition without leaking validation
    data into the representation.
    """

    if not 0.5 <= train_ratio < 1.0:
        raise ValueError("train_ratio must be in [0.5, 1.0)")
    if not 0.0 <= selection_ratio < 0.5:
        raise ValueError("selection_ratio must be in [0.0, 0.5)")
    shuffled = list(documents)
    random.Random(seed).shuffle(shuffled)
    train_end = max(2, min(len(shuffled) - 1, int(len(shuffled) * train_ratio)))
    train = shuffled[:train_end]
    validation = shuffled[train_end:]
    selection_count = min(
        max(0, int(len(train) * selection_ratio)),
        max(0, len(train) - 1),
    )
    selection = train[-selection_count:] if selection_count else []
    build = train[:-selection_count] if selection_count else train
    return build, selection, validation
