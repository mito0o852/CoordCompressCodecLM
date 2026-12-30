"""Prepare and load paired baseline/coordinate training corpora."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

from .coordinates import CoordinateUniverse, UniverseBuilder
from .minimum import MinimumBuilder
from .streams import read_ids, write_ids
from .tokenizer import TextTokenizer


@dataclass(frozen=True)
class PreparationReport:
    """Summary of a frozen paired corpus artifact.

    Args:
        documents: Total number of source documents.
        train_documents: Documents available to model training.
        validation_documents: Held-out validation documents.
        validation_bytes: Original UTF-8 bytes represented by validation data.
        baseline_train_tokens: Baseline BPE tokens in the training stream.
        coordinate_train_tokens: Coordinate tokens in the training stream.
        baseline_validation_tokens: Baseline BPE validation tokens.
        coordinate_validation_tokens: Coordinate validation tokens.
        coordinate_ratio: Coordinate validation tokens divided by baseline
            validation tokens.
        coordinate_saving_percent: Percentage reduction in validation tokens.
        exact_roundtrip: Whether every training and validation document decoded
            back to its exact BPE ID sequence and text.
    """

    documents: int
    train_documents: int
    validation_documents: int
    validation_bytes: int
    baseline_train_tokens: int
    coordinate_train_tokens: int
    baseline_validation_tokens: int
    coordinate_validation_tokens: int
    coordinate_ratio: float
    coordinate_saving_percent: float
    exact_roundtrip: bool


class PreparedCorpus:
    """Read a portable corpus artifact produced by :class:`CorpusPreparer`.

    Args:
        directory: Artifact directory containing metadata, tokenizer, universe,
            and compact uint32 token streams.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.metadata: dict[str, Any] = json.loads(
            (self.directory / "metadata.json").read_text(encoding="utf-8")
        )
        self.tokenizer = TextTokenizer.load(self.directory / "tokenizer.json")
        self.universe = CoordinateUniverse.load(self.directory / "universe.json")

    @property
    def report(self) -> PreparationReport:
        """Return the persisted corpus preparation report."""

        return PreparationReport(**self.metadata["report"])

    def stream(self, representation: str, split: str) -> list[int]:
        """Load one prepared token stream.

        Args:
            representation: ``baseline`` or ``coordinate``.
            split: ``train`` or ``validation``.

        Returns:
            A list of model token IDs.
        """

        if representation not in {"baseline", "coordinate"}:
            raise ValueError("unknown representation")
        if split not in {"train", "validation"}:
            raise ValueError("unknown split")
        return read_ids(self.directory / f"{representation}_{split}.ids")

    def encode_prompt(self, text: str, representation: str) -> list[int]:
        """Encode a human prompt for a baseline or coordinate checkpoint."""

        baseline = [self.tokenizer.bos_id, *self.tokenizer.encode(text, boundaries=False)]
        if representation == "baseline":
            return baseline
        if representation == "coordinate":
            return self.universe.encode(baseline)
        raise ValueError("unknown representation")

    def decode(self, ids: Sequence[int], representation: str) -> str:
        """Decode model IDs into human-readable text."""

        baseline = (
            list(ids)
            if representation == "baseline"
            else self.universe.decode(ids)
        )
        return self.tokenizer.decode(baseline)


class CorpusPreparer:
    """Build a reusable paired corpus from one shared text tokenizer.

    Args:
        base_vocab_size: Requested byte-level BPE vocabulary size.
        bpe_min_frequency: Minimum pair frequency for BPE training.
        coordinate_layers: Number of recursive coordinate passes.
        nodes_per_layer: Maximum coordinates selected in each pass.
        coordinate_min_count: Minimum discovery-partition pair frequency.
        selection_min_count: Minimum independent selection-partition frequency.
        minimum_nodes: Enable minimum-token parsing with this total node cap.
            The greedy layer count and per-layer cap then have no effect.
        preserve_lines: Prevent minimum-mode phrases from crossing newlines.
    """

    def __init__(
        self,
        *,
        base_vocab_size: int = 4_096,
        bpe_min_frequency: int = 2,
        coordinate_layers: int = 2,
        nodes_per_layer: int = 8_192,
        coordinate_min_count: int = 3,
        selection_min_count: int = 1,
        minimum_nodes: int | None = None,
        preserve_lines: bool = False,
    ) -> None:
        self.base_vocab_size = base_vocab_size
        self.bpe_min_frequency = bpe_min_frequency
        if preserve_lines and minimum_nodes is None:
            raise ValueError("preserve_lines requires minimum_nodes")
        self.preserve_lines = preserve_lines
        if minimum_nodes is not None:
            self.builder = MinimumBuilder(
                max_nodes=minimum_nodes,
                min_count=coordinate_min_count,
                selection_min_count=selection_min_count,
            )
        else:
            self.builder = UniverseBuilder(
                layers=coordinate_layers,
                nodes_per_layer=nodes_per_layer,
                min_count=coordinate_min_count,
                selection_min_count=selection_min_count,
            )

    def prepare(
        self,
        *,
        build_documents: Sequence[str],
        selection_documents: Sequence[str],
        validation_documents: Sequence[str],
        output_dir: str | Path,
        source: dict[str, Any] | None = None,
    ) -> PreparationReport:
        """Create tokenizer, universe, streams, and metadata artifacts.

        Args:
            build_documents: Training documents used for tokenizer and
                coordinate candidate discovery.
            selection_documents: Training documents used only to validate
                coordinate recurrence.
            validation_documents: Final held-out documents.
            output_dir: Destination artifact directory.
            source: Optional provenance metadata for the corpus.

        Returns:
            Token reduction and exact-roundtrip measurements.
        """

        if not build_documents or not validation_documents:
            raise ValueError("build and validation documents cannot be empty")
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)

        training_documents = [*build_documents, *selection_documents]
        tokenizer = TextTokenizer.train(
            training_documents,
            vocab_size=self.base_vocab_size,
            min_frequency=self.bpe_min_frequency,
        )
        build_ids = [tokenizer.encode(document) for document in build_documents]
        selection_ids = [
            tokenizer.encode(document)
            for document in selection_documents
        ]
        validation_ids = [
            tokenizer.encode(document)
            for document in validation_documents
        ]
        extra = {}
        if self.preserve_lines:
            extra["stop_after_ids"] = {
                token for token in range(tokenizer.vocab_size)
                if "\n" in tokenizer.decode([token])
            }
        universe = self.builder.fit(
            build_ids,
            base_vocab_size=tokenizer.vocab_size,
            forbidden_ids={tokenizer.bos_id, tokenizer.eos_id},
            selection_documents=selection_ids,
            **extra,
        )

        baseline_train_documents = [*build_ids, *selection_ids]
        coordinate_train_documents = [
            universe.encode(document)
            for document in baseline_train_documents
        ]
        coordinate_validation_documents = [
            universe.encode(document)
            for document in validation_ids
        ]
        for texts, originals, folded in (
            (training_documents, baseline_train_documents, coordinate_train_documents),
            (validation_documents, validation_ids, coordinate_validation_documents),
        ):
            for text, original, encoded in zip(texts, originals, folded, strict=True):
                restored = universe.decode(encoded)
                if restored != original or tokenizer.decode(restored) != text:
                    raise RuntimeError("coordinate corpus failed exact roundtrip validation")

        baseline_train = _flatten(baseline_train_documents)
        baseline_validation = _flatten(validation_ids)
        coordinate_train = _flatten(coordinate_train_documents)
        coordinate_validation = _flatten(coordinate_validation_documents)
        validation_bytes = sum(
            len(document.encode("utf-8"))
            for document in validation_documents
        )
        ratio = len(coordinate_validation) / max(1, len(baseline_validation))
        report = PreparationReport(
            documents=len(training_documents) + len(validation_documents),
            train_documents=len(training_documents),
            validation_documents=len(validation_documents),
            validation_bytes=validation_bytes,
            baseline_train_tokens=len(baseline_train),
            coordinate_train_tokens=len(coordinate_train),
            baseline_validation_tokens=len(baseline_validation),
            coordinate_validation_tokens=len(coordinate_validation),
            coordinate_ratio=ratio,
            coordinate_saving_percent=(1.0 - ratio) * 100.0,
            exact_roundtrip=True,
        )

        tokenizer.save(output / "tokenizer.json")
        universe.save(output / "universe.json")
        write_ids(output / "baseline_train.ids", baseline_train)
        write_ids(output / "baseline_validation.ids", baseline_validation)
        write_ids(output / "coordinate_train.ids", coordinate_train)
        write_ids(output / "coordinate_validation.ids", coordinate_validation)
        (output / "validation_samples.json").write_text(
            json.dumps(list(validation_documents[:10]), indent=2),
            encoding="utf-8",
        )
        metadata = {
            "format_version": 1,
            "source": source or {},
            "tokenizer": {
                "type": "byte-level-bpe",
                "vocab_size": tokenizer.vocab_size,
                "bos_id": tokenizer.bos_id,
                "eos_id": tokenizer.eos_id,
            },
            "coordinates": {
                "layers": len(universe.layers),
                "nodes": len(universe.nodes),
                "vocab_size": universe.vocab_size,
                **({"parser": "minimum", "preserve_lines": self.preserve_lines} if universe.minimum else {}),
            },
            "report": report.__dict__,
        }
        (output / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        return report


def _flatten(documents: Sequence[Sequence[int]]) -> list[int]:
    output: list[int] = []
    for document in documents:
        output.extend(document)
    return output
