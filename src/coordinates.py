"""Lossless recursive coordinates over model token IDs."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class CoordinateNode:
    """Define one coordinate as an exact pair of lower-level IDs.

    Args:
        token_id: Atomic ID presented to the language model.
        left_id: First child in the reversible expansion.
        right_id: Second child in the reversible expansion.
        layer: One-based recursive layer in which the node was created.
        frequency: Builder count. The minimum builder counts adjacent pairs,
            including overlapping occurrences, before reparsing the batch.
    """

    token_id: int
    left_id: int
    right_id: int
    layer: int
    frequency: int


class CoordinateUniverse:
    """Encode and decode recursively folded model-token sequences.

    Base IDs remain unchanged. The original encoder applies greedy layers.
    The optional minimum encoder finds a shortest path over all expansions.
    Both use the same recursive decoder and semantic initialization.

    Args:
        base_vocab_size: Number of IDs owned by the underlying tokenizer.
        layers: Ordered coordinate layers. Child IDs must belong to the base
            vocabulary or an earlier layer.
    """

    FORMAT_VERSION = 1
    MINIMUM_VERSION = 2

    def __init__(
        self,
        base_vocab_size: int,
        layers: Sequence[Sequence[CoordinateNode]],
        *,
        minimum: bool = False,
    ) -> None:
        if base_vocab_size < 1:
            raise ValueError("base_vocab_size must be positive")
        self.base_vocab_size = base_vocab_size
        self.layers = tuple(tuple(layer) for layer in layers)
        self._nodes = {
            node.token_id: node
            for layer in self.layers
            for node in layer
        }
        self._replacements = tuple(
            {(node.left_id, node.right_id): node.token_id for node in layer}
            for layer in self.layers
        )
        self._validate()
        self.minimum = minimum
        if minimum:
            from .minimum import PhraseIndex

            self._index = PhraseIndex(base_vocab_size)
            for node in self.nodes:
                self._index.add(node)

    @property
    def nodes(self) -> tuple[CoordinateNode, ...]:
        """Return all coordinate nodes in layer and ID order."""

        return tuple(node for layer in self.layers for node in layer)

    @property
    def vocab_size(self) -> int:
        """Return the vocabulary size required by a coordinate model."""

        return self.base_vocab_size + len(self._nodes)

    def encode(self, ids: Sequence[int]) -> list[int]:
        """Fold a BPE ID sequence through every coordinate layer.

        Args:
            ids: Base tokenizer IDs.

        Returns:
            A shorter model-visible coordinate sequence when selected pairs
            occur. IDs without a matching pair pass through unchanged.
        """

        if self.minimum:
            return self._index.encode(ids)
        current = list(ids)
        for replacements in self._replacements:
            current = self._apply_layer(current, replacements)
        return current

    def decode(self, ids: Sequence[int]) -> list[int]:
        """Expand coordinate IDs recursively into exact base tokenizer IDs."""

        output: list[int] = []
        for token_id in ids:
            self._expand(token_id, output)
        return output

    def expansion(self, token_id: int) -> tuple[int, ...]:
        """Return the complete base-ID expansion of one model token."""

        output: list[int] = []
        self._expand(token_id, output)
        return tuple(output)

    def save(self, path: str | Path) -> None:
        """Serialize the complete reversible universe as JSON."""

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": self.MINIMUM_VERSION if self.minimum else self.FORMAT_VERSION,
            "base_vocab_size": self.base_vocab_size,
            "layers": [
                [
                    {
                        "token_id": node.token_id,
                        "left_id": node.left_id,
                        "right_id": node.right_id,
                        "layer": node.layer,
                        "frequency": node.frequency,
                    }
                    for node in layer
                ]
                for layer in self.layers
            ],
        }
        destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CoordinateUniverse":
        """Load a universe serialized by :meth:`save`."""

        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format_version") not in (cls.FORMAT_VERSION, cls.MINIMUM_VERSION):
            raise ValueError("unsupported coordinate universe format")
        layers = [
            [CoordinateNode(**item) for item in layer]
            for layer in payload["layers"]
        ]
        return cls(payload["base_vocab_size"], layers, minimum=payload["format_version"] == cls.MINIMUM_VERSION)

    @staticmethod
    def _apply_layer(
        ids: Sequence[int],
        replacements: dict[tuple[int, int], int],
    ) -> list[int]:
        output: list[int] = []
        index = 0
        while index < len(ids):
            if index + 1 < len(ids):
                replacement = replacements.get((ids[index], ids[index + 1]))
                if replacement is not None:
                    output.append(replacement)
                    index += 2
                    continue
            output.append(ids[index])
            index += 1
        return output

    def _expand(self, token_id: int, output: list[int]) -> None:
        node = self._nodes.get(token_id)
        if node is None:
            if not 0 <= token_id < self.base_vocab_size:
                raise ValueError(f"unknown coordinate token ID {token_id}")
            output.append(token_id)
            return
        self._expand(node.left_id, output)
        self._expand(node.right_id, output)

    def _validate(self) -> None:
        expected_id = self.base_vocab_size
        for layer_index, layer in enumerate(self.layers, start=1):
            layer_start = expected_id
            for node in layer:
                if node.token_id != expected_id:
                    raise ValueError("coordinate IDs must be contiguous")
                if node.layer != layer_index:
                    raise ValueError("node layer does not match layer position")
                if not (0 <= node.left_id < layer_start and 0 <= node.right_id < layer_start):
                    raise ValueError("coordinate children must come from earlier layers")
                expected_id += 1


class UniverseBuilder:
    """Build a memory-bounded recursive coordinate universe.

    Candidate discovery counts adjacent pairs only. After selecting a layer,
    the corpus is folded and the next pass counts pairs of the newly produced
    symbols. This is the recursive level operation from the original research,
    but it avoids materializing every possible n-gram.

    Args:
        layers: Maximum number of recursive fold passes.
        nodes_per_layer: Maximum number of pair coordinates accepted per pass.
        min_count: Minimum build-corpus pair frequency.
        selection_min_count: Minimum frequency on an independent selection
            split. Set to zero to select entirely by build frequency.
    """

    def __init__(
        self,
        *,
        layers: int = 2,
        nodes_per_layer: int = 8_192,
        min_count: int = 3,
        selection_min_count: int = 1,
    ) -> None:
        if layers < 1 or nodes_per_layer < 1:
            raise ValueError("layers and nodes_per_layer must be positive")
        if min_count < 2 or selection_min_count < 0:
            raise ValueError("invalid coordinate frequency thresholds")
        self.layer_count = layers
        self.nodes_per_layer = nodes_per_layer
        self.min_count = min_count
        self.selection_min_count = selection_min_count

    def fit(
        self,
        build_documents: Sequence[Sequence[int]],
        *,
        base_vocab_size: int,
        forbidden_ids: Iterable[int] = (),
        selection_documents: Sequence[Sequence[int]] = (),
    ) -> CoordinateUniverse:
        """Learn recursive pair folds from tokenized training documents.

        Args:
            build_documents: Documents used to discover and count candidates.
            base_vocab_size: Vocabulary size of the underlying BPE tokenizer.
            forbidden_ids: IDs that may not participate in coordinates, usually
                BOS and EOS so generation stopping remains explicit.
            selection_documents: Independent training documents used to reject
                candidates that do not recur outside the discovery split.

        Returns:
            A deterministic, exact, layered coordinate universe.
        """

        forbidden = set(forbidden_ids)
        build_current = [list(document) for document in build_documents]
        selection_current = [list(document) for document in selection_documents]
        layers: list[list[CoordinateNode]] = []
        next_id = base_vocab_size

        for layer_number in range(1, self.layer_count + 1):
            build_counts = self._pair_counts(build_current, forbidden)
            selection_counts = (
                self._pair_counts(selection_current, forbidden)
                if selection_current
                else Counter()
            )
            candidates: list[tuple[int, int, tuple[int, int]]] = []
            for pair, build_count in build_counts.items():
                if build_count < self.min_count:
                    continue
                selected_count = selection_counts[pair] if selection_current else build_count
                if selected_count < self.selection_min_count:
                    continue
                score = build_count + selected_count
                candidates.append((score, build_count, pair))

            candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
            chosen = candidates[: self.nodes_per_layer]
            if not chosen:
                break

            nodes = [
                CoordinateNode(
                    token_id=next_id + index,
                    left_id=pair[0],
                    right_id=pair[1],
                    layer=layer_number,
                    frequency=build_count,
                )
                for index, (_, build_count, pair) in enumerate(chosen)
            ]
            replacements = {
                (node.left_id, node.right_id): node.token_id
                for node in nodes
            }
            build_current = [
                CoordinateUniverse._apply_layer(document, replacements)
                for document in build_current
            ]
            selection_current = [
                CoordinateUniverse._apply_layer(document, replacements)
                for document in selection_current
            ]
            layers.append(nodes)
            next_id += len(nodes)

        return CoordinateUniverse(base_vocab_size, layers)

    @staticmethod
    def _pair_counts(
        documents: Sequence[Sequence[int]],
        forbidden_ids: set[int],
    ) -> Counter[tuple[int, int]]:
        counts: Counter[tuple[int, int]] = Counter()
        for document in documents:
            for left_id, right_id in zip(document, document[1:]):
                if left_id in forbidden_ids or right_id in forbidden_ids:
                    continue
                counts[(left_id, right_id)] += 1
        return counts
