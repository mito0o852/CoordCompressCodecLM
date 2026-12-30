"""Recursive pair discovery with minimum-token reparsing after each batch."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

from .coordinates import CoordinateNode, CoordinateUniverse


class PhraseIndex:
    """A trie of fully expanded coordinates, keyed by original base IDs."""

    def __init__(self, base_vocab_size: int) -> None:
        self.base = base_vocab_size
        self.expansions = [(token,) for token in range(base_vocab_size)]
        self.trie: dict = {}

    def add(self, node: CoordinateNode) -> None:
        phrase = self.expansions[node.left_id] + self.expansions[node.right_id]
        branch = self.trie
        for token in phrase:
            branch = branch.setdefault(token, {})
        # Old universes can contain several derivations of the same phrase.
        branch.setdefault(None, node.token_id)
        self.expansions.append(phrase)

    def encode(self, ids: Sequence[int]) -> list[int]:
        """Find a shortest segmentation. Prefer longer left phrases on ties."""
        size = len(ids)
        cost = [0] * (size + 1)
        first = list(ids)
        for start in range(size - 1, -1, -1):
            token = ids[start]
            if not 0 <= token < self.base:
                raise ValueError("minimum encoding expects base tokenizer IDs")
            best = 1 + cost[start + 1]
            branch = self.trie.get(token)
            end = start + 1
            while branch and end < size:
                branch = branch.get(ids[end])
                end += 1
                if branch and None in branch and 1 + cost[end] <= best:
                    first[start] = branch[None]
                    best = 1 + cost[end]
            cost[start] = best
        output = []
        pos = 0
        while pos < size:
            token = first[pos]
            output.append(token)
            pos += len(self.expansions[token])
        return output


class MinimumBuilder:
    """Spend a single vocabulary budget on pairs used by successive parses.

    Small early batches let frequent templates grow before long-tail pairs
    consume the budget. The optional recurrence filter uses training data only.
    """

    def __init__(
        self, *, max_nodes: int, min_count: int = 3, selection_min_count: int = 1, max_span: int = 128
    ) -> None:
        if max_nodes < 1 or min_count < 2 or selection_min_count < 0 or max_span < 2:
            raise ValueError("invalid minimum builder settings")
        self.max_nodes = max_nodes
        self.min_count = min_count
        self.selection_min_count = selection_min_count
        self.max_span = max_span

    def fit(
        self,
        build_documents: Sequence[Sequence[int]],
        *,
        base_vocab_size: int,
        forbidden_ids: Iterable[int] = (),
        stop_after_ids: Iterable[int] = (),
        selection_documents: Sequence[Sequence[int]] = (),
    ) -> CoordinateUniverse:
        if not build_documents or base_vocab_size < 1:
            raise ValueError("expected nonempty build data and positive base vocabulary")
        index = PhraseIndex(base_vocab_size)
        forbidden = set(forbidden_ids)
        # A terminator may finish a phrase. No expansion may continue past it.
        stops = set(stop_after_ids)
        layers: list[list[CoordinateNode]] = []
        seen: set[tuple[int, ...]] = set()

        def count(documents: Sequence[Sequence[int]]) -> Counter[tuple[int, int]]:
            counts: Counter[tuple[int, int]] = Counter()
            for document in documents:
                tokens = index.encode(document)
                counts.update(zip(tokens, tokens[1:]))
            return counts

        while len(seen) < self.max_nodes:
            counts = count(build_documents)
            selection = count(selection_documents) if self.selection_min_count else None
            layer: list[CoordinateNode] = []
            # Start at 16, then double every two passes, then every pass.
            number = len(layers) + 1
            batch = 16 << max(0, (number - 3) // 2, number - 7)
            remaining = self.max_nodes - len(seen)
            for (left, right), frequency in counts.most_common():
                if frequency < self.min_count:
                    break
                if left in forbidden or right in forbidden or left in stops:
                    continue
                if selection_documents and selection is not None:
                    if selection[left, right] < self.selection_min_count:
                        continue
                phrase = index.expansions[left] + index.expansions[right]
                if phrase in seen or len(phrase) > self.max_span:
                    continue
                token = base_vocab_size + len(seen)
                layer.append(CoordinateNode(token, left, right, number, frequency))
                seen.add(phrase)
                if len(layer) == min(batch, remaining):
                    break
            if not layer:
                break
            layers.append(layer)
            for node in layer:
                index.add(node)
                if node.right_id in stops:
                    stops.add(node.token_id)

        return CoordinateUniverse(base_vocab_size, layers, minimum=True)
