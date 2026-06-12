"""Tests for recursive coordinate construction and exact inversion."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from coordcompresscodeclm.coordinates import CoordinateUniverse, UniverseBuilder


class CoordinateUniverseTests(unittest.TestCase):
    def test_recursive_layers_roundtrip(self) -> None:
        documents = [
            [0, 1, 0, 1, 2, 3, 2, 3],
            [0, 1, 0, 1, 2, 3, 2, 3],
        ]
        universe = UniverseBuilder(
            layers=2,
            nodes_per_layer=4,
            min_count=2,
            selection_min_count=0,
        ).fit(documents, base_vocab_size=4)

        encoded = universe.encode(documents[0])
        self.assertLess(len(encoded), len(documents[0]))
        self.assertEqual(universe.decode(encoded), documents[0])
        self.assertGreaterEqual(len(universe.layers), 1)

    def test_forbidden_ids_are_never_folded(self) -> None:
        documents = [[9, 1, 2, 10], [9, 1, 2, 10]]
        universe = UniverseBuilder(
            layers=2,
            nodes_per_layer=8,
            min_count=2,
            selection_min_count=0,
        ).fit(
            documents,
            base_vocab_size=11,
            forbidden_ids={9, 10},
        )
        for node in universe.nodes:
            self.assertNotIn(node.left_id, {9, 10})
            self.assertNotIn(node.right_id, {9, 10})

    def test_serialization_preserves_encoding(self) -> None:
        documents = [[0, 1, 0, 1], [0, 1, 0, 1]]
        universe = UniverseBuilder(
            layers=2,
            nodes_per_layer=4,
            min_count=2,
            selection_min_count=0,
        ).fit(documents, base_vocab_size=2)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "universe.json"
            universe.save(path)
            restored = CoordinateUniverse.load(path)
        self.assertEqual(restored.encode(documents[0]), universe.encode(documents[0]))
        self.assertEqual(restored.decode(restored.encode(documents[0])), documents[0])


if __name__ == "__main__":
    unittest.main()
