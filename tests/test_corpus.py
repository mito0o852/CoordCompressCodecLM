"""Tests for paired corpus preparation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from coordcompresscodeclm import CorpusPreparer, PreparedCorpus


DOCUMENTS = [
    "Mina carried a red kite to the hill.\n",
    "Mina carried a blue kite to the hill.\n",
    "Omar carried a red lantern to the hill.\n",
    "Omar carried a blue lantern to the hill.\n",
    "The kite rose above the quiet green trees.\n",
    "The lantern shone above the quiet green trees.\n",
]


class PreparedCorpusTests(unittest.TestCase):
    def test_prepare_load_and_decode(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "corpus"
            report = CorpusPreparer(
                base_vocab_size=300,
                coordinate_layers=2,
                nodes_per_layer=32,
                coordinate_min_count=2,
                selection_min_count=0,
            ).prepare(
                build_documents=DOCUMENTS[:4],
                selection_documents=DOCUMENTS[4:5],
                validation_documents=DOCUMENTS[5:],
                output_dir=directory,
            )
            corpus = PreparedCorpus(directory)
            coordinate = corpus.stream("coordinate", "validation")
            decoded = corpus.decode(coordinate, "coordinate")

        self.assertTrue(report.exact_roundtrip)
        self.assertEqual(decoded, DOCUMENTS[5])
        self.assertGreater(len(corpus.universe.nodes), 0)


if __name__ == "__main__":
    unittest.main()
