"""Properties of the reversible, minimum-token parser."""

from functools import lru_cache
from itertools import product
from pathlib import Path
import random
import tempfile
import unittest

from coordcompresscodeclm import (
    CoordinateNode,
    CoordinateUniverse,
    CorpusPreparer,
    MinimumBuilder,
    PreparedCorpus,
    TextTokenizer,
)


class MinimumTests(unittest.TestCase):
    def test_reject_same_layer_children_in_both_formats(self):
        layer = [CoordinateNode(2, 0, 1, 1, 4), CoordinateNode(3, 2, 2, 1, 2)]
        for mode in (True, False):
            with self.subTest(minimum=mode), self.assertRaisesRegex(ValueError, "earlier layers"):
                CoordinateUniverse(2, [layer], minimum=mode)

    def test_controls_and_literal_boundary_text_remain_distinct(self):
        text = "<|document|> café\n<|endoftext|>"
        tokenizer = TextTokenizer.train([text], vocab_size=300)
        encoded = tokenizer.encode(text)
        self.assertEqual(tokenizer.decode(encoded), text)
        self.assertEqual(tokenizer.decode(encoded, remove_boundaries=False),
                         "<|document|>" + text + "<|endoftext|>")

    def test_can_undo_early_greedy_choices(self):
        # A B C D -> AB C D by greedy layers, but A BCD is shorter.
        layers = [
            [CoordinateNode(4, 0, 1, 1, 3), CoordinateNode(5, 1, 2, 1, 3)],
            [CoordinateNode(6, 5, 3, 2, 3)],
        ]
        greedy = CoordinateUniverse(4, layers)
        optimal = CoordinateUniverse(4, layers, minimum=True)
        self.assertEqual(greedy.encode([0, 1, 2, 3]), [4, 2, 3])
        self.assertEqual(optimal.encode([0, 1, 2, 3]), [0, 6])
        with tempfile.TemporaryDirectory() as tmp:
            for universe in (greedy, optimal):
                path = Path(tmp) / "universe.json"
                universe.save(path)
                loaded = CoordinateUniverse.load(path)
                self.assertEqual(loaded.minimum, universe.minimum)
                self.assertEqual(loaded.encode([0, 1, 2, 3]), universe.encode([0, 1, 2, 3]))

    def test_minimality_against_exhaustive_segmentations(self):
        rng = random.Random(93)
        docs = [rng.choices(range(3), k=31) for _ in range(40)]
        builder = MinimumBuilder(max_nodes=28, min_count=2)
        u = builder.fit(docs, base_vocab_size=3)
        self.assertEqual(u.nodes, builder.fit(docs, base_vocab_size=3).nodes)
        self.assertLessEqual(len(u.nodes), 28)
        phrases = {u.expansion(x) for x in range(u.vocab_size)}
        self.assertEqual(len(phrases), u.vocab_size)

        @lru_cache(None)
        def best(text):
            if not text:
                return 0
            return min(1 + best(text[n:]) for n in range(1, len(text) + 1) if text[:n] in phrases)

        for length in range(7):
            for text in product(range(3), repeat=length):
                encoded = u.encode(text)
                self.assertEqual(len(encoded), best(text))
                self.assertEqual(u.decode(encoded), list(text))
        for token in (-1, 3):
            with self.assertRaises(ValueError):
                u.encode([token])

    def test_boundaries_and_selection(self):
        build = [[0, 2, 3, 4, 2, 5, 1]] * 10
        selection = [[0, 2, 3, 4, 2, 6, 1]] * 3
        u = MinimumBuilder(max_nodes=100, selection_min_count=2).fit(
            build,
            base_vocab_size=7,
            selection_documents=selection,
            forbidden_ids=(0, 1),
            stop_after_ids=(4,),
        )
        self.assertGreater(len(u.nodes), 0)
        for node in u.nodes:
            phrase = u.expansion(node.token_id)
            self.assertFalse(set(phrase) & {0, 1, 5, 6})
            self.assertNotIn(4, phrase[:-1])
        self.assertEqual(u.decode(u.encode(build[0])), build[0])

    def test_literal_special_tokens_are_data(self):
        text = "hello <|document|> <|unknown|> <|endoftext|>\r\nمرحبا 🌿"
        t = TextTokenizer.train([text] * 3, vocab_size=512)
        self.assertEqual(t.decode(t.encode(text)), text)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tok.json"
            t.save(path)
            restored = TextTokenizer.load(path)
            self.assertEqual(restored.decode(restored.encode(text)), text)

    def test_line_prompt_matches_training_prefix(self):
        prompt = "first line\nsecond line\n"
        docs = [prompt + ending + "\n" for ending in ("one", "two", "three")] * 5
        with tempfile.TemporaryDirectory() as tmp:
            report = CorpusPreparer(
                base_vocab_size=300,
                minimum_nodes=128,
                preserve_lines=True,
                coordinate_min_count=2,
                selection_min_count=0,
            ).prepare(
                build_documents=docs,
                selection_documents=[],
                validation_documents=[prompt + "🌿"],
                output_dir=tmp,
            )
            corpus = PreparedCorpus(tmp)
            prefix = corpus.encode_prompt(prompt, "coordinate")
            self.assertTrue(report.exact_roundtrip)
            self.assertEqual(prefix, corpus.stream("coordinate", "train")[: len(prefix)])
