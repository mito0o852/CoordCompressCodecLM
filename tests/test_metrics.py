"""Tests for representation-independent comparison metrics."""

from __future__ import annotations

import math
import unittest

from coordcompresscodeclm.metrics import (
    bits_per_original_byte,
    repeated_ngram_ratio,
    token_reduction,
)


class MetricTests(unittest.TestCase):
    def test_bits_per_byte_formula(self) -> None:
        value = bits_per_original_byte(math.log(2), 50, 100)
        self.assertAlmostEqual(value, 0.5)

    def test_token_reduction(self) -> None:
        ratio, saved = token_reduction(100, 40)
        self.assertAlmostEqual(ratio, 0.4)
        self.assertAlmostEqual(saved, 60.0)

    def test_repetition(self) -> None:
        self.assertGreater(
            repeated_ngram_ratio("rocket flies rocket flies rocket flies"),
            0.0,
        )
        self.assertEqual(repeated_ngram_ratio("one unique short sentence"), 0.0)


if __name__ == "__main__":
    unittest.main()
