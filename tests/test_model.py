"""Tests for the reference model and semantic coordinate initialization."""

from __future__ import annotations

import unittest

import torch

from coordcompresscodeclm import (
    CausalTransformer,
    CoordinateNode,
    CoordinateUniverse,
    ModelConfig,
)


class ModelTests(unittest.TestCase):
    def test_forward_shape(self) -> None:
        config = ModelConfig(
            context_length=16,
            d_model=16,
            n_heads=4,
            n_layers=1,
        )
        model = CausalTransformer(20, config)
        logits = model(torch.randint(0, 20, (2, 8)))
        self.assertEqual(tuple(logits.shape), (2, 8, 20))

    def test_semantic_initialization_uses_children(self) -> None:
        config = ModelConfig(
            context_length=16,
            d_model=8,
            n_heads=2,
            n_layers=1,
        )
        universe = CoordinateUniverse(
            2,
            [[CoordinateNode(2, 0, 1, 1, 10)]],
        )
        model = CausalTransformer(3, config)
        expected = model.token_embedding.weight[:2].mean(dim=0).clone()
        model.initialize_coordinates(universe)
        self.assertTrue(
            torch.allclose(model.token_embedding.weight[2], expected)
        )


if __name__ == "__main__":
    unittest.main()
