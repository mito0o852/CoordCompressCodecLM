"""Small reference causal Transformer for controlled representation tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from .config import ModelConfig

if TYPE_CHECKING:
    from .coordinates import CoordinateUniverse


class CausalTransformer(nn.Module):
    """A compact decoder-only language model built from PyTorch primitives.

    Args:
        vocab_size: Number of model-visible token IDs.
        config: Transformer dimensions and context length.

    This model is intentionally conventional. The repository studies the
    representation, so the default comparison avoids architecture-specific
    optimizations that could confound baseline and coordinate results.
    """

    def __init__(self, vocab_size: int, config: ModelConfig) -> None:
        super().__init__()
        config.validate()
        self.vocab_size = vocab_size
        self.config = config
        self.token_embedding = nn.Embedding(vocab_size, config.d_model)
        self.position_embedding = nn.Embedding(
            config.context_length,
            config.d_model,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.d_model * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer,
            num_layers=config.n_layers,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return next-token logits for a batch of token ID sequences."""

        _, length = token_ids.shape
        if length > self.config.context_length:
            raise ValueError("input exceeds configured context length")
        positions = torch.arange(length, device=token_ids.device)
        hidden = (
            self.token_embedding(token_ids)
            + self.position_embedding(positions)[None, :, :]
        )
        mask = torch.triu(
            torch.ones(
                length,
                length,
                dtype=torch.bool,
                device=token_ids.device,
            ),
            diagonal=1,
        )
        hidden = self.blocks(hidden, mask=mask, is_causal=True)
        return self.lm_head(self.norm(hidden))

    @torch.no_grad()
    def initialize_coordinates(self, universe: "CoordinateUniverse") -> None:
        """Initialize coordinate rows from their exact child expansions.

        Args:
            universe: Coordinate universe whose IDs match this model's
                vocabulary.

        Each new coordinate embedding and output row starts as the arithmetic
        mean of its two child rows. Since children always belong to the base
        vocabulary or an earlier layer, initialization proceeds in ID order.
        """

        if universe.vocab_size != self.vocab_size:
            raise ValueError("universe and model vocabulary sizes differ")
        for node in universe.nodes:
            children = torch.tensor(
                [node.left_id, node.right_id],
                device=self.token_embedding.weight.device,
            )
            self.token_embedding.weight[node.token_id].copy_(
                self.token_embedding.weight[children].mean(dim=0)
            )
            self.lm_head.weight[node.token_id].copy_(
                self.lm_head.weight[children].mean(dim=0)
            )

    @property
    def parameter_count(self) -> int:
        """Return the number of trainable scalar parameters."""

        return sum(parameter.numel() for parameter in self.parameters())
