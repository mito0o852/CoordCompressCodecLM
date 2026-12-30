"""Configuration objects shared by training and evaluation commands."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    """Describe the reference causal language model.

    Args:
        context_length: Maximum number of model-visible tokens in one example.
        d_model: Width of token embeddings and Transformer hidden states.
        n_heads: Number of self-attention heads.
        n_layers: Number of Transformer encoder blocks used causally.
        dropout: Dropout probability applied inside Transformer blocks.

    The same model configuration should be used for baseline and coordinate
    runs. Their total parameter counts may still differ because their
    vocabularies have different sizes.
    """

    context_length: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.0

    def validate(self) -> None:
        """Raise ``ValueError`` when dimensions cannot form a valid model."""

        if self.context_length < 8:
            raise ValueError("context_length must be at least 8")
        if self.d_model < 8 or self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_layers < 1:
            raise ValueError("n_layers must be positive")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")


@dataclass(frozen=True)
class TrainConfig:
    """Describe one reproducible language-model training run.

    Args:
        representation: Either ``baseline`` or ``coordinate``.
        optimizer: ``adamw`` or hidden-layer ``muon`` with AdamW elsewhere.
        steps: Number of optimizer updates.
        batch_size: Number of sampled sequences per optimizer update.
        learning_rate: AdamW learning rate.
        lr_schedule: Learning-rate schedule, either ``constant`` or ``cosine``.
        warmup_steps: Linear warmup updates for cosine scheduling.
        min_learning_rate: Final cosine learning rate floor.
        weight_decay: AdamW decoupled weight decay.
        beta1: First Adam moment coefficient.
        beta2: Second Adam moment coefficient.
        grad_clip: Maximum gradient norm; use zero to disable clipping.
        eval_interval: Updates between validation measurements.
        eval_batches: Number of random validation batches per measurement.
        save_interval: Updates between intermediate checkpoints.
        seed: Random seed for model initialization and batch sampling.
        device: ``auto``, ``cpu``, ``mps``, or ``cuda``.
        semantic_init: Initialize coordinate rows from their exact expansions.
        model: Reference model dimensions.
    """

    representation: str = "coordinate"
    optimizer: str = "adamw"
    steps: int = 2_000
    batch_size: int = 16
    learning_rate: float = 5e-4
    lr_schedule: str = "constant"
    warmup_steps: int = 0
    min_learning_rate: float = 0.0
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_batches: int = 20
    save_interval: int = 1_000
    seed: int = 31
    device: str = "auto"
    semantic_init: bool = True
    model: ModelConfig = ModelConfig()

    def validate(self) -> None:
        """Raise ``ValueError`` when the training setup is inconsistent."""

        if self.representation not in {"baseline", "coordinate"}:
            raise ValueError("representation must be 'baseline' or 'coordinate'")
        if self.optimizer not in {"adamw", "muon"}:
            raise ValueError("optimizer must be 'adamw' or 'muon'")
        if self.steps < 1 or self.batch_size < 1:
            raise ValueError("steps and batch_size must be positive")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.lr_schedule not in {"constant", "cosine"}:
            raise ValueError("lr_schedule must be 'constant' or 'cosine'")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative")
        if self.min_learning_rate < 0:
            raise ValueError("min_learning_rate cannot be negative")
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate cannot exceed learning_rate")
        if self.eval_interval < 1 or self.eval_batches < 1:
            raise ValueError("evaluation settings must be positive")
        if self.save_interval < 0:
            raise ValueError("save_interval cannot be negative")
        self.model.validate()

    @classmethod
    def from_file(cls, path: str | Path) -> "TrainConfig":
        """Load a JSON configuration file.

        Args:
            path: Path to a JSON object containing training fields and an
                optional nested ``model`` object.

        Returns:
            A validated ``TrainConfig`` instance.
        """

        payload: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
        model = ModelConfig(**payload.pop("model", {}))
        config = cls(model=model, **payload)
        config.validate()
        return config

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable representation of this configuration."""

        return asdict(self)
