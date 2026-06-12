"""Portable checkpoint loading and persistence."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from typing import Any

import torch

from .config import ModelConfig, TrainConfig
from .coordinates import CoordinateUniverse
from .model import CausalTransformer
from .tokenizer import TextTokenizer


@dataclass
class ModelCheckpoint:
    """Loaded model checkpoint with all representation artifacts.

    Attributes:
        directory: Checkpoint directory.
        model: Restored causal Transformer.
        tokenizer: Baseline byte-level BPE tokenizer.
        universe: Recursive coordinate universe.
        config: Training configuration used by the run.
        metadata: Checkpoint metadata and latest metrics.
    """

    directory: Path
    model: CausalTransformer
    tokenizer: TextTokenizer
    universe: CoordinateUniverse
    config: TrainConfig
    metadata: dict[str, Any]

    @classmethod
    def load(
        cls,
        directory: str | Path,
        *,
        device: torch.device,
    ) -> "ModelCheckpoint":
        """Load a self-contained checkpoint onto ``device``."""

        source = Path(directory)
        metadata = json.loads(
            (source / "checkpoint.json").read_text(encoding="utf-8")
        )
        config_payload = dict(metadata["train_config"])
        model_config = ModelConfig(**config_payload.pop("model"))
        config = TrainConfig(model=model_config, **config_payload)
        tokenizer = TextTokenizer.load(source / "tokenizer.json")
        universe = CoordinateUniverse.load(source / "universe.json")
        vocab_size = (
            tokenizer.vocab_size
            if config.representation == "baseline"
            else universe.vocab_size
        )
        model = CausalTransformer(vocab_size, model_config).to(device)
        state = torch.load(
            source / "model.pt",
            map_location=device,
            weights_only=True,
        )
        model.load_state_dict(state)
        return cls(source, model, tokenizer, universe, config, metadata)


def save_checkpoint(
    directory: str | Path,
    *,
    model: CausalTransformer,
    config: TrainConfig,
    corpus_dir: str | Path,
    step: int,
    metrics: dict[str, Any],
) -> None:
    """Save model state plus tokenizer and universe artifacts.

    Args:
        directory: Destination checkpoint directory.
        model: Model whose state should be persisted.
        config: Complete training configuration.
        corpus_dir: Prepared corpus containing tokenizer and universe files.
        step: Optimizer step represented by the checkpoint.
        metrics: Latest training and validation measurements.
    """

    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), destination / "model.pt")
    source = Path(corpus_dir)
    shutil.copy2(source / "tokenizer.json", destination / "tokenizer.json")
    shutil.copy2(source / "universe.json", destination / "universe.json")
    payload = {
        "format_version": 1,
        "step": step,
        "train_config": config.to_dict(),
        "metrics": metrics,
    }
    (destination / "checkpoint.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
