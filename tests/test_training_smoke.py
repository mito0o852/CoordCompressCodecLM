"""End-to-end smoke test for training and checkpoint reload."""

from __future__ import annotations

from dataclasses import replace
import tempfile
import unittest
from pathlib import Path

import torch

from coordcompresscodeclm import (
    CorpusPreparer,
    LanguageModelTrainer,
    ModelCheckpoint,
    ModelConfig,
    PreparedCorpus,
    TrainConfig,
)


class TrainingSmokeTests(unittest.TestCase):
    def test_coordinate_training_creates_portable_checkpoint(self) -> None:
        documents = [
            f"Story {index}: the small rocket crossed the bright sky safely.\n"
            for index in range(12)
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data"
            checkpoint_dir = root / "checkpoint"
            CorpusPreparer(
                base_vocab_size=300,
                coordinate_layers=2,
                nodes_per_layer=32,
                coordinate_min_count=2,
                selection_min_count=0,
            ).prepare(
                build_documents=documents[:9],
                selection_documents=documents[9:10],
                validation_documents=documents[10:],
                output_dir=data,
            )
            config = TrainConfig(
                representation="coordinate",
                steps=2,
                batch_size=2,
                learning_rate=1e-3,
                eval_interval=1,
                eval_batches=1,
                save_interval=0,
                device="cpu",
                model=ModelConfig(
                    context_length=16,
                    d_model=16,
                    n_heads=4,
                    n_layers=1,
                ),
            )
            report = LanguageModelTrainer(
                PreparedCorpus(data),
                config,
                checkpoint_dir,
            ).train()
            continued = LanguageModelTrainer(
                PreparedCorpus(data),
                replace(config, steps=4, lr_schedule="cosine", warmup_steps=1,
                        min_learning_rate=1e-4),
                root / "continued",
            ).train(resume_from=checkpoint_dir)
            self.assertEqual(continued["history"][:2], report["history"])
            self.assertEqual([row["step"] for row in continued["history"]], [1, 2, 3, 4])
            self.assertGreaterEqual(continued["train_seconds"], report["train_seconds"])
            self.assertAlmostEqual(continued["history"][-1]["learning_rate"], 1e-4)
            checkpoint = ModelCheckpoint.load(
                checkpoint_dir,
                device=torch.device("cpu"),
            )

        self.assertEqual(report["representation"], "coordinate")
        self.assertGreater(report["evaluation"]["bits_per_byte"], 0.0)
        self.assertEqual(checkpoint.config.representation, "coordinate")


if __name__ == "__main__":
    unittest.main()
