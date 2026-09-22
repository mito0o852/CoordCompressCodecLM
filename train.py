"""Train a baseline or coordinate language model from a prepared corpus."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from coordcompresscodeclm import LanguageModelTrainer, PreparedCorpus, TrainConfig


def main() -> None:
    """Load configuration, run training, and print the final fair metrics."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--representation",
        choices=("baseline", "coordinate"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"))
    args = parser.parse_args()

    config = TrainConfig.from_file(args.config)
    config = replace(
        config,
        representation=args.representation,
        steps=args.steps if args.steps is not None else config.steps,
        seed=args.seed if args.seed is not None else config.seed,
        device=args.device if args.device is not None else config.device,
    )
    trainer = LanguageModelTrainer(
        PreparedCorpus(args.data),
        config,
        args.output,
    )
    report = trainer.train(resume_from=args.resume_from)
    evaluation = report["evaluation"]
    print()
    print("metric             | value")
    print("-------------------+----------")
    print(f"representation     | {report['representation']}")
    print(f"parameters         | {report['parameters']:,}")
    print(f"validation tokens  | {report['validation_tokens']:,}")
    print(f"nats/token         | {evaluation['nats_per_token']:.3f}")
    print(f"bits/original byte | {evaluation['bits_per_byte']:.3f}")
    print(f"train seconds      | {report['train_seconds']:.1f}")
    print(f"checkpoint         | {args.output}")


if __name__ == "__main__":
    main()
