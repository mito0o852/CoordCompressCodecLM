"""Evaluate a checkpoint on its frozen validation corpus."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from coordcompresscodeclm import ModelCheckpoint, PreparedCorpus, evaluate_model
from coordcompresscodeclm.training import choose_device


def main() -> None:
    """Measure BPB and optional decoded generation speed."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--prompt")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--save-report", type=Path)
    args = parser.parse_args()

    device = choose_device(args.device)
    checkpoint = ModelCheckpoint.load(args.checkpoint, device=device)
    corpus = PreparedCorpus(args.data)
    result = evaluate_model(
        checkpoint.model,
        corpus=corpus,
        representation=checkpoint.config.representation,
        device=device,
        context_length=checkpoint.config.model.context_length,
        batch_size=checkpoint.config.batch_size,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens if args.prompt else 0,
        temperature=args.temperature,
        top_k=args.top_k,
    )
    print("metric             | value")
    print("-------------------+----------")
    print(f"representation     | {checkpoint.config.representation}")
    print(f"validation tokens  | {result.target_tokens:,}")
    print(f"nats/token         | {result.nats_per_token:.3f}")
    print(f"bits/original byte | {result.bits_per_byte:.3f}")
    if result.sample is not None:
        print(f"generated tok/s    | {result.generation_tokens_per_second:.1f}")
        print(f"decoded bytes/s    | {result.generation_bytes_per_second:.1f}")
        print(f"repeat ratio       | {result.repeated_bigram_ratio:.3f}")
        print(f"EOS reached        | {'yes' if result.eos_reached else 'no'}")
        print()
        print("Decoded continuation:")
        print(result.sample)
    if args.save_report:
        args.save_report.parent.mkdir(parents=True, exist_ok=True)
        args.save_report.write_text(
            json.dumps(result.to_dict(), indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
