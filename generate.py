"""Generate coordinate or baseline tokens and decode them to normal text."""

from __future__ import annotations

import argparse
from pathlib import Path

from coordcompresscodeclm import ModelCheckpoint
from coordcompresscodeclm.training import choose_device, generate_ids


def main() -> None:
    """Load one checkpoint and display both model IDs and decoded text."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = choose_device(args.device)
    checkpoint = ModelCheckpoint.load(args.checkpoint, device=device)
    representation = checkpoint.config.representation
    baseline_prefix = [
        checkpoint.tokenizer.bos_id,
        *checkpoint.tokenizer.encode(args.prompt, boundaries=False),
    ]
    prefix = (
        baseline_prefix
        if representation == "baseline"
        else checkpoint.universe.encode(baseline_prefix)
    )
    generated, reached_eos, elapsed = generate_ids(
        checkpoint.model,
        prefix,
        eos_id=checkpoint.tokenizer.eos_id,
        context_length=checkpoint.config.model.context_length,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        device=device,
    )
    continuation = generated[len(prefix) :]
    baseline_ids = (
        continuation
        if representation == "baseline"
        else checkpoint.universe.decode(continuation)
    )
    decoded = checkpoint.tokenizer.decode(baseline_ids)
    print("Model-visible continuation IDs:")
    print(" ".join(str(token_id) for token_id in continuation))
    print()
    print("Decoded continuation:")
    print(decoded)
    print()
    print(
        f"{len(continuation)} model tokens in {elapsed:.2f}s | "
        f"EOS {'reached' if reached_eos else 'not reached'}"
    )


if __name__ == "__main__":
    main()
