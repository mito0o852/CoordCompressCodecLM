"""Prepare paired BPE and coordinate corpora for reproducible LM experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

from coordcompresscodeclm import CorpusPreparer
from coordcompresscodeclm.data import (
    load_documents,
    load_huggingface_documents,
    split_documents,
)


def main() -> None:
    """Parse command-line arguments and build one frozen corpus artifact."""

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", nargs="+", type=Path)
    source.add_argument("--hf-dataset")
    parser.add_argument("--hf-split", default="train")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--limit", type=int, default=100_000)
    parser.add_argument("--max-chars", type=int, default=2_000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.95)
    parser.add_argument("--selection-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--base-vocab-size", type=int, default=4_096)
    parser.add_argument("--bpe-min-frequency", type=int, default=2)
    parser.add_argument("--coordinate-layers", type=int, default=2)
    parser.add_argument("--nodes-per-layer", type=int, default=8_192)
    parser.add_argument("--minimum-nodes", type=int,
                        help="Learn recursive pairs with a total node cap and minimum-token parsing. Overrides layer settings.")
    parser.add_argument("--preserve-lines", action="store_true",
                        help="With --minimum-nodes, allow phrases to end at newlines but never continue past them.")
    parser.add_argument("--coordinate-min-count", type=int, default=3)
    parser.add_argument("--selection-min-count", type=int, default=1)
    args = parser.parse_args()

    if args.input:
        documents = load_documents(
            args.input,
            text_field=args.text_field,
            max_chars=args.max_chars,
        )
        documents = documents[: args.limit]
        source_metadata = {
            "type": "local",
            "paths": [str(path) for path in args.input],
        }
    else:
        documents = load_huggingface_documents(
            args.hf_dataset,
            split=args.hf_split,
            text_field=args.text_field,
            limit=args.limit,
            max_chars=args.max_chars,
        )
        source_metadata = {
            "type": "huggingface",
            "dataset": args.hf_dataset,
            "split": args.hf_split,
            "limit": args.limit,
        }

    build, selection, validation = split_documents(
        documents,
        train_ratio=args.train_ratio,
        selection_ratio=args.selection_ratio,
        seed=args.seed,
    )
    preparer = CorpusPreparer(
        base_vocab_size=args.base_vocab_size,
        bpe_min_frequency=args.bpe_min_frequency,
        coordinate_layers=args.coordinate_layers,
        nodes_per_layer=args.nodes_per_layer,
        minimum_nodes=args.minimum_nodes,
        preserve_lines=args.preserve_lines,
        coordinate_min_count=args.coordinate_min_count,
        selection_min_count=args.selection_min_count,
    )
    report = preparer.prepare(
        build_documents=build,
        selection_documents=selection,
        validation_documents=validation,
        output_dir=args.output,
        source=source_metadata,
    )
    print()
    print("metric                     | value")
    print("---------------------------+----------")
    print(f"documents                  | {report.documents:,}")
    print(f"baseline validation tokens | {report.baseline_validation_tokens:,}")
    print(f"coordinate validation IDs  | {report.coordinate_validation_tokens:,}")
    print(f"coordinate ratio           | {report.coordinate_ratio:.3f}")
    print(f"tokens saved               | {report.coordinate_saving_percent:.1f}%")
    print(f"exact roundtrip             | {'yes' if report.exact_roundtrip else 'no'}")
    print(f"artifact                    | {args.output}")


if __name__ == "__main__":
    main()
