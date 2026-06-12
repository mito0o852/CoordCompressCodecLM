"""Compare baseline and coordinate training reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    """Print a compact, fair before-and-after experiment table."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--coordinate", type=Path, required=True)
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    coordinate = json.loads(args.coordinate.read_text(encoding="utf-8"))
    before = baseline["validation_tokens"]
    after = coordinate["validation_tokens"]
    ratio = after / before
    baseline_bpb = baseline["evaluation"]["bits_per_byte"]
    coordinate_bpb = coordinate["evaluation"]["bits_per_byte"]

    print("model      | val tokens | ratio | saved | nats/token | bits/byte | train s")
    print("-----------+------------+-------+-------+------------+-----------+--------")
    print(
        f"baseline   | {before:>10,} | 1.000 |  0.0% | "
        f"{baseline['evaluation']['nats_per_token']:>10.3f} | "
        f"{baseline_bpb:>9.3f} | {baseline['train_seconds']:>7.1f}"
    )
    print(
        f"coordinate | {after:>10,} | {ratio:>5.3f} | "
        f"{(1 - ratio) * 100:>4.1f}% | "
        f"{coordinate['evaluation']['nats_per_token']:>10.3f} | "
        f"{coordinate_bpb:>9.3f} | {coordinate['train_seconds']:>7.1f}"
    )
    print()
    if coordinate_bpb < baseline_bpb:
        print(
            "Result: coordinate representation wins BPB by "
            f"{(1 - coordinate_bpb / baseline_bpb) * 100:.1f}%."
        )
    else:
        print(
            "Result: coordinate representation saves tokens, but BPB is "
            f"{(coordinate_bpb / baseline_bpb - 1) * 100:.1f}% worse."
        )


if __name__ == "__main__":
    main()
