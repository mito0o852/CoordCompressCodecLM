"""Measure sensitivity to exact cleaned training matches in the original story split."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from minimum_coordinate_experiment import (
    CoordinateUniverse, SHARD_SHA256, Tokenizer, V2, clean_story, digest, evaluate, pq, split_train_val,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=Path(".cache/lossless/tables"))
    parser.add_argument("--shard", type=Path, default=Path(".cache/lossless/stories.parquet"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if digest(args.shard) != SHARD_SHA256:
        raise ValueError("unexpected TinyStories shard")
    texts = pq.ParquetFile(args.shard).read_row_groups(range(100))["text"].to_pylist()
    prepared = [clean_story(s.strip() + "\n", max_chars=500) for s in texts]
    train, validation = split_train_val([s for s in prepared if len(s) > 80], 0.95)
    seen = set(train)
    kept = [s for s in validation if s not in seen]
    tables, hashes = {}, {}
    for key, suffix in (("minimum_15797", ""), ("minimum_61440_full", "_full")):
        original = json.loads(Path(f"outputs/minimum_tinystories{suffix}.json").read_text())
        table = args.tables / (key + ".json")
        hashes[key] = digest(table)
        if hashes[key] != original["tables"][key]["sha256"]:
            raise ValueError("dictionary changed: " + key)
        tables[key] = CoordinateUniverse.load(table)
    tokenizer = Tokenizer.from_file(str(V2 / "tokenizer.json"))
    report = {
        "shard_sha256": SHARD_SHA256,
        "tables_sha256": hashes,
        "training_documents": len(train),
        "unique_training_documents": len(seen),
        "validation_documents": len(validation),
        "unique_validation_documents": len(set(validation)),
        "validation_matches_by_training_prefix": {},
    }
    for count in (10000, 20000, len(train)):
        prefix = set(train[:count])
        report["validation_matches_by_training_prefix"][str(count)] = sum(s in prefix for s in validation)
    for name, docs in (("original", validation), ("excluding_training_matches", kept)):
        measurement = evaluate(tokenizer, docs, V2, tables)
        report[name] = measurement
        print(name, measurement["documents"], measurement["targets"], flush=True)
    if report["original"]["targets_sha256"] != original["evaluations"]["original_100k"]["targets_sha256"]:
        raise ValueError("original response split changed")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
