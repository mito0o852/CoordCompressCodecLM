"""Compare lossless token counts on the original TinyStories PrefixLM targets.

Use the first parquet shard of the project's roneneldan/TinyStories train split.
The frozen tokenizer and V2 dictionaries are read from existing checkpoint JSON.
No model weights or validation documents are used for discovery.
"""

from __future__ import annotations

import argparse
from array import array
from hashlib import sha256
import json
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from coordcompresscodeclm import CoordinateUniverse, MinimumBuilder
from reproduction.story_inputs import (
    BOS, EOS, bpe_encode_story, clean_story, load_universe, make_pairs, split_train_val,
)

V2 = Path("outputs/checkpoints/l2_16k_coordinate_hrm_tinystories100k")
SEMANTIC = Path("outputs/checkpoints/l2_semantic_init_continue_no_aux_gate_tinystories10k")
SHARD_SHA256 = "77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b"


def digest(path: Path) -> str:
    with path.open("rb") as f:
        result = sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            result.update(chunk)
        return result.hexdigest()


def evaluate(tokenizer, stories, folder, dictionaries):
    docs = [bpe_encode_story(tokenizer, story) for story in stories]
    pairs = make_pairs(
        docs,
        encode_side=list,
        tokenizer=tokenizer,
        prompt_fraction=0.35,
        min_prompt_tokens=8,
        min_response_tokens=8,
        max_sequence_tokens=129,
    )
    if len(pairs) != len(stories):
        raise RuntimeError("prompt/response construction dropped documents")
    targets = [p.ids[p.prefix_len :] for p in pairs]
    l1 = load_universe(folder / "l1_universe.json")
    l2 = load_universe(folder / "l2_universe.json")
    totals = {"bpe": 0, "l1": 0, "l2": 0, **dict.fromkeys(dictionaries, 0)}
    full = dict.fromkeys(totals, 0)
    for story, document, target in zip(stories, docs, targets):
        if tokenizer.decode(document, skip_special_tokens=True) != story:
            raise RuntimeError("BPE changed a cleaned document")
        for ids, counts in ((target, totals), (document, full)):
            first = l1.encode_ids(ids)
            second = l2.encode_ids(first)
            if l1.decode_ids(l2.decode_ids(second)) != ids:
                raise RuntimeError("saved coordinates changed BPE IDs")
            counts["bpe"] += len(ids)
            counts["l1"] += len(first)
            counts["l2"] += len(second)
            for key, universe in dictionaries.items():
                encoded = universe.encode(ids)
                if universe.decode(encoded) != ids:
                    raise RuntimeError("new coordinates changed BPE IDs")
                counts[key] += len(encoded)
    return {
        "documents": len(docs),
        "target_bytes": sum(p.response_bytes for p in pairs),
        "targets": totals,
        "full_cleaned_documents": full,
        "exact_ids": True,
        "exact_cleaned_text": True,
        "targets_sha256": sha256(json.dumps(targets, separators=(",", ":")).encode()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, default=Path(".cache/lossless/stories.parquet"))
    parser.add_argument("--work", type=Path, default=Path(".cache/lossless/tables"))
    discovery = parser.add_mutually_exclusive_group()
    discovery.add_argument(
        "--scale", action="store_true", help="Use 30k discovery documents and test up to 65,536 IDs."
    )
    discovery.add_argument("--full", action="store_true", help="Use the full 94,983 training documents.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        suffix = "_full" if args.full else "_scale" if args.scale else ""
        args.output = Path(f"outputs/minimum_tinystories{suffix}.json")
    if digest(args.shard) != SHARD_SHA256:
        raise ValueError("unexpected TinyStories shard")
    if digest(V2 / "tokenizer.json") != digest(SEMANTIC / "tokenizer.json"):
        raise ValueError("saved tokenizers differ")
    shard = pq.ParquetFile(args.shard)
    groups = 115 if args.full else 110 if args.scale else 105
    raw = shard.read_row_groups(range(groups))["text"].to_pylist()
    if len(raw) != groups * 1000:
        raise ValueError("unexpected TinyStories row groups")

    def clean(texts):
        docs = [clean_story(text.strip() + "\n", max_chars=500) for text in texts]
        return [doc for doc in docs if len(doc) > 80]

    tokenizer = Tokenizer.from_file(str(V2 / "tokenizer.json"))
    train, validation = split_train_val(clean(raw[:100000]), 0.95)
    training = set(train)
    later = [doc for doc in clean(raw[100000:105000]) if doc not in training]
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "shard_sha256": SHARD_SHA256,
        "train_documents": len(train),
        "saved_files": {
            str(folder / name): digest(folder / name)
            for folder in (V2, SEMANTIC)
            for name in ("tokenizer.json", "l1_universe.json", "l2_universe.json")
        },
        "tables": {},
        "evaluations": {},
    }

    def save_table(universe, build, budget):
        key = f"minimum_{budget}" + ("_full" if args.full else "_30k" if args.scale else "")
        path = args.work / f"{key}.json"
        universe.save(path)
        restored = CoordinateUniverse.load(path)
        for document in build:
            if restored.decode(restored.encode(document)) != list(document):
                raise RuntimeError("build document mismatch")
        report["tables"][key] = {
            "build_documents": len(build),
            "nodes": len(restored.nodes),
            "vocab": restored.vocab_size,
            "layers": len(restored.layers),
            "bytes": path.stat().st_size,
            "sha256": digest(path),
        }
        print(key, report["tables"][key], flush=True)
        return key, restored

    def fit(stories, budgets):
        build = [array("H", bpe_encode_story(tokenizer, d)) for d in stories]
        forbidden = {tokenizer.token_to_id(BOS), tokenizer.token_to_id(EOS)}
        tables = {}
        # With no selection filter a smaller cap just truncates the final batch.
        universe = MinimumBuilder(max_nodes=max(budgets), min_count=4, selection_min_count=0).fit(
            build, base_vocab_size=tokenizer.get_vocab_size(), forbidden_ids=forbidden
        )
        for budget in budgets:
            end = universe.base_vocab_size + budget
            layers = [
                [node for node in layer if node.token_id < end]
                for layer in universe.layers
                if layer[0].token_id < end
            ]
            sized = CoordinateUniverse(universe.base_vocab_size, layers, minimum=True)
            key, tables_for_budget = save_table(sized, build, budget)
            tables[key] = tables_for_budget
        return tables

    jobs = []
    if args.scale or args.full:
        tables = fit(train if args.full else train[:30000], (15797, 32236, 61440))
        start = len(raw) - 5000
        earlier = training.union(validation, clean(raw[100000:start]))
        unseen = [doc for doc in clean(raw[start:]) if doc not in earlier]
        jobs.append((f"rows_{start}_to_{len(raw)-1}_excluding_earlier_duplicates", unseen, V2, tables))
    else:
        small_train, small_val = split_train_val(clean(raw[:10000]), 0.95)
        jobs.append(("old_10k_gate", small_val, SEMANTIC, fit(small_train, (14319,))))
        tables = fit(train[:10000], (15797, 32236))
        jobs.append(("rows_100000_to_104999_excluding_train_duplicates", later, V2, tables))
    jobs.append(("original_100k", validation, V2, tables))
    for name, docs, folder, vocabularies in jobs:
        result = evaluate(tokenizer, docs, folder, vocabularies)
        if name in ("old_10k_gate", "original_100k"):
            historical = json.loads((folder / "report.json").read_text())
            if result["target_bytes"] != historical["val_response_bytes"] or list(
                result["targets"].values()
            )[:3] != [historical[k] for k in ("bpe_val_targets", "v1_val_targets", "l2_val_targets")]:
                raise RuntimeError(f"failed baseline replay on {name}")
        report["evaluations"][name] = result
        print(name, result["targets"], flush=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
