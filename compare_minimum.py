"""Reproduce the saved structured-data baselines and test minimum-token parsing."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter

import tokenizers
import torch

from coordcompresscodeclm import (
    CoordinateUniverse,
    CorpusPreparer,
    LanguageModelTrainer,
    ModelCheckpoint,
    ModelConfig,
    PreparedCorpus,
    TrainConfig,
    evaluate_model,
)
from coordcompresscodeclm.data import load_documents, split_documents


@dataclass(frozen=True)
class Experiment:
    documents: int
    vocab: int
    per_layer: int
    min_count: int
    train_ratio: float
    seed: int
    expected_bpe: int
    expected_pairs: int


CASES = {
    "pilot": Experiment(1000, 1024, 1024, 2, 0.90, 52, 9867, 4071),
    "traces": Experiment(10000, 2048, 4096, 2, 0.90, 52, 95578, 34784),
    "math": Experiment(20000, 2048, 4096, 3, 0.95, 42, 64751, 23720),
    "apache": Experiment(10000, 4096, 8192, 3, 0.95, 31, 47860, 15431),
}
PROMPT = "<record>\n<domain> synthetic_arithmetic\n"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_case(name: str, work: Path):
    """Load the same ordered partitions for every representation study."""
    spec = CASES[name]
    work.mkdir(parents=True, exist_ok=True)
    path = Path("../sample_data/apache_logs")
    if name != "apache":
        path = work / "source.jsonl"
        args = (
            ["make_math_dataset.py", "--allow-negative"]
            if name == "math"
            else ["make_reasoning_trace_dataset.py"]
        )
        subprocess.run(
            [
                sys.executable,
                *args,
                "--output",
                str(path),
                "--count",
                str(spec.documents),
                "--seed",
                str(spec.seed),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    documents = load_documents([path], max_chars=2000)
    build, selection, validation = split_documents(
        documents, train_ratio=spec.train_ratio, selection_ratio=0.05, seed=spec.seed
    )
    return path, build, selection, validation


def prepare(name: str, work: Path) -> tuple[dict, dict[str, PreparedCorpus]]:
    spec = CASES[name]
    path, build, selection, validation = load_case(name, work)
    training_texts = set(build + selection)
    unseen = [doc for doc in validation if doc not in training_texts]
    result = {
        "settings": asdict(spec),
        "source_sha256": sha(path),
        "split_counts": [len(build), len(selection), len(validation)],
        "duplicate_validation_documents_in_train": len(validation) - len(unseen),
        "representations": {},
    }
    corpora = {}
    modes = ["pairs", "minimum"] + (["compact", "lines"] if name == "pilot" else [])
    for label in modes:
        limit = None
        if label != "pairs":
            limit = 256 if label in ("compact", "lines") else len(corpora["pairs"].universe.nodes)
        folder = work / label
        start = perf_counter()
        preparer = CorpusPreparer(
            base_vocab_size=spec.vocab,
            coordinate_layers=2,
            nodes_per_layer=spec.per_layer,
            coordinate_min_count=spec.min_count,
            selection_min_count=1,
            minimum_nodes=limit,
            preserve_lines=label == "lines",
        )
        report = preparer.prepare(
            build_documents=build,
            selection_documents=selection,
            validation_documents=validation,
            output_dir=folder,
            source={"path": str(path), "sha256": result["source_sha256"]},
        )
        seconds = perf_counter() - start
        corpus = corpora[label] = PreparedCorpus(folder)
        if label == "pairs" and (
            report.baseline_validation_tokens,
            report.coordinate_validation_tokens,
        ) != (spec.expected_bpe, spec.expected_pairs):
            raise RuntimeError(f"{name} did not reproduce the published baseline: {report}")
        # Exercise each persisted stream with a fresh decoder, including training data.
        for split, texts in (("train", build + selection), ("validation", validation)):
            base = corpus.stream("baseline", split)
            coords = corpus.stream("coordinate", split)
            if (
                base != corpora["pairs"].stream("baseline", split)
                or corpus.universe.decode(coords) != base
                or corpus.decode(coords, "coordinate") != "".join(texts)
            ):
                raise RuntimeError(f"{name}/{label}/{split} changed the source")
        if len(unseen) != len(validation):
            ids = [corpus.tokenizer.encode(doc) for doc in unseen]
            result.setdefault("validation_excluding_train_duplicates", {}).update(
                {
                    "documents": len(ids),
                    "bpe": sum(map(len, ids)),
                    label: sum(len(corpus.universe.encode(d)) for d in ids),
                }
            )
        if name == "pilot":
            prefix = corpus.encode_prompt(PROMPT, "coordinate")
            result.setdefault("train_documents_starting_with_encoded_prompt", {})[label] = sum(
                corpus.universe.encode(corpus.tokenizer.encode(doc))[: len(prefix)] == prefix
                for doc in build + selection
            )
        if label == "pairs":
            reparse = CoordinateUniverse(
                corpus.tokenizer.vocab_size, corpus.universe.layers, minimum=True
            )
            validation_ids = corpus.stream("baseline", "validation")
            reparsed = reparse.encode(validation_ids)
            if reparse.decode(reparsed) != validation_ids:
                raise RuntimeError("minimum reparse failed")
            result["old_dictionary_minimum_tokens"] = len(reparsed)
        result["representations"][label] = {
            **asdict(report),
            "node_limit": limit,
            "nodes": len(corpus.universe.nodes),
            "layers": len(corpus.universe.layers),
            "vocab": corpus.universe.vocab_size,
            "universe_json_bytes": (folder / "universe.json").stat().st_size,
            "prepare_seconds": seconds,
            "train_and_validation_reload_exact": True,
            "sha256": {p.name: sha(p) for p in sorted(folder.iterdir()) if p.name != "metadata.json"},
        }
        print(name, label, report.coordinate_validation_tokens, len(corpus.universe.nodes), flush=True)
    return result, corpora


def training(corpora: dict, work: Path, device: str):
    """Repeat the original AdamW pilot and control for approximate corpus passes."""
    for seed in (31, 42, 52):
        for label in ("baseline", "pairs", "minimum", "compact", "lines"):
            corpus = corpora["pairs" if label == "baseline" else label]
            rep = "baseline" if label == "baseline" else "coordinate"
            train_length = len(corpus.stream(rep, "train"))
            bpe_length = corpus.report.baseline_train_tokens
            budgets = [600] if rep == "baseline" else [600, round(600 * train_length / bpe_length)]
            for steps in budgets:
                config = TrainConfig(
                    representation=rep,
                    steps=steps,
                    batch_size=8,
                    learning_rate=0.001,
                    eval_interval=200,
                    eval_batches=4,
                    save_interval=0,
                    seed=seed,
                    device=device,
                    model=ModelConfig(context_length=64, d_model=64, n_heads=4, n_layers=2),
                )
                directory = work / f"{label}_{seed}_{steps}"
                print(directory, flush=True)
                report = LanguageModelTrainer(corpus, config, directory).train()
                checkpoint = ModelCheckpoint.load(directory, device=torch.device(device))
                torch.manual_seed(seed)
                eval_result = evaluate_model(
                    checkpoint.model,
                    corpus=corpus,
                    representation=rep,
                    device=torch.device(device),
                    context_length=64,
                    batch_size=8,
                    prompt=PROMPT,
                    max_new_tokens=64,
                )
                if abs(eval_result.bits_per_byte - report["evaluation"]["bits_per_byte"]) > 1e-5:
                    raise RuntimeError("checkpoint BPB mismatch")
                yield {
                    "name": label,
                    "config": config.to_dict(),
                    "parameters": report["parameters"],
                    "train_seconds": report["train_seconds"],
                    "equivalent_passes": steps * 8 * 64 / train_length,
                    "train_tokens": train_length,
                    "validation_tokens": report["validation_tokens"],
                    "evaluation": eval_result.to_dict(),
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--work", type=Path, default=Path("artifacts/minimum_validation"))
    parser.add_argument("--output", type=Path, default=Path("results/minimum"))
    parser.add_argument("--train-pilot", action="store_true")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(exist_ok=True, parents=True)
    for name in args.cases:
        result, corpora = prepare(name, args.work / name)
        result["versions"] = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "tokenizers": tokenizers.__version__,
        }
        path = args.output / f"{name}.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        if name == "pilot" and args.train_pilot:
            runs = []
            for row in training(corpora, args.work / "models", args.device):
                runs.append(row)
                (args.output / "training.json").write_text(json.dumps(runs, indent=2) + "\n")


if __name__ == "__main__":
    main()
