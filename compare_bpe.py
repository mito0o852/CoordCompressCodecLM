"""Control for vocabulary budget and word boundaries on the four saved splits."""

import argparse
import json
from pathlib import Path
import tokenizers

from compare_minimum import CASES, load_case, sha
from coordcompresscodeclm import CoordinateNode, TextTokenizer
from coordcompresscodeclm.minimum import PhraseIndex


def whole_document_index(path):
    """Re-use the saved ByteLevel BPE vocabulary, keeping its exact IDs.

    The first 259 IDs are three controls and 256 byte symbols. A BPE merge
    can only use earlier IDs. No subsequent dictionary is fitted or sent.
    """
    data = json.loads(path.read_text())
    if data["pre_tokenizer"]["use_regex"]:
        raise ValueError("expected unrestricted document BPE")
    model = data["model"]
    vocab = model["vocab"]
    index = PhraseIndex(259)
    for pair in model["merges"]:
        left, right = pair.split(" ") if isinstance(pair, str) else pair
        token = vocab[left + right]
        if token != len(index.expansions) or max(vocab[left], vocab[right]) >= token:
            raise ValueError("expected ordered ByteLevel merges")
        index.add(CoordinateNode(token, vocab[left], vocab[right], token - 258, 0))
    if len(index.expansions) != len(vocab):
        raise ValueError("unexpected control or byte alphabet")
    return index


def reparse(ids, index):
    """Expand the ordinary parse, then find the shortest path over its bytes."""
    raw = [b for token in ids for b in index.expansions[token]]
    result = index.encode(raw)
    if len(result) > len(ids) or [b for token in result for b in index.expansions[token]] != raw:
        raise ValueError("invalid shortest BPE parse")
    return result


def trace_line(folder, validation):
    """Record one real line without document controls for the paper illustration."""
    line = "Break 626 into 620 and 6."
    if not any(line in doc.splitlines() for doc in validation):
        raise ValueError("illustration missing from validation partition")
    base, whole = (TextTokenizer.load(folder / f"{name}.json") for name in ("base", "whole"))
    ids = whole.encode(line, boundaries=False)
    best = reparse(ids, whole_document_index(folder / "whole.json"))
    trace = {"text": line}
    for key, tokenizer, seq in [
        ("base", base, base.encode(line, boundaries=False)),
        ("whole", whole, ids),
        ("minimum", whole, best),
    ]:
        parts = [tokenizer.decode([v]) for v in seq]
        if "".join(parts) != line:
            raise ValueError("illustration changed text")
        trace[key] = {"ids": seq, "parts": parts}
    return trace


def measure(documents, validation, cap, split, path):
    tok = TextTokenizer.train(documents, vocab_size=cap, min_frequency=2, use_regex=split)
    tok.save(path)
    tok = TextTokenizer.load(path)
    index = None if split else whole_document_index(path)
    count = minimum = 0
    for partition, texts in (("training", documents), ("validation", validation)):
        for text in texts:
            ids = tok.encode(text)
            if tok.decode(ids) != text:
                raise ValueError(f"{partition} roundtrip failure")
            if partition == "validation":
                count += len(ids)
                if index is not None:
                    shortest = reparse(ids, index)
                    if tok.decode(shortest) != text:
                        raise ValueError("shortest BPE roundtrip failure")
                    minimum += len(shortest)
    return dict(vocab=tok.vocab_size, validation_tokens=count,
                minimum_tokens=minimum if index is not None else None,
                roundtrip=True, tokenizer_sha256=sha(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("artifacts/bpe_controls"))
    parser.add_argument("--reports", type=Path, default=Path("results/minimum"))
    parser.add_argument("--output", type=Path, default=Path("results/minimum/bpe_controls.json"))
    args = parser.parse_args()
    report = {"tokenizers": tokenizers.__version__, "min_frequency": 2, "cases": {}}
    for name, spec in CASES.items():
        work = args.work / name
        path, build, selection, validation = load_case(name, work)
        old = json.loads((args.reports / f"{name}.json").read_text())
        if sha(path) != old["source_sha256"] or list(map(len, (build, selection, validation))) != old["split_counts"]:
            raise ValueError(f"{name} source or partition change")
        ref = old["representations"]["minimum"]
        cap = ref["vocab"]
        docs = build + selection
        base = measure(docs, validation, spec.vocab, True, work / "base.json")
        if (base["validation_tokens"] != ref["baseline_validation_tokens"]
                or base["tokenizer_sha256"] != ref["sha256"]["tokenizer.json"]):
            raise ValueError(f"{name} original BPE mismatch")
        row = dict(source_sha256=sha(path), cap=cap, base=base,
                   split=measure(docs, validation, cap, True, work / "split.json"),
                   whole=measure(docs, validation, cap, False, work / "whole.json"),
                   minimum=ref["coordinate_validation_tokens"])
        report["cases"][name] = row
        if name == "pilot":
            report["example"] = trace_line(work, validation)
        print(name, cap, row["split"]["validation_tokens"], row["whole"]["validation_tokens"],
              row["whole"]["minimum_tokens"], row["minimum"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
