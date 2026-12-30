<div align="center">

# CoordCompressCodecLM

Reversible token sequences for language-model experiments.

</div>

## Research paper

[**Lossless Recursive Tokenization and Adaptive Byte Coding**](docs/recursive-compression.pdf)

Moustapha Oumar · December 26, 2026 · 12 pages

The paper compares token counts, prediction costs and lossless file sizes.
The `research-findings` branch cited in Appendix A has been merged into `main`.
The [experiment registry](results/experiment_registry.json) and
[per-seed results](Obsidian/data/seed_replication_100k_l2_1k.csv) remain
available here and in the [original research snapshot](https://github.com/mito0o852/CoordCompressCodecLM/tree/872b7a62a936b6f47290175ba45e071ce75e33a0).

The [earlier draft](paper/README.md) covers the language-model experiments.
The companion [CoordCompressCodec repository](https://github.com/mito0o852/CoordCompressCodec)
also hosts the same 12-page manuscript.

[Check the twelve reports](reproduction/README.md) · [TinyStories experiments](minimum_coordinate_experiment.py) · [Training pilot](results/minimum/training.json)

## Manuscript results

Each coordinate has a fixed expansion. The original greedy encoder and
the minimum-length parser share a decoder. The latter uses a trie and a
shortest path over base IDs. Add `--minimum-nodes K` to `prepare.py` to
opt in. The original greedy behavior remains the default.

| Validation set | Original BPE | Greedy pairs | New recursive table | Document BPE | Same document vocabulary, shortest parse |
|---|---:|---:|---:|---:|---:|
| 100 short traces | 9,867 | 4,071 | 2,656 | 2,463 | 2,379 |
| 1,000 traces | 95,578 | 34,784 | 19,858 | 17,072 | 16,710 |
| 1,000 arithmetic records | 64,751 | 23,720 | 14,478 | 13,457 | 12,948 |
| 500 Apache log rows | 47,860 | 15,431 | 7,017 | 5,534 | 5,451 |

The last three columns share a vocabulary size in each row. Document BPE
can merge across words within a record. It gave shorter sequences than the
recursive table on all four splits. [Read the controls and training results](docs/minimum.md)
or inspect [the full BPE comparison](results/minimum/bpe_controls.json).
The document-wide control measures representation only.

In 27 saved synthetic pilot runs, the line-preserving model had lower mean
bits per byte than the original BPE at equal steps and higher mean bits per
byte at approximately equal corpus passes. Recovered text was exact for
the prepared inputs. Generated answers could still be wrong.

## How the recursive representation works

```text
text -> BPE IDs -> L1 coordinates -> L2 coordinates -> language model
language model -> inverse L2 -> inverse L1 -> BPE decode -> text
```

![Coordinate language-model pipeline](docs/assets/training_pipeline.svg)

## What Is Different

This is not prompt summarization and it is not a lossy latent code. Every
coordinate has an exact expansion:

```text
C4096 -> (token 81, token 19)
C8192 -> (C4096, C4096)
```

The decoder recursively applies those definitions until only ordinary BPE IDs
remain. Exact roundtrip is tested before a corpus is accepted.

One coordinate can therefore carry several baseline tokens while remaining one
atomic prediction step for the model.

![Recursive coordinate layers](docs/assets/recursive_coordinates.svg)

## Earlier experiments

The repository separates representation wins from modeling wins.

| experiment | baseline tokens | coordinate tokens | ratio | saved | BPB result | exact |
|---|---:|---:|---:|---:|---|---|
| Apache logs, 10k rows, greedy builder | 47,860 | 15,431 | 0.322 | 67.8% | preparation only | yes |
| TinyStories 100k, L2 16k research run | 404,056 | 206,215 | 0.510 | 49.0% | representation only | yes |
| TinyStories 10k, paired native LM | 209,377 | 132,145 | 0.631 | 36.9% | 1.7% worse | yes |
| Synthetic reasoning traces, 1k local gate | 9,867 | 4,071 | 0.413 | 58.7% | preparation only | yes |
| Synthetic reasoning traces, 10k paired LM | 95,578 | 34,784 | 0.364 | 63.6% | 4.7% BPB win | yes |

The paired 10k model generated `7.5%` more decoded bytes per second in that run,
but used a larger vocabulary and trained more slowly per optimizer step. That is
promising evidence, not a claim that coordinate training already beats BPE in
every metric.

The earlier comparison is recorded in
[`results/validated_results.json`](results/validated_results.json).

## Scoring a chosen token sequence

Token reduction alone is insufficient. A coordinate can shorten the sequence
while making the next symbol harder to predict.

```text
bits per original byte
  = tokens per original byte
    * nats per token
    / ln(2)
```

This score uses one canonical tokenization. Alternative sequences can decode
to the same text. It excludes model weights and table costs. State the budget,
byte denominator and context policy before comparing scores.

![Compression and learnability balance](docs/assets/evaluation_balance.svg)

## Design

The implementation keeps five artifacts independent:

| artifact | purpose |
|---|---|
| `tokenizer.json` | shared byte-level BPE tokenizer |
| `universe.json` | exact recursive coordinate definitions |
| `*.ids` | compact prepared baseline and coordinate streams |
| `model.pt` | model weights |
| `report.json` | configuration, losses, timing, and BPB |

Coordinate discovery is memory-bounded. Each level counts adjacent pairs,
selects recurring candidates, folds the corpus, and repeats on the new stream.
It does not materialize every possible n-gram.

Special document boundary IDs are never folded. The model can therefore learn
and emit a normal explicit end-of-text token.

## Install

Python 3.10+ is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Hugging Face datasets are optional:

```bash
pip install -e ".[datasets]"
```

## Quick Start

Prepare one paired corpus:

```bash
python prepare.py \
  --input examples/data/mini_stories.jsonl \
  --output artifacts/mini_stories \
  --base-vocab-size 512 \
  --coordinate-layers 2 \
  --nodes-per-layer 256 \
  --coordinate-min-count 2
```

Train matched models:

```bash
python train.py \
  --data artifacts/mini_stories \
  --config configs/smoke.json \
  --representation baseline \
  --output checkpoints/baseline

python train.py \
  --data artifacts/mini_stories \
  --config configs/smoke.json \
  --representation coordinate \
  --output checkpoints/coordinate
```

Compare them:

```bash
python compare.py \
  --baseline checkpoints/baseline/report.json \
  --coordinate checkpoints/coordinate/report.json
```

Generate model-visible IDs and decoded text:

```bash
python generate.py \
  --checkpoint checkpoints/coordinate \
  --prompt "Mina carried a red kite" \
  --max-new-tokens 120
```

Evaluate BPB and decoded throughput:

```bash
python evaluate.py \
  --checkpoint checkpoints/coordinate \
  --data artifacts/mini_stories \
  --prompt "The little robot found" \
  --max-new-tokens 160
```

## Hugging Face Corpus

Prepare TinyStories without changing the training code:

```bash
python prepare.py \
  --hf-dataset roneneldan/TinyStories \
  --hf-split train \
  --text-field text \
  --limit 100000 \
  --output artifacts/tinystories_100k \
  --base-vocab-size 4096 \
  --coordinate-layers 2 \
  --nodes-per-layer 16000 \
  --coordinate-min-count 4
```

The prepared tokenizer and universe are cached in the output directory.
Subsequent training runs load them directly and never rebuild the coordinate
vocabulary.

## Synthetic Math Corpus

Generate a structured arithmetic corpus:

```bash
python make_math_dataset.py \
  --output artifacts/math_synthetic/math_20000.jsonl \
  --count 20000 \
  --allow-negative
```

Then prepare and train it with:

```bash
python prepare.py \
  --input artifacts/math_synthetic/math_20000.jsonl \
  --output artifacts/math_synthetic_prepared \
  --base-vocab-size 2048 \
  --coordinate-layers 2 \
  --nodes-per-layer 4096

python train.py \
  --data artifacts/math_synthetic_prepared \
  --config configs/math_local.json \
  --representation coordinate \
  --output checkpoints/math_coordinate
```

The first local 20k probe reached `63.4%` fewer validation tokens with exact
roundtrip. At 600 small-model steps, coordinate BPB was `4.8%` worse than the
baseline, which makes this a useful learnability stress test rather than a
final win claim.

## Synthetic Reasoning Traces

The short and long trace controls use `make_reasoning_trace_dataset.py`
with seed 52 and either 1,000 or 10,000 rows. The tagged records include
the problem, steps and final answer. See [the split counts and exact
reconstruction checks](docs/minimum.md) for the full comparison.

## Python API

```python
from coordcompresscodeclm import (
    CorpusPreparer,
    LanguageModelTrainer,
    PreparedCorpus,
    TrainConfig,
)

preparer = CorpusPreparer(
    base_vocab_size=4096,
    coordinate_layers=2,
    nodes_per_layer=16000,
)

report = preparer.prepare(
    build_documents=train_build,
    selection_documents=train_selection,
    validation_documents=validation,
    output_dir="artifacts/corpus",
)

config = TrainConfig.from_file("configs/reference.json")
trainer = LanguageModelTrainer(
    PreparedCorpus("artifacts/corpus"),
    config,
    "checkpoints/coordinate",
)
training_report = trainer.train()
```

Lower-level coordinate usage:

```python
from coordcompresscodeclm import UniverseBuilder

documents = [
    [81, 19, 81, 19, 42, 7],
    [81, 19, 81, 19, 42, 7],
]

universe = UniverseBuilder(
    layers=2,
    nodes_per_layer=128,
    min_count=2,
    selection_min_count=0,
).fit(documents, base_vocab_size=100)

encoded = universe.encode(documents[0])
restored = universe.decode(encoded)

assert restored == documents[0]
```

## Repository Structure

```text
CoordCompressCodecLM/
├── src/                  library code
├── tests/                exactness and training smoke tests
├── configs/              reproducible model configurations
├── examples/             small local corpus
├── docs/                 method, protocol, findings, and limitations
├── results/              curated machine-readable results
├── prepare.py            freeze a paired corpus
├── train.py              train or resume one model
├── evaluate.py           measure BPB and decoded throughput
├── generate.py           inspect IDs and decoded output
└── compare.py            compare matched reports
```

## Research Status

What is established:

- Coordinate encoding and decoding are lossless.
- Recursive layers can reduce model-visible token count substantially.
- At 19,893 total IDs, the revised 10k-discovery TinyStories table saved 50.54% of response positions against 4,096-ID BPE.
- The pilot initialized new input and output rows using child averages.
- Decoded bytes per second measures text throughput separately from accuracy.

What remains open:

- Matching or beating baseline BPB reliably across datasets and model sizes.
- Reducing the softmax and embedding cost of large coordinate vocabularies.
- Establishing quality parity with long, compute-matched training runs.
- Learning transferable coordinate universes across domains.

See [docs/findings.md](docs/findings.md) for the evidence and
[docs/limitations.md](docs/limitations.md) for the failure modes.

## Related Project

[CoordCompressCodec](https://github.com/mito0o852/CoordCompressCodec) provides
the general-purpose lossless coordinate file codec. This repository studies the
separate language-model question: using reversible coordinates as the model's
training and generation vocabulary.

## License

CoordCompressCodecLM is released under the
[CoordCompressCodec Non-Commercial License](LICENSE).

Non-commercial use is permitted. Commercial use requires prior written
permission from Moustapha Oumar.
