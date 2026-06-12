# Synthetic Math Dataset Probe

Date: 2026-06-12

## Purpose

Validate CoordCompressCodecLM on a structured arithmetic domain inspired by the
earlier `LLM-Domain-Temperature` experiment.

The old project used tagged records like:

```text
<record>
<domain> arithmetic
<task> solve
<operation> addition
<a> 81
<b> 14
<prompt> Return only the integer: 81 + 14.
<final> 95
</record>
```

This repo now has `make_math_dataset.py`, which generates similar records with
addition, subtraction, multiplication, and exact integer division.

## Commands

```bash
python make_math_dataset.py \
  --output artifacts/math_synthetic/math_20000.jsonl \
  --count 20000 \
  --seed 42 \
  --max-value 999 \
  --max-factor 99 \
  --allow-negative
```

```bash
python prepare.py \
  --input artifacts/math_synthetic/math_20000.jsonl \
  --output artifacts/math_synthetic_prepared \
  --base-vocab-size 2048 \
  --coordinate-layers 2 \
  --nodes-per-layer 4096 \
  --coordinate-min-count 3 \
  --selection-min-count 1 \
  --train-ratio 0.95 \
  --selection-ratio 0.05 \
  --seed 42
```

```bash
python train.py \
  --data artifacts/math_synthetic_prepared \
  --config configs/math_local.json \
  --representation baseline \
  --output checkpoints/math_baseline_20k_600

python train.py \
  --data artifacts/math_synthetic_prepared \
  --config configs/math_local.json \
  --representation coordinate \
  --output checkpoints/math_coordinate_20k_600
```

## Preparation Result

| metric | value |
|---|---:|
| documents | 20,000 |
| validation documents | 1,000 |
| validation bytes | 181,203 |
| baseline validation tokens | 64,751 |
| coordinate validation IDs | 23,720 |
| coordinate ratio | 0.366 |
| token saving | 63.4% |
| coordinate nodes | 8,192 |
| exact roundtrip | yes |

## 600-Step Local Training Result

| model | params | val tokens | ratio | nats/token | BPB | train time |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 629,376 | 64,751 | 1.000 | 1.146 | 0.591 | 23.0s |
| coordinate | 2,202,240 | 23,720 | 0.366 | 3.278 | 0.619 | 46.9s |

## Interpretation

The coordinate stream is much shorter:

```text
64,751 -> 23,720 validation targets
```

That is a strong representation win. At this short 600-step local budget, it is
not yet a predictive efficiency win:

```text
baseline BPB:   0.591
coordinate BPB: 0.619
relative gap:   4.8% worse
```

The reason is the familiar tradeoff:

```text
coordinate tokens carry more information,
so nats/token is higher.
```

The math domain is therefore an excellent stress test. It compresses extremely
well, but a coordinate model still needs better learnability or longer training
to convert token savings into lower BPB.

## Generation Check

Prompt:

```text
<record>
<domain> arithmetic
<task> solve
<operation> addition
<a> 25
<b> 759
<prompt> Compute exactly: 25 + 759.
<scratch>
```

After 600 steps, both models produce structured endings and reach EOS, but they
do not reliably solve the arithmetic. This run validates the compression and
training pipeline, not arithmetic competence.

