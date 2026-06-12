# Experimental Protocol

## Question

Does a reversible coordinate representation reduce the model-visible sequence
enough to improve language-model efficiency without reducing predictive quality?

## Controlled Comparison

Baseline and coordinate runs must use:

- the same original documents;
- the same train and validation split;
- one shared BPE tokenizer;
- the same model dimensions;
- the same optimizer and update budget;
- the same random seed where practical;
- the same original validation byte denominator.

The coordinate model necessarily has a larger vocabulary. Parameter count,
training time, and throughput must therefore be reported rather than assumed
equal.

## Primary Metric

```text
BPB = validation nats/token
      * validation target tokens
      / original validation bytes
      / ln(2)
```

Lower is better.

## Required Secondary Metrics

| metric | reason |
|---|---|
| coordinate token ratio | measures sequence-length reduction |
| exact roundtrip | detects representation corruption |
| nats per token | measures coordinate predictability |
| parameter count | exposes vocabulary cost |
| training tokens per second | measures optimizer throughput |
| decoded bytes per second | measures useful generation throughput |
| repeated bigram ratio | detects degenerate loops |
| EOS stop rate | detects termination failures |

## Data Partitions

The preparation command creates three partitions:

1. `train-build`: tokenizer and candidate discovery.
2. `train-selection`: reject candidates that do not recur outside discovery.
3. `validation`: final BPB and quality measurement only.

Both training partitions are used for model optimization after the universe has
been frozen.

## Reporting Rule

Do not claim a model win from token reduction alone.

```text
representation win:
  coordinate token ratio < 1

predictive efficiency win:
  coordinate BPB < baseline BPB

throughput win:
  coordinate decoded bytes/second > baseline decoded bytes/second

quality win:
  matched human or task evaluation is equal or better
```
