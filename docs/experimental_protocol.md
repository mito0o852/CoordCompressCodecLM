# Experimental Protocol

## Question

Does a reversible coordinate representation reduce the model-visible sequence
enough to improve language-model efficiency without reducing predictive quality?

## Manuscript protocol

The [follow-up](minimum.md) separates a parser-only comparison, a dictionary
rebuild, and a vocabulary-matched BPE control with and without the default
pre-tokenizer split. Only the earlier BPE and recursive variants entered the
training pilot. Its two budgets match steps or approximate corpus passes.
Canonical BPB scores one path using every validation target except the first
stream ID. The last partial context contributes to the score.

## Paired model comparison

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

1. The build split supplies discovery pairs and helps train the base tokenizer.
2. The selection split also trains BPE and filters pairs for recurrence.
3. The validation split supplies counts, loss and quality checks.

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
