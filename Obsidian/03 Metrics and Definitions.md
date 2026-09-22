# Metrics and Definitions

## Raw Loss

Raw loss is nats per model-visible token.

This is not directly comparable between baseline and coordinate models because
the model-visible token units are different.

## BPB

BPB means bits per original byte. Lower is better.

```text
BPB = validation_nats_per_token
      * validation_target_tokens
      / original_validation_bytes
      / ln(2)
```

This is the primary metric.

## Token Ratio

```text
token_ratio = coordinate_validation_tokens / baseline_validation_tokens
```

Lower means fewer model-visible tokens.

## Tokens Saved

```text
tokens_saved = 1 - token_ratio
```

## Exact Roundtrip

Coordinate decode must reconstruct the original BPE ID sequence exactly. Any
run without exact roundtrip is invalid.

## Time-to-Threshold

For convergence analysis, record when each run first reaches BPB thresholds such
as:

- BPB <= 1.20
- BPB <= 1.10
- BPB <= 1.00
- BPB <= 0.95
- BPB <= matched baseline final BPB

## Original-Text Coverage

Coordinate tokens cover more original bytes per visible token.

For TinyStories 100k:

| model | bytes per visible token | original bytes per update |
|---|---:|---:|
| baseline BPE | 3.905 | 1,999 |
| coordinate L2 1k | 5.974 | 3,059 |
| coordinate L2 2k | 6.408 | 3,281 |
| coordinate L2 4k | 6.942 | 3,554 |

This supports the efficiency argument, but it has not yet produced a clear
wall-clock convergence win.
