# Method Summary

## Pipeline

```text
text
-> byte-level BPE IDs
-> L1 coordinate folding
-> L2 coordinate folding
-> causal Transformer training
-> inverse coordinate expansion
-> BPE decode
-> text
```

## Coordinate Token

A coordinate token is an atomic model-visible ID with an exact expansion:

```text
C4096 -> (token 81, token 19)
C8192 -> (C4096, C4096)
```

This is lossless. Coordinates are not summaries or latent codes.

## Why Loss Can Be Higher

The coordinate model predicts larger symbols. A coordinate token may encode
multiple BPE tokens, so a coordinate nats/token value of 4 is not equivalent to
a baseline nats/token value of 4.

The fair comparison is BPB:

```text
bits per original byte =
  nats_per_token * target_tokens / original_bytes / ln(2)
```

## Practical Discovery

Current experiments show a vocabulary-size tradeoff:

- L2 16k saves the most tokens but is too hard to predict.
- L2 4k is better but still worse than baseline.
- L2 2k is close.
- L2 1k currently gives the best BPB tradeoff.

## Current Architecture

All main 100M-class runs use:

- context length: 256
- d_model: 768
- layers: 12
- heads: 12
- batch size: 2
- optimizer: AdamW
- learning rate: 3e-4 constant
- device: RTX 3060 12 GB
