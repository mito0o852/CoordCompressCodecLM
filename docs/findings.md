# Findings

The [minimum-token follow-up](minimum.md) includes shorter coordinate streams,
the effect of prompt boundaries, and a three-seed comparison at equal steps
and approximately equal passes over the data.

## Summary

The research has established that recursive coordinates can halve the number of
language-model target steps while preserving exact decode. It has not yet
established a universal quality or BPB advantage over ordinary BPE.

The document-wide BPE control with a shortest parse gave the fewest IDs
on all four structured validation splits. These controls have no trained
model comparison. See [the report](../results/minimum/bpe_controls.json).

## Earlier results

| experiment | token ratio | token saving | BPB comparison | decoded throughput | status |
|---|---:|---:|---|---|---|
| Apache logs 10k, original greedy builder | 0.322 | 67.8% | not trained | not measured | reproduced |
| TinyStories 100k L2 16k | 0.510 | 49.0% | not paired in that gate | proxy +64.5% | archived |
| TinyStories 10k native paired LM | 0.631 | 36.9% | 1.7% worse | 7.5% faster | archived |
| TinyStories 10k combined V2 gate | 0.510 | 49.0% | 1.655 BPB | model-specific | archived |

The throughput proxy is based on random-generation model timing multiplied by
decoded bytes per token. It is not a trained quality comparison.

## What Worked

### Recursive Layers

Moving from one coordinate layer to two reduced TinyStories validation targets:

```text
BPE:      404,056
L1:       261,608
L2 16k:   206,215
L2 32k:   192,224
```

### Semantic Initialization

Initializing coordinate rows from their expansions improved a short V2 gate
from about `1.689` to `1.663` BPB while preserving the `0.510` token ratio.

### Model-Aware Pruning

A held-out selector reduced the active vocabulary and repetition, although the
first version did not independently beat the frequency selector on BPB.

### Correct Throughput Measurement

Raw model tokens per second can make a compressed model appear slower even when
it produces more decoded text. The useful metric is decoded UTF-8 bytes per
second.

## What Did Not Work

- Blindly adding more recursive levels eventually increased vocabulary cost and
  prediction difficulty.
- A large coordinate vocabulary slowed the softmax and added many embedding
  rows.
- Bag-of-expansion auxiliary loss was weaker than semantic initialization.
- LoRA adaptation of a pretrained BPE model did not remove the mismatch between
  its learned vocabulary and new coordinate IDs.
- Short training runs could achieve good loss while still producing repetitive
  decoded stories.

## Present Conclusion

The codec side is ahead of the modeling side:

```text
sequence compression: demonstrated
lossless decode: demonstrated
baseline quality parity: not yet demonstrated consistently
```

The next research target is not maximum coordinate count. It is the smallest
coordinate vocabulary that lowers held-out BPB after accounting for sequence
reduction, predictability, and softmax cost.
