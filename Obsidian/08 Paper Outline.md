# Paper Outline

## Working Title

Lossless Recursive Coordinate Tokens for Shorter Language-Model Training
Sequences

## Abstract Skeleton

We study a lossless coordinate representation for language-model training. A
byte-level BPE stream is folded by recurring adjacent pairs into recursive
coordinate tokens with exact inverse decoding. This reduces the number of
model-visible targets while preserving the original text. We evaluate matched
causal Transformer baselines on TinyStories and report bits per original byte,
not raw token loss. In a 3-seed TinyStories 100k study, L2 1k coordinates
reduce validation length by 34.6% and improve mean BPB by 0.89%; on TinyStories
500k, the same setting reaches BPB parity after 40k steps.

## Sections

1. Introduction
   - token length is a training bottleneck
   - token count reduction is not enough
   - need exact decode and fair BPB metric
2. Method
   - BPE base tokenizer
   - coordinate discovery
   - recursive coordinate universe
   - exact inverse expansion
3. Experimental Protocol
   - matched baseline and coordinate models
   - same original documents
   - same architecture
   - same BPB denominator
4. Results
   - token reduction table
   - BPB table
   - coordinate-vocabulary sweep
   - 100k and 500k scaling
   - seed replication
   - learning-rate schedule stress test
5. Convergence Analysis
   - BPB thresholds
   - original bytes per update
   - wall-clock caveats
6. Limitations
   - not clearly faster in wall-clock time
   - raw generation quality mixed
   - still needs more datasets
   - TinyStories only so far
7. Future Work
   - repeated seeds
   - LR schedules
   - mixed precision
   - non-story datasets
   - optimized softmax / factorized output

## Main Figure Ideas

- Figure 1: coordinate pipeline.
- Figure 2: token savings versus BPB for L2 1k, 2k, 4k, 16k.
- Figure 3: BPB over optimizer steps.
- Figure 4: compression ratio 100k versus 500k.
- Figure 5: raw loss versus BPB explanation.
- Figure 6: seed replication result with mean and error bars.
- Figure 7: constant LR versus cosine schedule for baseline and coordinate.

## Core Claim

A small recursive-coordinate vocabulary can reduce model-visible sequence length
by about one third while preserving or slightly improving predictive efficiency
in BPB on TinyStories.
