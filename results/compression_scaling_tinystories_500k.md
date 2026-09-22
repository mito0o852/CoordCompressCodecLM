# Compression Scaling: TinyStories 100k to 500k

Date: 2026-06-27

Question: Does the coordinate compression ratio improve when the source corpus
grows from 100k to 500k TinyStories documents?

## Results

| corpus | coordinate nodes | baseline validation tokens | coordinate validation IDs | ratio | saved | exact |
|---|---:|---:|---:|---:|---:|---|
| TinyStories 100k | L2 1k/layer | 1,110,484 | 725,824 | 0.654 | 34.6% | yes |
| TinyStories 500k | L2 1k/layer | 5,715,101 | 3,731,493 | 0.653 | 34.7% | yes |
| TinyStories 100k | L2 2k/layer | 1,110,484 | 676,698 | 0.609 | 39.1% | yes |
| TinyStories 500k | L2 2k/layer | 5,715,101 | 3,476,883 | 0.608 | 39.2% | yes |

## Interpretation

At fixed coordinate vocabulary size, compression is already stable by 100k
TinyStories documents. Increasing the preparation corpus to 500k does not
materially improve the validation token ratio for L2 1k or L2 2k.

This is useful for the paper:

- It suggests the coordinate universe is not underfit for recurring pair
  discovery at 100k.
- The larger-data question should move from representation compression to model
  training behavior: whether a coordinate model trained on more source text can
  preserve or improve BPB more reliably than the 100k run.
- Fixed-node scaling is predictable, which makes ablations easier to explain.

## Next Training Candidate

The best candidate remains L2 1k:

- 34.6-34.7% token reduction
- near-baseline parameter count
- first observed BPB win at 100k / 20k steps

The next serious run should train matched baseline and L2 1k coordinate models
on the 500k prepared artifact.
