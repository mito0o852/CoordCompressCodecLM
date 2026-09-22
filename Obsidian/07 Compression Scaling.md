# Compression Scaling

Source note: [[../results/compression_scaling_tinystories_500k]]

## Question

Does the coordinate compression ratio improve when TinyStories grows from 100k
to 500k documents?

## Result

| corpus | coordinate nodes | baseline validation tokens | coordinate validation IDs | ratio | saved |
|---|---:|---:|---:|---:|---:|
| TinyStories 100k | L2 1k/layer | 1,110,484 | 725,824 | 0.654 | 34.6% |
| TinyStories 500k | L2 1k/layer | 5,715,101 | 3,731,493 | 0.653 | 34.7% |
| TinyStories 100k | L2 2k/layer | 1,110,484 | 676,698 | 0.609 | 39.1% |
| TinyStories 500k | L2 2k/layer | 5,715,101 | 3,476,883 | 0.608 | 39.2% |

## Interpretation

Compression ratio is effectively stable. More documents do not materially
increase compression at fixed coordinate node budgets.

This is good for experimental design:

- 100k runs are useful for fast ablations.
- 500k runs test model behavior, not representation discovery.
- Fixed-node coordinate settings behave predictably.
