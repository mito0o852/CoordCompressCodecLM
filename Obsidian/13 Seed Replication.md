# Seed Replication

Source note: [[../results/seed_replication_tinystories_100k_l2_1k]]

## Question

Does the TinyStories 100k L2 1k result replicate across random seeds?

## Setup

- Artifact: `artifacts/tinystories_100k_l2_1k`
- Steps: 20k
- Coordinate setting: L2 1k/layer
- Baseline parameters: 91.5M
- Coordinate parameters: 94.7M
- Coordinate token reduction: 34.6%
- Seeds: 31, 42, 123

## Result

| seed | baseline BPB | coordinate BPB | coordinate change |
|---:|---:|---:|---:|
| 31 | 0.921509 | 0.913775 | -0.839% |
| 42 | 0.917040 | 0.908767 | -0.902% |
| 123 | 0.919955 | 0.911393 | -0.931% |

## Summary Statistics

| metric | value |
|---|---:|
| baseline mean BPB | 0.919502 |
| coordinate mean BPB | 0.911312 |
| mean improvement | 0.891% |
| improvement standard deviation | 0.047% |

## Interpretation

This is the strongest evidence so far. The coordinate result replicated across
all three seeds, and the variance of the improvement is low.

The claim can now move from:

> one 100k run slightly improved BPB

to:

> in a 3-seed TinyStories 100k study, L2 1k coordinates reduced sequence length
> by 34.6% and improved mean BPB by 0.89%.

## Paper Use

This should become a main result table, not an appendix-only result.
