# Seed Replication: TinyStories 100k L2 1k

Date: 2026-06-28

Question: Does the TinyStories 100k L2 1k coordinate BPB advantage replicate
across random seeds?

## Setup

- Dataset artifact: `artifacts/tinystories_100k_l2_1k`
- Baseline model: 91.5M parameters
- Coordinate model: 94.7M parameters
- Coordinate token ratio: 0.654
- Tokens saved: 34.6%
- Steps: 20,000
- Batch size: 2
- Context length: 256
- Learning rate: constant 3e-4
- Device: RTX 3060 12 GB

## Results

| seed | baseline BPB | coordinate BPB | coordinate change |
|---:|---:|---:|---:|
| 31 | 0.921509 | 0.913775 | -0.839% |
| 42 | 0.917040 | 0.908767 | -0.902% |
| 123 | 0.919955 | 0.911393 | -0.931% |

Mean values:

| metric | value |
|---|---:|
| baseline BPB mean | 0.919502 |
| baseline BPB standard deviation | 0.002269 |
| coordinate BPB mean | 0.911312 |
| coordinate BPB standard deviation | 0.002505 |
| mean coordinate change | -0.891% |
| coordinate change standard deviation | 0.047% |

## Interpretation

The L2 1k coordinate result is no longer a single-run accident. Across three
seeds, the coordinate model consistently improves BPB by about 0.9% while
reducing validation sequence length by 34.6%.

This is the strongest result so far and should become the center of the paper.

## Remaining Caution

The improvement is small. A paper should still include:

- stronger baseline tuning;
- learning-rate schedule;
- at least one non-TinyStories dataset;
- clean timing reruns.
