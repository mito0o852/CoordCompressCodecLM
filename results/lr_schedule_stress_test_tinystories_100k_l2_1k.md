# LR Schedule Stress Test: TinyStories 100k L2 1k

Date: 2026-06-28

Question: Does the coordinate result survive a stronger learning-rate schedule?

## Setup

- Dataset artifact: `artifacts/tinystories_100k_l2_1k`
- Seed: 31
- Steps: 20,000
- Schedule: 1,000-step warmup, cosine decay
- Peak LR: 3e-4
- Minimum LR: 3e-5
- Baseline parameters: 91.5M
- Coordinate parameters: 94.7M
- Coordinate token ratio: 0.654
- Tokens saved: 34.6%

## Result

| model | nats/token | BPB |
|---|---:|---:|
| baseline BPE | 2.331892 | 0.861562 |
| coordinate L2 1k | 3.503303 | 0.846008 |

Coordinate BPB change: -1.805%.

## Interpretation

The scheduled baseline is much stronger than the previous constant-LR baseline,
but the scheduled coordinate run also improves and wins by a larger margin than
the constant-LR seed-31 run.

This is important because it weakens the concern that the coordinate result only
appears because the baseline was undertrained or badly scheduled.

## Remaining Work

This schedule stress test has only been run for seed 31. Repeat it for seeds 42
and 123 before using it as a main paper result.
