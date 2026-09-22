# Convergence Analysis: TinyStories 100k

Date: 2026-06-27

Baseline checkpoint: `checkpoints/tinystories_100k_baseline_100m`

Coordinate checkpoints:

- `checkpoints/tinystories_100k_coordinate_95m_l2_1k`
- `checkpoints/tinystories_100k_coordinate_98m_l2_2k`
- `checkpoints/tinystories_100k_coordinate_104m_l2_4k`

## Final 20k-Step Result

| model | params | token ratio | saved | BPB | vs baseline |
|---|---:|---:|---:|---:|---:|
| baseline BPE | 91.5M | 1.000 | 0.0% | 0.922 | baseline |
| coordinate L2 1k | 94.7M | 0.654 | 34.6% | 0.914 | 0.8% better |
| coordinate L2 2k | 97.8M | 0.609 | 39.1% | 0.941 | 2.2% worse |
| coordinate L2 4k | 104.1M | 0.562 | 43.8% | 0.998 | 8.3% worse |

The best current result is L2 1k. It is the first run where the coordinate
model both reduces model-visible tokens and improves held-out bits per original
byte.

## Time-To-Threshold

Threshold crossings are computed from saved validation history using each run's
held-out original-byte denominator.

| model | BPB <= 1.20 | BPB <= 1.10 | BPB <= 1.00 | BPB <= 0.95 | BPB <= 0.922 |
|---|---:|---:|---:|---:|---:|
| baseline BPE | 3.8k steps / 317s | 6.3k / 525s | 11.9k / 990s | 15.5k / 1289s | final eval only |
| coordinate L2 1k | 4.6k / 390s | 7.3k / 619s | 12.0k / 1019s | 16.0k / 1360s | 19.4k / 1650s |
| coordinate L2 2k | 5.2k / 452s | 8.3k / 722s | 13.5k / 1172s | 19.2k / 1667s | not reached |
| coordinate L2 4k | 6.5k / 594s | 10.8k / 986s | 19.3k / 1765s | not reached | not reached |

This does not yet show faster wall-clock convergence to the same BPB threshold.
The coordinate representation covers more original text per visible token, but
its next-token prediction is harder and the larger vocabulary adds softmax cost.

## Original-Text Coverage Estimate

Each optimizer update uses 512 model-visible tokens because batch size is 2 and
context length is 256. Using validation bytes per visible token as an estimate:

| model | bytes per visible token | original bytes per update | approximate original bytes/sec |
|---|---:|---:|---:|
| baseline BPE | 3.905 | 1,999 | 24,045 |
| coordinate L2 1k | 5.974 | 3,059 | 35,972 |
| coordinate L2 2k | 6.408 | 3,281 | 37,787 |
| coordinate L2 4k | 6.942 | 3,554 | 38,885 |

The method's computational argument is real: coordinate training exposes each
optimizer step to substantially more original text. The current bottleneck is
learnability and vocabulary cost, not representation exactness.

## Current Paper Claim Candidate

On TinyStories 100k with a 95M-parameter coordinate model and a 91.5M-parameter
baseline, L2 1k recursive coordinates reduce validation sequence length by
34.6% and improve held-out BPB by 0.8% after 20k optimizer steps.

This claim is promising but still needs repeated seeds, a larger-data run, and a
stronger baseline schedule before being treated as paper-ready.
