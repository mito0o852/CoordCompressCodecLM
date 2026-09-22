# LR Schedule Stress Test

Source note: [[../results/lr_schedule_stress_test_tinystories_100k_l2_1k]]

## Question

Does coordinate L2 1k still win when both baseline and coordinate use a stronger
warmup+cosine learning-rate schedule?

## Setup

- Dataset: TinyStories 100k
- Coordinate setting: L2 1k/layer
- Seed: 31
- Steps: 20k
- Schedule: 1k warmup, cosine decay
- Peak LR: 3e-4
- Minimum LR: 3e-5

## Result

| model | nats/token | BPB |
|---|---:|---:|
| baseline BPE | 2.331892 | 0.861562 |
| coordinate L2 1k | 3.503303 | 0.846008 |

Coordinate wins by 1.805% BPB while saving 34.6% validation tokens.

## Interpretation

This is a strong stress-test result. The baseline improved substantially with
cosine scheduling, but coordinate improved even more. It suggests the coordinate
result is not merely an artifact of a weak constant-LR baseline.

## Caution

Only seed 31 has been tested with the schedule. Repeat seeds 42 and 123 before
making this a central paper table.
