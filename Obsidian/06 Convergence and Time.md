# Convergence and Time

## Short Answer

The coordinate system does not clearly converge faster in wall-clock time yet.
It covers more original text per optimizer update, but each coordinate token is
harder to predict and the vocabulary is larger.

## TinyStories 100k Thresholds

| model | BPB <= 1.20 | BPB <= 1.10 | BPB <= 1.00 | BPB <= 0.95 | BPB <= 0.922 |
|---|---:|---:|---:|---:|---:|
| baseline BPE | 3.8k / 317s | 6.3k / 525s | 11.9k / 990s | 15.5k / 1289s | final eval only |
| coordinate L2 1k | 4.6k / 390s | 7.3k / 619s | 12.0k / 1019s | 16.0k / 1360s | 19.4k / 1650s |
| coordinate L2 2k | 5.2k / 452s | 8.3k / 722s | 13.5k / 1172s | 19.2k / 1667s | not reached |
| coordinate L2 4k | 6.5k / 594s | 10.8k / 986s | 19.3k / 1765s | not reached | not reached |

## Interpretation

Coordinate training has two opposing forces:

- positive: fewer model-visible tokens per original byte;
- negative: higher nats/token and larger vocabulary cost.

In current code, the negative side cancels the convergence-speed advantage.

## Paper Wording

Use:

> Coordinate training increases original-byte coverage per optimizer update, but
> does not yet show a clear wall-clock convergence advantage in the reference
> implementation.

Avoid:

> Coordinate training converges faster.

That claim is not proven yet.
