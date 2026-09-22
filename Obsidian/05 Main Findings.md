# Main Findings

## Finding 1: Coordinate Compression Is Reliable

Coordinate preparation consistently passes exact roundtrip validation.

Token savings:

| corpus | coordinate setting | saved |
|---|---|---:|
| TinyStories 100k | L2 1k | 34.6% |
| TinyStories 100k | L2 2k | 39.1% |
| TinyStories 100k | L2 4k | 43.8% |
| TinyStories 100k | L2 16k | 52.9% |
| TinyStories 500k | L2 1k | 34.7% |
| TinyStories 500k | L2 2k | 39.2% |

## Finding 2: More Coordinates Is Not Always Better

Larger coordinate vocabularies save more tokens but are harder to predict.

On TinyStories 100k:

| setting | saved | BPB |
|---|---:|---:|
| baseline | 0.0% | 0.921509 |
| L2 1k | 34.6% | 0.913775 |
| L2 2k | 39.1% | 0.941440 |
| L2 4k | 43.8% | 0.997994 |
| L2 16k | 52.9% | 1.251364 |

The sweet spot is currently L2 1k.

## Finding 3: BPB Can Be Preserved

The strongest result is that L2 1k preserves BPB while reducing tokens by about
one third.

| corpus | baseline BPB | coordinate BPB | conclusion |
|---|---:|---:|---|
| TinyStories 100k, 20k, 3-seed mean | 0.919502 | 0.911312 | replicated coordinate win |
| TinyStories 500k, 40k | 0.848197 | 0.848285 | parity |

Across seeds 31, 42, and 123 on TinyStories 100k, coordinate L2 1k improved BPB
in every run. The mean improvement was 0.891%, with standard deviation 0.047%.

## Finding 4: Convergence Is Not Clearly Faster Yet

Coordinate tokens expose more original text per optimizer update, but prediction
is harder. Current runs do not prove a wall-clock convergence win.

## Finding 4b: Cosine Scheduling Strengthens The Seed-31 Result

With a 1k-step warmup and cosine decay, both baseline and coordinate improve
substantially on TinyStories 100k seed 31.

| model | BPB |
|---|---:|
| scheduled baseline | 0.861562 |
| scheduled coordinate L2 1k | 0.846008 |

Coordinate wins by 1.805% while saving 34.6% validation tokens. This is only
one scheduled seed so far, but it weakens the concern that the coordinate result
depends on a weak constant-LR baseline.

## Finding 5: Compression Ratio Is Stable From 100k to 500k

At fixed node budget, the validation token ratio barely changes between 100k
and 500k TinyStories documents.

This suggests 100k is enough to estimate the coordinate compression ratio for
these node budgets.
