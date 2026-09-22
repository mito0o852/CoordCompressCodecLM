# Chart Specs

These are chart recipes for the eventual paper. Raw data is in
[[data/run_ledger.csv]] and [[data/compression_scaling.csv]].

## Figure: BPB by Coordinate Vocabulary

```mermaid
xychart-beta
  title "TinyStories 100k BPB by Coordinate Size"
  x-axis ["Baseline", "L2 1k", "L2 2k", "L2 4k", "L2 16k"]
  y-axis "BPB" 0.85 --> 1.30
  bar [0.921509, 0.913775, 0.941440, 0.997994, 1.251364]
```

## Figure: Token Savings by Coordinate Vocabulary

```mermaid
xychart-beta
  title "TinyStories 100k Token Savings"
  x-axis ["L2 1k", "L2 2k", "L2 4k", "L2 16k"]
  y-axis "Tokens Saved (%)" 0 --> 60
  bar [34.6, 39.1, 43.8, 52.9]
```

## Figure: 100k vs 500k Compression Scaling

```mermaid
xychart-beta
  title "Compression Ratio Stable From 100k to 500k"
  x-axis ["100k L2 1k", "500k L2 1k", "100k L2 2k", "500k L2 2k"]
  y-axis "Coordinate Token Ratio" 0.55 --> 0.70
  bar [0.654, 0.653, 0.609, 0.608]
```

## Figure: Best Result Summary

```mermaid
xychart-beta
  title "Baseline vs Best Coordinate BPB"
  x-axis ["100k baseline", "100k coord", "500k baseline", "500k coord"]
  y-axis "BPB" 0.80 --> 0.95
  bar [0.921509, 0.913775, 0.848197, 0.848285]
```

## Paper Table: Final Results

Use [[04 Experiment Ledger]] as the source table. Include exact BPB values and
rounded values separately if space allows.

## Figure: Seed Replication

```mermaid
xychart-beta
  title "TinyStories 100k L2 1k Seed Replication"
  x-axis ["31 base", "31 coord", "42 base", "42 coord", "123 base", "123 coord"]
  y-axis "BPB" 0.90 --> 0.93
  bar [0.921509, 0.913775, 0.917040, 0.908767, 0.919955, 0.911393]
```

## Figure: LR Schedule Stress Test

```mermaid
xychart-beta
  title "TinyStories 100k Seed 31: Constant vs Cosine"
  x-axis ["Const base", "Const coord", "Cosine base", "Cosine coord"]
  y-axis "BPB" 0.82 --> 0.94
  bar [0.921509, 0.913775, 0.861562, 0.846008]
```
