# CoordCompressCodecLM Research Dashboard

Status: active research vault
Last updated: 2026-06-28

## One-Sentence Claim

Recursive coordinate tokens can reduce model-visible validation length by about
35% while preserving held-out bits per original byte. In a 3-seed TinyStories
100k study, L2 1k coordinates improved mean BPB by 0.89%; the larger
TinyStories 500k run showed near-exact BPB parity at 40k steps.

## Current Best Result

| corpus | baseline BPB | coordinate BPB | token saved | interpretation |
|---|---:|---:|---:|---|
| TinyStories 100k, 20k steps, 3 seeds | 0.919502 mean | 0.911312 mean | 34.6% | coordinate wins by 0.89% mean |
| TinyStories 100k, cosine, seed 31 | 0.861562 | 0.846008 | 34.6% | coordinate wins by 1.81% |
| TinyStories 500k, 40k steps | 0.848197 | 0.848285 | 34.7% | BPB parity, coordinate 0.01% worse |

## Navigation

- [[01 Research Objective]]
- [[02 Method Summary]]
- [[03 Metrics and Definitions]]
- [[04 Experiment Ledger]]
- [[05 Main Findings]]
- [[06 Convergence and Time]]
- [[07 Compression Scaling]]
- [[08 Paper Outline]]
- [[09 Next Experiments]]
- [[10 Caveats and Risks]]
- [[11 Chart Specs]]
- [[12 Timeline Log]]
- [[13 Seed Replication]]
- [[14 LR Schedule Stress Test]]

## High-Value Takeaways

- Token reduction is real and exact: coordinate streams roundtrip back to the
  original BPE stream.
- Raw coordinate loss is expected to be higher because each coordinate token can
  stand for more original text.
- The fair metric is BPB, not raw nats/token.
- L2 1k is currently the best tradeoff: enough compression to matter, small
  enough vocabulary to remain learnable, and replicated across 3 seeds.
- A first warmup+cosine stress test improved both models and increased the
  coordinate BPB advantage on seed 31.
- Larger coordinate vocabularies save more tokens but currently hurt BPB.
- Time-to-convergence is not clearly faster yet; original-text coverage per
  optimizer update is higher, but the coordinate target is harder.

## Current Paper Posture

Ready for a serious technical-paper draft. The strongest result is now a
3-seed TinyStories 100k replication where coordinate L2 1k improves mean BPB by
0.89% while saving 34.6% validation tokens. The paper should still avoid an
over-strong claim that the method universally beats BPE.
