# Timeline Log

## 2026-06-27: Environment and Smoke Validation

- Created local Python 3.11 virtual environment.
- Installed project dependencies with datasets support.
- Replaced CPU-only PyTorch with CUDA PyTorch.
- Verified CUDA sees NVIDIA GeForce RTX 3060.
- Ran repository tests: 10 passed.

## 2026-06-27: First 100M-Class Configuration

- Added `configs/rtx3060_100m.json`.
- Model shape:
  - context length 256
  - d_model 768
  - 12 layers
  - 12 heads
  - batch size 2
- Baseline parameter count: 91.5M.
- Coordinate parameter count depends on coordinate vocabulary.

## 2026-06-27: TinyStories 10k Pilot

- Prepared `artifacts/tinystories_10k_l2_8k`.
- Token savings: 47.0%.
- Exact roundtrip: yes.
- Trained baseline and coordinate to 10k steps.
- Result: coordinate saved tokens but BPB was 16.0% worse.

Interpretation: large coordinate vocabulary was too hard to predict.

## 2026-06-27: TinyStories 100k L2 16k

- Prepared `artifacts/tinystories_100k_l2_16k`.
- Token savings: 52.9%.
- Exact roundtrip: yes.
- Coordinate model size: 140.7M.
- 10k-step result: BPB 1.251 versus baseline 1.023.

Interpretation: very strong compression, but too much vocabulary/prediction
difficulty.

## 2026-06-27: TinyStories 100k L2 4k

- Prepared `artifacts/tinystories_100k_l2_4k`.
- Token savings: 43.8%.
- Coordinate model size: 104.1M.
- 20k-step result: BPB 0.998 versus baseline 0.922.

Interpretation: smaller vocabulary substantially improved BPB, but still worse
than baseline.

## 2026-06-27: TinyStories 100k L2 1k and L2 2k Sweep

- Prepared `artifacts/tinystories_100k_l2_1k`.
- Prepared `artifacts/tinystories_100k_l2_2k`.
- L2 1k:
  - token savings 34.6%
  - parameters 94.7M
  - BPB 0.913775
  - beat baseline 0.921509 by 0.8%
- L2 2k:
  - token savings 39.1%
  - parameters 97.8M
  - BPB 0.941440
  - 2.2% worse than baseline

Interpretation: L2 1k is the current sweet spot.

## 2026-06-27: Convergence Analysis

- Computed BPB threshold crossings.
- Found coordinate L2 1k does not clearly converge faster in wall-clock time.
- Found coordinate L2 1k covers about 3,059 original bytes/update versus
  baseline 1,999 original bytes/update.

Interpretation: original-text coverage improves, but harder prediction and
vocabulary cost cancel the expected speedup in this implementation.

## 2026-06-27: TinyStories 500k Compression Scaling

- Prepared `artifacts/tinystories_500k_l2_1k`.
- Prepared `artifacts/tinystories_500k_l2_2k`.
- L2 1k saved 34.7%, almost identical to 34.6% at 100k.
- L2 2k saved 39.2%, almost identical to 39.1% at 100k.

Interpretation: compression ratio is stable from 100k to 500k at fixed node
budget.

## 2026-06-27: TinyStories 500k Training

- Trained matched baseline and coordinate L2 1k.
- Baseline run hit disk-full during intermediate checkpoint writing.
- Removed redundant intermediate checkpoints and preserved useful final/latest
  checkpoints.
- Added `configs/rtx3060_100m_nosave.json` to prevent repeated checkpoint
  folders.
- Completed 40k-step matched runs.

Final 40k result:

| model | BPB | token saved |
|---|---:|---:|
| baseline | 0.848197 | 0.0% |
| coordinate L2 1k | 0.848285 | 34.7% |

Interpretation: coordinate reaches BPB parity on 500k while using one-third
fewer validation tokens.

## 2026-06-28: Obsidian Vault

- Created this vault under `Obsidian/`.
- Organized findings into objective, method, metrics, ledger, findings,
  convergence, scaling, paper outline, next experiments, caveats, chart specs,
  and raw CSV data.
