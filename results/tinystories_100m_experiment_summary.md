# TinyStories 100M-Class Coordinate Experiments

Date: 2026-06-27

Hardware: NVIDIA GeForce RTX 3060 12 GB

## Environment

- Python: 3.11 virtual environment in `.venv`
- PyTorch: 2.11.0+cu128
- CUDA visible to PyTorch: yes
- Repository tests: 10 passed

## Model Configuration

All reported model runs use:

- context length: 256
- hidden width: 768
- attention heads: 12
- layers: 12
- batch size: 2
- AdamW learning rate: 3e-4
- weight decay: 0.1
- seed: 31
- device: cuda

## TinyStories 10k Pilot

Prepared corpus: `artifacts/tinystories_10k_l2_8k`

- documents: 10,000
- baseline validation tokens: 114,798
- coordinate validation tokens: 60,810
- coordinate token ratio: 0.530
- tokens saved: 47.0%
- exact roundtrip: yes

Matched 20k training was not run for this pilot; 10k-step results were:

| representation | parameters | validation tokens | nats/token | BPB | train seconds |
|---|---:|---:|---:|---:|---:|
| baseline | 91,544,064 | 114,798 | 2.795 | 1.041 | 582.8 |
| coordinate L2 8k | 116,709,888 | 60,810 | 6.118 | 1.207 | 703.2 |

Result: coordinate saved 47.0% tokens but BPB was 16.0% worse.

## TinyStories 100k, Large Coordinate Vocabulary

Prepared corpus: `artifacts/tinystories_100k_l2_16k`

- documents: 99,983
- baseline validation tokens: 1,110,484
- coordinate validation tokens: 522,724
- coordinate token ratio: 0.471
- tokens saved: 52.9%
- exact roundtrip: yes

10k-step results:

| representation | parameters | validation tokens | nats/token | BPB | train seconds |
|---|---:|---:|---:|---:|---:|
| baseline | 91,544,064 | 1,110,484 | 2.770 | 1.023 | 832.9 |
| coordinate L2 16k | 140,696,064 | 522,724 | 7.195 | 1.251 | 1,143.1 |

Result: coordinate saved 52.9% tokens but BPB was 22.3% worse.

## TinyStories 100k, Smaller Coordinate Vocabulary

Prepared corpus: `artifacts/tinystories_100k_l2_4k`

- documents: 99,983
- baseline validation tokens: 1,110,484
- coordinate validation tokens: 624,634
- coordinate token ratio: 0.562
- tokens saved: 43.8%
- exact roundtrip: yes

20k-step results:

| representation | parameters | validation tokens | nats/token | BPB | train seconds |
|---|---:|---:|---:|---:|---:|
| baseline | 91,544,064 | 1,110,484 | 2.494 | 0.922 | 1,662.9 |
| coordinate L2 4k | 104,126,976 | 624,634 | 4.802 | 0.998 | 1,828.1 |

Result: coordinate saved 43.8% tokens but BPB was 8.3% worse.

Generation sample with prompt `The little robot found`:

| representation | generated tok/s | decoded bytes/s | repeat ratio | EOS reached |
|---|---:|---:|---:|---|
| baseline 20k | 96.0 | 353.3 | 0.163 | no |
| coordinate L2 4k 20k | 47.5 | 282.0 | 0.041 | yes |

## Current Interpretation

The coordinate representation reliably compresses the model-visible sequence and
roundtrips exactly. The main limitation is learnability: coordinate tokens remain
harder to predict than baseline BPE tokens. Reducing the coordinate vocabulary
from 36,096 to 12,288 improved BPB substantially, suggesting that vocabulary
size and coordinate selection are the right next optimization targets.

No current run supports the claim that coordinate training beats baseline BPB.

## Recommended Next Runs

1. Sweep smaller coordinate universes on TinyStories 100k:
   - L2 1k nodes per layer
   - L2 2k nodes per layer
   - L2 4k nodes per layer, longer 40k run
2. Add a learning-rate schedule; the current constant 3e-4 setup may be leaving
   both models under-tuned.
3. Add mixed precision to increase batch size on RTX 3060.
4. Evaluate multiple prompts and report mean decoded bytes/sec, EOS rate, and
   repetition instead of relying on one prompt.
5. Only push to Hugging Face after a result is clearly reproducible and labelled
   honestly as either a positive result or a negative/diagnostic research result.

## Update: L2 1k Sweep and 500k Scaling

The later sweep found the first positive predictive-efficiency result. A
follow-up 3-seed replication confirmed the TinyStories 100k L2 1k advantage.

| corpus | model | params | steps | token ratio | saved | BPB | result |
|---|---|---:|---:|---:|---:|---:|---|
| TinyStories 100k | baseline BPE | 91.5M | 20k | 1.000 | 0.0% | 0.921509 | baseline |
| TinyStories 100k | coordinate L2 1k | 94.7M | 20k | 0.654 | 34.6% | 0.913775 | 0.8% better |
| TinyStories 100k | coordinate L2 2k | 97.8M | 20k | 0.609 | 39.1% | 0.941 | 2.2% worse |
| TinyStories 500k | baseline BPE | 91.5M | 40k | 1.000 | 0.0% | 0.848197 | baseline |
| TinyStories 500k | coordinate L2 1k | 94.7M | 40k | 0.653 | 34.7% | 0.848285 | parity, 0.01% worse |

3-seed TinyStories 100k L2 1k replication:

| seed | baseline BPB | coordinate BPB | coordinate change |
|---:|---:|---:|---:|
| 31 | 0.921509 | 0.913775 | -0.839% |
| 42 | 0.917040 | 0.908767 | -0.902% |
| 123 | 0.919955 | 0.911393 | -0.931% |

Mean coordinate BPB improvement: 0.891% with 0.047% standard deviation.

The 500k L2 1k preparation showed almost the same compression ratio as 100k:
34.7% saved versus 34.6%. At fixed coordinate vocabulary size, TinyStories
compression appears stable by 100k documents.

The strongest current paper claim is not that coordinates always beat BPE. The
more defensible claim is:

> A small recursive-coordinate vocabulary can reduce model-visible validation
> length by about 35% while preserving BPB. In a 3-seed TinyStories 100k matched
> run, it improves mean BPB by 0.891%.

This needs repeated seeds and a better tuned baseline before publication.
