# Experiment Ledger

Raw machine-readable data is in [[data/run_ledger.csv]].

## Main Runs

| run | corpus | representation | params | steps | saved | nats/token | BPB | result |
|---|---|---|---:|---:|---:|---:|---:|---|
| TinyStories 10k baseline | 10k | BPE | 91.5M | 10k | 0.0% | 2.795016 | 1.041248 | baseline |
| TinyStories 10k coordinate L2 8k | 10k | coordinate | 116.7M | 10k | 47.0% | 6.118476 | 1.207398 | worse |
| TinyStories 100k baseline | 100k | BPE | 91.5M | 20k | 0.0% | 2.494143 | 0.921509 | baseline |
| TinyStories 100k coordinate L2 16k | 100k | coordinate | 140.7M | 10k | 52.9% | 7.195247 | 1.251364 | worse |
| TinyStories 100k coordinate L2 4k | 100k | coordinate | 104.1M | 20k | 43.8% | 4.802159 | 0.997994 | worse |
| TinyStories 100k coordinate L2 2k | 100k | coordinate | 97.8M | 20k | 39.1% | 4.181499 | 0.941440 | close, worse |
| TinyStories 100k coordinate L2 1k | 100k | coordinate | 94.7M | 20k | 34.6% | 3.783925 | 0.913775 | wins by 0.8% |
| TinyStories 500k baseline | 500k | BPE | 91.5M | 40k | 0.0% | 2.285171 | 0.848197 | baseline |
| TinyStories 500k coordinate L2 1k | 500k | coordinate | 94.7M | 40k | 34.7% | 3.500301 | 0.848285 | parity, 0.01% worse |

## Seed Replication Summary

TinyStories 100k L2 1k was repeated for seeds 31, 42, and 123.

| metric | value |
|---|---:|
| baseline mean BPB | 0.919502 |
| coordinate mean BPB | 0.911312 |
| mean coordinate improvement | 0.891% |
| improvement standard deviation | 0.047% |
| tokens saved | 34.6% |

Exact seed-level data is in [[data/seed_replication_100k_l2_1k.csv]].

## Important Artifacts

| artifact | purpose |
|---|---|
| `artifacts/tinystories_100k_l2_1k` | best 100k coordinate corpus |
| `artifacts/tinystories_500k_l2_1k` | best 500k coordinate corpus |
| `checkpoints/tinystories_100k_coordinate_95m_l2_1k` | best 100k coordinate checkpoint |
| `checkpoints/tinystories_500k_coordinate_95m_l2_1k` | best 500k coordinate checkpoint |
| `results/experiment_registry.json` | source registry |

## Disk Event

During the 500k baseline 20k run, the drive filled while writing an intermediate
checkpoint. Training had reached step 18k. Redundant intermediate checkpoints
were removed, a valid step-17500 checkpoint was preserved, and training resumed.

The 500k baseline BPB is valid. Its saved wall-clock timing is not clean enough
for publication and should be rerun for timing tables.
