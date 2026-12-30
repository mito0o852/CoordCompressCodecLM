# Reproducing the compression study

[Lossless Recursive Tokenization and Adaptive Byte Coding](../docs/recursive-compression.pdf)

Moustapha Oumar · December 26, 2026

## Check the paper without training

Place both repositories in the same parent directory. The commands below start
in that directory. Use Python 3.10 or newer.

```sh
git clone https://github.com/mito0o852/CoordCompressCodec
git clone https://github.com/mito0o852/CoordCompressCodecLM
python3 CoordCompressCodecLM/reproduction/verify.py
```

The verifier uses only the standard library. It checks both PDF hashes and the
[twelve saved reports](manifest.json), recomputes 27 pilot scores, tests the
saved reconstruction flags, and compares the generated table rows to
[the original LaTeX table source](results.tex). This step reads recorded
measurements. The next sections describe how to repeat the experiments.

| Paper result | Public files |
|---|---|
| Worked examples and Table 11 | [Example code and binary vectors](https://github.com/mito0o852/CoordCompressCodec/blob/main/scripts/paper_examples.py) |
| Tables 2–3, Figures 15–16 | [Minimum parser](../src/minimum.py), [paired runs](../compare_minimum.py), [BPE controls](../compare_bpe.py), [six reports](../results/minimum/) |
| Tables 4 and 6 | [TinyStories experiment](../minimum_coordinate_experiment.py), [recorded counts](../outputs/) |
| Table 5 | [Overlap test](../scripts/check_story_overlap.py), [measurements](../outputs/tinystories_overlap.json) |
| Tables 7–8 | [Pilot runs](../results/minimum/training.json), [interpretation](../docs/minimum.md) |
| Tables 9–10 | [DCC2 source](https://github.com/mito0o852/CoordCompressCodec/blob/main/native/mix.cpp), [archive results](https://github.com/mito0o852/CoordCompressCodec/blob/main/docs/archive_results.json), [byte study](https://github.com/mito0o852/CoordCompressCodec/blob/main/results/minimum_bytes.json) |

Appendix A describes the author's original working directory. This public
layout splits the same twelve reports between the two packages. The four
story reports are in this repository's `outputs/`. The byte-table report
is in `CoordCompressCodec/results/`. The [LM source used for the study](https://github.com/mito0o852/CoordCompressCodecLM/tree/e3df408ad432bbf2030ff2c75db53356143b4608)
preserves the paper's training implementation. The integrated version on
`main` also supports the learning-rate schedule and checkpoint history from
the earlier research branch. The paper used AdamW with a constant rate.

## Build, test and run the examples

The reference environment used Python 3.13.3, the [listed dependencies](requirements.txt)
and a C++17 compiler available as `c++`. If macOS cannot find the C++ standard
headers, set the SDK paths in the [codec guide](https://github.com/mito0o852/CoordCompressCodec/blob/main/docs/archive.md).

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r CoordCompressCodecLM/reproduction/requirements.txt -e ./CoordCompressCodecLM
python CoordCompressCodecLM/reproduction/replay.py --output runs/smoke
```

Use a fresh output folder for each run. The smoke run builds the native
encoder, runs both test suites and checks exact decoding on short examples.
It requires no external dataset.

## Repeat the token comparisons

The download script is optional if you already have the matching input.
It checks file hashes before saving and leaves existing files alone.

```sh
python CoordCompressCodec/scripts/fetch_samples.py --only apache_logs
python CoordCompressCodecLM/reproduction/replay.py --mode structured --output runs/structured
```

The three synthetic cases come from the two arithmetic generators. The fourth
uses 10,000 log rows. This mode checks the split sizes, target counts, token
and dictionary hashes, and the BPE comparisons against the stored results.
For an optional new training run, use the following command in a separate
directory. Results can vary by hardware and random seed.

```sh
(cd CoordCompressCodecLM && python compare_minimum.py --cases pilot --train-pilot --device cpu --work artifacts/pilot --output artifacts/pilot-reports)
```

## Repeat the byte and story studies

Install the Brotli and Zstandard command-line tools. The saved comparison used
Brotli 1.1.0 and Zstandard 1.5.7. The five text inputs are downloaded from
[their original sources](https://github.com/mito0o852/CoordCompressCodec/blob/main/docs/archive.md).
You will also need the [first TinyStories training shard](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64).
Run the download commands only if you need these inputs.

```sh
python CoordCompressCodec/scripts/fetch_samples.py
curl -fL 'https://huggingface.co/datasets/roneneldan/TinyStories/resolve/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/data/train-00000-of-00004-2d5a1467fff1081b.parquet' -o stories.parquet
python CoordCompressCodecLM/reproduction/replay.py --mode all --shard stories.parquet --output runs/full
```

The story script checks the shard against SHA-256
`77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b`.
The [frozen inputs](../outputs/checkpoints/) contain tokenizers, reversible
integer tables and four historical counts per baseline. The replay refits
the new tables from 10,000, 30,000 and 94,983 discovery documents. It requires
no neural weights. It compares deterministic results while excluding run times
and environment labels.

The PNG and JPEG measurements are included in the stored report. The two raw
image fixtures are local. To replay those rows as well, supply matching
`sample_data/example_png.png` and `sample_data/example_jpg_low_quality.jpg`
and pass `--with-images`. The expected SHA-256 values are in
[the archive report](https://github.com/mito0o852/CoordCompressCodec/blob/main/docs/archive_results.json).
The replay skips those two rows by default. The saved-report check always
covers both.
