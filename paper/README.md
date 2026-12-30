# CoordCompressCodecLM Paper Draft

This directory preserves the earlier language-model study. Read the
[December 26, 2026 manuscript](../docs/recursive-compression.pdf) for the
combined tokenization and adaptive byte coding experiments.

This directory contains an arXiv-style LaTeX draft for the recursive coordinate
token compression experiments.

## Main files

- `main.tex`: paper entry point.
- `sections/`: section-level LaTeX files.
- `references.bib`: bibliography.
- `scripts/make_figures.py`: no-dependency SVG figure generator.
- `figures/`: generated SVG figure assets.

## Build

If a LaTeX toolchain is installed:

```powershell
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

This environment did not have `pdflatex` or `latexmk` available when the draft
was created, so the source was validated structurally rather than compiled to
PDF here.

## Result sources

The core numbers come from:

- `../Obsidian/data/seed_replication_100k_l2_1k.csv`
- `../Obsidian/data/run_ledger.csv`
- `../results/experiment_registry.json`
- `../results/convergence_analysis_tinystories_100k.md`
- `../results/lr_schedule_stress_test_tinystories_100k_l2_1k.md`

The draft uses [commit 0879187](https://github.com/mito0o852/CoordCompressCodecLM/commit/08791871b9a78cd7f83ea612d45c1fb8a3fa641b)
from the former `research-findings` branch. That history is now on `main`.
