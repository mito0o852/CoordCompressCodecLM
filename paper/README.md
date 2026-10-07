# CoordCompressCodecLM Paper Draft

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

The draft is based on `https://github.com/mito0o852/CoordCompressCodecLM`,
branch `research-findings`, commit `0879187`.
