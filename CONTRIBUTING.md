# Contributing

Contributions should preserve the central experimental contract:

1. Coordinate encoding must roundtrip exactly.
2. Validation data must not influence tokenizer or universe construction.
3. Baseline and coordinate comparisons must use the same original documents.
4. Token reduction must be reported together with BPB and parameter count.
5. New results must include the command, configuration, hardware, and seed.

## Development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m unittest discover -s tests -v
```

Keep modules focused, public APIs documented, and generated checkpoints outside
version control.
