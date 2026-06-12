# Results

`validated_results.json` contains the small set of results suitable for public
comparison.

`math_synthetic_20k_600.json` records a local arithmetic-domain probe generated
by `make_math_dataset.py`.

Every entry has a status:

- `reproduced-in-this-repository`: rerun with the clean implementation.
- `archived-research-result`: copied from a preserved experiment report.
- `archived-proxy-not-trained-quality`: useful systems estimate that is not a
  trained model-quality comparison.

Large streams, tokenizer caches, and model checkpoints are intentionally not
stored in Git. Commands and configuration belong in the report; generated
weights belong in release artifacts or external model storage.
