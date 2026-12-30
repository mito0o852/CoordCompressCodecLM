# Related Work

CoordCompressCodecLM sits between learned tokenization, hierarchical sequence
models, discrete representations, and language-model compression.

| work | relationship |
|---|---|
| [PathPiece](https://arxiv.org/abs/2402.18376) | Prior minimum-length segmentation over a fixed vocabulary. Here the parser is reused while building the recursive dictionary. |
| [Chirkova et al.](https://arxiv.org/abs/2306.17757) | Scoring a selected tokenization differs from marginalizing over all valid sequences. |
| [Re-Pair](https://arxiv.org/abs/1704.08558) | Recursive pair substitution has a history in grammar compression. |
| [Subword NMT / BPE](https://arxiv.org/abs/1508.07909) | frequent subword merging; coordinates extend this into explicit recursive layers |
| [SentencePiece](https://arxiv.org/abs/1808.06226) | tokenizer as a learned artifact; this project adds an exact coordinate universe above BPE |
| [Charformer](https://arxiv.org/abs/2106.12672) | learns latent subword blocks; coordinates remain explicit and reversible |
| [CANINE](https://arxiv.org/abs/2103.06874) | token-free character modeling; useful contrast to a larger learned symbolic vocabulary |
| [MEGABYTE](https://arxiv.org/abs/2305.07185) | multi-scale byte patches; related to hierarchical sequence shortening |
| [Byte Latent Transformer](https://arxiv.org/abs/2412.09871) | entropy-aware byte patches; motivates model-aware coordinate boundaries |
| [VQ-VAE](https://papers.neurips.cc/paper/7210-neural-discrete-representation-learning) | discrete codes; coordinates differ by having deterministic exact text expansions |
| [LLMLingua](https://arxiv.org/abs/2310.05736) | reduces prompt length; this project targets full training and generation streams |
| [Gist Tokens](https://arxiv.org/abs/2304.08467) | learned compact context summaries; coordinates preserve exact symbolic content |
| [HRM-Text](https://sapientinc.github.io/HRM-Text/assets/HRM_Text.pdf) | motivates recurrence and PrefixLM experiments for reasoning over dense symbols |

The intended research contribution is not simply another file compressor:

```text
exact text
  -> shorter reversible model language
  -> training and generation
  -> exact human-readable text
```

The central unresolved question is whether this shorter language can match the
predictive efficiency and quality of ordinary BPE at useful model scales.
