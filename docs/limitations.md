# Limitations

## Position count and archive size

The prepared coordinate streams are optimized for model sequence length. Their
serialized byte size also includes integer width, tokenizer artifacts, and the
shared universe. Use
[CoordCompressCodec](https://github.com/mito0o852/CoordCompressCodec) when the
primary objective is archive size.

## Vocabulary Cost

Every coordinate adds an embedding row and an output-logit row. A shorter
sequence can therefore require:

- more parameters;
- a larger softmax;
- slower optimizer updates;
- more data per coordinate.

The best token ratio is not automatically the best system.

## Domain Dependence

Coordinates learned from stories may not recur in logs, code, scientific text,
or another language. Cross-domain and multilingual transfer remain open.

## Small-Model Evidence

Most paired experiments used small reference models and limited training
budgets. They are appropriate for hypothesis tests, not for claims about
frontier-model quality.

## Exactness Boundary

Coordinate decode is exact with respect to the baseline tokenizer ID sequence.
The byte-level tokenizer is expected to decode ordinary UTF-8 text exactly, and
corpus preparation verifies this on both training and validation documents.
The loader can normalize, truncate or split raw files before this check.

## Alternative paths and prompt boundaries

A decoder may map several valid sequences to the same string. Canonical BPB
scores one of them. A complete-document parse can change the tokenization
of an earlier prefix. Test the standalone prompt separately, especially
when phrases can continue across newlines.

## Generation Failures

A model can emit valid coordinate IDs while producing poor text. Observed
failures include repetition, weak EOS behavior, and incoherent combinations of
otherwise valid coordinates. Exact decoding prevents corruption; it does not
guarantee language quality.

## Reproducibility

GPU kernels, PyTorch versions, and sampling can change timing or generated
samples. Compare runs on the same hardware and report software versions for
serious benchmarks.
