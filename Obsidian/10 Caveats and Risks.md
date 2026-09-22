# Caveats and Risks

## Single Seed

Most results are single-seed. The 0.8% BPB win at 100k could be within run
variance. Repeated seeds are required.

## Timing Caveat

The 500k baseline run hit a disk-full failure while writing an intermediate
checkpoint. It resumed from a valid checkpoint and the final BPB is usable, but
the wall-clock timing should not be used in a paper without a clean rerun.

## TinyStories Domain

All current language-modeling results are on TinyStories. This is a useful first
domain, but not enough for broad claims.

## Quality Evaluation Is Thin

Generation samples are mixed. Coordinate models can reach EOS and sometimes
repeat less, but quality is not robustly evaluated.

## Raw Loss Misinterpretation

Coordinate nats/token is higher because coordinate tokens are denser symbols.
Reviewers may misunderstand this. The paper must explain why BPB is the fair
metric.

## Vocabulary Cost

Large coordinate vocabularies hurt BPB. This is central to the method's
tradeoff:

- too few coordinates: weak compression;
- too many coordinates: harder prediction and larger softmax.

## Claim Discipline

Do not claim:

- universal superiority over BPE;
- proven faster convergence;
- production-ready tokenizer replacement.

Safe claim:

- exact coordinate tokens can reduce visible sequence length by about one third
  while preserving BPB in the current TinyStories experiments.
