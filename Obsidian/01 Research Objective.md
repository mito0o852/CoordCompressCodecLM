# Research Objective

## Central Question

Can a language model train and evaluate on fewer model-visible tokens while
preserving the same original text and matching or improving predictive
efficiency?

## Method Hypothesis

If recurring adjacent BPE token pairs are replaced by exact recursive coordinate
tokens, then the model sees shorter sequences. Each coordinate token is harder
to predict, but fewer predictions are required per original byte.

The tradeoff is favorable only when:

```text
coordinate nats/token * coordinate target tokens
<
baseline nats/token * baseline target tokens
```

after normalizing by the same original validation bytes.

## Desired Contribution

The paper should establish whether recursive coordinate tokens can:

- reduce model-visible sequence length;
- preserve exact decoding back to the original text;
- maintain or improve BPB;
- expose more original text per optimizer update;
- reveal a practical vocabulary-size tradeoff.

## Current Best Claim

Coordinate L2 1k reduces TinyStories validation length by about 35%. In the
100k-document run it improves BPB by 0.8%; in the 500k-document 40k-step run it
matches BPB to within 0.01%.

## Claim Boundary

We cannot yet claim universal superiority. We need repeated seeds, stronger
baselines, learning-rate schedules, and at least one non-TinyStories dataset.
