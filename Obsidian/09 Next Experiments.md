# Next Experiments

## Priority 1: Repeated Seeds

Run 3 seeds for:

- TinyStories 100k baseline
- TinyStories 100k coordinate L2 1k
- TinyStories 500k baseline
- TinyStories 500k coordinate L2 1k

Target seeds:

- 31
- 42
- 123

## Priority 2: Stronger Baseline

Add learning-rate schedule:

- warmup
- cosine decay
- same schedule for baseline and coordinate

Reason: constant 3e-4 may not be optimal and reviewers will ask.

## Priority 3: Mixed Precision

Use AMP/bfloat16 or fp16 if stable on RTX 3060.

Goals:

- larger batch size
- faster training
- cleaner wall-clock convergence study

## Priority 4: Non-TinyStories Dataset

Candidate datasets:

- WikiText-103 subset
- OpenWebText subset
- code corpus subset
- logs / structured text

The paper becomes much stronger if the representation works beyond short
children's stories.

## Priority 5: Generation Evaluation

Use multiple prompts and report:

- decoded bytes/sec
- EOS rate
- repeated n-gram ratio
- sample quality notes

Do not rely on one prompt.

## Priority 6: Output-Layer Cost

Coordinate vocabularies increase softmax cost. Explore:

- smaller coordinate vocabularies
- adaptive softmax
- factorized output head
- sampled softmax for training

This may turn token reduction into wall-clock speed.
