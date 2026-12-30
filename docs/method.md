# Method

## Two encoders, one inverse

The default greedy path below uses format 1. [Minimum-token parsing](minimum.md)
uses format 2 and can reconsider earlier choices. Both formats validate that
children exist strictly before their parent's layer. The document-wide BPE
control applies a shortest parse directly to byte expansions in the frozen
BPE vocabulary. It needs no coordinate table.

## Greedy representation

Let a tokenizer encode a document as:

```text
S0 = [s1, s2, ..., sn]
```

A coordinate node stores an ordered pair:

```text
c = (x, y)
```

The encoder scans left to right and replaces a selected non-overlapping
occurrence of `x y` with `c`. After one layer:

```text
S1 = F1(S0)
```

The next layer counts adjacent pairs in `S1`, creates new nodes, and produces:

```text
S2 = F2(S1)
```

This can continue for any configured number of layers.

## Exact Decode

Every node stores its inverse:

```text
c -> x y
```

Children belong to the base vocabulary or an earlier coordinate layer. The node
graph is therefore acyclic. Recursively expanding every coordinate in `Sk`
returns `S0`.

Proof by induction:

1. A layer-one node expands to two base IDs exactly.
2. Assume every node through layer `k - 1` expands exactly.
3. A layer-`k` node expands to two earlier IDs.
4. By the induction hypothesis, both children expand exactly.
5. Their ordered concatenation is the exact span replaced by the encoder.

Therefore:

```text
decode(encode(S0)) = S0
```

The tokenizer recovers the prepared document. File preprocessing can change whitespace or truncate input.

## Greedy candidate selection

Candidate discovery is layer-local:

```text
count adjacent pairs
reject pairs below min_count
reject pairs absent from the training-selection split
sort deterministically by recurrence
accept at most nodes_per_layer
fold and repeat
```

The independent selection split is taken from training data. Validation text is
never used to build the tokenizer or coordinate universe.

## Semantic Initialization

A new coordinate is not initialized as an unrelated random symbol. Its
embedding and output row begin as:

```text
E(c) = (E(x) + E(y)) / 2
```

Because children come from earlier layers, this initialization can proceed in
coordinate ID order. It gives each new model token a representation derived from
its exact expansion before optimization begins.

## Greedy scan complexity

For `N` encoded IDs, `L` layers, and pair tables bounded by observed adjacent
pairs:

```text
time:   O(LN)
memory: O(N + P)
```

where `P` is the number of distinct adjacent pairs in the current layer.

Sorting candidate pairs adds up to O(P log P) per layer. A shortest parse instead costs O(Nm) with maximum span m and O(N) working memory in addition to its phrase index.
