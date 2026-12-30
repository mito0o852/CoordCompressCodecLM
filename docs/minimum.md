# Minimum-token coordinates

The new encoder shortens the same BPE sequences by learning reusable pairs in
small batches. It retains one fixed expansion per coordinate, so the existing
recursive decoder and semantic embedding initialization work unchanged.

## Use it

Run in `CoordCompressCodecLM` with the package installed in the project's
virtual environment. The previous greedy builder is still the default.

```sh
python prepare.py --input ../sample_data/apache_logs \
  --output artifacts/my_logs --minimum-nodes 6641
python -m unittest discover -s tests -v
python compare_minimum.py --cases pilot traces math --output artifacts/replay/structured
```

The first command uses the optional log input. The third command generates
three synthetic cases without external data. Use `--cases pilot --train-pilot --device cpu` instead of the three-case option to retrain the models. Keep the
output separate from the [published reports](../results/minimum). See the
[reproduction guide](../reproduction/README.md) for all four cases and
the vocabulary-matched BPE comparison. The comparison regenerates the local synthetic corpora with
the original generators, checks the historical validation counts, and checks
both saved streams after reloading.

`--minimum-nodes` sets a total cap across all layers. Add `--preserve-lines`
for line-oriented prompts. Each phrase may end at a base token containing a
newline and cannot include another token after that boundary. This helps when
the tokenizer itself produces the same prefix in the complete record and the
standalone prompt. Multi-character whitespace tokens can still span a split.

## Why it works

The original builder commits to the first matching pair as it scans a layer.
For example, taking `AB` can leave `AB C D` when the dictionary also contains
`BCD`. The minimum parser can choose `A BCD` instead.

1. Count adjacent pairs in the current parses of the discovery documents.
   When configured, require a second occurrence in the selection partition.
   BOS and EOS always remain literal.
2. Accept a small batch in descending frequency order, breaking ties by
   first observation. Skip duplicate expansions and spans over 128 base IDs.
   The first four batches take up to 16 nodes each. Subsequent batches take
   32, 32, 64, 64, 128, 128, 256, 512 and successively larger caps.
3. Index all expansions in a trie. Reparse the original documents after
   every batch. Each position can emit one literal or any matching phrase.
   The shortest suffix cost is `cost[i] = 1 + min(cost[j])` over valid next
   positions `j`, with `cost[n] = 0`. On equal cost prefer the longer left
   phrase. This is optimal for the given dictionary. Pair discovery itself
   remains a heuristic.
4. Persist the same pair children with format version 2. The version selects
   the encoder on reload. The loader also reads version 1 with its original
   greedy parser.

For a sequence of length `n` and a longest expansion of `m`, parsing costs
at most `O(n m)` time and `O(n)` working memory in addition to the trie.
Every edge consumes exactly its own expansion, so concatenating the decoded
edges recovers the input IDs. Repeated passes cost more preparation time.

## Held-out representation results

| Corpus | BPE IDs | Original pairs | Same pairs, minimum parse | New pairs and parse | Saved vs BPE | Nodes before → after |
|---|---:|---:|---:|---:|---:|---:|
| [1k traces](../results/minimum/pilot.json) | 9,867 | 4,071 | 4,040 | 2,656 | 73.08% | 1,170 → 711 |
| [10k traces](../results/minimum/traces.json) | 95,578 | 34,784 | 34,363 | 19,858 | 79.22% | 8,192 → 6,239 |
| [20k arithmetic](../results/minimum/math.json) | 64,751 | 23,720 | 23,376 | 14,478 | 77.64% | 8,192 → 6,259 |
| [10k log rows](../results/minimum/apache.json) | 47,860 | 15,431 | 15,051 | 7,017 | 85.34% | 6,641 → 6,641 |

The reparse column isolates the effect of dynamic programming on the old
dictionary. Most savings come from relearning which pairs deserve space.
All training and validation streams matched their original BPE IDs and
prepared UTF-8 text after serialization. The input loader normalizes documents.
For each of the three synthetic datasets the replayed baseline and original
coordinate streams matched all four existing train/validation ID files byte
for byte.
These tests measure the prepared text. A raw file archive must preserve even
the bytes that preprocessing would discard.

The split seeds were 52 for traces, 42 for arithmetic and 31 for logs.
Training shares were 90%, 95% and 95%, respectively. Five percent of each
training split served as the recurrence check. Two validation log rows also
occurred in training. Removing both leaves 498 rows, 47,724 BPE IDs, 15,388
old coordinates and 7,001 new coordinates. No exact training-document
duplicates were found in the synthetic validation sets.

## Vocabulary and boundary controls

Run `python compare_bpe.py` inside this package after the four representation
reports are available. Use `--reports` to point at fresh reports, `--work`
for tokenizer artifacts and `--output` for the new JSON. The script checks
the original tokenizer hash, documents and base counts, and fits BPE with
two occurrences required per merge. Its cap is the actual size of the
new recursive vocabulary on each split. Only the default split BPE leaves
capacity unused. The document-wide tokenizer uses
`ByteLevel(add_prefix_space=False, use_regex=False)`.

| Corpus | Cap | Split BPE vocabulary | Split BPE IDs | Recursive IDs | Document BPE IDs | Document BPE, shortest |
|---|---:|---:|---:|---:|---:|---:|
| 1k traces | 1,735 | 1,550 | 9,703 | 2,656 | 2,463 | 2,379 |
| 10k traces | 8,287 | 2,184 | 95,544 | 19,858 | 17,072 | 16,710 |
| Arithmetic | 8,307 | 4,814 | 63,747 | 14,478 | 13,457 | 12,948 |
| Logs | 10,737 | 6,050 | 47,722 | 7,017 | 5,534 | 5,451 |

The final column uses the same learned symbols and decoder as document BPE.
The parser indexes the existing byte expansions, expands the ordinary parse,
then minimizes the count on that byte sequence. No additional entries are
learned. Every validation sequence recovers the same base bytes and text.
The [report](../results/minimum/bpe_controls.json) includes the worked line
from the paper. These are token counts. No model was trained in this control.

## Learnability and prompt boundaries

[All 27 runs](../results/minimum/training.json) repeat the original 1k-trace
AdamW setup on seeds 31, 42 and 52. The 100 validation documents contain
31,615 bytes. Each run used batch 8, context 64, width 64, four heads, two
layers, learning rate 0.001, MPS and semantic coordinate initialization.
The loss includes the last partial window and all targets except the first
stream token. Canonical BPB is total validation loss in bits divided by the same 31,615
bytes. Values below are three-seed means.

| Representation | IDs on validation | Parameters | BPB at 600 steps | Approx. passes at 600 | Steps at matched passes | BPB at matched passes | Nonempty at 600 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BPE | 9,867 | 235,264 | 0.46453 | 3.53 | 600 | 0.46453 | 3/3 |
| Original pairs | 4,071 | 385,024 | 0.49168 | 8.53 | 248 | 0.66193 | 0/3 |
| Minimum, 711 nodes | 2,656 | 326,272 | 0.47949 | 13.12 | 161 | 0.62508 | 0/3 |
| Minimum, 256 nodes | 3,121 | 268,032 | 0.44894 | 11.18 | 189 | 0.62731 | 1/3 |
| Minimum, 256 nodes, preserve lines | 3,919 | 268,032 | **0.43645** | 8.84 | 239 | **0.61139** | 3/3 |

The saved prompt ends after the arithmetic domain line. With unrestricted
merges, the prompt can end inside a longer training coordinate. Its encoded
prefix occurred at the start of zero training records for the original pairs
and the unrestricted variants. With line preservation it occurred in all
675 records with that domain. The other 225 records have a different domain.
This variant was tested after seeing empty samples, so its result is exploratory.

At 600 steps the line-preserving variant beat BPE on all three seeds and
reduced mean BPB by 6.05%. It saw more of the original data and used 13.9%
more parameters than BPE. The second comparison scales steps by the ratio of
training stream lengths. It approximates equal corpus passes under random
window sampling. It does not guarantee identical byte exposure or compute.
BPE wins this comparison by a wide margin.

The generation probe sampled up to 64 tokens once per seed. Even the nonempty
outputs contain wrong arithmetic. These experiments establish representation
savings and a prompt-boundary effect. They do not establish arithmetic
accuracy, a general language-model advantage or a speedup.
