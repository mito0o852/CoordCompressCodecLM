from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output" / "pdf"


STYLE = """
@page { size: letter; margin: 0.55in 0.52in; }
* { box-sizing: border-box; }
body {
  color: #171717;
  font-family: Georgia, "Times New Roman", serif;
  font-size: 8.7pt;
  line-height: 1.18;
  margin: 0;
}
h1, h2, h3 {
  font-family: Arial, Helvetica, sans-serif;
  line-height: 1.15;
}
h1 {
  font-size: 17.5pt;
  font-weight: 700;
  margin: 0 auto 5px;
  max-width: 6.8in;
  text-align: center;
}
.author {
  font-family: Arial, Helvetica, sans-serif;
  font-size: 9pt;
  margin: 0 0 9px;
  text-align: center;
}
.author a {
  color: #171717;
  text-decoration: none;
}
.abstract {
  font-size: 8.4pt;
  line-height: 1.13;
  margin: 0 auto 12px;
  max-width: 5.9in;
  text-align: justify;
}
.abstract-title {
  font-family: Arial, Helvetica, sans-serif;
  font-size: 9pt;
  font-weight: 700;
  letter-spacing: .02em;
  margin-bottom: 3px;
  text-align: center;
}
.paper-columns {
  column-count: 2;
  column-gap: 0.26in;
  column-rule: 0 solid #fff;
  text-align: justify;
}
h2 {
  break-after: avoid;
  border-bottom: none;
  font-size: 9.7pt;
  font-weight: 700;
  margin: 9px 0 4px;
  padding-bottom: 0;
}
h3 {
  break-after: avoid;
  font-size: 8.8pt;
  font-weight: 700;
  margin: 7px 0 3px;
}
p { margin: 0 0 5px; }
ul { margin: 4px 0 10px 20px; padding: 0; }
li { margin-bottom: 3px; }
table {
  border-collapse: collapse;
  break-inside: avoid;
  font-size: 6.6pt;
  line-height: 1.08;
  margin: 6px auto 3px;
  table-layout: auto;
  width: 100%;
}
caption {
  caption-side: bottom;
  color: #333;
  font-size: 6.6pt;
  line-height: 1.1;
  margin-top: 3px;
  text-align: justify;
}
th, td {
  border-bottom: 1px solid #ddd;
  padding: 2px 3px;
  vertical-align: top;
}
th {
  border-bottom: 1.5px solid #222;
  font-family: Arial, Helvetica, sans-serif;
  text-align: left;
}
td.num, th.num { text-align: right; }
.figure {
  break-inside: avoid;
  margin: 7px auto;
  text-align: center;
}
.figure img {
  max-height: 2.35in;
  max-width: 100%;
}
.caption {
  color: #333;
  font-size: 6.8pt;
  line-height: 1.12;
  margin: 3px auto 0;
  text-align: justify;
  width: 100%;
}
.math {
  font-family: "Courier New", monospace;
  font-size: 7.4pt;
  margin: 5px 0;
  text-align: center;
}
.code {
  background: #f6f7f8;
  border: 1px solid #ddd;
  font-family: "Courier New", monospace;
  font-size: 5.9pt;
  line-height: 1.08;
  margin: 5px 0;
  padding: 5px;
  white-space: pre-wrap;
}
.pagebreak { break-before: page; }
.refs {
  font-size: 7.4pt;
  padding-left: 16px;
}
.refs li {
  margin-bottom: 2px;
}
"""


def fig(name: str, caption: str) -> str:
    path = (ROOT / "paper" / "figures" / name).resolve().as_uri()
    return f"""
    <div class="figure">
      <img src="{path}" alt="{caption}">
      <div class="caption"><strong>Figure.</strong> {caption}</div>
    </div>
    """


def table(headers: list[str], rows: list[list[str]], caption: str, numeric: set[int] | None = None) -> str:
    numeric = numeric or set()
    head = "".join(f'<th class="{"num" if i in numeric else ""}">{h}</th>' for i, h in enumerate(headers))
    body_rows = []
    for row in rows:
        cells = "".join(f'<td class="{"num" if i in numeric else ""}">{v}</td>' for i, v in enumerate(row))
        body_rows.append(f"<tr>{cells}</tr>")
    return f"""
    <table>
      <thead><tr>{head}</tr></thead>
      <tbody>{''.join(body_rows)}</tbody>
      <caption>{caption}</caption>
    </table>
    """


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Lossless Recursive Coordinate Tokens for Shorter Language-Model Training Sequences</title>
<style>{STYLE}</style>
</head>
<body>
<h1>Lossless Recursive Coordinate Tokens for Shorter Language-Model Training Sequences</h1>
<p class="author">Moustapha Oumar<br><a href="https://github.com/mito0o852/CoordCompressCodecLM">github.com/mito0o852/CoordCompressCodecLM</a></p>

<div class="abstract">
<div class="abstract-title">Abstract</div>
Language models are trained over token sequences whose length affects memory, optimization cost, and the amount of original text covered by each update. This work presents recursive coordinate token compression, a lossless representation that folds recurring adjacent byte-level BPE pairs into coordinate tokens with exact inverse expansion. A coordinate model predicts a shorter symbolic stream, while every coordinate token deterministically expands back to the original BPE sequence and decoded text. Because coordinate tokens are denser targets than ordinary BPE tokens, raw token-level cross entropy is not directly comparable across representations; the primary metric is bits per original byte (BPB). On TinyStories 100k, an L2 1k coordinate vocabulary reduces validation length by 34.6% and improves mean BPB from 0.919502 to 0.911312 across three seeds, a 0.89% relative improvement. With a 1k-step warmup and cosine learning-rate schedule, the same setting improves seed-31 BPB by 1.81%. On TinyStories 500k, coordinate training reaches near BPB parity after 40k steps while saving 34.7% of validation tokens. Larger coordinate budgets compress more aggressively but degrade BPB, and current constant-LR wall-clock measurements do not show faster convergence. These results suggest that recursive coordinate tokens are a promising lossless sequence-shortening representation, while also exposing a practical tradeoff between compression ratio, vocabulary cost, and prediction difficulty.
</div>

<main class="paper-columns">
<h2>1. Introduction</h2>
<p>Language-model training cost is strongly shaped by sequence length. Longer token streams increase the number of model targets, the number of positions processed by attention, and the number of optimization steps required to expose the model to a fixed amount of source text. Tokenization is often treated as a fixed preprocessing decision, but it is also a modeling interface: it determines which symbolic units the model predicts and how many targets are required to cover a document.</p>
<p>This paper studies a reversible alternative representation for language-model training. Starting from a byte-level BPE stream, we replace frequent adjacent token pairs with new coordinate tokens. Each coordinate token records an exact expansion into two earlier symbols. Because coordinate construction is recursive, a higher-layer coordinate can expand into lower-layer coordinates, which themselves expand until the original BPE sequence is recovered. The representation therefore shortens the model-visible sequence without discarding text.</p>
<p>The central tension is that shorter sequences are not automatically better. A coordinate token can cover more original bytes than a BPE token, so each context window and optimizer update may expose the model to more original text. However, coordinate tokens are also denser prediction targets. They enlarge the vocabulary, increase embedding and output-head parameters, and may be harder to predict.</p>
{fig("method_pipeline.svg", "Coordinate compression changes the model-visible language while preserving an exact inverse path to the original BPE stream and decoded text.")}
<p>We evaluate this tradeoff with matched Transformer language models on TinyStories. Our primary metric is bits per original byte (BPB), computed from validation loss, the number of model-visible target tokens, and the original validation byte denominator. This metric lets ordinary BPE and coordinate-token models be compared on the same original text.</p>
<p>The paper contributes a lossless recursive coordinate-token representation, a byte-normalized evaluation protocol, empirical evidence that L2 1k coordinates save 34.6-34.7% of validation tokens while preserving or slightly improving BPB in the tested regimes, and negative results showing that more aggressive compression can hurt.</p>

<h2>2. Background and Related Work</h2>
<p>Byte pair encoding was originally introduced as a data-compression algorithm and later adapted to neural machine translation as a subword segmentation method. SentencePiece generalized subword tokenization into a language-independent tokenizer and detokenizer pipeline. Coordinate compression differs from ordinary tokenizer learning in that it is built above an existing BPE stream, stores explicit recursive inverse rules, and is evaluated as a reversible transformation of the original token stream.</p>
<p>Character and byte-level approaches such as CANINE, Charformer, MEGABYTE, and Byte Latent Transformer also address limitations of fixed tokenization and long byte streams. Coordinate compression shares the goal of shortening effective sequences, but it keeps an explicit symbolic stream and exact expansion back to BPE tokens.</p>
<p>Prompt-compression and discrete-latent methods, including gist tokens and vector-quantized representations, are related in spirit. Coordinate tokens are narrower: they are not learned summaries and do not discard content. Each token has a deterministic expansion into the original tokenizer IDs.</p>

<h2>3. Method</h2>
<h3>3.1 Baseline Token Stream</h3>
<p>Let a corpus D be encoded by a byte-level BPE tokenizer into a token sequence x = (x1, x2, ..., xn), where each xi belongs to the BPE vocabulary. The baseline language model is a causal Transformer trained to predict xt from previous tokens. Its validation objective is ordinary next-token cross entropy over BPE token IDs.</p>
<h3>3.2 Coordinate Token Construction</h3>
<p>A coordinate token is a new symbol that stores an ordered pair of earlier symbols. At layer 1, the children are BPE tokens. At later layers, the children may be BPE tokens or lower-layer coordinates. For example, C4096 expands to (81, 19), and C8192 may expand to (C4096, C4096).</p>
{fig("coordinate_tree.svg", "Example recursive coordinate expansion. Higher-layer coordinates expand into earlier coordinates or base BPE token IDs until all leaves are original BPE tokens.")}
<div class="code">build_coordinate_vocab(stream, nodes_per_layer, layers):
    universe = {{}}
    current = stream
    for layer in 1..layers:
        counts = count_adjacent_pairs(current)
        pairs = filter_by_min_count_and_selection_split(counts)
        pairs = sort_by_frequency_then_id(pairs)
        accept at most nodes_per_layer pairs
        current = compress_sequence(current, accepted_pairs)
    return universe, current</div>
<h3>3.3 Recursive Expansion and Losslessness</h3>
<p>The key invariant is that every coordinate token has a deterministic expansion tree ending in original BPE tokens. Because a layer-k coordinate only points to symbols from earlier layers, the coordinate graph is acyclic. By induction over layers, expanding the compressed stream recovers the original BPE sequence exactly. The byte-level BPE tokenizer then decodes the recovered IDs back to text.</p>
<h3>3.4 Coordinate Budgets and Training Objective</h3>
<p>The experiments vary the L2 coordinate budget across 1k, 2k, 4k, and 16k nodes per layer. Larger budgets reduce sequence length more aggressively but also increase vocabulary size and create rarer, denser prediction targets. Both baseline and coordinate models use standard next-token cross entropy. Their raw losses are not directly comparable because a coordinate target can represent multiple original tokens and more original bytes.</p>

<h2>4. Metrics</h2>
<p>The coordinate token ratio is Ncoord / NBPE, and the token saving is 1 - Ncoord / NBPE. On TinyStories 100k, L2 1k has ratio 0.6536 and saves 34.6% of validation tokens. On TinyStories 500k, the same setting saves 34.7%.</p>
<div class="math">BPB = nats_per_token * target_tokens / original_bytes / ln(2)</div>
<p>BPB is the primary quality metric because it compares how many bits the model assigns per byte of the original text, not per token of whichever representation it happened to predict.</p>

<h2>5. Experimental Setup</h2>
<p>All reported runs were conducted on a single NVIDIA GeForce RTX 3060 with 12 GB of VRAM. The experiment registry records PyTorch 2.11.0+cu128. Batch size and context length were chosen to fit this hardware.</p>
{table(["Setting", "Value"], [
["Architecture", "Causal Transformer LM"],
["Layers", "12"],
["Attention heads", "12"],
["Model width", "768"],
["Context length", "256"],
["Batch size", "2"],
["Baseline parameters", "91.5M"],
["Coordinate L2 1k parameters", "94.7M"],
["Optimizer", "AdamW"],
["Default learning rate", "3e-4"],
["Weight decay", "0.1"],
], "Main model and optimization settings.")}
<p>The 100k subset is used for controlled sweeps and seed replication. The 500k subset tests whether compression ratio and BPB behavior persist at a larger preparation and training scale. The main 100k seed-replication study trains each model for 20k optimizer steps with constant learning rate 3e-4. The learning-rate stress test uses seed 31, 1k warmup steps, and cosine decay from 3e-4 to 3e-5. The 500k comparison trains matched baseline and L2 1k coordinate models for 40k steps.</p>

<h2>6. Results</h2>
<h3>6.1 Main 100k Three-Seed Result</h3>
<p>The strongest current evidence is the TinyStories 100k L2 1k seed replication. Coordinate compression improves BPB for all three tested seeds while reducing validation sequence length by 34.6%.</p>
{table(["Seed", "Baseline BPB", "Coordinate BPB", "Relative change"], [
["31", "0.921509", "0.913775", "-0.839%"],
["42", "0.917040", "0.908767", "-0.902%"],
["123", "0.919955", "0.911393", "-0.931%"],
["Mean", "0.919502", "0.911312", "-0.891%"],
], "TinyStories 100k seed replication after 20k steps. Coordinate L2 1k saves 34.6% of validation tokens.", {0,1,2,3})}
{fig("seed_replication.svg", "The coordinate model improves BPB in all three tested seeds.")}
<p>The improvement is small but consistent. The standard deviation of the relative improvement is 0.047 percentage points. This result supports a cautious claim: in this setting, recursive coordinates shorten the validation stream by about one third and slightly improve byte-normalized predictive efficiency.</p>

<h3>6.2 Learning-Rate Schedule Stress Test</h3>
{table(["System", "Schedule", "Seed", "BPB"], [
["Baseline BPE", "Warmup + cosine", "31", "0.861562"],
["Coordinate L2 1k", "Warmup + cosine", "31", "0.846008"],
], "Learning-rate schedule stress test on TinyStories 100k. Coordinate L2 1k improves BPB by 1.805% in this single-seed run.", {2,3})}
<p>The coordinate model still wins under this stronger schedule. Because this is a single-seed result, it is supporting evidence rather than the main replicated claim.</p>

<h3>6.3 Larger Dataset Result</h3>
{table(["Dataset", "System", "Steps", "Tokens saved", "BPB"], [
["TinyStories 500k", "Baseline BPE", "40k", "0.0%", "0.848197"],
["TinyStories 500k", "Coordinate L2 1k", "40k", "34.7%", "0.848285"],
], "TinyStories 500k result. Coordinate L2 1k reaches practical BPB parity while saving 34.7% of validation tokens. Baseline timing is caveated by a disk-full checkpoint interruption and resume.", {2,3,4})}
<p>The coordinate model is 0.010% worse in BPB in this run, effectively tied at the precision relevant to this experiment. The result is not evidence of a larger-data BPB win, but it is evidence that a one-third token reduction can preserve quality at this scale.</p>

<h3>6.4 Coordinate Budget Sweep</h3>
{table(["Setting", "Tokens saved", "BPB", "Interpretation"], [
["L2 1k", "34.6%", "0.913775", "Best current setting"],
["L2 2k", "39.1%", "0.941440", "Worse than baseline"],
["L2 4k", "43.8%", "0.997994", "Substantially worse"],
["L2 16k", "52.9%", "1.251364", "Much worse"],
], "Coordinate budget sweep on TinyStories 100k. More aggressive compression increases token savings but degrades BPB.", {1,2})}
{fig("compression_frontier.svg", "More coordinate nodes save more tokens but degrade BPB in the current 100k sweep.")}
<p>This is an important negative result. The best representation is not the one with the shortest sequence. The useful regime appears to be moderate compression, where the model gets a shorter stream without making the target vocabulary too sparse or too hard to predict.</p>

<h3>6.5 Compression Scaling</h3>
{table(["Setting", "100k saved", "500k saved"], [
["L2 1k", "34.6%", "34.7%"],
["L2 2k", "39.1%", "39.2%"],
], "Compression ratio scaling from 100k to 500k TinyStories documents.", {1,2})}

<h2>7. Convergence and Time-to-Threshold</h2>
<p>Coordinate compression has a plausible computational advantage: each model-visible token corresponds to more original text. With context length 256 and batch size 2, each update consumes 512 model-visible tokens. Using validation bytes per visible token as an estimate, the baseline covers about 1,999 original bytes per update, while TinyStories 100k L2 1k covers about 3,059 original bytes per update.</p>
{table(["System", "Bytes/visible token", "Original bytes/update", "Approx. original bytes/sec"], [
["Baseline BPE", "3.905", "1,999", "24,045"],
["Coordinate L2 1k", "5.974", "3,059", "35,972"],
["Coordinate L2 2k", "6.408", "3,281", "37,787"],
["Coordinate L2 4k", "6.942", "3,554", "38,885"],
], "Estimated original-text coverage per optimizer update on TinyStories 100k.", {1,2,3})}
{table(["BPB threshold", "Baseline BPE", "Coordinate L2 1k"], [
["<= 1.20", "3.8k steps / 317s", "4.6k steps / 390s"],
["<= 1.10", "6.3k / 525s", "7.3k / 619s"],
["<= 1.00", "11.9k / 990s", "12.0k / 1019s"],
["<= 0.95", "15.5k / 1289s", "16.0k / 1360s"],
["<= 0.922", "Final eval only", "19.4k / 1650s"],
], "Time-to-threshold comparison on TinyStories 100k constant-LR runs. Coordinate compression does not yet show faster wall-clock convergence to the same BPB thresholds.")}
{fig("time_thresholds.svg", "Wall-clock threshold crossings do not yet show a clean convergence-speed win for coordinates.")}
<p>The current interpretation is that the representation-level argument is real, but the modeling cost is also real. Coordinate tokens expose more original text per update, yet they are harder targets and require a larger vocabulary.</p>

<h2>8. Discussion</h2>
<p>Coordinate raw loss is measured per coordinate target, not per original BPE token. A coordinate token can represent multiple lower-level tokens and more original bytes. Therefore, a coordinate loss around 4 nats/token and a baseline loss around 2 nats/token are not in the same units of useful work. BPB converts both losses back to the original byte denominator.</p>
<p>L2 1k appears to provide enough compression to reduce sequence length substantially without making the prediction problem too sparse. Larger L2 budgets produce shorter streams, but their coordinate targets are rarer and denser. The L2 2k, 4k, and 16k results show a compression-predictability frontier.</p>
<p>The token savings for L2 1k and L2 2k are stable from 100k to 500k TinyStories documents. The remaining research question is not whether the representation compresses, but whether models can exploit the representation across datasets, scales, and schedules.</p>

<h2>9. Limitations</h2>
<p>The current evidence is promising but incomplete. Results are primarily on TinyStories, a synthetic story dataset. The strongest replicated result is the TinyStories 100k three-seed study; the scheduled result has only been run for seed 31. The 500k result has a timing caveat because the baseline run was resumed after a disk-full checkpoint failure.</p>
<p>The coordinate model is slightly larger than the baseline because coordinate IDs add embedding and output-head rows. Wall-clock convergence speedup is not yet demonstrated. Higher compression settings degrade BPB. These experiments do not yet establish general performance on web text, code, multilingual data, instruction tuning, or downstream generation quality.</p>

<h2>10. Reproducibility</h2>
<p>The paper draft is based on the CoordCompressCodecLM repository at <code>https://github.com/mito0o852/CoordCompressCodecLM</code>, branch <code>research-findings</code>, commit <code>0879187</code> for the original research findings, with the PDF/paper draft added afterward. The experiment registry is stored in <code>results/experiment_registry.json</code>; run summaries and Obsidian research notes are stored under <code>results/</code> and <code>Obsidian/</code>.</p>
<p>The main random seeds are 31, 42, and 123. The main TinyStories 100k seed-replication artifact is <code>artifacts/tinystories_100k_l2_1k</code>. The 500k comparison uses <code>artifacts/tinystories_500k_l2_1k</code>. Primary logged metrics include raw validation nats/token, validation target count, original validation byte count, BPB, parameter count, training seconds, and caveats.</p>

<h2>11. Conclusion</h2>
<p>Recursive coordinate tokens provide a lossless way to shorten language-model training sequences above an existing byte-level BPE tokenizer. In the best tested setting, L2 1k, the representation saves about one third of validation tokens while matching or improving BPB on TinyStories experiments. The 100k three-seed result shows a consistent 0.89% mean BPB improvement, and the 500k result shows near parity with 34.7% fewer validation tokens.</p>
<p>The method is not yet a complete efficiency win. Larger coordinate vocabularies hurt BPB, and current constant-LR runs do not show faster wall-clock convergence. The main scientific result is therefore balanced: moderate recursive coordinate compression can preserve byte-normalized modeling quality while substantially shortening the target stream, but the best coordinate budget and training recipe matter.</p>

<h2>References</h2>
<ol class="refs">
<li>Gage, P. A New Algorithm for Data Compression. C Users Journal, 1994.</li>
<li>Sennrich, R., Haddow, B., and Birch, A. Neural Machine Translation of Rare Words with Subword Units. arXiv:1508.07909, 2016.</li>
<li>Kudo, T. and Richardson, J. SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing. arXiv:1808.06226, 2018.</li>
<li>Vaswani, A. et al. Attention Is All You Need. arXiv:1706.03762, 2017.</li>
<li>Eldan, R. and Li, Y. TinyStories: How Small Can Language Models Be and Still Speak Coherent English? arXiv:2305.07759, 2023.</li>
<li>Tay, Y. et al. Charformer: Fast Character Transformers via Gradient-based Subword Tokenization. arXiv:2106.12672, 2021.</li>
<li>Clark, J. H. et al. CANINE: Pre-training an Efficient Tokenization-Free Encoder for Language Representation. TACL, 2022.</li>
<li>Yu, L. et al. MEGABYTE: Predicting Million-byte Sequences with Multiscale Transformers. arXiv:2305.07185, 2023.</li>
<li>Pagnoni, A. et al. Byte Latent Transformer: Patches Scale Better Than Tokens. arXiv:2412.09871, 2024.</li>
<li>van den Oord, A., Vinyals, O., and Kavukcuoglu, K. Neural Discrete Representation Learning. NeurIPS, 2017.</li>
<li>Mu, J., Li, X. L., and Goodman, N. Learning to Compress Prompts with Gist Tokens. arXiv:2304.08467, 2023.</li>
</ol>
</main>
</body>
</html>
"""
    (OUT / "coordcompress_research_paper_arxiv.html").write_text(html, encoding="utf-8")
    print(OUT / "coordcompress_research_paper_arxiv.html")


if __name__ == "__main__":
    main()
