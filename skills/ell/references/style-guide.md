# ELL Style Guide

An analysis of how the three source posts are built, from the whole post down to single sentences. Use it in blog mode together with `html-format.md` (formatting) and `blog-template.md` (outline). The posts themselves are on the Hugging Face blog:

- https://huggingface.co/blog/not-lain/tensor-dims
- https://huggingface.co/blog/not-lain/kv-caching
- https://huggingface.co/blog/not-lain/vlms

## Post archetypes

Each post follows one of three shapes. Pick the one that fits the topic.

### A. Shape tutorial ("Mastering Tensor Dimensions in Transformers")

For topics where the learning *is* the shape math: attention, a layer type, an architecture's tensor flow.

1. **Prerequisites**: one sentence plus an embedded interactive Space for the underlying skill (matrix multiplication shapes).
2. **Setup**: the model family (decoder-only), an architecture figure floated right, then the running input built step by step: sentence, tokens, special tokens and why they're there, token ids, the batched tensor, and finally just the shape `[1, 4]` with each dimension named.
3. **One `##` per layer, in forward-pass order**: embedding, positional encoding, decoder layer (attention, add & norm, feed-forward), LM head.
4. **The densest section is the core mechanism** (masked multi-head attention). It is broken into a bold-labelled bullet sequence (masking, attention weights, calculate attention, concat, projection), one shape change per bullet, and ends with an Observation.
5. **The extension becomes an exercise**: cross-attention with a second input of a different length, solution collapsed, ending with its own Observation.
6. **Final Words**: a one-sentence summary of what the post aimed to do, the upvote line, and a contact link.

There is no Introduction section. The post opens on Prerequisites, because the title already says what it is.

### B. Inference technique ("KV Caching Explained")

For optimizations and runtime tricks: caching, quantization, speculative decoding, batching.

1. **Introduction**: the problem in plain words (models repeat work), the technique in one bolded name, and a promise to explain it "in an easy-to-understand way". Hero image.
2. **Prerequisites**: a numbered list of three concepts, a link to the earlier shape post, and a collapsed box restating the 2-3 facts from that post that this one depends on, with images and a video.
3. **Baseline first**: a short section on how things work *without* the technique, with a video, then a bold blockquote that states the technique's core idea in one sentence, with another video.
4. **How it works**: a numbered 4-step process with bold step names and a loop back ("go back to step 2"), a figure, a plain-text trace of the cache growing, then side-by-side videos (with vs. without), with a note that sizes were shrunk for the visuals.
5. **Comparison table** with five bold-labelled rows and a short paragraph restating the win.
6. **Practical Implementation**: a toy class labelled as pseudocode, then the real library flag with a link to its docs, then a measured benchmark.
7. **Conclusion** (two short paragraphs), **thanks** to a named reviewer, then **References** as a numbered list.

### C. Architecture walkthrough ("Visualizing How VLMs Work")

For whole models with several components: VLMs, encoder-decoders, MoE, diffusion pipelines.

1. **Introduction**: what the model family is (bold key terms), which models it covers, and the single reference checkpoint with a link.
2. **Pipeline order, grouped in two halves**: data side (`## Processor` with image/text `###` subsections, `## Data Preparation`), then `## Model Architecture` with one `###` per component (embedding, vision model, connector, input merger, decoder).
3. **Inside a component, italic sub-step lines** (`*Patch Embedding*`, `*Positional Encoder*`, `*Encoder*`) separated by `---`.
4. **A magic number introduced early and paid off later**: the 64-tokens-per-split constant is derived in the processor section ("we'll get back to this formula later") and explained in the connector section, where pixel shuffle produces exactly 64.
5. **Real code everywhere**: links to the exact processor and modeling lines at pinned commits, a collapsed runnable encoding example with its printed output, and the layer definition with value comments.
6. **The running example is a real image**: 13 splits of `[3, 512, 512]`, carried from the processor through to the merger, so every shape (`[13, 1024, 768]`, `[13, 64, 12288]`, `[13, 64, 576]`) refers to the same input.
7. **Conclusion**: one framing sentence, a 5-bullet recap (one per component), and a closing line in which the key phrase is bolded.

## Section anatomy

Most sections follow the same order:

1. **Definition sentence.** The component's name in bold, then what it does in one clause. ("The **connector** serves as the bridge between ...")
2. **Reason.** Why it exists, often starting with *Since ...* or *This is crucial because ...*.
3. **Mechanism.** How it works, with the concrete operation (`nn.Linear(768, 768)`, a Conv2d with kernel = stride = patch size).
4. **Shape.** Input to output, as math or a table, using the running example.
5. **Figure.** Right after the text it illustrates, never before.
6. **Implication.** What this means for the next layer, as a sentence or an Observation callout.

Short components (positional encoding, add & norm) get only steps 1, 2, 4, and 5, in 2-4 sentences. Say "does not alter the tensor dimensions" and move on. Don't pad them.

When a component has two jobs, say so up front and list them as two bold-verb bullets ("**Compressing** the visual output", "**Casting** the embedding dimension"), then give each one its own sub-step.

## Paragraphs and sentences

- Paragraphs are 1-3 sentences. A new idea gets a new paragraph or a bullet.
- Sentences are mostly declarative and present tense: "The data first passes through ...", "This reshapes the tensor to ...".
- Transitions are plain and spatial or sequential: *First, ...*, *Then ...*, *After passing through ...*, *When applied to ...*, *by doing so we get ...*, *This transformation unfolds as follows:*.
- Explanations are concrete instead of metaphorical. The few analogies are light and functional: the connector as a "bridge", the cache as "remembering". The usual clarifier is a number, not a metaphor (token ids 8848 vs 9584 for "king" and "man" to show that raw ids carry no meaning).
- The reader is addressed indirectly ("readers should be familiar with", "It's recommended to manually calculate"). "we" leads the walkthrough. "I" appears only in the thanks.
- Terms get a short parenthetical gloss when first used: "patches (or "splits")", "logits", "the *error* (or loss)".

## Recurring phrases

Use these naturally, not all at once:

- "under the hood", "let's start with an input example for reference"
- "As model reference in this blogpost we will use ..."
- "think of it as:", followed by a bold blockquote
- "We'll get back to this formula later"
- "The key thing to keep in mind here"
- "note that ..." for an aside that matters
- "This consistency is essential to ensure compatibility with subsequent layers"
- "for better visuals, note that this number can be significantly bigger"
- "here's a minimalistic code"
- "click here for some of the most essential takeaways."
- "If you found this blogpost helpful, consider upvoting 🤗."

## Figures and media

- The density is high: about one figure per section, and the shape-tutorial post has more than a dozen. A section that introduces a new structure with no figure is the exception.
- What figures show: architecture block diagrams with the current layer highlighted, the masked attention matrix, token-to-id tables, shape annotations on arrows, and before/after grids (pixel shuffle).
- The same block diagram can repeat with different parts highlighted, which acts as a "you are here" marker.
- Animation is used for anything sequential (generation, caching). Static images cover structure.
- Figures from earlier posts are reused in a later post's prerequisites box and link back to that post. Posts build into a series.

## Code

There are four kinds, each with one job:

1. **Layer definitions** with a `# value` comment on each argument.
2. **Shape chains** written as commented pseudo-steps (`# (permute dimensions)` then `→ [splits, W/scale, H, C×scale]`).
3. **A toy implementation** labelled `# Pseudocode for ...`, short enough to read in one screen.
4. **A runnable library snippet** using a small `HuggingFaceTB` checkpoint (SmolLM2, SmolVLM), with the relevant flag commented (`use_cache = True # by default is set to True`), and printed output when the output teaches something (the expanded image-token string).

## Length

- Each post runs about 1,200-2,000 words of prose, plus figures and code.
- Introductions and conclusions are short (2-5 sentences). Most of the words go into the mechanism sections.

## Clean up while matching the voice

The posts were written quickly. Keep the casual, friendly rhythm, but don't copy these slips:

- **Typos**: proofread the output ("bloat", not "bload"; "keep in mind", not "keep on mind").
- **Comma splices**: the posts often join two clauses with a comma ("..., the core principle behind this is ..."). One now and then keeps the voice. Split them when they hurt clarity.
- **Doubled phrases** like "~5.21x times faster": use "~5.21x faster".
- **Claims to verify, not repeat.** Check these against the real model config or a reference before reusing them:
  - The feed-forward expansion factor is model-specific (often 4x, or a gated MLP with a different `intermediate_size`). Don't say "usually 3x".
  - Softmax makes each row of attention weights sum to 1. It doesn't make "each token's vector representation" sum to 1.
  - The cache is concatenated along the sequence dimension of the tensor as actually laid out (often `dim=-2` for `[batch, heads, seq, head_dim]`). Check the layout before writing `dim=1`.
  - The cache is kept **per layer** (and per head). Say so, because readers ask.
  - If you mention a special token like `<bos>`, define it on first use. Readers ask about these too.
- **Classic architecture vs. the reference model.** The tensor-dims post teaches the original transformer (additive positional encoding, post-norm, equal Q/K/V heads, 4x FFN). If the reference model is Llama-style (SmolLM2, Qwen, Llama), use its real RoPE, pre-norm RMSNorm, GQA, and SwiGLU shapes instead. See the architecture traps table in `SKILL.md`.
