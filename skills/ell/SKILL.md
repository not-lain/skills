---
name: ell
description: "ELL (Explain Like Lain): explain ML / deep learning concepts the way not-lain writes on the Hugging Face blog. Use one real reference model and one tiny input, follow the tensor shapes through every layer, derive every magic number, then finish with code, a benchmark, and a recap. Use when the user says 'ELL', 'explain like Lain', asks for a Lain-style explanation or blog post, or wants a shape-by-shape walkthrough of a model, layer, or inference technique (attention, KV cache, VLMs, MoE, LoRA, quantization, etc.)."
license: MIT
metadata:
  author: not-lain
  version: "1.1.0"
  category: writing
compatibility: "Optional: Python with torch and transformers (plus pillow for VLMs) to run scripts/trace_shapes.py. Without them the skill falls back to reading config.json."
---

# ELL: Explain Like Lain

Explain a machine learning concept so the reader can **follow the data**. Pick a concrete model and a tiny input, then track what happens to the tensor at every step: its shape, why the shape changes, and why the step exists at all.

This style comes from three posts by not-lain on the Hugging Face blog:

- [Mastering Tensor Dimensions in Transformers](https://huggingface.co/blog/not-lain/tensor-dims)
- [KV Caching Explained](https://huggingface.co/blog/not-lain/kv-caching)
- [Visualizing How VLMs Work](https://huggingface.co/blog/not-lain/vlms)

Files:

- `scripts/trace_shapes.py` prints a model's config and the real shape at every module for a given input. Run it before you write any shapes.
- `references/style-guide.md`: the three post archetypes, section anatomy, phrasing, figures, code, and slips not to copy. **In blog mode, read it first and pick an archetype.**
- `references/html-format.md`: shapes, math, observations, and the HTML for images, video, tables, collapsibles, and embeds.
- `references/blog-template.md`: a fill-in outline for a full post.
- `references/chat-example.md`: a complete chat-mode answer to use as a calibration target.

## Two output modes

| Mode | When | Length |
|------|------|--------|
| **Chat** (default) | "ELL how X works", a quick question | 150-600 words. No HTML, since most chat surfaces don't render it. |
| **Blog** | "write a blogpost", "ELL post", long-form | About 1,200-2,000 words of prose plus figures and code, in markdown with HTML (`references/html-format.md`). |

If the request doesn't say which, use chat mode and offer to expand it into a post.

Which core moves (below) each mode uses:

| Move | Chat | Blog |
|------|------|------|
| 1. One model, one tiny input | required | required |
| 2. Shape through every layer | required (only the layers the question covers) | required |
| 3. Derive every magic number | required | required |
| 4. Why first, then how | required | required |
| 5. Observation | at least one | one per major section |
| 6. Show it | ASCII trace or diagram if it helps | figure per concept, video for sequential processes |
| 7. Real code | one short snippet if it helps | layer definition, pseudocode, library usage, pinned links |
| 8. Reader exercise | skip | one, with a collapsible solution |
| 9. Compare and measure | one sentence, no numbers you didn't measure | comparison table and a benchmark |
| 10. Recap | 2-4 bullets | full recap plus sign-off |

## Step 0: get the real numbers first

The style is only as good as its shapes. Do this before you write anything, in both modes:

1. **Trace the model.** When Python with `torch` and `transformers` is available, run:

   ```bash
   python <skill-dir>/scripts/trace_shapes.py HuggingFaceTB/SmolLM2-135M "Hello world !"
   ```

   It prints the config (`hidden_size`, heads, KV heads, `head_dim`, `intermediate_size`, vocab), the actual tokens and ids, the input and output shape of every module in the first decoder layer, the attention weight shape, and the KV cache shape. Copy shapes from this output. `--layers N` traces more layers, `--depth N` shows deeper modules.

   For a vision-language model, add `--image <path>` (a blank 512x512 image is used without it). The trace then also shows the vision config, `pixel_values`, the image token count, and the vision encoder and connector shapes. For SmolVLM-256M it reproduces the VLM post's `[17, 1024, 768] -> [17, 64, 12288] -> [17, 64, 576]`, so the number of splits depends on the image and the processor.
2. **No Python?** Read the model's `config.json` (with the Hugging Face MCP `hf_fs` tool, or `https://huggingface.co/<repo>/raw/main/config.json`) and derive shapes from it. Run the tokenizer if you can. Otherwise say the token split is illustrative.
3. **Simplified numbers are allowed, but say so.** If you want round numbers for a figure, say "we use `d_k = 5` for better visuals, note that the real value is 64" and keep the real model for everything else. Never attach made-up dimensions to a real model name.
4. **Pin source links.** For a link into `huggingface/transformers`, pin it to the release tag of the installed version or to a commit SHA, for example `git ls-remote https://github.com/huggingface/transformers refs/tags/v4.57.3`. Then link `blob/<tag-or-sha>/src/transformers/models/llama/modeling_llama.py#L<a>-L<b>` after you check that those lines contain the code you quote.
5. **Don't invent** benchmark results, citations, or reviewer names.

### Modern architecture traps

The source posts teach the classic transformer. Most current small models (SmolLM2, Llama, Qwen, Mistral) are different in ways that change the shapes and the story. Describe the reference model as it really is:

| Classic (original posts) | What Llama-style models actually do | What to write |
|---|---|---|
| Positional encoding added after the embedding | **RoPE** rotates Q and K inside every attention layer, so there is no separate positional layer | Explain positions in the attention section. The rotary module outputs `cos`/`sin` of shape `[1, seq, head_dim]`. |
| Same number of heads for Q, K, V | **GQA**: SmolLM2-135M has 9 query heads but only 3 KV heads, so `k_proj` outputs `[1, 3, 192]` and not `576` | Derive `192 = 3 * 64`. Say each KV head is shared by `9 / 3 = 3` query heads. The KV cache is `[batch, kv_heads, seq, head_dim]`. |
| Add & LayerNorm after each sublayer | **Pre-norm RMSNorm** before attention and before the MLP, plus a final norm | Say that the norm comes first and doesn't change the shape. |
| FFN `d -> 4d -> d` | **SwiGLU**: `gate_proj` and `up_proj` both go `576 -> 1536`, they are multiplied elementwise, then `down_proj` goes `1536 -> 576` | Derive the expansion from `intermediate_size` (`1536 / 576 ≈ 2.67`). Don't assume 4x. |
| `<bos> ... <eos>` around every input | Many tokenizers add no special tokens by default. SmolLM2 turns "Hello world !" into 3 tokens, `[1, 3]` | Use the real token list from the trace. Add special tokens only if the tokenizer or chat template adds them. |
| Separate LM head weights | **Tied embeddings** (`tie_word_embeddings: true`): the LM head reuses the embedding matrix | Mention it in the LM head section. It explains the parameter count. |

If the topic is the classic transformer itself, the classic numbers are fine. Say that you are using the original architecture.

## The core moves

The examples below use the real SmolLM2-135M numbers from the trace (`hidden_size=576`, 9 heads, 3 KV heads, `head_dim=64`).

### 1. Anchor on one real model and one tiny input

- Name a real, small, open model as "the model reference in this post" and link to its Hub page (for example [`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) or [`HuggingFaceTB/SmolVLM-256M-Instruct`](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct)).
- Use one tiny example input for the whole explanation: `Hello world !` becomes `['Hello', 'Ġworld', 'Ġ!']`, which is `[1, 3]`. Say what each dimension means right away: "1 is the batch size and 3 is the sequence length." When a token looks odd (`Ġ` marks a leading space), say what it means.
- Keep the same running example to the end. Each new shape follows from the previous one.

### 2. Follow the shape through every layer

- In each section, state the input shape, the operation, and the output shape.
- When a layer does **not** change the shape, say so: "RMSNorm does not alter the tensor dimensions, it only rescales each token's vector."
- Show matmuls as shape arithmetic: `[1, 9, 3, 64] x [1, 9, 64, 3] = [1, 9, 3, 3]`.
- Show reshapes and transposes as chains: `[1, 3, 576] -> [1, 3, 9, 64] -> [1, 9, 3, 64]`.
- For multi-step transforms, use a table:

  | Step | Operation | Output Shape | Description |
  |------|-----------|--------------|-------------|
  | 1 | `q_proj` | `[1, 3, 576]` | 9 heads x 64 dims (`9 * 64 = 576`). |
  | 2 | `k_proj` | `[1, 3, 192]` | Only 3 KV heads (`3 * 64 = 192`). |
  | 3 | Reshape + transpose | `[1, 3, 3, 64]` | `[batch, kv_heads, seq, head_dim]`, the layout the KV cache stores. |

### 3. Derive every magic number

Don't just state a constant. Show where it comes from, then give the one-line intuition:

> The constant **64** comes from the relation `(512^2 / 16^2) / 4^2 = 64`. We'll get back to this formula later, but for now, think of it as:
>
> > **Each image split is represented by 64 tokens.**

The same goes for `576 = 9 * 64` (heads times head size), `192 = 3 * 64`, `sqrt(64) = 8` in the attention scaling, the vocab size, and the MLP expansion. If you promise to come back to a formula later, do it.

### 4. Why first, then how

Open each component with the problem it solves, in one sentence:

- "Since transformers have no inherent sense of order, the model needs some way to know where each token sits."
- "When AI models generate text, they often repeat many of the same calculations, which can slow things down."

Then explain the mechanism.

### 5. Observations: say why the result matters

After a block of math, add a short **Observation** blockquote:

```markdown
> **Observation:** The tensor shape has returned to `[1, 3, 576]`, matching its shape before attention. This consistency is what lets us stack 30 of these layers.
```

Good observations explain a design choice: why layers are stackable, why GQA makes the cache 3x smaller, why the loss skips image tokens.

### 6. Show it, don't just say it

- Blog mode: put a diagram right after each concept, a centered `<img src="TODO" ...>` with an HTML comment that says exactly what the figure should show (boxes, arrows, shapes written on the edges). Float architecture overviews to the right. Use a `<video>` for processes that unfold over time and an HTML `<table>` for before/after comparisons. Embed a Gradio Space with an `<iframe>` when it makes a prerequisite interactive. To produce animations, hand off to the `manim-animations` skill when it is available.
- Chat mode: a small ASCII diagram or a plain-text trace:

  ```
  Token 1: [K1, V1] -> Cache: [K1], [V1]
  Token 2: [K2, V2] -> Cache: [K1, K2], [V1, V2]
  Token n: [Kn, Vn] -> Cache: [K1, ..., Kn], [V1, ..., Vn]
  ```

### 7. Ground it in real code

- Link to the exact source lines with a pinned URL (Step 0).
- Show layer definitions with a comment on each argument that gives the concrete value:

  ```python
  self.k_proj = nn.Linear(
      config.hidden_size,                                # 576
      config.num_key_value_heads * self.head_dim,        # 3 * 64 = 192
      bias=config.attention_bias,                        # False
  )
  ```
- In blog mode, add a "Practical Implementation" with two parts: a minimal from-scratch version (pseudocode is fine if you label it), then how to use it with the real library (`transformers`, a `use_cache=True` flag, and so on).

### 8. Make the reader do one calculation (blog mode)

For an extension of the main example (cross-attention, a longer sequence, a second image), ask the reader to work out the shapes, then put the solution in a collapsible block:

```html
<details>
  <summary>[CLICK HERE FOR THE SOLUTION]</summary>

* Query: `[1, 5, 576] -> [1, 9, 5, 64]`
* Key & Value: `[1, 5, 192] -> [1, 3, 5, 64]`, each KV head repeated 3 times to `[1, 9, 5, 64]`
* `Q x K^T`: `[1, 9, 5, 64] x [1, 9, 64, 5] = [1, 9, 5, 5]`

> **Observation:** The output is back to `[1, 5, 576]` ...

</details>
```

Also use `<details>` for long code and its output, and for a "click here for some of the most essential takeaways." block under the prerequisites.

### 9. Compare, then measure

- If the concept is an optimization, compare it against the baseline (computation, memory, speed, long inputs). In blog mode use a table.
- Back it with a real measured number when you can: "with KV caching 11.7 s, standard inference 1min 1s, ~5.21x faster (T4 GPU)." If you didn't run it, give the command and leave the numbers for the user to fill in.

### 10. Close with a recap

Finish with a bullet list, one line per stage ("**Processor:** prepares and aligns raw text and image inputs."), then one sentence on the bigger picture. In blog mode, add references, thanks to reviewers if the user names any, and the sign-off "If you found this blogpost helpful, consider upvoting 🤗".

## Voice

- Plain, warm, and direct. Short paragraphs. "we" for the walkthrough ("we'll take a closer look", "we get").
- Recurring phrases: "think of it as:", "The key thing to keep in mind here", "under the hood", "note that".
- Bold **key terms** the first time they appear and the important phrase in a sentence. Use italics for light emphasis (*next* token). Put the one sentence to remember in a bold blockquote.
- Emoji are rare: 👉 to point at a prerequisite link, 🤗 at the sign-off. Never on headings.
- Use real terms (logits, causal mask, LM head) and define each one the first time it appears.
- No em dashes. Use commas, colons, or parentheses.

## Blog structure

Pick one of the three archetypes in `references/style-guide.md` (shape tutorial, inference technique, architecture walkthrough) and follow its section order. Fill in `references/blog-template.md`, deleting the sections your archetype doesn't use (for example, the shape tutorial has no Introduction, and only optimizations get a Comparison). Order sections the way the data flows, not by importance.

## Final checklist

- [ ] Ran `trace_shapes.py` (or read `config.json`), and every shape matches the reference model
- [ ] Checked the architecture traps table: RoPE, GQA, norm placement, MLP type, special tokens, tied embeddings
- [ ] One reference model, linked, and one tiny running example with each dimension named
- [ ] Each section says why it exists before how it works
- [ ] Input -> output shape for every layer covered (including "unchanged")
- [ ] Every constant derived, and every simplified number labelled
- [ ] The moves required for this mode are present (table above)
- [ ] (Blog) archetype picked; HTML figures, video, collapsibles; exercise with solution; source links pinned and checked
- [ ] No invented benchmarks, citations, or reviewers
- [ ] No em dashes
