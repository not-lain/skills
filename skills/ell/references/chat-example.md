# Chat-mode calibration example

A complete chat-mode answer to "ELL how grouped query attention works". It is about 450 words, uses only real SmolLM2-135M shapes (from `scripts/trace_shapes.py`), and covers moves 1-5, 6 (trace), 9 (one sentence), and 10. Match this length and density in chat mode.

---

**Grouped query attention (GQA)** exists because of the KV cache: during generation the model stores a key and a value for every past token in every layer, and that memory grows with the sequence. GQA shrinks it by letting several query heads **share** one key/value head.

As model reference we'll use [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M): `hidden_size = 576`, 9 query heads, only **3** KV heads, and `head_dim = 64`.

Let's start with an input example for reference. `Hello world !` tokenizes into `['Hello', 'Ġworld', 'Ġ!']` (`Ġ` marks a leading space), so the input is `[1, 3]`: 1 is the batch size and 3 is the sequence length. After the embedding we have `[1, 3, 576]`.

**Projections.** The three projections don't produce the same width:

| Projection | Output Shape | Where the number comes from |
|---|---|---|
| `q_proj` | `[1, 3, 576]` | 9 heads x 64 (`9 * 64 = 576`) |
| `k_proj` | `[1, 3, 192]` | 3 KV heads x 64 (`3 * 64 = 192`) |
| `v_proj` | `[1, 3, 192]` | same as keys |

**Split into heads.** Q becomes `[1, 3, 576] -> [1, 3, 9, 64] -> [1, 9, 3, 64]`. K and V become `[1, 3, 192] -> [1, 3, 3, 64] -> [1, 3, 3, 64]` (batch, KV heads, sequence, head dim). This `[1, 3, 3, 64]` is exactly what goes into the cache.

**Share the KV heads.** Each KV head serves `9 / 3 = 3` query heads, so K and V are repeated along the head dimension, `[1, 3, 3, 64] -> [1, 9, 3, 64]`, right before the matmul. Think of it as:

> **3 groups of 3 query heads, each group reading from one key/value pair.**

**Attention.** From here it's ordinary attention:
`[1, 9, 3, 64] x [1, 9, 64, 3] = [1, 9, 3, 3]`, scaled by `1 / sqrt(64) = 1 / 8`, causally masked, and softmaxed so each row sums to 1. Then `[1, 9, 3, 3] x [1, 9, 3, 64] = [1, 9, 3, 64]`, which is merged back to `[1, 3, 576]` and passed through `o_proj`.

> **Observation:** The repeat happens *after* the cache. The cache only ever stores 3 heads, so per layer and per token it holds `2 * 3 * 64 = 384` numbers instead of `2 * 9 * 64 = 1152`. That's a 3x smaller cache with the same number of query heads.

Compared to standard multi-head attention, GQA keeps the query side intact and gives up some key/value diversity in exchange for that memory saving, which matters most for long generations.

**Recap:**

* **Projections:** queries get 9 heads, keys and values get only 3.
* **Cache:** stores the small `[batch, 3, seq, 64]` tensors.
* **Repeat:** each KV head is shared by 3 query heads at compute time.
* **Output:** back to `[1, 3, 576]`, so the layer stacks like any other.

Want me to expand this into a full ELL blog post with figures and a cache-size benchmark?
