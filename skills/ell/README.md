# ELL: Explain Like Lain

Explain ML and deep learning concepts in the style of not-lain's Hugging Face blog posts: one real model, one tiny input, and the tensor shape followed through every layer.

Based on:

- [Mastering Tensor Dimensions in Transformers](https://huggingface.co/blog/not-lain/tensor-dims)
- [KV Caching Explained](https://huggingface.co/blog/not-lain/kv-caching)
- [Visualizing How VLMs Work](https://huggingface.co/blog/not-lain/vlms)

## Installation

```bash
npx skills add https://github.com/not-lain/skills --skill ell
```

## Example Usage

- "ELL how multi-head attention works"
- "Explain like Lain: grouped query attention"
- "Write an ELL blogpost on how LoRA changes the shapes of a linear layer"
- "ELL the SmolVLM connector, shape by shape"

## What's Included

| File | Purpose |
|------|---------|
| `SKILL.md` | The style rules, per-mode move table, accuracy step, architecture traps, and checklist |
| `references/style-guide.md` | Analysis of the source posts: archetypes, section anatomy, phrasing, figures, code, and pitfalls |
| `references/html-format.md` | Formatting: shapes, math, observations, and HTML for images, video, tables, collapsibles, embeds |
| `references/blog-template.md` | Fill-in skeleton for a full blog post |
| `references/chat-example.md` | A complete chat-mode answer to calibrate length and density |
| `scripts/trace_shapes.py` | Prints a model's config and the real shape at every module (needs `torch`, `transformers`) |
