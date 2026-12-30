# ELL Formatting

ELL posts are markdown with plenty of HTML. Use HTML whenever it gives better control over layout: figures, video, side-by-side comparisons, collapsibles, and embeds. Don't use platform-specific markdown extensions (GitHub-style `[!NOTE]` alerts, `\\( \\)` math escapes, bare video URLs that only auto-embed on one site).

## Shapes and math

- Write shapes as inline code: `[1, 4, 768]`.
- Matmuls and reshapes: `[1, 8, 4, 96] x [1, 8, 96, 4] = [1, 8, 4, 4]`, `[1, 8, 4, 96] -> [1, 4, 8, 96] -> [1, 4, 768]`.
- Longer formulas go in display math on their own lines:

  ```
  $$
  \frac{512^2 / 16^2}{4^2} = 64
  $$
  ```

## Observations and takeaways

Observations are a blockquote with a bold label:

```markdown
> **Observation:** The tensor shape has returned to `[1, 4, 768]`, matching its initial shape before the attention mechanism.
```

The one-line "think of it as" takeaway is a bold blockquote:

```markdown
> **Each image split is represented by 64 tokens.**
```

Point to further reading with a plain sentence and a short list of links.

## Images

While drafting, use `src="TODO"` plus an HTML comment that describes exactly what the figure should show.

Centered, half width (the most common form):

```html
<!-- FIGURE: boxes for Q, K, V with shapes on the arrows -->
<img src="TODO" alt="attention shapes" style="display: block; margin-left: auto; margin-right: auto; width: 50%;"/>
```

Floated to the right of the text that follows (for architecture overviews next to an explanation):

```html
<img src="TODO" alt="architecture" style="margin-left: auto; margin-right: 0; width: 50%; float: right"/>
...paragraphs...
<div style="clear: both;"></div>
```

Two images side by side:

```html
<div style="display: flex; justify-content: center; align-items: center; gap: 10px;">
    <img src="TODO" style="height: 300px; width: auto;" />
    <img src="TODO" style="height: 300px; width: auto;" />
</div>
```

## Video

Use a `<video>` tag for processes that unfold over time: token-by-token generation, a cache growing, a mask being applied. Animations can be made with the `manim-animations` skill.

```html
<video src="TODO.mp4" controls loop muted style="display: block; margin: auto; width: 70%;"></video>
```

## Side-by-side comparisons

HTML tables, with media or code in the cells:

```html
<table>
    <tr><th>With KV Caching</th><th>Standard Inference</th></tr>
    <tr>
        <td><video src="TODO-with-cache.mp4" controls loop muted></video></td>
        <td><video src="TODO-without-cache.mp4" controls loop muted></video></td>
    </tr>
</table>
```

For code next to a diagram, put a fenced block inside `<td>` with blank lines around it, using four backticks so it nests cleanly:

```html
<table>
<tr><th>Description</th><th>Code</th></tr>
<tr>
<td>

````python
→ [splits, H, W, C]
````

</td>
<td><img src="TODO" alt="Pixel Shuffling Diagram"></td>
</tr>
</table>
```

Benchmark results go in a small centered table:

```html
<table style="margin: auto;">
    <thead><tr><th>with KV Caching</th><th>Standard Inference</th><th>Speedup</th></tr></thead>
    <tbody><tr><td>11.7 s</td><td>1min 1s</td><td>~5.21x faster</td></tr></tbody>
</table>
```

Text comparison tables can stay as regular markdown tables.

## Collapsible blocks

````html
<details>
    <summary><strong>Encoding Example (click to expand)</strong></summary>

```python
...
```

</details>
````

- Exercises: `<summary>[CLICK HERE FOR THE SOLUTION]</summary>`, and the solution ends with its own Observation.
- Prerequisite takeaways: `<summary>click here for some of the most essential takeaways.</summary>`, followed by a `<ul><li>` list and optionally images or a video.
- Leave blank lines around markdown inside `<details>` so it renders.

## Interactive embeds

Embed a Gradio Space with an iframe (the URL is `https://<owner>-<space-name>.hf.space`):

```html
<iframe
    src="https://not-lain-pytorch-matrix-multiplication.hf.space"
    frameborder="0"
    width="850"
    height="450"
></iframe>
```

## Text structure

- `#` title, `##` sections, `###` subsections. Inside a subsection, smaller steps are introduced by an italic line such as `*Patch Embedding*`, separated by `---`.
- `---` separates major sections in long posts.
- Numbered lists for prerequisites, process steps, and references. `*` bullets for properties and recaps.
- Draft notes can stay in `<!-- HTML comments -->`.
- Thanks use an HTML link: `<a href="https://hf.co/<user>">Name</a> 🤗`.
- The final section is `## Conclusion` or `## Final Words`, followed by `## References & Further Reading` as a numbered list.
