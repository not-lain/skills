# ELL Blog Template

Fill in the `<...>` parts. Delete any section that doesn't apply (for example, Comparison applies only to optimizations, and Setup only when there is a running input). The formatting follows `html-format.md`.

````markdown
# <Visualizing How X Works | X Explained: <benefit> | Mastering X in Y>

## Introduction

<What X is, with **key terms** bolded.> <The problem it solves or why it matters.> In this post, we'll take a closer look at how X works under the hood.

As model reference in this blogpost we will use [<org/model>](https://huggingface.co/<org/model>).

<!-- FIGURE: one-glance overview of the whole pipeline -->
<img src="TODO" alt="<alt>" style="display: block; margin-left: auto; margin-right: auto;">

---

## Prerequisites

To fully grasp the content, readers should be familiar with:

1. **<Topic>**: <one line>
2. **<Topic>**: <one line>

This 👉 [**BLOG**](<link to earlier post>) should cover up most of the prerequisites needed for this article.
<details>
<summary>click here for some of the most essential takeaways. </summary>
<ul>
<li> <shape fact, e.g. attention weight has a shape of <code>[batch, heads, seq_len, seq_len]</code>></li>
<li> <behavior fact></li>
</ul>
</details>

## Setup

Let's start with an input example for reference.
<tiny input> can be tokenized into <tokens>. <Why any special tokens are added.>

After tokenization, the input becomes a tensor like `<ids>`. For simplicity, we'll focus on tensor dimensionalities, representing the input as `[<b>, <s>]`, where <b> is the batch size and <s> is the sequence length.

## <Stage 1>

<Why this stage exists, one sentence.> <What it does to the tensor.> The shape goes from `[...]` to `[...]`.

<!-- FIGURE: boxes and arrows for stage 1, shapes written on the edges -->
<img src="TODO" style="display: block; margin-left: auto; margin-right: auto; width: 50%;"/>

```python
self.<layer> = nn.<Layer>(
    <arg>=config.<name>,  # <concrete value>
)
```

| Step | Operation   | Output Shape | Description            |
| ---- | ----------- | ------------ | ---------------------- |
| 1    | **<op>**    | `[...]`      | <where the number comes from> |

The constant **<N>** comes from the relation:
$$
<derivation>
$$

We'll get back to this formula later, but for now, think of it as:

> **<one-sentence takeaway>**

> **Observation:** <why this result matters for the next stage>

---

## <Stage 2 ... N>

*<Sub-step name>*

...

It's recommended to manually calculate the tensor dimensions for clarity, but the solution is provided below for verification.

<details>
  <summary>[CLICK HERE FOR THE SOLUTION]</summary>

* <tensor> : `[...]`
* `<op>` : `[...] * [...] = [...]`

> **Observation:** <what the final shape matches and why>

</details>

## Comparison: X vs. <Baseline>

Here's how X compares to <baseline>:

| **Feature**        | **<Baseline>** | **X** |
|--------------------|----------------|-------|
| **Computation**    | ...            | ...   |
| **Memory Usage**   | ...            | ...   |
| **Speed**          | ...            | ...   |
| **Handling Long Inputs** | ...      | ...   |

## Practical Implementation

This is a simplified example of implementing X in PyTorch:

```python
# Pseudocode for X in PyTorch
...
```

When using the transformers library, <how it's enabled>, here's a minimalistic code:

```python
from transformers import ...
```

We benchmarked the code above with/without X on a <GPU> and got the following results:

<table style="margin: auto;">
    <thead><tr><th>with X</th><th><Baseline></th><th>Speedup</th></tr></thead>
    <tbody><tr><td><measured></td><td><measured></td><td>~<N>x faster</td></tr></tbody>
</table>

## Conclusion

In this post, we explored <X>, breaking down <what>.

Here's a quick recap of each stage:

* **<Stage 1>:** <one line>
* **<Stage 2>:** <one line>

<One sentence on the bigger picture, with the key phrase in **bold**.>

If you found this blogpost helpful, consider upvoting 🤗.

## References & Further Reading

1. [<title>](<url>)
````
