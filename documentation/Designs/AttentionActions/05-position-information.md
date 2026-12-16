# Design 5: Add Position Table (position information)

A design, not implemented. Part of [the attention actions task](attention-actions-analysis.md).

## Why it is needed

An average over positions, with or without scores, reads a set: it does not know which token came first. "dog bites man" and "man bites dog" would look almost the same. Something must tell the network where each token is.

A convolution does not have this problem (its kernel knows left from right), so this action matters only once a network mixes positions by an average.

## What it does

It adds one learned vector per position to the data, once, near the input.

![Before and after, on tokens and on images](images/05-positions-before-after.png)

*Figure 1. Left: before. Middle: on tokens, a table with one vector per position is added after the embedding. Right: on images, a table with one vector per pixel is added after the first convolution. It is the same action on both.*

The table is a parameter of shape (positions, features) for tokens and (channels, height, width) for images. In general: the shape of one input example at that point. It is added by a sum.

So yes, it is "decide whether to add position information at the start", and it is general: the action does not know what tokens or pixels are. It only needs data with a positions axis.

## Where it is offered: the rule

**Once per network, at the first stream point, and only when the network holds an average over positions and has no position table yet.**

- At most one candidate, and none at all for most networks.
- Not offered on vectors (no positions).
- Not offered while the network mixes positions only by convolutions, where it would add little.

## How it starts

The table is zero. The sum adds nothing, so the output is kept exactly, and the table gets a gradient from the first step.

## Why this kind, and not the one language models use

| Kind | Used by | General? | Verdict |
| --- | --- | --- | --- |
| Learned table added at the start (proposed) | GPT-2, the Vision Transformer | yes: tokens, images, any fixed size | the action |
| Rotation of query and key by position (RoPE) | Llama, Qwen, Gemma, Mistral, Phi-3, LFM2: all current language models | weak: defined for one axis; for images it needs a two-axis variant; lives inside the scores, so it is not one place in the network | [to-do list](todo.md) |
| Learned bias on the scores by distance | T5 and some vision models | medium | [to-do list](todo.md) |

The honest cost of this choice: with the table we can reach a GPT-2-style block exactly, and a Llama or Qwen block only up to its positions. The rotation has a start that keeps the output (a learned scale at 0; checked: 0.0 change, gradient 0.31), so it can be added later as a variant of Add Scores.

## A limit to know

The table fixes the number of positions: a network with a table for 256 tokens cannot read 300. Images in one data set have one size, so this costs nothing there. For tokens the table is as long as the longest input the model is built for, and shorter inputs use its first rows.


## Risks and open questions

- **Useful only with a mixing branch.** The rule makes sure it is offered only then, but the search must still pick it, and by itself it starts at zero.
- **Rotation left out.** If reaching the current language models exactly matters more than being general, the rotation must come first. See the question in the [README](attention-actions-analysis.md).
