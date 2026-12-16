# Design 4: Add Scores (weights from the data)

A design, not implemented. Part of [the attention actions task](attention-actions-analysis.md).

## What it does

It turns a plain average over positions into a weighted one, where the weights are computed from the data.

![Plain average and weighted average](images/04-scores-weights.png)

*Figure 1. Left: the plain average of [design 3](03-average-over-positions.md) gives every earlier token the same weight. Right: with scores, the token "sat" can give most of its weight to "cat". Right after the action the weights are still equal.*

Each token gets two new vectors, a `query` ("what I look for") and a `key` ("what I am"). The weight that token `t` gives to an earlier token `s` is

`weight(t, s) = softmax over s of ( query(t) · key(s) )`.

A context branch with scores is one attention head. Nothing else is needed.

## Before and after

![Before and after Add Scores](images/04-scores-before-after.png)

*Figure 2. Left: a context branch. Right: two new layers, `query` and `key`, read the stream, and the average uses them as weights. `value` and `out` are not touched.*

This is a new action. It does not add a connection point: the join into the stream is still the same sum. It changes one operation (average → weighted average) and gives it two more inputs.

## Where it is offered: the rule

**On each average over positions that has no scores yet. One candidate per such average.**

A network with no context branch gets no candidate. So the action can only come after design 3, and never appears on vectors.

## How it starts

`query` starts at zero, `key` starts with normal random weights. Then every score is 0, the softmax gives equal weights, and the weighted average is the plain average. Checked numerically: the difference to the plain average is 1.2e-07.

The gradient reaches `query` at once because `key` is not zero.

## The width of query and key

It is a new free width (only `query` and `key` share it). It starts small, for example a quarter of the stream, and `AddNeurons` and `DelNeurons` can change it. This needs one new size rule: the two layers must always have the same width, and nothing else depends on it.

## What it does not include, on purpose

| Left out | Why | Where it goes |
| --- | --- | --- |
| Several heads | a second head is a second context branch with its own scores, beside the first. Two branches with shared keys equal one layer with two heads (checked: 3.6e-07) | no action needed |
| Rotation of positions (RoPE) | see [design 5](05-position-information.md) | to-do list |
| Norm on query and key | a refinement of some recent models | to-do list |
| Fewer key heads than query heads | a saving of parameters, not a new function | to-do list |


## Risks and open questions

- **Cost.** Scores need positions × positions numbers per head. For short inputs this is small; the search should still see the cost in its score.
- **Neutral start and a short score.** Equal weights at the start mean the search sees "no change" unless the short training moves the queries. Same risk as in the other designs.
- **Order.** The action needs design 3 first. If a plain average alone does not pay, the search will never get here by itself, and the two may have to be offered as one recipe.
