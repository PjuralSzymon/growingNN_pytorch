# Design 2: Branch around one point

A design, not implemented. Part of [the attention actions task](attention-actions-analysis.md).

## What it does, and how it differs from the residual action

It is a residual connection. The difference from today's residual action is what goes into the sum.

![Today's residual layer and the new branch](images/02-branch-today-and-new.png)

*Figure 1. Left: today's residual linear action adds a layer R from layer A into layer B's output. Right: the new mode starts and ends at the same point, so the untouched data `x` goes into the sum next to a new two-layer branch.*

| | Today's residual linear action | The new mode |
| --- | --- | --- |
| Connects | the output of one layer to the output of a later layer | one point to itself |
| What goes into the sum | `B(A) + R(A)`: both inputs went through a layer | `x + out(in(x))`: `x` itself, untouched |
| New layers | one | two, `in` and `out` |
| Connection point | a sum | a sum (the same one) |

The right-hand shape is the one all modern networks are built from: a stream `x` that nothing rewrites, and steps that each read it and add something to it. Today the search can only get near it. The closest path takes 3 actions (a linear layer, a residual layer into it, a linear layer before it) and gives `skip(x) + out(in(x))`, where the skip is a trainable matrix and not `x` itself.

So this is not a new action and not a new connection point. It is the residual linear action with a new case: the same start and end, and two layers in place of one.

## Before and after

![Before and after the branch](images/02-branch-before-after.png)

*Figure 2. Left: the smallest network. Middle: after the action. Right: the branch holds two layers in a row, so Add Activation ([design 1](01-activation-function.md)) is now offered there, and only there.*

The action adds the two layers only. The activation is a separate action, and its rule finds exactly this place. A second branch after the first sum gives a stream with two steps, and so on.

Why two layers and not one: with one layer the branch is `x + W·x`, which is one linear layer again. Two layers give the middle a width of its own, which `AddNeurons` and `DelNeurons` can then change without touching the width of the stream.

## Where it is offered: the rule

**At stream points: the output of the embedding or of the first layer, and the output of each sum. One candidate per point, with the middle as wide as the stream.**

- Not at points inside a branch. Branches in branches can come later if a need shows up.
- One width only. `AddNeurons` makes it wider later.
- A network with `n` branches has `n + 1` stream points, so the action adds `n + 1` candidates.

## How it starts

`out` starts at zero, `in` starts with normal random weights. The branch adds zero, so the output is kept exactly, and `out` gets a gradient from the first step. This is the "zero the layer that carries it into the sum" start the residual action already uses.


## Risks and open questions

- **Stream width.** Widening the stream touches every branch. It is possible but it is the largest piece of work in this design.
- **Depth without a norm.** Many branches in a row may train badly without a norm in front of each. The existing `AddNormalization` cannot place a norm in front of one reader only; that is in the [to-do list](todo.md).
- **Overlap with the old mode.** The old residual layers are most of today's pool. Whether the old mode is still needed once this one exists is a question for the review of all actions in the [to-do list](todo.md).
