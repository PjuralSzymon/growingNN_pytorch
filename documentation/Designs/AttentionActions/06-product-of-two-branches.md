# Design 6: Add Gate (product of two branches)

A design, not implemented. Part of [the attention actions task](attention-actions-analysis.md).

## What it does

It lets one branch scale another: the two are multiplied, value by value.

This is the one design that brings **a new kind of connection point**. Until now two branches can only be added. Here they are multiplied.

![Before and after Add Gate](images/06-gate-before-after.png)

*Figure 1. Left: a feed-forward branch with an activation. Right: a new gate layer reads the same input, and its output (plus one) multiplies the activated values.*

In formulas: before, the branch computes `out( f(in(x)) )`. After, it computes `out( f(in(x)) · (1 + gate(x)) )`.

## Why we need it

Of the 12 attention models measured, 11 hold a product of two branches; only GPT-2 does not. It is the feed-forward step of Llama, Qwen, Gemma, Mistral and Phi-3 (often called SwiGLU): `out( f(a(x)) · b(x) )`.

A product is also a different kind of function from anything a sum of layers and an activation gives directly: one part of the network decides how strongly another part passes.

## Is it "a residual layer joined in another way"?

Yes, that is a fair way to see it. A residual layer is "a new layer whose output is added to an existing point". A gate is "a new layer whose output multiplies an existing point". The two differ in the join and in the neutral start:

| | Residual layer | Gate |
| --- | --- | --- |
| Join | sum | product |
| Value of the new layer that changes nothing | 0 | 1 |
| Start | weights zero | weights zero, and the join uses `1 + gate` |

Writing the factor as `1 + gate(x)` lets the same zero start work for both. A trained `1 + gate(x)` is the same as a plain `b(x)` whose bias took in the 1, so the result is the standard gated step.

It is still proposed as its own action and not as a mode of the residual action, because of where it is useful (next section): the residual action connects any two layers, and a product between any two layers would be a very large and mostly harmful set.

## Where it is offered: the rule

**Inside a branch, on the output of its activation, when that branch has no gate yet. The gate layer reads the input of the branch. One candidate per such branch.**

- A branch without an activation gets no candidate. So the order is: branch, activation, gate.
- With `n` feed-forward branches there are at most `n` candidates.
- Never on the stream itself: scaling the stream would change what every later branch reads.

## How it starts

The gate layer is zero, so the factor is 1 and the output is kept exactly. Checked numerically: output change 0.0, gradient on the gate layer 129.7.

## Size rule

The gate layer must be as wide as the middle of the branch (the output of `in`). When `AddNeurons` widens the middle, `in`, the gate layer and the input of `out` change together. This is one more "these widths move together" group, of the kind the width groups already hold for sums.


## Why it is last

It is the least needed of the six. A branch with an activation already computes a non-linear step, and GPT-2 works without a gate. The gate is here because 11 of 12 models use it, not because something is unreachable without it. If the list must be shorter, this is the one to drop first.

## Risks and open questions

- **Does it pay?** Papers report a small gain of the gated step over the plain one at equal size. Small gains are hard for a short score to see.
- **Pool.** Small by the rule, but it is one more action kind for the search to spend visits on.
