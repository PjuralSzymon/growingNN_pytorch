# Design 3: Average over positions

A design, not implemented. Part of [the attention actions task](attention-actions-analysis.md).

## What the average is, and what it is not

It is not a new connection point. A sum point joins **two branches** for the same token. The average has **one input**: it mixes **the tokens of one branch** with each other.

![A sum point and an average over positions](images/03-average-what-it-is.png)

*Figure 1. Left: a sum point. Token 3 of one branch is added to token 3 of another branch; no token reads another token. Right: the average over positions. Inside one branch, each token becomes the mean of itself and the tokens before it.*

For data of shape (batch, positions, features), the operation is: the new vector at position `t` is the mean of the vectors at positions `1 … t`. It has no weights. In the graph it sits on one line, like an activation or a dropout.

So the residual action is not changed to "join by average". The join stays a sum. The average is an operation inside the branch.

## Why we need it

Today nothing lets one position read another, except a convolution that the starting network already has. Measured: from `embedding -> output layer`, 120 random actions never produced a network that reads any token but the current one. A language model that sees one token cannot work, whatever its size.

The average is the smallest operation that gives every token a view of all earlier ones. It is also attention with all weights equal, which is why [design 4](04-weights-from-the-data.md) can turn it into attention with one more action.

## Before and after

![Before and after the context branch](images/03-average-before-after.png)

*Figure 2. Left: each token passes through alone. Right: a branch with the average inside. `value` prepares what each token offers, the average mixes, `out` writes the result back into the stream.*

The structure is the branch of [design 2](02-branch-around-one-point.md) with one operation in the middle. The two layers have the names they have in attention: `value` (before the mixing) and `out` (after it).

## Why a branch, and not the average alone

Putting the average alone into the stream would replace each token by a mean and destroy what the network learned. There are two ways to keep the output:

| Way | Structure | Verdict |
| --- | --- | --- |
| Inside a new branch whose last layer is zero (proposed) | the branch of design 2 plus one operation | no new mechanism; the result is the shape attention has |
| Alone in the stream, with a blend `x + a·(mean(x) − x)`, `a = 0` | one operation | atomic, but it mixes the stream itself, which no known model does, and it needs the blend |

The proposal is the first: the action is "branch around one point" with a kind, `plain` or `context`. This is one step less atomic than the rest (two layers and one operation in one action). The reason is that the average has no place where it is useful and harmless except inside such a branch.

## Where it is offered: the rule

**At stream points whose data has a positions axis. One candidate per point.**

- Vectors have no positions, so the action is never offered there.
- On images the positions are the pixels (see below).
- With `n` branches there are `n + 1` candidates.

## Is it general? Tokens, images, vectors

| Data | Positions | What the average reads |
| --- | --- | --- |
| Tokens, model predicts the next token | the tokens | only earlier positions (the model must not see the answer) |
| Tokens or a series, model classifies the whole input | the tokens | all positions |
| Images | the pixels | all pixels: each pixel gets the mean of the whole feature map |
| Vectors | none | not offered |

On images this is a known and useful structure: the global average that squeeze-and-excitation networks use to tell every pixel what the whole image holds. So the action is not special to language.

**Earlier only, or all?** The library cannot see this from the graph. A user must say it. The proposal is one argument in the public API that says the model predicts the next position, so later positions must not be read. `WidenConv` has the same need today and solves it by recognising a causal convolution from its padding; an average has no padding to look at. This is an API change and needs agreement.

## How it starts

`out` is zero, as in design 2. The output is kept exactly; checked numerically (output change 0.0, the gradient on the new part 224.7).


## Risks and open questions

- **Atomic enough?** See the table above. This is the main question of this design.
- **The API argument** for "earlier positions only".
- **A plain average is a weak reader.** It gives the same weight to the last token and to a token 200 positions back. It may not pay by itself, and the search may never keep it long enough to add scores on top. If so, designs 3 and 4 have to be offered together.
- **Cost.** A running mean is cheap. Scores (design 4) cost positions × positions.
