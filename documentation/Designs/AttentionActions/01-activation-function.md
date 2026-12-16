# Design 1: Add Activation

A design, not implemented. Part of [the attention actions task](attention-actions-analysis.md).

## What it does

It puts an activation function between two layers that follow each other directly.

![Before and after Add Activation](images/01-activation-before-after.png)

*Figure 1. Left: two linear layers in a row compute the same as one linear layer. Right: the action puts SiLU between them, so the pair can compute something a single layer cannot.*

## Why we need it

No action creates an activation function today. Measured: from `linear -> output layer`, all 10 networks grown with 12 random actions each were still one linear function of the input. From `embedding -> output layer` the result was the same. Only the convolution action can bring a ReLU, and only together with a new convolution and a BatchNorm.

This is also why the extra linear layers were noise in the TinyStories runs: without an activation between them they add parameters and no new function.

## Where it is offered: the rule

An activation can be placed after any operation, which would be a very large set. The rule proposed is one sentence:

**Add Activation is offered between a layer with weights and its reader only when every reader is also a layer with weights, with nothing between them but dropout or a change of shape.**

A "layer with weights" is a linear layer or a convolution. An embedding does not count as the first layer of the pair.

![Where Add Activation is offered](images/01-activation-where.png)

*Figure 2. The rule on one small network. Two places are offered, four are not.*

| Place | Offered? | Why |
| --- | --- | --- |
| Between two layers in a row | yes | this is the only place where the network gains a new function for certain: before, the pair was one linear layer |
| After an embedding | no | an embedding is a free table. Any function of its rows can be learned by the table itself |
| Where an activation, a norm or another operation already sits | no | the pair is already not linear. A second activation there is a detail, not a new structure |
| After a layer that writes into a sum | no | the sum carries the stream that every later branch reads. An activation there would cut what all of them see. In every model we measured, the layer before a sum has no activation after it |
| After the output layer | no | the output goes to the loss |

Two things support the rule.

**It finds nothing to add in the models people designed.** Measured on GPT-2, Llama, Qwen3, Gemma 3 and LFM2 at tiny size: the rule offers 0 places in each. Every place where two layers follow each other is already filled, and people left the other places empty. So the rule offers what a designer would call missing.

**It keeps the pool small.** Measured on networks grown with 12 random actions, 10 networks per start:

| Start | Layers with weights | Candidates if offered after every layer, 5 kinds | Candidates with the rule, 1 kind | Candidates the search already has |
| --- | --- | --- | --- | --- |
| tokens: embedding, output layer | 5 to 15 | 25 to 75 | 0 to 3 | 22 to 194 |
| tokens: embedding, linear, output layer | 8 to 13 | 40 to 65 | 0 to 2 | 51 to 152 |
| vectors: linear, output layer | 5 to 15 | 25 to 75 | 0 to 6 | 21 to 212 |
| images: convolution, output layer | 6 to 12 | 30 to 60 | 0 to 5 | 34 to 97 |
| Experiment 021 start | 13 to 32 | 65 to 160 | 0 to 6 | 136 to 872 |

The count is in `measurements/count_activation_places.py`. With the rule the action adds at most 6 candidates to a pool of 21 to 872.

One consequence: on the smallest start, `embedding -> output layer`, the action is not offered at all. It appears when a linear layer or a branch ([design 2](02-branch-around-one-point.md)) is added. That is correct: between a free table and the output layer an activation adds nothing.

## Which function

One kind per run, chosen in the settings, SiLU by default. Of the 12 attention models measured, 8 use SiLU in the feed-forward step, 3 use a GELU (the Gemmas) and GPT-2 uses another GELU. SiLU and GELU are close, so offering both would double the candidates for almost no difference.

An action that changes the kind of an existing activation is in the [to-do list](todo.md).

## How it starts

A new activation changes what the network computes, so the loss would jump. The start proposed is a blend:

`y = x + a · (f(x) − x)`, with `a` one learned number that starts at 0.

At `a = 0` the output is exactly `x`, so nothing changes. At `a = 1` it is the plain activation. Checked numerically for SiLU: output change 0.0, and the gradient on `a` is not zero (164.3 in the check), so training can open it at once.

Two other starts were considered:

| Start | Keeps the output? | Cost |
| --- | --- | --- |
| Blend with a learned `a` (proposed) | exactly | one extra number per activation. The grown network holds a "partly open" activation until someone sets `a` to 1 |
| Insert the activation as it is | no, the loss jumps | none. The simplest code |
| ReLU with every neuron doubled (`relu(z) − relu(−z) = z`) | exactly | the layer becomes twice as wide, and it works only for ReLU |

When the reader has weights of zero (the last layer of a fresh branch), the plain activation already keeps the output and no blend is needed.


## Risks and open questions

- **The score may not see it.** The search scores a candidate after a short training. A blend at 0 starts as "no action" and has little time to open. This is the same risk as for every neutral start in this task.
- **Is the blend acceptable?** It leaves one extra number in the network. If not, the choice is the plain insert and a jump in loss.
- **Deleting it.** There is no way back yet. `DelLayer` would have to accept an activation.
