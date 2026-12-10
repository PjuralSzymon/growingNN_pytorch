---
name: function-preserving-actions
description: How an architecture action should initialize new weights so the network keeps what it learned, and the rule not to change an existing action's initialization as a side effect of other work. Use when writing an action or a new kind of an action in growingnn/actions, when a change would touch how an existing action initializes weights, or when judging why an action makes the loss jump.
---

# Function-preserving actions

## Do not change an action's initialization on the side

How an existing action initializes its new weights is a decision, often the user's (each action's
docstring says what it does and why). Change it only when that is the task. If other work (a
refactor, a generalization, a bug fix) would change it, stop and ask first, with the reason and
what would change.

## When writing a new action

Right after the action the network should compute the same function, or very nearly, so
training shows no jump in loss; training then decides how to use the new capacity. Make the
initialization do this by construction. Do not filter candidates by comparing outputs.

Find where the new weights meet the old computation:

| The new part enters through | Neutral initialization |
| --- | --- |
| an addition (a residual branch, new channels or neurons summed by the next layer) | zero the weights that carry it into the sum |
| a composition (a new layer between two layers) | identity (an eye matrix, a delta kernel) |
| an element-wise multiplication (a gate, a scale) | ones |
| a concatenation | zero the later layer's weights for the new part |

Keep gradients flowing: at least one side of every new unit must be non-zero, or it never learns.

Things that break this quietly: BatchNorm after an identity layer (batch statistics in training
mode), an activation after a layer that can output negatives, training versus evaluation mode,
and a later causal cut (new kernel positions must not look ahead).

## Prove it with a test

For each action (or kind of an action), a unit test that builds a small network with what the
action touches, gives normalization layers non-trivial values, runs a fixed batch before and after
the action in evaluation and training mode, and checks that the output is kept (or changes only as
the docstring says) and that the parameter count grew.
