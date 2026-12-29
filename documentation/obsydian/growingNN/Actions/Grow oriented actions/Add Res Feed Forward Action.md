[[Actions]]

This page is about `growingnn/actions/add_res_feed_forward_layer.py` and the class `AddResFeedForwardLayer`.

It adds a feed-forward residual step: the value `x` of a point becomes `x + output(activation(inner(x)))`. It is the action that brings an activation function into a network that has none, together with a wide layer for it to work on. Off by default: `gnn.Actions(feed_forward=True)` turns it on (`ACTIONS_ENABLE_ADD_RES_FEED_FORWARD` on `RunningConfig` in `growingnn/core/config.py`).

---

## What it adds

| Part | What it is | Start |
|------|------------|-------|
| `feed_forward_inner_N` | linear layer, features → `FEED_FORWARD_WIDTH_RATIO` (4) × features | random (PyTorch's default) |
| `feed_forward_activation_N` | `nn.SiLU()` | |
| `res_feed_forward_N` | linear layer, back to features | zero |

The output layer starts at zero, so the network's output is kept exactly. The inner layer starts random: with both layers at zero neither would get a gradient.

---

## Why a whole step and not only an activation

An activation put behind one existing layer of the same width changed the loss of a TinyStories model by less than 0.003. The same activation inside this step, between a wide layer and a zero layer, gained 0.09. The step is what every transformer has after its attention.

---

## Where it is offered

At the points of the main path, the output of the first layer and every sum that every path to the output goes through (`GraphStructureQuery.main_path_points` in [[Graph analysis]]), when the data there has its features on the last axis: a vector `(batch, features)` or a sequence `(batch, positions, features)`.

Not offered:

1. inside a branch, or at a point that feeds the network's output directly
2. for images
3. when the inner layer would exceed `MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE`

---

## Growing it later

[[Add neurons Action]] widens the inner layer (`feed_forward_inner_N`) and keeps the output. A wider token vector widens the step with it. [[Residual Block Action]] copies or removes the whole step.

---

## Executing actions

`execute` calls `ModelStructureEditor.add_new_feed_forward_branch` from [[Graph editor]]. `params` is `[graph node, output name, output layer, inner name, inner layer, activation name, activation]`.

---

## Comparison with the original growingNN paper

The paper's networks have their activations from the start. Adding one during growth is an extension of this repo.

---

## Known limitations

1. The activation is always SiLU. ReLU and GELU measured the same.

2. Every layer the step adds is a new place for [[Residual Linear Actions]] and [[Sequential Linear Actions]], so the search has more candidates after it.
