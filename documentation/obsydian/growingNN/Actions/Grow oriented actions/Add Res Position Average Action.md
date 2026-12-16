[[Actions]]

This page is about `growingnn/actions/add_res_position_average_layer.py` and the class `AddResPositionAverageLayer`.

It adds a residual layer that reads the average over the positions (the tokens of a text, the pixels of an image): `x` becomes `x + layer(average(x))`. It is the action that lets one position read others. [[Add Attention Weights Action]] can later turn the average into attention. Enabled when `ACTIONS_ENABLE_ADD_RES_POSITION_AVERAGE` is true on `RunningConfig` in `growingnn/core/config.py`.

---

## What it adds

- `average_over_positions` from [[Position average]], which has no weights
- one square layer after it: a linear layer for `(batch, positions, features)`, a 1x1 convolution for an image `(batch, channels, height, width)`

The layer starts at zero, so the network's output is kept exactly. The branch is joined by a sum, like every residual branch.

---

## Earlier positions or all of them

A language model must not read the tokens it predicts. It is recognised by its output: when the output has one entry per position, the average reads only the position itself and the ones before it. Otherwise it reads all positions.

| Network | Output | Average reads |
|---------|--------|---------------|
| language model, 16 tokens | `(batch, 16, vocabulary)` | earlier tokens and itself |
| text classifier, 16 tokens | `(batch, classes)` | all tokens |
| image classifier | `(batch, classes)` | all pixels |

---

## Where it is offered

At the points of the main path: the output of the first layer, and every sum that every path to the output goes through (`GraphStructureQuery.main_path_points` in [[Graph analysis]]).

Not offered:

1. inside a branch, or at a point that feeds the network's output directly
2. when the data has no positions (plain vectors) or only one
3. for `Conv1d` and `Conv3d` data
4. when the square layer would exceed `MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE`

---

## Executing actions

`execute` calls `ModelStructureEditor.add_new_position_average_branch` from [[Graph editor]]. `params` is `[graph node, layer, name, feature axis, only earlier positions]`.

---

## Comparison with the original growingNN paper

The paper grows dense and convolutional networks. An operation that mixes positions is an extension of this repo.

---

## Known limitations

1. The average does not know where a token stood, only that it was there.

2. A network that gives one output per token but may read the whole text (a tagger) also gets the earlier-only version.

3. Padding counts as tokens.
