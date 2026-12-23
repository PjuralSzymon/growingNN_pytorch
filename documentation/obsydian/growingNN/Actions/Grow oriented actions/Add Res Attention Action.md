[[Actions]]

This page is about `growingnn/actions/add_res_attention_layer.py` and the class `AddResAttentionLayer`.

It adds one head of attention as a residual step: the value `x` of a point becomes `x + output(attention(x, query(x), key(x)))`. It is the action that lets one position of a sequence (a token) read the others. Off by default: `gnn.Actions(attention=True)` turns it on (`ACTIONS_ENABLE_ADD_RES_ATTENTION` on `RunningConfig` in `growingnn/core/config.py`).

---

## What it adds

| Part | What it is | Start |
|------|------------|-------|
| `attention_query_N` | linear layer, features → `ATTENTION_HEAD_WIDTH` (16) | zero |
| `attention_key_N` | linear layer, features → `ATTENTION_HEAD_WIDTH` | identity |
| `attention_over_positions` | the operation from [[Position attention]], no weights | |
| `res_attention_N` | linear layer, features → features | zero |

The output layer starts at zero, so the network's output is kept exactly. The query starts at zero too: the head first reads the plain average of the positions, and training then moves the weights. Training reaches the query as soon as the output layer has left zero.

The head has no layer for the values: it averages `x` itself, and the output layer does the rest.

---

## Positions

Query and key are turned by their positions (rotary positions, see [[Position attention]]). The head can then tell a near token from a far one. It costs no parameters and needs no table of positions. Without it attention gained a third or less of what it gains with it, in short checks on TinyStories.

---

## Earlier positions or all of them

A language model must not read the tokens it predicts. It is recognised by its output: when the output has one entry per position, a position reads only itself and the ones before it. Otherwise it reads all positions.

| Network | Output | A position reads |
|---------|--------|------------------|
| language model, 16 tokens | `(batch, 16, vocabulary)` | earlier tokens and itself |
| text classifier, 16 tokens | `(batch, classes)` | all tokens |

---

## Where it is offered

At the points of the main path, the output of the first layer and every sum that every path to the output goes through (`GraphStructureQuery.main_path_points` in [[Graph analysis]]), when the data there is a sequence `(batch, positions, features)`.

Not offered:

1. inside a branch, or at a point that feeds the network's output directly
2. for plain vectors and for images
3. for one position, or more than `MAX_POSITIONS_FOR_ATTENTION` (1024): attention computes positions × positions weights for every example
4. when the output layer would exceed `MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE`

---

## The head keeps its width

Query and key are `ATTENTION_HEAD_WIDTH` wide whatever the width of `x` is, and no action resizes them: [[Add neurons Action]] and [[Del neurons Action]] do not offer them. A wider token vector widens only their inputs and the output layer, and the network's output is kept. A network gets more attention by more heads, so the action can be chosen again at the same point.

[[Delete Layer Action]] does not delete a query or a key alone. [[Residual Block Action]] copies or removes the whole step.

Query and key belong to their head, so they are not layers to the other actions: `TracedModel.layers()` leaves them out, and no residual layer, sequential layer or normalization is offered at them. The output layer of the step is a layer like any other.

---

## Executing actions

`execute` calls `ModelStructureEditor.add_new_attention_branch` from [[Graph editor]]. `params` is `[graph node, output name, output layer, query name, query layer, key name, key layer, only earlier positions]`.

---

## Comparison with the original growingNN paper

The paper grows dense and convolutional networks. An operation that mixes positions is an extension of this repo.

---

## Known limitations

1. One head for each action, and a head never gets wider.

2. A network that gives one output per token but may read the whole text (a tagger) also gets the earlier-only version.

3. Padding counts as tokens.

4. Images are not offered the step: the turning by position is written for one axis of positions.

5. Every layer the step adds is a new place for [[Residual Linear Actions]] and [[Sequential Linear Actions]], so the search has more candidates after it.
