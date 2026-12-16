[[Actions]]

This page is about `growingnn/actions/add_attention_weights.py` and the class `AddAttentionWeights`.

It turns a plain average over positions, added by [[Add Res Position Average Action]], into a weighted one, with weights computed from the data. That is attention with one head. Enabled when `ACTIONS_ENABLE_ADD_ATTENTION_WEIGHTS` is true on `RunningConfig` in `growingnn/core/config.py`.

---

## What it adds

Two layers, `query` and `key`, that read what the average reads. The average then weighs the positions by `softmax(query · key / sqrt(width))`.

- The query starts at zero, so all weights are equal and the output is kept (up to rounding). The key starts as an identity, so that the query gets a gradient.
- The width is a quarter of the features (`ATTENTION_WIDTH_RATIO`), at least `MIN_ATTENTION_WIDTH`. [[Add neurons Action]] and [[Del neurons Action]] change the query and the key together.

---

## Where it is offered

Once for every average that has no query and key yet, when there are at most `MAX_POSITIONS_FOR_ATTENTION` positions. Attention computes positions × positions weights for every example, so its time grows with the square of the number of positions: on a 32×32 image one attention made an epoch of the small CIFAR-10 starting network about 25 times slower.

---

## Executing actions

`execute` calls `ModelStructureEditor.add_query_and_key_to_position_average` from [[Graph editor]]. `params` is `[graph node of the average, query layer, query name, key layer, key name]`.

---

## Comparison with the original growingNN paper

The paper does not grow attention. This is an extension of this repo.

---

## Known limitations

1. The benefit comes late. Right after the average was added its layer is still zero, so the query gets its first gradient in the second step and the key in the third.

2. Widening a query and key that are already trained changes the output, because attention divides by the square root of their width.

3. The query or the key cannot be deleted alone. Deleting the layer after the average removes the whole branch.

4. One head, and no information about positions.
