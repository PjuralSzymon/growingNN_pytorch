[[Torch.fx]]

File: `growingnn/utils/fx/position_average.py`.

The operation that lets one position read others. [[Add Res Position Average Action]] puts it into the graph and [[Add Attention Weights Action]] gives it weights.

---

## `average_over_positions(values, feature_axis, only_earlier, query=None, key=None)`

Every position's vector of features becomes an average of vectors. The shape stays the same.

- `feature_axis` — the axis with the features; all other axes except the batch are positions
- `only_earlier` — average the position itself and the ones before it, instead of all positions
- `query`, `key` — when given, the average is weighted (`F.scaled_dot_product_attention` with one head; the features are filled with zeros up to a multiple of 4, so that PyTorch can use the version that does not store every weight)

It has no weights of its own and works for any number of positions.

---

## Node checks

- `is_position_average(node)` — a call of `average_over_positions`
- `is_plain_position_average(node)` — the same, without a query and a key
