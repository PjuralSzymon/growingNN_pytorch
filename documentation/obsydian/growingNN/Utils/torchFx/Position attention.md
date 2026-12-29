[[Torch.fx]]

File: `growingnn/utils/fx/position_attention.py`.

The operation that lets one position of a sequence read the others. [[Add Res Attention Action]] puts it into the graph.

---

## `attention_over_positions(values, query, key, only_earlier, head_width)`

Attention with one head over `(batch, positions, features)`. Every position's vector of `values` becomes a weighted average of the vectors it may read: all positions, or with `only_earlier` the position itself and the ones before it. The weights are `softmax(query · key / sqrt(head_width))` of the query and key turned by their positions. The shape of `values` stays the same. A query of zeros gives the plain average.

- `head_width` — the width the head was made with. A query or a key of another width is an error. This is how the width analysis ([[Width analysis]]) learns that it must never resize them.
- It uses `F.scaled_dot_product_attention`. The features are filled with zeros up to a multiple of 4, so that PyTorch can use the version that does not store every weight.

It has no weights of its own.

---

## `rotated_by_position(vectors)`

Rotary positions (RoFormer). Features 0 and 1 are one pair, 2 and 3 the next. Each pair is turned by an angle that grows with the position: the first pair by 1 radian for each position, the last one almost `ROTARY_BASE` (10,000) times slower. The product of a query and a key turned this way depends on how far apart their positions are, not on where they are. A last feature without a partner is not turned.

---

## Node check

- `is_attention_over_positions(node)` — a call of `attention_over_positions`
- `is_query_or_key_of_a_head(node)` — a node read only as the query or the key of attention heads. `op_roles.layer_modules` leaves such a module out of the layers, and `LayerBypassFinder.how_to_delete` does not delete it alone
