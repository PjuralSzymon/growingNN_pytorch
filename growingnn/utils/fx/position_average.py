"""The average over positions: the operation that lets one position read others.

A tensor of shape (batch, positions, features), or (batch, channels, height, width) for an image,
has one vector of features per position (a token, a pixel). ``average_over_positions`` replaces each
vector by the average of the vectors it may read. With a query and a key the average is weighted,
and the weights come from the data: that is attention with one head.
"""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn.functional as F


def _positions_then_features(tensor: torch.Tensor, feature_axis: int) -> torch.Tensor:
    """*tensor* as (batch, positions, features), whatever the number of position axes."""
    return tensor.movedim(feature_axis, -1).flatten(1, -2)


def average_over_positions(
    values: torch.Tensor,
    feature_axis: int,
    only_earlier: bool,
    query: torch.Tensor | None = None,
    key: torch.Tensor | None = None,
) -> torch.Tensor:
    """Each position's vector becomes the average of all positions, or with *only_earlier* of itself
    and the positions before it. With *query* and *key* (any width, features on the same axis) the
    average is weighted by ``softmax(query · key / sqrt(width))``. The shape of *values* is kept."""
    vectors = _positions_then_features(values, feature_axis)
    if query is not None:
        averaged = F.scaled_dot_product_attention(_positions_then_features(query, feature_axis),
                                                  _positions_then_features(key, feature_axis),
                                                  vectors, is_causal=only_earlier)
    elif only_earlier:
        vectors_so_far = torch.arange(1, vectors.shape[1] + 1, device=vectors.device)
        averaged = vectors.cumsum(dim=1) / vectors_so_far.unsqueeze(-1)
    else:
        averaged = vectors.mean(dim=1, keepdim=True).expand_as(vectors)
    return averaged.reshape(values.movedim(feature_axis, -1).shape).movedim(-1, feature_axis)


def is_position_average(node: fx.Node) -> bool:
    return node.op == "call_function" and node.target is average_over_positions


def is_plain_position_average(node: fx.Node) -> bool:
    """True for an average over positions without a query and a key: every weight is equal."""
    return is_position_average(node) and len(node.args) == 3
