"""Attention over positions: the operation that lets one position of a sequence read the others.

A tensor of shape (batch, positions, features) has one vector of features per position (a token).
``attention_over_positions`` replaces each vector by a weighted average of the vectors it may read.
The weight of a position comes from the data (the query of the reading position times the key of
the position read) and from how far apart the two positions are (rotary positions).
"""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn.functional as F

# Rotary positions (RoFormer, arXiv 2104.09864): features 0 and 1 of a query or a key are one pair,
# 2 and 3 the next. The first pair turns by 1 radian for each position, the last one almost this
# many times slower, the pairs between them in equal steps.
ROTARY_BASE = 10_000.0


def rotated_by_position(vectors: torch.Tensor) -> torch.Tensor:
    """*vectors* (batch, positions, features) with every pair of features turned by an angle that
    grows with the position. The product of a query and a key turned this way depends on how far
    apart their positions are, not on where they are. The fast pairs tell near positions apart, the
    slow ones hardly turn and compare the data. A last feature without a partner is not turned."""
    pairs = vectors.shape[-1] // 2
    speeds = ROTARY_BASE ** (-torch.arange(pairs, device=vectors.device, dtype=vectors.dtype) / max(pairs, 1))
    angles = torch.arange(vectors.shape[1], device=vectors.device, dtype=vectors.dtype).unsqueeze(-1) * speeds
    cos, sin = angles.cos(), angles.sin()
    first, second = vectors[..., 0:2 * pairs:2], vectors[..., 1:2 * pairs:2]
    turned = torch.stack((first * cos - second * sin, first * sin + second * cos), dim=-1).flatten(-2)
    return torch.cat((turned, vectors[..., 2 * pairs:]), dim=-1)


def _with_head_axis(tensor: torch.Tensor) -> torch.Tensor:
    """(batch, positions, features) with an axis for one head, zeros added to the features up to a
    multiple of 4, and the features of a position next to each other in memory. PyTorch's attention
    that does not store every weight needs all three."""
    return F.pad(tensor, (0, -tensor.shape[-1] % 4)).unsqueeze(1).contiguous()


def attention_over_positions(
    values: torch.Tensor, query: torch.Tensor, key: torch.Tensor, only_earlier: bool, head_width: int,
) -> torch.Tensor:
    """Attention with one head over (batch, positions, features). Each position's vector of *values*
    becomes the average of all positions, or with *only_earlier* of itself and the positions before
    it, weighted by ``softmax(query · key / sqrt(head_width))`` of the query and key turned by their
    positions. The shape of *values* is kept. A query of zeros gives every position the same weight.

    *head_width* is the width the head was made with. A query or a key of another width is an
    error, so the width analysis never resizes them: two copies of a query feature times two copies
    of a key feature would count twice, and every pair has its own speed. A network gets more
    attention with more heads, not with wider ones."""
    if query.shape[-1] != head_width or key.shape[-1] != head_width:
        raise ValueError(f"this attention head has a query and a key of width {head_width}, "
                         f"not {query.shape[-1]} and {key.shape[-1]}")
    averaged = F.scaled_dot_product_attention(
        _with_head_axis(rotated_by_position(query)), _with_head_axis(rotated_by_position(key)),
        _with_head_axis(values), is_causal=only_earlier, scale=head_width ** -0.5)
    return averaged.squeeze(1)[..., :values.shape[-1]]


def is_attention_over_positions(node: fx.Node) -> bool:
    return node.op == "call_function" and node.target is attention_over_positions


def is_query_or_key_of_a_head(node: fx.Node) -> bool:
    """True when *node* is read only as the query or the key of attention heads. It belongs to its
    head then: no action works on it alone."""
    return bool(node.users) and all(is_attention_over_positions(reader) and node in reader.args[1:3]
                                    for reader in node.users)
