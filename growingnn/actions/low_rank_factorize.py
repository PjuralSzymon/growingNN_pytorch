"""Shrink a layer by splitting its weight matrix into two smaller ones.

A Linear(in -> out) becomes Linear(in -> r, no bias) -> Linear(r -> out).
A Conv2d(Cin -> Cout, k x k) becomes Conv2d(Cin -> r, k x k, no bias) -> Conv2d(r -> Cout, 1 x 1).
Input and output shapes stay the same, so no other layer changes.

**Which rank-r map.** The truncated SVD of W (Eckart-Young: the closest rank-r matrix), split
evenly between the two layers: for W ~ U S V^T, first = sqrt(S) V^T, second = U sqrt(S). The bias
stays on the second layer. It is computed in `execute`, like the other actions' new weights.

**Which rank.** As for the other actions that change a layer's size, listing names the layer and its
size only: the two new layers keep a share of the layer's parameters chosen by the factor finder
(`actions/utils/factor_finder.py`), a point in `config.LOW_RANK_KEEP_RANGE`, lower for a layer
whose outputs use little of their width.

**Already factorized layers.** A layer that feeds straight into a second layer with nothing in
between (the result of an earlier factorization) is treated as one map W = B A. Factorizing it
again replaces both layers by a smaller pair instead of stacking a third layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from torch import fx, nn

from growingnn.actions.utils.factor_finder import keep_fraction, valid_range
from growingnn.actions.utils.dry_run import output_shapes
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import ModuleResolver
from growingnn.utils.fx.node_editor import NodeEditor
from .action import Action

FACTORIZABLE_MODULES = (nn.Linear, nn.Conv2d)


def is_factorizable(module: nn.Module) -> bool:
    if isinstance(module, nn.Conv2d):
        return module.groups == 1
    return isinstance(module, nn.Linear)


def _weight_matrix(module: nn.Module) -> torch.Tensor:
    """Weight as a 2-D matrix: rows are outputs, columns are inputs (times kernel positions)."""
    return module.weight.detach().reshape(module.weight.shape[0], -1)


def module_param_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


# ----------------------------------------------------------------------------- targets


def _is_pointwise_second(first: nn.Module, second: nn.Module) -> bool:
    """True when *second* applied right after *first* composes into one map of *first*'s geometry."""
    if isinstance(first, nn.Linear):
        return isinstance(second, nn.Linear) and second.in_features == first.out_features
    return (isinstance(second, nn.Conv2d) and second.in_channels == first.out_channels
            and second.groups == 1 and second.kernel_size == (1, 1) and second.stride == (1, 1)
            and second.padding == (0, 0) and second.dilation == (1, 1)
            and second.padding_mode == "zeros")


@dataclass
class Target:
    """A layer, or an already factorized pair of layers, seen as one map x -> W x + b."""

    layer_id: str                 # the (first) module; it keeps its name
    second_id: str | None         # the second module of an existing pair
    out_node: fx.Node             # node whose output is the map's output
    weight: torch.Tensor          # out x (in * kernel), float64
    bias: torch.Tensor | None     # out, float64; None when neither layer has a bias
    params: int                   # parameters the map uses now

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.weight.shape)


def _call_counts(gm: fx.GraphModule) -> dict[str, int]:
    counts: dict[str, int] = {}
    for node in gm.graph.nodes:
        if node.op == "call_module":
            counts[str(node.target)] = counts.get(str(node.target), 0) + 1
    return counts


def _pair_second(gm: fx.GraphModule, node: fx.Node, counts: dict[str, int]) -> fx.Node | None:
    if len(node.users) != 1:
        return None
    user = next(iter(node.users))
    if user.op != "call_module" or counts.get(str(user.target)) != 1 or user.args[:1] != (node,):
        return None
    if len(user.args) != 1 or user.kwargs:
        return None
    first, second = gm.get_submodule(str(node.target)), gm.get_submodule(str(user.target))
    return user if _is_pointwise_second(first, second) else None


def _make_target(gm: fx.GraphModule, node: fx.Node, second: fx.Node | None) -> Target:
    first_mod = gm.get_submodule(str(node.target))
    w = _weight_matrix(first_mod).double()
    b = first_mod.bias.detach().double() if first_mod.bias is not None else None
    params = module_param_count(first_mod)
    if second is not None:
        second_mod = gm.get_submodule(str(second.target))
        s = _weight_matrix(second_mod).double()
        bias = s @ b if b is not None else None
        if second_mod.bias is not None:
            bias = second_mod.bias.detach().double() + (bias if bias is not None else 0.0)
        w, b = s @ w, bias
        params += module_param_count(second_mod)
    return Target(str(node.target), None if second is None else str(second.target),
                  second if second is not None else node, w, b, params)


def factorization_targets(gm: fx.GraphModule) -> list[Target]:
    """Every Linear / ungrouped Conv2d called once, with existing pairs merged into one target."""
    counts = _call_counts(gm)
    seconds: set[fx.Node] = set()
    targets = []
    for node in gm.graph.nodes:
        if node.op != "call_module" or node in seconds or counts[str(node.target)] != 1:
            continue
        if not is_factorizable(gm.get_submodule(str(node.target))):
            continue
        second = _pair_second(gm, node, counts)
        if second is not None:
            seconds.add(second)
        targets.append(_make_target(gm, node, second))
    return targets


def find_target(gm: fx.GraphModule, layer_id: str) -> Target:
    for target in factorization_targets(gm):
        if target.layer_id == layer_id:
            return target
    raise ValueError(f"{layer_id} is not a factorizable layer")


# ----------------------------------------------------------------------------- decomposition


def decompose(weight: torch.Tensor, bias: torch.Tensor | None,
              rank: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """(first r x cols, second out x r, second bias or None) of the rank-*rank* truncated SVD, float64."""
    rank = max(1, min(int(rank), *weight.shape))
    u, s, vh = torch.linalg.svd(weight, full_matrices=False)
    root = s[:rank].sqrt()
    return root[:, None] * vh[:rank], u[:, :rank] * root, bias


def _build(target: Target, gm: fx.GraphModule, first_w, second_w, second_b) -> tuple[nn.Module, nn.Module]:
    template = gm.get_submodule(target.layer_id)
    rank, out = first_w.shape[0], second_w.shape[0]
    has_bias = second_b is not None
    if isinstance(template, nn.Linear):
        first = nn.Linear(template.in_features, rank, bias=False)
        second = nn.Linear(rank, out, bias=has_bias)
    else:
        first = nn.Conv2d(template.in_channels, rank, template.kernel_size, stride=template.stride,
                          padding=template.padding, dilation=template.dilation, bias=False,
                          padding_mode=template.padding_mode)
        second = nn.Conv2d(rank, out, 1, bias=has_bias)
    device, dtype = template.weight.device, template.weight.dtype
    first, second = first.to(device=device, dtype=dtype), second.to(device=device, dtype=dtype)
    with torch.no_grad():
        first.weight.copy_(first_w.reshape(first.weight.shape))
        second.weight.copy_(second_w.reshape(second.weight.shape))
        if has_bias:
            second.bias.copy_(second_b)
    first.train(template.training)
    second.train(template.training)
    return first, second


def factorized_param_count(target: Target, rank: int, with_bias: bool) -> int:
    rows, cols = target.shape
    return rank * (rows + cols) + (rows if with_bias else 0)


def largest_saving_rank(target: Target, min_param_saving: float, with_bias: bool) -> int:
    """Largest rank whose two layers still remove *min_param_saving* of the target's parameters."""
    rows, cols = target.shape
    budget = (1.0 - min_param_saving) * target.params - (rows if with_bias else 0)
    return min(int(budget // (rows + cols)), rows, cols)


def valid_keep_range(target: Target, with_bias: bool,
                     keep_range: tuple[float, float] = config.LOW_RANK_KEEP_RANGE) -> tuple[float, float] | None:
    """The part of *keep_range* this layer can use: the two new layers need at least rank 1 and
    must end with fewer parameters than the layer has now. None when no part of the range is allowed."""
    if target.params <= 0:
        return None
    lowest = factorized_param_count(target, 1, with_bias) / target.params
    return valid_range(keep_range, lowest, (target.params - 1) / target.params)


def factorize_layer(gm: fx.GraphModule, layer_id: str, rank: int) -> str:
    """Replace the target at *layer_id* by its rank-*rank* pair in place; return the second layer's name.

    A single layer keeps its name for the first part; the second is inserted right after it. An
    existing pair keeps both names and gets smaller modules.
    """
    target = find_target(gm, layer_id)
    first, second = _build(target, gm, *decompose(target.weight, target.bias, rank))
    if target.second_id is not None:
        NodeEditor.replace_submodule(gm, target.layer_id, first)
        NodeEditor.replace_submodule(gm, target.second_id, second)
        gm.recompile()
        return target.second_id
    second_name = ModuleResolver.unique_call_module_name(f"{layer_id.replace('.', '_')}_lowrank", gm)
    NodeEditor.replace_submodule(gm, layer_id, first)
    gm.add_module(second_name, second)
    node = ModuleResolver.find_call_module(list(gm.graph.nodes), layer_id)
    with gm.graph.inserting_after(node):
        second_node = gm.graph.call_module(second_name, args=(node,))
    node.replace_all_uses_with(second_node, delete_user_cb=lambda user: user is not second_node)
    gm.graph.lint()
    gm.recompile()
    return second_name


class LowRankFactorize(Action):
    """params: [layer name, rank]."""

    def _execute(self, traced: TracedModel):
        probe = traced.probe()
        expected = output_shapes(traced.gm, probe)
        factorize_layer(traced.gm, self.params[0], self.params[1])
        if output_shapes(traced.gm, probe) != expected:
            raise RuntimeError(f"{self} changed the network's output shape")

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def generate_all_actions(
        traced: TracedModel,
        usage: dict[str, float] | None = None,
        keep_range: tuple[float, float] = config.LOW_RANK_KEEP_RANGE,
        min_model_saving: float = config.LOW_RANK_MIN_MODEL_SAVING,
    ) -> List[Action]:
        """At most one action per layer (or factorized pair).

        The two new layers keep the factor finder's share of the layer's parameters: a point in
        the layer's valid part of *keep_range* (`valid_keep_range`) for its *usage* (the middle
        without one). The action is offered only if that removes at least *min_model_saving* of
        the network's parameters.
        """
        gm = traced.gm
        least_removed = min_model_saving * sum(p.numel() for p in gm.parameters())
        actions: List[Action] = []
        for target in factorization_targets(gm):
            with_bias = target.bias is not None
            valid = valid_keep_range(target, with_bias, keep_range)
            if valid is None:
                continue
            # A pair's output is its last layer's output, which the factor finder measured.
            keep = keep_fraction((usage or {}).get(str(target.out_node.target)), valid)
            # The small term keeps a share that is exactly rank 1 from rounding down to rank 0.
            rank = largest_saving_rank(target, 1.0 - keep - 1e-9, with_bias)
            if rank < 1 or target.params - factorized_param_count(target, rank, with_bias) < least_removed:
                continue
            actions.append(LowRankFactorize([target.layer_id, rank]))
        return actions

    def __str__(self):
        return " ( Low Rank Factorize Action: " + str(self.params) + " ) "
