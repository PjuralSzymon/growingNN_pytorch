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
    first: nn.Module
    second_id: str | None = None  # the second module of an existing pair
    second: nn.Module | None = None

    @property
    def output_id(self) -> str:
        """The module whose output is the map's output."""
        return self.layer_id if self.second_id is None else self.second_id

    @property
    def shape(self) -> tuple[int, int]:
        """(outputs, inputs times kernel positions) of W."""
        last = self.first if self.second is None else self.second
        return last.weight.shape[0], self.first.weight[0].numel()

    @property
    def has_bias(self) -> bool:
        return self.first.bias is not None or (self.second is not None and self.second.bias is not None)

    @property
    def params(self) -> int:
        """Parameters the map uses now."""
        return module_param_count(self.first) + (0 if self.second is None else module_param_count(self.second))

    def weight_and_bias(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """W (out x in * kernel) and b (None without a bias) of the map, float64."""
        weight = _weight_matrix(self.first).double()
        bias = None if self.first.bias is None else self.first.bias.detach().double()
        if self.second is not None:
            outer = _weight_matrix(self.second).double()
            weight = outer @ weight
            bias = None if bias is None else outer @ bias
            if self.second.bias is not None:
                outer_bias = self.second.bias.detach().double()
                bias = outer_bias if bias is None else bias + outer_bias
        return weight, bias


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
        target = Target(str(node.target), gm.get_submodule(str(node.target)))
        second = _pair_second(gm, node, counts)
        if second is not None:
            seconds.add(second)
            target.second_id, target.second = str(second.target), gm.get_submodule(str(second.target))
        targets.append(target)
    return targets


def find_target(gm: fx.GraphModule, layer_id: str) -> Target:
    for target in factorization_targets(gm):
        if target.layer_id == layer_id:
            return target
    raise ValueError(f"{layer_id} is not a factorizable layer")


# ----------------------------------------------------------------------------- decomposition


def decompose(weight: torch.Tensor, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(first r x cols, second out x r) of the rank-*rank* truncated SVD, split evenly."""
    rank = max(1, min(int(rank), *weight.shape))
    u, s, vh = torch.linalg.svd(weight, full_matrices=False)
    root = s[:rank].sqrt()
    return root[:, None] * vh[:rank], u[:, :rank] * root


def _build(template: nn.Module, first_w: torch.Tensor, second_w: torch.Tensor,
           second_b: torch.Tensor | None) -> tuple[nn.Module, nn.Module]:
    """The two layers with the given weights, on *template*'s device, dtype, geometry and mode."""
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


def factorized_param_count(target: Target, rank: int) -> int:
    """Parameters of the two layers at *rank* (the bias stays on the second layer)."""
    rows, cols = target.shape
    return rank * (rows + cols) + (rows if target.has_bias else 0)


def largest_saving_rank(target: Target, min_param_saving: float) -> int:
    """Largest rank whose two layers still remove *min_param_saving* of the target's parameters."""
    rows, cols = target.shape
    budget = (1.0 - min_param_saving) * target.params - (rows if target.has_bias else 0)
    return min(int(budget // (rows + cols)), rows, cols)


def valid_keep_range(target: Target,
                     keep_range: tuple[float, float] = config.LOW_RANK_KEEP_RANGE) -> tuple[float, float] | None:
    """The part of *keep_range* this layer can use: the two new layers need at least rank 1 and
    must end with fewer parameters than the layer has now. None when no part of the range is allowed."""
    params = target.params
    if params <= 0:
        return None
    return valid_range(keep_range, factorized_param_count(target, 1) / params, (params - 1) / params)


def factorize_layer(gm: fx.GraphModule, layer_id: str, rank: int) -> str:
    """Replace the target at *layer_id* by its rank-*rank* pair in place; return the second layer's name.

    A single layer keeps its name for the first part; the second is inserted right after it. An
    existing pair keeps both names and gets smaller modules.
    """
    target = find_target(gm, layer_id)
    weight, bias = target.weight_and_bias()
    first, second = _build(target.first, *decompose(weight, rank), bias)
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
            valid = valid_keep_range(target, keep_range)
            if valid is None:
                continue
            # A pair's output is its last layer's output, which the factor finder measured.
            keep = keep_fraction((usage or {}).get(target.output_id), valid)
            # The small term keeps a share that is exactly rank 1 from rounding down to rank 0.
            rank = largest_saving_rank(target, 1.0 - keep - 1e-9)
            if rank < 1 or target.params - factorized_param_count(target, rank) < least_removed:
                continue
            actions.append(LowRankFactorize([target.layer_id, rank]))
        return actions

    def __str__(self):
        return " ( Low Rank Factorize Action: " + str(self.params) + " ) "
