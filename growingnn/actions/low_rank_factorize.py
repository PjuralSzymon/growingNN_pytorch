"""Shrink a layer by splitting its weight matrix into two smaller ones (truncated SVD).

A Linear(in -> out) becomes Linear(in -> r, no bias) -> Linear(r -> out).
A Conv2d(Cin -> Cout, k x k) becomes Conv2d(Cin -> r, k x k, no bias) -> Conv2d(r -> Cout, 1 x 1).

The weight W (out x in, or Cout x Cin*k*k for a convolution) is replaced by its best rank-r
approximation U_r S_r V_r^T (Eckart-Young), split evenly: A = sqrt(S_r) V_r^T, B = U_r sqrt(S_r).
Input and output shapes stay the same, so no other layer changes. The output changes by the
discarded part of the spectrum only; at full rank it is unchanged.
"""

from __future__ import annotations

from typing import List

import torch
from torch import fx, nn

from growingnn.actions.utils.amount import Calibration, smallest_passing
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


def singular_values(module: nn.Module) -> torch.Tensor:
    return torch.linalg.svdvals(_weight_matrix(module).double())


def rank_for_energy(sv: torch.Tensor, energy: float) -> int:
    """Smallest rank whose singular values keep at least *energy* of the squared spectrum."""
    power = sv.pow(2)
    total = float(power.sum())
    if total == 0.0:
        return 1
    cumulative = torch.cumsum(power, 0) / total
    reached = (cumulative >= energy - 1e-12).nonzero()
    rank = int(reached[0]) + 1 if len(reached) else len(sv)
    return max(1, rank)


def factorized_param_count(module: nn.Module, rank: int) -> int:
    rows, cols = _weight_matrix(module).shape
    bias = rows if module.bias is not None else 0
    return rank * (rows + cols) + bias


def module_param_count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def factorize_module(module: nn.Module, rank: int, svd=None) -> tuple[nn.Module, nn.Module]:
    """Return (first, second) modules whose composition is the rank-*rank* approximation of *module*.

    *svd* is an optional (U, S, Vh) of the module's weight matrix, to reuse across ranks.
    """
    if not is_factorizable(module):
        raise TypeError(f"{type(module).__name__} cannot be factorized")
    weight = _weight_matrix(module)
    rank = max(1, min(int(rank), min(weight.shape)))
    u, s, vh = svd if svd is not None else torch.linalg.svd(weight.double(), full_matrices=False)
    root = s[:rank].sqrt()
    first_w = root[:, None] * vh[:rank]
    second_w = u[:, :rank] * root
    device, dtype = module.weight.device, module.weight.dtype
    has_bias = module.bias is not None

    if isinstance(module, nn.Linear):
        first = nn.Linear(module.in_features, rank, bias=False)
        second = nn.Linear(rank, module.out_features, bias=has_bias)
    else:
        first = nn.Conv2d(
            module.in_channels, rank, module.kernel_size,
            stride=module.stride, padding=module.padding, dilation=module.dilation,
            bias=False, padding_mode=module.padding_mode,
        )
        second = nn.Conv2d(rank, module.out_channels, 1, bias=has_bias)
    first = first.to(device=device, dtype=dtype)
    second = second.to(device=device, dtype=dtype)
    with torch.no_grad():
        first.weight.copy_(first_w.reshape(first.weight.shape).to(dtype))
        second.weight.copy_(second_w.reshape(second.weight.shape).to(dtype))
        if has_bias:
            second.bias.copy_(module.bias.detach())
    first.train(module.training)
    second.train(module.training)
    return first, second


def largest_saving_rank(module: nn.Module, min_param_saving: float) -> int:
    """Largest rank whose two layers still remove *min_param_saving* of the module's parameters."""
    rows, cols = _weight_matrix(module).shape
    bias = rows if module.bias is not None else 0
    budget = (1.0 - min_param_saving) * module_param_count(module) - bias
    return min(int(budget // (rows + cols)), min(rows, cols))


def calibrated_rank(gm: fx.GraphModule, layer_id: str, calibration: Calibration, limit: float,
                    max_rank: int) -> int | None:
    """Smallest rank up to *max_rank* that keeps the calibration loss within *limit*, or None.

    The layer is swapped for its factorization in place for each measurement and restored after.
    """
    module = gm.get_submodule(layer_id)
    svd = torch.linalg.svd(_weight_matrix(module).double(), full_matrices=False)

    def passes(rank: int) -> bool:
        NodeEditor.replace_submodule(gm, layer_id, nn.Sequential(*factorize_module(module, rank, svd)))
        try:
            return calibration.loss(gm) <= limit
        finally:
            NodeEditor.replace_submodule(gm, layer_id, module)

    if not passes(max_rank):
        return None
    return smallest_passing(1, max_rank, passes)


def factorize_layer(gm: fx.GraphModule, layer_id: str, rank: int) -> str:
    """Replace *layer_id* by its two-layer decomposition in place; return the second layer's name.

    The first layer keeps *layer_id*; the second is inserted right after it and takes over all of
    the original node's users.
    """
    module = gm.get_submodule(layer_id)
    first, second = factorize_module(module, rank)
    second_name = ModuleResolver.unique_call_module_name(
        f"{layer_id.replace('.', '_')}_lowrank", gm
    )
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
        calibration: Calibration | None = None,
        tolerance: float = config.SHRINK_LOSS_TOLERANCE,
        min_param_saving: float = config.LOW_RANK_MIN_PARAM_SAVING,
        fallback_energy: float = config.LOW_RANK_FALLBACK_ENERGY,
    ) -> List[Action]:
        """At most one action per layer: the smallest rank that keeps the loss within tolerance.

        A layer gets no action when no rank both saves *min_param_saving* of its parameters and
        keeps the calibration loss within *tolerance*. Without a calibration batch the rank keeps
        *fallback_energy* of the squared singular values.
        """
        gm = traced.gm
        limit = None if calibration is None else calibration.loss(gm) * (1.0 + tolerance)
        actions: List[Action] = []
        for node in gm.graph.nodes:
            if node.op != "call_module":
                continue
            layer_id = str(node.target)
            module = gm.get_submodule(layer_id)
            if not is_factorizable(module):
                continue
            max_rank = largest_saving_rank(module, min_param_saving)
            if max_rank < 1:
                continue
            if calibration is None:
                rank = rank_for_energy(singular_values(module), fallback_energy)
                if rank > max_rank:
                    continue
            else:
                rank = calibrated_rank(gm, layer_id, calibration, limit, max_rank)
                if rank is None:
                    continue
            actions.append(LowRankFactorize([layer_id, rank]))
        return actions

    def __str__(self):
        return " ( Low Rank Factorize Action: " + str(self.params) + " ) "
