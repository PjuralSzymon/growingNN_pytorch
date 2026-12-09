"""Duplicate or shrink shape-preserving residual blocks in an FX graph.

Supported regions are closed, single-entry, single-output tensor regions
ending in an addition recognized by ``sum_nodes.is_sum_node``. This supports
identity-shape residual blocks such as ``relu(x + F(x))`` and the project's
``residual_skip`` example. A block stays discoverable when another action
(for example ``AddResConvLayer``) wired a side input from an earlier layer
into its body.

Operations
----------
``duplicate``
    Insert a copy of the block right after it. When the block's add is
    followed by an activation (``relu(x + F(x))``), the copy goes after that
    activation and includes its own, so the two blocks are separated by a
    nonlinearity. Side inputs are not copied: the copy computes only
    ``y + F'(y)``. The copy's tail modules (the last ones on the branch before
    its sum, such as ``o_proj`` or ``down_proj``) start at zero, so ``F'(y)``
    is exactly zero and the network computes the same function (when an
    activation follows the sum, only if applying it twice changes nothing, as
    for ReLU); training then grows the copy. Its other modules use quasi-identity weights (identity
    conv/linear, reset norm), or keep their trained values when the
    quasi-identity does not know them (a Hugging Face RMSNorm). Offered only
    when every path of the branch ends in a tail module that can start at
    zero (``ResidualRegionFinder.branch_output_can_start_at_zero``).
``remove``
    Bypass the whole block (its exit is replaced by its entry). Side
    branches feeding only the block are deleted with it. Not offered for the
    last residual block in the graph.
``merge``
    Offered instead of ``remove`` when two identical blocks are adjacent:
    the second block is folded into the first (parameters averaged, last
    branch layer summed) and then removed.

Projection blocks that change shape are rejected, as are regions with side
exits or whose boundary shape cannot be propagated.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from copy import deepcopy

import torch
import torch.fx as fx
import torch.nn as nn

from growingnn.actions.action import Action
from growingnn.core.logger import logger
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx.graph_analysis import GraphConnectivity
from growingnn.utils.fx.graph_editor import ModelStructureEditor
from growingnn.utils.fx.node_analysis import NodeTypeChecker
from growingnn.utils.fx.residual_regions import ResidualRegion, ResidualRegionFinder
from growingnn.utils.quaziIdentity import quasi_identity_copy, supports_quasi_identity


def discover_residual_regions(traced: TracedModel) -> list[ResidualRegion]:
    """Public read-only discovery result for diagnostics and visualizers."""
    return ResidualRegionFinder.find(traced)


class ResidualBlockOperation(ABC):
    """One way to change residual blocks; *blocks* are the blocks named in the action's params."""

    @abstractmethod
    def apply(self, gm: fx.GraphModule, blocks: list[ResidualRegion]) -> None: ...


class RemoveBlock(ResidualBlockOperation):
    """Bypass the block: its exit is replaced by its entry, and its nodes and modules are deleted."""

    def apply(self, gm, blocks):
        (block,) = blocks
        ModelStructureEditor.bypass_region(gm, block.entry, block.exit_node, block.members)


class DuplicateBlock(ResidualBlockOperation):
    """Insert a copy of the block right after it (after its trailing activation, which the copy
    includes). The copy's tail modules start at zero, so it adds nothing until training grows it;
    its other modules come from :func:`quasi_identity_copy`, or keep their trained values when the
    quasi-identity does not know them. Side inputs are not copied, so the copy computes only
    ``y + F'(y)``."""

    def apply(self, gm, blocks):
        (block,) = blocks
        exit_node, nodes = block.exit_node, set(block.members)
        activation = ResidualRegionFinder.trailing_activation(gm, block.exit_node)
        if activation is not None:
            exit_node = activation
            nodes.add(activation)
        side_nodes = ResidualRegionFinder.side_nodes(gm, block)
        tails = {str(node.target) for node, _ in ResidualRegionFinder.branch_tail_modules(gm, block)}

        def copy_module(node: fx.Node):
            if NodeTypeChecker.is_activation(node, gm):
                return None
            module = gm.get_submodule(str(node.target))
            if str(node.target) in tails:
                return DuplicateBlock._copy_that_outputs_zero(module)
            return quasi_identity_copy(module) if supports_quasi_identity(module) else deepcopy(module)

        ModelStructureEditor.copy_region_after(gm, block.entry, exit_node, nodes - side_nodes, side_nodes,
                                               copy_module, module_name_suffix="_block")

    @staticmethod
    def _copy_that_outputs_zero(module: nn.Module) -> nn.Module:
        """A quasi-identity copy of a tail module with every parameter zero: its output is zero, and
        its weights still get gradients, because its input is not."""
        copied = quasi_identity_copy(module)
        with torch.no_grad():
            for parameter in copied.parameters():
                parameter.zero_()
        return copied


class MergeBlocks(ResidualBlockOperation):
    """Fold the second of two identical adjacent blocks into the first (parameters averaged, the
    last branch layer summed), then remove it."""

    def apply(self, gm, blocks):
        first, second = blocks
        tail_targets = {str(node.target) for node, _ in ResidualRegionFinder.branch_tail_modules(gm, first)}
        pairs = zip(GraphConnectivity.in_graph_order(gm, first.members),
                    GraphConnectivity.in_graph_order(gm, second.members))
        for node_a, node_b in pairs:
            if node_a.op != "call_module" or node_b.op != "call_module" or node_a.target == node_b.target:
                continue
            MergeBlocks.merge_parameters_into(gm.get_submodule(str(node_a.target)),
                                              gm.get_submodule(str(node_b.target)),
                                              sum_parameters=str(node_a.target) in tail_targets)
        ModelStructureEditor.bypass_region(gm, second.entry, second.exit_node, second.members)

    @staticmethod
    def merge_parameters_into(target: nn.Module, source: nn.Module, *, sum_parameters: bool) -> None:
        """Fold *source*'s parameters and floating-point buffers into *target*, in place.

        Parameters are averaged, or summed when *sum_parameters* is set: the last layer of two
        branches whose outputs were added keeps their sum. Floating-point buffers (running
        statistics) are always averaged."""
        with torch.no_grad():
            for (_, mine), (_, theirs) in zip(target.named_parameters(), source.named_parameters()):
                mine.add_(theirs)
                if not sum_parameters:
                    mine.mul_(0.5)
            for (_, mine), (_, theirs) in zip(target.named_buffers(), source.named_buffers()):
                if mine.is_floating_point():
                    mine.add_(theirs).mul_(0.5)


_OPERATIONS: dict[str, ResidualBlockOperation] = {
    "duplicate": DuplicateBlock(),
    "remove": RemoveBlock(),
    "merge": MergeBlocks(),
}


class ResidualBlockAction(Action):
    """Grow or shrink a residual block.

    Action params:
        ``["duplicate", entry, exit]``, ``["remove", entry, exit]``, or
        ``["merge", entry_a, exit_a, entry_b, exit_b]`` (block b folds into block a).
    """

    def _execute(self, traced: TracedModel) -> None:
        operation_name, block_names = self.params[0], self.params[1:]
        if operation_name not in _OPERATIONS:
            raise ValueError(f"Unknown residual block operation: {operation_name}")
        blocks = [ResidualRegionFinder.find_editable(traced, block_names[i], block_names[i + 1])
                  for i in range(0, len(block_names), 2)]
        _OPERATIONS[operation_name].apply(traced.gm, blocks)

    @staticmethod
    def generate_all_actions(
        traced: TracedModel,
        *,
        grow: bool = True,
        shrink: bool = True,
    ) -> list["ResidualBlockAction"]:
        """One duplicate per block; shrink merges identical neighbours, otherwise removes a block."""
        actions: list[ResidualBlockAction] = []
        valid: list[ResidualRegion] = []
        for block in discover_residual_regions(traced):
            if block.reason:
                logger.debug("ResidualBlock skip %s: %s", block.exit_node.name, block.reason)
                continue
            valid.append(block)
            if grow and ResidualRegionFinder.branch_output_can_start_at_zero(traced.gm, block):
                actions.append(ResidualBlockAction(["duplicate", block.entry.name, block.exit_node.name]))
        if not shrink:
            return actions
        paired: set[fx.Node] = set()
        for first, second in ResidualRegionFinder.adjacent_identical_pairs(traced.gm, valid):
            paired.update((first.exit_node, second.exit_node))
            actions.append(ResidualBlockAction(["merge", first.entry.name, first.exit_node.name,
                                                second.entry.name, second.exit_node.name]))
        if len(valid) > 1:  # never remove the last residual block
            for block in valid:
                if block.exit_node not in paired:
                    actions.append(ResidualBlockAction(["remove", block.entry.name, block.exit_node.name]))
        return actions

    def __str__(self):
        return f"Residual Block Action: {self.params}"
