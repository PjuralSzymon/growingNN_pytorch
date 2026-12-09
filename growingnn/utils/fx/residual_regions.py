"""Find residual blocks in an FX graph: closed, single-entry regions that end in a sum.

Supported regions end in an addition recognized by ``sum_nodes.is_sum_node``, such as
``relu(x + F(x))``. A block stays discoverable when another action wired a side input from an
earlier layer into its body. Blocks whose boundary changes shape, or whose entry does not fit a
reader of the exit, are reported with a reason and are not edited.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterator, NamedTuple

import torch.fx as fx
import torch.nn as nn

from growingnn.core.logger import logger
from growingnn.utils.fx.graph_analysis import GraphConnectivity, LayerShapeAnalyser
from growingnn.utils.fx.node_analysis import NORM_TYPES, WEIGHTED_LAYER_TYPES, NodeTypeChecker
from growingnn.utils.fx.sum_nodes import is_sum_node


if TYPE_CHECKING:
    from growingnn.core.traced_model import TracedModel

class ResidualRegion(NamedTuple):
    """One residual block: the value it starts from, its sum, the nodes inside it, and why it cannot
    be edited (None when it can)."""

    entry: fx.Node
    exit_node: fx.Node
    members: set[fx.Node]
    reason: str | None


class ResidualRegionFinder:
    """Finds residual blocks and answers questions about them."""

    @staticmethod
    def find(traced: TracedModel) -> list[ResidualRegion]:
        """Every residual block of *traced*'s graph, in graph order. Boundary shapes come from the
        shape metadata of its (cached) shape analysis."""
        gm = traced.gm
        traced.shapes()  # fills the node shape metadata that node_shape reads
        order = {node: i for i, node in enumerate(gm.graph.nodes)}
        found = []
        for add in gm.graph.nodes:
            if not is_sum_node(add):
                continue
            region = ResidualRegionFinder._region_for_add(add, order)
            if region is None:
                logger.debug("ResidualBlock skip %s: no closed single-entry region", add.name)
                continue
            entry, members = region
            found.append(ResidualRegion(entry, add, members, ResidualRegionFinder._why_not_editable(entry, add)))
        return found

    @staticmethod
    def find_editable(traced: TracedModel, entry_name: str, exit_name: str) -> ResidualRegion:
        """The editable block that starts at node *entry_name* and ends at node *exit_name*.
        ValueError when there is no such block any more."""
        by_name = {node.name: node for node in traced.gm.graph.nodes}
        entry, exit_node = by_name.get(entry_name), by_name.get(exit_name)
        block = next((region for region in ResidualRegionFinder.find(traced)
                      if region.entry is entry and region.exit_node is exit_node), None)
        if block is None or block.reason is not None:
            raise ValueError("Residual block candidate is no longer valid")
        return block

    @staticmethod
    def trailing_activation(gm: fx.GraphModule, add: fx.Node) -> fx.Node | None:
        """The activation applied directly (and only) to the block's sum."""
        users = list(add.users)
        if len(users) == 1 and NodeTypeChecker.is_activation(users[0], gm):
            return users[0]
        return None

    @staticmethod
    def side_nodes(gm: fx.GraphModule, block: ResidualRegion) -> set[fx.Node]:
        """Members of *block* that do not depend on its entry: a side input wired in from an earlier
        layer."""
        entry_side = {block.entry}
        for node in GraphConnectivity.in_graph_order(gm, block.members):
            if any(parent in entry_side for parent in node.all_input_nodes):
                entry_side.add(node)
        return block.members - entry_side

    @staticmethod
    def branch_tail_modules(gm: fx.GraphModule, block: ResidualRegion) -> list[tuple[fx.Node, nn.Module]]:
        """The parameterized modules whose output reaches the block's sum on the branch side.

        Walks back from the non-skip input of the sum through scale-keeping ops (ReLU, dropout,
        pooling) and sums; any other op ends the walk."""
        return ResidualRegionFinder._walk_back_to_branch_tails(gm, block)[0]

    @staticmethod
    def branch_output_can_start_at_zero(gm: fx.GraphModule, block: ResidualRegion) -> bool:
        """True when every path from the branch back from the block's sum ends in a tail module whose
        output is zero once its parameters are zero (a linear layer, a convolution, a norm with a
        scale): a copy of the block with zeroed tails adds exactly zero to its sum."""
        tails, every_path_ends_in_a_tail = ResidualRegionFinder._walk_back_to_branch_tails(gm, block)
        return bool(tails) and every_path_ends_in_a_tail and all(
            isinstance(module, WEIGHTED_LAYER_TYPES) or getattr(module, "weight", None) is not None
            for _, module in tails)

    @staticmethod
    def _walk_back_to_branch_tails(gm: fx.GraphModule, block: ResidualRegion
                                   ) -> tuple[list[tuple[fx.Node, nn.Module]], bool]:
        """The branch tail modules, and whether every path of the walk ended in one."""
        found: list[tuple[fx.Node, nn.Module]] = []
        every_path_ends_in_a_tail = True
        seen: set[fx.Node] = set()
        stack = [node for node in block.exit_node.all_input_nodes if node is not block.entry]
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            if node is block.entry or node not in block.members:
                every_path_ends_in_a_tail = False
                continue
            if is_sum_node(node):
                stack.extend(node.all_input_nodes)
                continue
            if node.op == "call_module":
                module = gm.get_submodule(str(node.target))
                if isinstance(module, NORM_TYPES + WEIGHTED_LAYER_TYPES):
                    found.append((node, module))
                    continue
                if NodeTypeChecker.is_scale_keeping_module(module):
                    stack.extend(node.all_input_nodes)
                    continue
            if NodeTypeChecker.is_scale_keeping_function(node):
                stack.extend(node.all_input_nodes[:1])
                continue
            logger.debug("ResidualBlock branch tail search stops at %s", node.name)
            every_path_ends_in_a_tail = False
        return found, every_path_ends_in_a_tail

    @staticmethod
    def adjacent_identical_pairs(gm: fx.GraphModule, blocks: list[ResidualRegion]
                                 ) -> Iterator[tuple[ResidualRegion, ResidualRegion]]:
        """(first, second) blocks where second starts right after first and both are built alike."""
        for first in blocks:
            activation = ResidualRegionFinder.trailing_activation(gm, first.exit_node)
            for second in blocks:
                if second is first:
                    continue
                if second.entry is not first.exit_node and second.entry is not activation:
                    continue
                if ResidualRegionFinder._signature(gm, first.members) != ResidualRegionFinder._signature(gm, second.members):
                    continue
                yield first, second

    @staticmethod
    def _why_not_editable(entry: fx.Node, add: fx.Node) -> str | None:
        in_shape, out_shape = LayerShapeAnalyser.node_shape(entry), LayerShapeAnalyser.node_shape(add)
        if in_shape is None or out_shape is None:
            return "boundary tensor shape unavailable"
        if in_shape != out_shape:
            return f"shape-changing boundary {in_shape} -> {out_shape}"
        # A block may only be bypassed if its entry is valid for every user
        # outside the region (including the residual's downstream path).
        for user in add.users:
            user_shape = LayerShapeAnalyser.input_shape_for_layer(user) if user.op == "call_module" else None
            if user_shape is not None and user_shape != out_shape:
                return f"incompatible external consumer {user.name}"
        return None

    @staticmethod
    def _region_for_add(add: fx.Node, order: dict[fx.Node, int]) -> tuple[fx.Node, set[fx.Node]] | None:
        """Infer a closed one-entry region ending at a binary add.

        The body may also read nodes that do not depend on the entry: a side input
        from an earlier layer, or tables computed once for every block (rotary
        position tables, attention masks in language models). Those stay outside
        the region; everything that depends on the entry must be inside it. A region
        without parameters is not a block (the steps of a recurrence unrolled by
        the export are sums too).
        """
        if len(add.all_input_nodes) != 2:
            return None
        left, right = add.all_input_nodes
        # Include each branch value itself: for the common ``x + F(x)`` pattern,
        # the entry is the direct skip value ``x``.
        ancestors, descendants = GraphConnectivity.ancestors, GraphConnectivity.descendants
        common = (ancestors(left) | {left}) & (ancestors(right) | {right})
        if not common:
            return None
        entry = max(common, key=order.__getitem__)
        from_entry = descendants(entry)
        members = (ancestors(add) - ancestors(entry) - {entry}) | {add}
        # Inputs that do not depend on the entry belong to the block only while nothing else
        # reads them: a side branch into this block does, tables shared by every block do not.
        changed = True
        while changed:
            shared = {node for node in members - from_entry
                      if any(user not in members for user in node.users)}
            members -= shared
            changed = bool(shared)
        if any(n.op in ("placeholder", "output") for n in members):
            return None
        # Everything that depends on the entry is inside; the add is the only exit.
        for node in members:
            if any(parent not in members and parent in from_entry for parent in node.all_input_nodes):
                return None
            if any(user not in members and node is not add for user in node.users):
                return None
        parameters = {parent for node in members for parent in node.all_input_nodes if parent.op == "get_attr"}
        if not parameters and not any(node.op == "call_module" and ResidualRegionFinder._has_parameters(node)
                                      for node in members):
            return None
        return entry, members

    @staticmethod
    def _has_parameters(node: fx.Node) -> bool:
        module = node.graph.owning_module.get_submodule(str(node.target))
        return any(True for _ in module.parameters())

    @staticmethod
    def _signature(gm: fx.GraphModule, members: set[fx.Node]) -> tuple:
        def node_signature(node: fx.Node) -> tuple:
            if node.op == "call_module":
                module = gm.get_submodule(str(node.target))
                return ("module", type(module).__name__, tuple(tuple(p.shape) for p in module.parameters(recurse=True)))
            return (node.op, str(node.target), len(node.all_input_nodes))
        return tuple(node_signature(node) for node in GraphConnectivity.in_graph_order(gm, members))
