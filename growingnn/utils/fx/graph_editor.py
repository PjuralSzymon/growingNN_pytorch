"""Graph-level edits: add/remove layers and rewire connections."""

from __future__ import annotations

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

from growingnn.utils.delayed_build import build_delayed_layer
from growingnn.utils.fx.graph_analysis import (
    GraphStructureQuery,
    LayerShapeAnalyser,
    GraphConnectivity,
    LayerBridgeFinder,
)
from growingnn.utils.fx.node_analysis import ModuleResolver
from growingnn.utils.fx.node_editor import NodeEditor
from growingnn.utils.fx.op_roles import analyse_graph_roles, layer_modules
from growingnn.utils.fx.sum_nodes import connect_residual_branch, is_merge_branch_layer, is_sum_node, remove_layer_from_sums


def _insert_call_module_after(gm, insert_after, module_name, module_input):
    with gm.graph.inserting_after(insert_after):
        return gm.graph.call_module(module_name, args=(module_input,))


def _append_batchnorm_and_relu(gm, conv_node, conv_module: nn.Conv2d, name: str):
    """Place BatchNorm and ReLU after a new conv so stacked inserts stay nonlinear."""
    bn_name = f"{name}_bn"
    bn = _align_new_module_to_graph(gm, nn.BatchNorm2d(conv_module.out_channels))
    gm.add_module(bn_name, bn)
    bn_node = _insert_call_module_after(gm, conv_node, bn_name, conv_node)
    with gm.graph.inserting_after(bn_node):
        return gm.graph.call_function(F.relu, args=(bn_node,))


def _align_new_module_to_graph(gm: fx.GraphModule, new_layer):
    """
    Move *new_layer* onto the GraphModule device/dtype before insertion.

    Action factories often build modules on CPU. Live and simulation models may
    already be on CUDA; ShapeProp then crashes with mixed CUDA inputs / CPU weights.
    A layer made by ``delay_build`` (``growingnn.utils.delayed_build``) is built here, when the action runs.
    """
    new_layer = build_delayed_layer(new_layer)
    try:
        param = next(gm.parameters())
        return new_layer.to(device=param.device, dtype=param.dtype)
    except StopIteration:
        return new_layer


def bypass_shapes_compatible(
    predecessor_output_shape: tuple[int, ...] | None,
    successor_input_shape: tuple[int, ...] | None,
) -> bool:
    """True when a predecessor output can feed a successor input without a bridge layer."""
    return (
        predecessor_output_shape is not None
        and successor_input_shape is not None
        and predecessor_output_shape == successor_input_shape
    )


def compute_bypass_matching(
    input_layers: list[str],
    output_layers: list[str],
    output_shapes: dict[str, tuple[int, ...]],
    input_shapes: dict[str, tuple[int, ...]],
) -> dict[str, str] | None:
    """Map each successor to one compatible predecessor using the fewest pairwise skips."""
    if not input_layers or not output_layers:
        return None

    matching: dict[str, str] = {}
    used_inputs: set[str] = set()

    for out_id in output_layers:
        succ_in_shape = input_shapes.get(out_id)
        if succ_in_shape is None:
            return None
        candidates = [
            in_id for in_id in input_layers
            if bypass_shapes_compatible(output_shapes.get(in_id), succ_in_shape)
        ]
        if not candidates:
            return None
        picked = next((c for c in candidates if c not in used_inputs), candidates[0])
        matching[out_id] = picked
        used_inputs.add(picked)

    return matching


def branch_only_bypass_compatible(
    layer_node: fx.Node,
    input_shapes: dict[str, tuple[int, ...]],
) -> bool:
    """True when a layer without sequential successors can be skipped via one FX input."""
    inputs = list(layer_node.all_input_nodes)
    if len(inputs) != 1:
        return False
    replacement_shape = LayerShapeAnalyser.node_shape(inputs[0])
    if replacement_shape is None or not layer_node.users:
        return False
    for user in layer_node.users:
        if is_sum_node(user) or user.op != "call_module":
            return False
        if not bypass_shapes_compatible(replacement_shape, input_shapes.get(str(user.target))):
            return False
    return True


def _producer_before_layer(
    gm: fx.GraphModule,
    layer_node: fx.Node,
    input_layer_id: str,
) -> fx.Node:
    """Return the FX node that feeds layer_node on the path from input_layer_id."""
    src = ModuleResolver.find_call_module(gm.graph.nodes, input_layer_id)
    path = LayerBridgeFinder.path_dst_to_src(layer_node, src)
    if path is None:
        return src
    return path[1] if len(path) >= 2 else src


def _reachable_output_layers(
    start: fx.Node,
    output_layer_ids: set[str],
) -> list[str]:
    """Return output layer ids reachable forward from start without crossing another call_module target."""
    found: list[str] = []
    stack = [start]
    seen: set[fx.Node] = set()
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.op == "call_module" and str(node.target) in output_layer_ids:
            found.append(str(node.target))
            continue
        stack.extend(node.users)
    return list(dict.fromkeys(found))


def _rewire_branch_only_layer(layer_node: fx.Node) -> None:
    """Wire the single FX producer of a branch-only layer directly to its users."""
    inputs = list(layer_node.all_input_nodes)
    if len(inputs) != 1:
        raise ValueError("Branch-only layer delete requires exactly one FX input")
    replacement = inputs[0]
    for user in layer_node.users.copy():
        user.replace_input_with(layer_node, replacement)


def _rewire_layer_users(
    gm: fx.GraphModule,
    layer_node: fx.Node,
    matching: dict[str, str],
    output_layers: list[str],
) -> None:
    """Replace layer_node in each user with the minimal compatible predecessor branch."""
    if len(matching) == 1:
        replacement = _producer_before_layer(gm, layer_node, next(iter(matching.values())))
        for user in layer_node.users.copy():
            user.replace_input_with(layer_node, replacement)
        return

    default_out = output_layers[0]
    for user in layer_node.users.copy():
        reached = _reachable_output_layers(user, set(matching))
        out_id = reached[0] if reached else default_out
        replacement = _producer_before_layer(gm, layer_node, matching[out_id])
        user.replace_input_with(layer_node, replacement)


def _delete_unused_submodules(gm: fx.GraphModule, targets) -> None:
    """Delete the submodules named in *targets* that no remaining node calls."""
    live_targets = {str(node.target) for node in gm.graph.nodes if node.op == "call_module"}
    for name in dict.fromkeys(targets):
        if name not in live_targets:
            gm.delete_submodule(name)  # handles nested names such as "layer1.0.bn2"


def prune_unreachable_nodes(gm: fx.GraphModule) -> list[str]:
    """Erase nodes not on any path to output and drop orphaned submodules."""
    live = GraphConnectivity.nodes_reachable_from_output(gm)
    removed_modules: list[str] = []
    for node in reversed(list(gm.graph.nodes)):
        if node in live:
            continue
        if node.op == "call_module":
            removed_modules.append(str(node.target))
        gm.graph.erase_node(node)
    _delete_unused_submodules(gm, removed_modules)
    if removed_modules:
        gm.graph.lint()
        gm.recompile()
    return list(dict.fromkeys(removed_modules))


class ModelStructureEditor:
    """Add and remove layers in an FX graph."""

    @staticmethod
    def add_new_residual_layer(gm, src_name, dst_name, new_layer, name):
        """Insert *new_layer* as a residual branch from *src_name* added to *dst_name* output."""
        new_layer = _align_new_module_to_graph(gm, new_layer)
        gm.add_module(name, new_layer)
        nodes = list(gm.graph.nodes)
        connect_residual_branch(
            gm,
            ModuleResolver.find_call_module(nodes, dst_name),
            ModuleResolver.find_call_module(nodes, src_name),
            name,
        )
        gm.graph.lint()
        gm.recompile()

    @staticmethod
    def add_new_seq_layer(gm, src_name, dst_name, new_layer, name, add_batchnorm_and_relu: bool = False):
        """Insert *new_layer* sequentially on the path from *src_name* to *dst_name*."""
        new_layer = _align_new_module_to_graph(gm, new_layer)
        gm.add_module(name, new_layer)
        nodes = list(gm.graph.nodes)
        src = ModuleResolver.find_call_module(nodes, src_name)
        dst = ModuleResolver.find_call_module(nodes, dst_name)
        if src is dst:
            raise ValueError("src and dst must differ.")

        path = LayerBridgeFinder.path_dst_to_src(dst, src)
        if path is None:
            raise ValueError(f"No path from {dst_name!r} back to {src_name!r} in the FX graph.")

        new_out = _insert_call_module_after(gm, path[1], name, path[1])
        tail = _append_batchnorm_and_relu(gm, new_out, new_layer, name) if add_batchnorm_and_relu else new_out
        NodeEditor.swap_node_input(dst, path[1], tail)
        gm.graph.lint()
        gm.recompile()

    @staticmethod
    def add_new_seq_layer_before_flatten(
        gm, src_name, dst_name, new_layer, name,
        add_batchnorm_and_relu: bool = False,
        before_global_pool: bool = True,
    ):
        """Insert *new_layer* immediately before the flatten node on the src→dst sequential path."""
        from growingnn.utils.fx.graph_analysis import GraphStructureQuery

        new_layer = _align_new_module_to_graph(gm, new_layer)
        gm.add_module(name, new_layer)
        nodes = list(gm.graph.nodes)
        src = ModuleResolver.find_call_module(nodes, src_name)
        dst = ModuleResolver.find_call_module(nodes, dst_name)
        if src is dst:
            raise ValueError("src and dst must differ.")

        path_destination_to_source = LayerBridgeFinder.path_dst_to_src(dst, src)
        if path_destination_to_source is None:
            raise ValueError(f"No path from {dst_name!r} back to {src_name!r} in the FX graph.")

        flatten_node = GraphStructureQuery.find_flatten_node_on_path_toward_source(
            path_destination_to_source, gm,
        )
        if flatten_node is None:
            raise ValueError(f"No flatten on path from {src_name!r} to {dst_name!r}.")

        pools_before_flatten = GraphStructureQuery.find_pool_nodes_between_flatten_and_source(
            path_destination_to_source, flatten_node, gm,
        )
        if not pools_before_flatten:
            raise ValueError("Sequential conv before flatten requires at least one pool before flatten.")
        flatten_index = path_destination_to_source.index(flatten_node)
        if before_global_pool:
            insert_after_node = GraphStructureQuery.conv_insert_after_node_before_flatten(
                path_destination_to_source, flatten_node, gm,
            )
        else:
            insert_after_node = path_destination_to_source[flatten_index + 1]
        insert_index = path_destination_to_source.index(insert_after_node)
        consumer = path_destination_to_source[insert_index - 1] if insert_index > flatten_index else flatten_node

        new_out = _insert_call_module_after(gm, insert_after_node, name, insert_after_node)
        tail = _append_batchnorm_and_relu(gm, new_out, new_layer, name) if add_batchnorm_and_relu else new_out
        NodeEditor.swap_node_input(consumer, insert_after_node, tail)
        gm.graph.lint()
        gm.recompile()

    @staticmethod
    def delete_layer(
        gm: fx.GraphModule,
        layer_id: str,
        input_shape: tuple[int, ...] | None = None,
        example: torch.Tensor | None = None,
    ) -> fx.GraphModule:
        """Remove *layer_id* and wire shape-compatible predecessor branches to successors only.

        Shapes come from running *example*, or a random input of *input_shape* without one.
        """
        layer_node = ModuleResolver.find_call_module(gm.graph.nodes, layer_id)
        if example is None:
            example = LayerShapeAnalyser.make_probe(gm, input_shape)
        layers = layer_modules(gm, analyse_graph_roles(gm, example))
        input_layers = GraphStructureQuery.get_input_layers(layer_id, gm, layers)
        output_layers = GraphStructureQuery.get_output_layers(layer_id, gm, layers)
        output_shapes, input_shapes = LayerShapeAnalyser.collect_layer_shapes(gm, example)
        if is_merge_branch_layer(layer_node):
            remove_layer_from_sums(gm, layer_node)
        else:
            matching = compute_bypass_matching(input_layers, output_layers, output_shapes, input_shapes)
            if not output_layers:
                if not input_layers:
                    raise ValueError(f"Cannot delete {layer_id!r}: layer has no sequential neighbours")
                if not branch_only_bypass_compatible(layer_node, input_shapes):
                    raise ValueError(f"Cannot delete {layer_id!r}: no shape-compatible branch-only bypass")
                _rewire_branch_only_layer(layer_node)
            elif matching is None:
                raise ValueError(f"Cannot delete {layer_id!r}: no shape-compatible bypass matching")
            else:
                _rewire_layer_users(gm, layer_node, matching, output_layers)

        gm.graph.erase_node(layer_node)
        gm.delete_submodule(layer_id)  # handles nested names such as "layer1.0.bn2"

        prune_unreachable_nodes(gm)
        gm.graph.lint()
        gm.recompile()
        return gm

    @staticmethod
    def bypass_region(gm: fx.GraphModule, entry: fx.Node, exit_node: fx.Node, members: set[fx.Node]) -> None:
        """Remove the region *members* that reads *entry* and ends at *exit_node*: every reader of
        *exit_node* reads *entry* instead, and the region's nodes and submodules are deleted."""
        removed_targets = [str(node.target) for node in members if node.op == "call_module"]
        exit_node.replace_all_uses_with(entry)
        # Delete in reverse topological order after replacing external uses.
        for node in reversed(list(gm.graph.nodes)):
            if node in members and len(node.users) == 0:
                gm.graph.erase_node(node)
        _delete_unused_submodules(gm, removed_targets)
        gm.graph.lint()
        gm.recompile()

    @staticmethod
    def copy_region_after(
        gm: fx.GraphModule,
        entry: fx.Node,
        exit_node: fx.Node,
        nodes: set[fx.Node],
        left_out: set[fx.Node],
        copy_module,
        module_name_suffix: str = "_copy",
    ) -> fx.Node:
        """Insert a copy of the region *nodes* right after *exit_node*, reading *exit_node* where the
        original reads *entry*; every former reader of *exit_node* reads the copy's exit instead.

        Nodes in *left_out* are not copied, and a sum in the copy drops its terms from them.
        ``copy_module(node)`` gives the new module for a ``call_module`` node, or None to call the
        same module again. Returns the copy's exit node."""
        env: dict[fx.Node, fx.Node] = {entry: exit_node}

        def lookup(node: fx.Node) -> fx.Node:
            if node in env:
                return env[node]
            if node in nodes:
                raise KeyError(f"copy of {node.name} used before it was created")
            return node  # a node outside the region

        module_names: dict[str, str | None] = {}  # original target -> copy's target, None to reuse it

        def copied_target(node: fx.Node) -> str | None:
            old_name = str(node.target)
            if old_name not in module_names:
                module = copy_module(node)
                module_names[old_name] = None
                if module is not None:
                    base = old_name.rsplit(".", 1)[-1] + module_name_suffix
                    module_names[old_name] = ModuleResolver.unique_call_module_name(base, gm)
                    gm.add_module(module_names[old_name], module)
            return module_names[old_name]

        original_users = list(exit_node.users)
        cursor = exit_node
        for node in GraphConnectivity.in_graph_order(gm, nodes):
            with gm.graph.inserting_after(cursor):
                if is_sum_node(node):
                    terms = [lookup(term) for term in node.all_input_nodes if term not in left_out]
                    if len(terms) == 1:
                        # Only a left-out input was summed here; the copy passes the value through.
                        env[node] = terms[0]
                        continue
                    new_node = gm.graph.call_function(node.target, args=tuple(terms))
                elif node.op == "call_module" and (target := copied_target(node)) is not None:
                    new_node = gm.graph.call_module(target, args=fx.map_arg(node.args, lookup),
                                                    kwargs=fx.map_arg(node.kwargs, lookup))
                else:
                    new_node = gm.graph.node_copy(node, lookup)
            env[node] = new_node
            cursor = new_node
        copied_exit = env[exit_node]
        # Redirect only readers that existed before copying; the copy itself reads the original exit.
        for user in original_users:
            if user not in env.values() and user is not copied_exit:
                user.replace_input_with(exit_node, copied_exit)
        gm.graph.lint()
        gm.recompile()
        return copied_exit
