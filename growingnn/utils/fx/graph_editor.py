"""Graph-level edits: add/remove layers and rewire connections."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _reverse_repeat_tuple

from growingnn.utils.delayed_build import build_delayed_layer
from growingnn.utils.fx.graph_analysis import (
    GraphStructureQuery,
    GraphConnectivity,
)
from growingnn.utils.fx.layer_bypass import LayerBypassFinder, ModuleDeletion
from growingnn.utils.fx.node_analysis import ModuleResolver, convolution_weight_name, function_argument_index
from growingnn.utils.fx.position_attention import attention_over_positions
from growingnn.utils.fx.sum_nodes import connect_residual_branch, is_sum_node, remove_layer_from_sums, sum_nodes

if TYPE_CHECKING:
    from growingnn.core.traced_model import TracedModel


def _add_module(gm: fx.GraphModule, name: str, new_module) -> nn.Module:
    """Add *new_module* to *gm* as *name*, built and moved onto the graph's device and dtype."""
    new_module = _align_new_module_to_graph(gm, new_module)
    gm.add_module(name, new_module)
    return new_module


def _call_module_after(gm: fx.GraphModule, node: fx.Node, name: str) -> fx.Node:
    with gm.graph.inserting_after(node):
        return gm.graph.call_module(name, args=(node,))


def _add_branch_to_what_the_readers_read(gm: fx.GraphModule, node: fx.Node, readers: list[fx.Node],
                                         branch: fx.Node) -> fx.Node:
    """Each of *readers* reads ``node + branch`` instead of *node*. Returns the new sum."""
    new_sum = sum_nodes(gm, [node, branch])
    for reader in readers:
        reader.replace_input_with(node, new_sum)
    gm.graph.lint()
    gm.recompile()
    return new_sum


def _append_batchnorm_and_relu(gm, conv_node, conv_module: nn.Conv2d, name: str):
    """Place BatchNorm and ReLU after a new conv so stacked inserts stay nonlinear."""
    bn_name = f"{name}_bn"
    _add_module(gm, bn_name, nn.BatchNorm2d(conv_module.out_channels))
    bn_node = _call_module_after(gm, conv_node, bn_name)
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


def _producer_before_layer(
    gm: fx.GraphModule,
    layer_node: fx.Node,
    input_layer_id: str,
) -> fx.Node:
    """Return the FX node that feeds layer_node on the path from input_layer_id."""
    src = ModuleResolver.find_call_module(gm.graph.nodes, input_layer_id)
    path = GraphConnectivity.path_dst_to_src(layer_node, src)
    return path[1] if path is not None and len(path) >= 2 else src


def _hand_the_one_input_to_the_readers(layer_node: fx.Node) -> None:
    """Every reader of *layer_node* reads the one tensor *layer_node* reads instead."""
    inputs = list(layer_node.all_input_nodes)
    if len(inputs) != 1:
        raise ValueError(f"{layer_node.name} reads {len(inputs)} tensors; only the one it reads can be handed on")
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
        reached = GraphStructureQuery.layers_reached_from([user], set(matching))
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
        _add_module(gm, name, new_layer)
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
    def add_new_attention_branch(gm: fx.GraphModule, node: fx.Node, query, query_name: str, key, key_name: str,
                                 output, output_name: str, only_earlier: bool) -> fx.Node:
        """Every reader of *node* reads ``node + output(attention_over_positions(node, query(node),
        key(node)))`` instead: the new layers *query* and *key* weigh the positions, *output* reads
        the weighted average. Returns the new sum."""
        readers = list(node.users)
        for name, layer in ((query_name, query), (key_name, key), (output_name, output)):
            _add_module(gm, name, layer)
        query_node = _call_module_after(gm, node, query_name)
        key_node = _call_module_after(gm, query_node, key_name)
        key_node.args = (node,)
        with gm.graph.inserting_after(key_node):
            attention = gm.graph.call_function(
                attention_over_positions, args=(node, query_node, key_node, only_earlier, query.out_features))
        return _add_branch_to_what_the_readers_read(gm, node, readers, _call_module_after(gm, attention, output_name))

    @staticmethod
    def add_new_feed_forward_branch(gm: fx.GraphModule, node: fx.Node, inner, inner_name: str, activation,
                                    activation_name: str, output, output_name: str) -> fx.Node:
        """Every reader of *node* reads ``node + output(activation(inner(node)))`` instead. Returns the
        new sum."""
        readers = list(node.users)
        branch = node
        for name, module in ((inner_name, inner), (activation_name, activation), (output_name, output)):
            _add_module(gm, name, module)
            branch = _call_module_after(gm, branch, name)
        return _add_branch_to_what_the_readers_read(gm, node, readers, branch)

    @staticmethod
    def add_new_seq_layer(gm, src_name, dst_name, new_layer, name, add_batchnorm_and_relu: bool = False):
        """Insert *new_layer* sequentially on the path from *src_name* to *dst_name*, right before
        *dst_name*."""
        path = ModelStructureEditor._path_for_insert(gm, src_name, dst_name)
        ModelStructureEditor.insert_module_after(gm, path[1], new_layer, name, readers=[path[0]],
                                                 add_batchnorm_and_relu=add_batchnorm_and_relu)

    @staticmethod
    def add_new_seq_layer_before_flatten(
        gm, src_name, dst_name, new_layer, name,
        add_batchnorm_and_relu: bool = False,
        before_global_pool: bool = True,
    ):
        """Insert *new_layer* immediately before the flatten node on the src→dst sequential path."""
        path_destination_to_source = ModelStructureEditor._path_for_insert(gm, src_name, dst_name)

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

        ModelStructureEditor.insert_module_after(gm, insert_after_node, new_layer, name, readers=[consumer],
                                                 add_batchnorm_and_relu=add_batchnorm_and_relu)

    @staticmethod
    def delete_layer(traced: TracedModel, layer_id: str) -> fx.GraphModule:
        """Remove the module *layer_id* and nothing else, the way ``LayerBypassFinder.how_to_delete``
        says: a layer that is a whole branch of a sum leaves the sum, a module whose readers can read
        its one input gets that input handed on, and any other layer is bypassed through
        shape-compatible layers before and after.

        Layers and shapes come from *traced*'s cached analysis of the graph before the edit.
        """
        gm = traced.gm
        output_shapes, input_shapes = traced.shapes()
        layer_node = ModuleResolver.find_call_module(gm.graph.nodes, layer_id)
        deletion = LayerBypassFinder.how_to_delete(traced, layer_id)
        if deletion is None:
            raise ValueError(f"Cannot delete {layer_id!r} alone")
        if deletion is ModuleDeletion.LEAVE_THE_SUMS:
            remove_layer_from_sums(gm, layer_node)
        elif deletion is ModuleDeletion.HAND_THE_INPUT_ON:
            _hand_the_one_input_to_the_readers(layer_node)
        else:
            output_layers = GraphStructureQuery.get_output_layers(layer_id, traced.sequential_pairs())
            matching = LayerBypassFinder.layer_before_for_each_layer_after(
                GraphStructureQuery.get_input_layers(layer_id, traced.sequential_pairs()),
                output_layers, output_shapes, input_shapes)
            _rewire_layer_users(gm, layer_node, matching, output_layers)

        gm.graph.erase_node(layer_node)
        gm.delete_submodule(layer_id)  # handles nested names such as "layer1.0.bn2"

        prune_unreachable_nodes(gm)
        gm.graph.lint()
        gm.recompile()
        return gm

    @staticmethod
    def delete_one_call(traced: TracedModel, module_id: str, call_name: str) -> fx.GraphModule:
        """Remove the call *call_name* of *module_id*, a module used in several places that keeps
        the shape of its one input there: its readers read that input instead, and the module
        stays for its other calls."""
        gm = traced.gm
        call = next((node for node in gm.graph.nodes if node.name == call_name
                     and node.op == "call_module" and node.target == module_id), None)
        if call is None:
            raise ValueError(f"No call {call_name!r} of {module_id!r}")
        if not LayerBypassFinder.call_keeps_the_shape_of_its_one_input(traced, call):
            raise ValueError(f"Cannot delete {call_name!r}: it does not keep the shape of its one input")
        _hand_the_one_input_to_the_readers(call)
        gm.graph.erase_node(call)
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

    @staticmethod
    def insert_module_after(
        gm: fx.GraphModule,
        node: fx.Node,
        new_module: nn.Module,
        name: str,
        readers: list[fx.Node] | None = None,
        add_batchnorm_and_relu: bool = False,
    ) -> fx.Node:
        """Add *new_module* as *name* and call it on *node*'s output. *readers* (every former reader
        of *node* when None) read the new output instead. With *add_batchnorm_and_relu*, a new
        convolution is followed by BatchNorm and ReLU. Returns the node the readers now read."""
        readers = list(node.users) if readers is None else readers
        module = _add_module(gm, name, new_module)
        new_node = _call_module_after(gm, node, name)
        tail = _append_batchnorm_and_relu(gm, new_node, module, name) if add_batchnorm_and_relu else new_node
        for reader in readers:
            reader.replace_input_with(node, tail)
        gm.graph.lint()
        gm.recompile()
        return tail

    @staticmethod
    def replace_parameter(gm: fx.GraphModule, name: str, value) -> None:
        """Replace parameter *name* of *gm* with *value*, keeping whether it is trained."""
        owner, _, local = name.rpartition(".")
        module = gm.get_submodule(owner) if owner else gm
        module._parameters[local] = nn.Parameter(value, requires_grad=module._parameters[local].requires_grad)

    @staticmethod
    def set_convolution(gm: fx.GraphModule, node: fx.Node, weight, **settings) -> None:
        """Give a convolution node a new *weight* and new settings (``groups``, ``padding``): on the
        module for a module call, as arguments of the node for a function call (see
        ``node_analysis.convolution_nodes``)."""
        ModelStructureEditor.replace_parameter(gm, convolution_weight_name(node), weight)
        if node.op == "call_module":
            module = gm.get_submodule(str(node.target))
            module.kernel_size = tuple(weight.shape[2:])
            for setting, value in settings.items():
                setattr(module, setting, value)
            if not isinstance(module.padding, str):  # used instead of `padding` when padding_mode is not "zeros"
                module._reversed_padding_repeated_twice = _reverse_repeat_tuple(module.padding, 2)
            return
        args = list(node.args)
        for setting, value in settings.items():
            index = function_argument_index(node, setting)
            if index < len(args):
                args[index] = value
            else:
                node.kwargs = {**node.kwargs, setting: value}
        node.args = tuple(args)
        gm.recompile()

    @staticmethod
    def _path_for_insert(gm: fx.GraphModule, src_name: str, dst_name: str) -> list[fx.Node]:
        """The path from layer *dst_name* back to layer *src_name*; ValueError when they are the same
        layer or no path joins them."""
        if src_name == dst_name:
            raise ValueError("src and dst must differ.")
        path = GraphConnectivity.path_between_layers(gm, src_name, dst_name)
        if path is None:
            raise ValueError(f"No path from {dst_name!r} back to {src_name!r} in the FX graph.")
        return path
