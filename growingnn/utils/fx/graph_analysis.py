"""Whole-graph read-only queries: module classification, topology, reachability and shape propagation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.fx as fx
from torch.fx.passes.shape_prop import ShapeProp

from collections.abc import Collection

from growingnn.core.logger import logger
from growingnn.utils.fx.dry_run import evaluation_mode
from growingnn.utils.fx.node_analysis import ModuleResolver, NodeTypeChecker, acts_as_dropout
from growingnn.utils.fx.sum_nodes import is_sum_node


class ModuleClassifier:
    """Classify call_module nodes by their position and role in the graph."""

    @staticmethod
    def is_hidden_module(node: fx.Node) -> bool:
        """True for call_module nodes that sit strictly between the input and output boundaries."""
        if len(node.users) == 0 or len(node.all_input_nodes) == 0:
            return False
        if any(user.op == "output" for user in node.users):
            return False
        if any(inp.op == "placeholder" for inp in node.all_input_nodes):
            return False
        if len(node.all_input_nodes) == 1:
            inp = node.all_input_nodes[0]
            if inp is None:
                return False
            if len(inp.all_input_nodes) == 0:
                return False
        return True

    @staticmethod
    def is_layer(node: fx.Node, layers: Collection[str]) -> bool:
        """True for a call of one of *layers* (module paths, see ``op_roles.layer_modules``)."""
        return node.op == "call_module" and str(node.target) in layers

class GraphStructureQuery:
    """Structural queries over the full FX graph: hidden modules, pairs, adjacency, parameters."""

    @staticmethod
    def get_all_hidden_modules(model: nn.Module | fx.GraphModule) -> list[str]:
        """Return the target names of all hidden call_module nodes."""
        gm = model if isinstance(model, fx.GraphModule) else fx.symbolic_trace(model)
        nodes: list[str] = []
        for n in gm.graph.nodes:
            if n.op != "call_module":
                continue
            if not ModuleClassifier.is_hidden_module(n):
                logger.debug("n.target: %s is not a hidden module", n.target)
                continue
            nodes.append(str(n.target))
        return nodes

    @staticmethod
    def get_all_hidden_layers(gm: fx.GraphModule, layers: Collection[str]) -> list[str]:
        """Hidden modules (see ``get_all_hidden_modules``) that are also *layers*, once each, in graph order."""
        hidden = dict.fromkeys(GraphStructureQuery.get_all_hidden_modules(gm))
        return [name for name in hidden if name in layers]

    @staticmethod
    def module_dependency_pairs(model: nn.Module | fx.GraphModule, layers: Collection[str]) -> list[tuple[str, str]]:
        """All (ancestor, descendant) pairs where the descendant is a hidden module reachable forward."""
        gm = model if isinstance(model, fx.GraphModule) else fx.symbolic_trace(model)
        edges: list[tuple[str, str]] = []
        for n in gm.graph.nodes:
            if not ModuleClassifier.is_layer(n, layers):
                continue
            for cur in GraphConnectivity.in_graph_order(gm, GraphConnectivity.descendants(n)):
                if ModuleClassifier.is_layer(cur, layers) and ModuleClassifier.is_hidden_module(cur):
                    edges.append((str(n.target), str(cur.target)))
        logger.debug("number of dependency pairs: %s", len(edges))
        return list(dict.fromkeys(edges))

    @staticmethod
    def module_sequential_pairs(model: nn.Module | fx.GraphModule, layers: Collection[str]) -> list[tuple[str, str]]:
        """All (ancestor, descendant) layer pairs on the forward path (boundaries allowed)."""
        gm = model if isinstance(model, fx.GraphModule) else fx.symbolic_trace(model)
        edges = [(str(n.target), layer) for n in gm.graph.nodes if ModuleClassifier.is_layer(n, layers)
                 for layer in GraphStructureQuery.layers_reached_from(n.users, layers)]
        logger.debug("number of sequential pairs: %s", len(edges))
        return list(dict.fromkeys(edges))

    @staticmethod
    def layers_reached_from(start: Collection[fx.Node], layers: Collection[str]) -> list[str]:
        """The layers reached walking forward from *start* (included) without passing another layer."""
        found: list[str] = []
        stack, seen = list(start), set()
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            if ModuleClassifier.is_layer(node, layers):
                found.append(str(node.target))
                continue
            stack.extend(node.users)
        return list(dict.fromkeys(found))

    @staticmethod
    def readers_past_linear_operations(gm: fx.GraphModule, node: fx.Node) -> list[fx.Node]:
        """The nodes that read *node*, looking past operations that keep a linear path linear
        (``NodeTypeChecker.keeps_a_linear_path_linear``)."""
        found: list[fx.Node] = []
        stack, seen = list(node.users), set()
        while stack:
            reader = stack.pop()
            if reader in seen:
                continue
            seen.add(reader)
            if NodeTypeChecker.keeps_a_linear_path_linear(reader, gm):
                stack.extend(reader.users)
            else:
                found.append(reader)
        return found

    @staticmethod
    def main_path_points(gm: fx.GraphModule, layers: Collection[str]) -> list[fx.Node]:
        """The points where a new step can start and end: the output of the first layer and of every
        sum, when every path to the network's output goes through it (so never inside a branch).
        Needs the shape metadata of a recent :meth:`LayerShapeAnalyser.collect_layer_shapes`."""
        points: list[fx.Node] = []
        for node in gm.graph.nodes:
            is_first_layer = (ModuleClassifier.is_layer(node, layers)
                              and any(source.op == "placeholder" for source in node.all_input_nodes))
            if not is_first_layer and not is_sum_node(node):
                continue
            readers = list(node.users)
            only_feeds_one_sum = len(readers) == 1 and is_sum_node(readers[0])
            feeds_the_output = any(reader.op == "output" for reader in readers)
            if (not only_feeds_one_sum and not feeds_the_output
                    and GraphConnectivity.every_path_to_the_output_passes(gm, node)):
                points.append(node)
        return points

    @staticmethod
    def _sum_graph_module_parameters(gm: fx.GraphModule) -> int:
        """Sum unique parameters reachable from call_module nodes in the FX graph."""
        seen: set[int] = set()
        total = 0
        for node in gm.graph.nodes:
            if node.op != "call_module":
                continue
            module = ModuleResolver.get_layer_module(node, gm)
            if module is None:
                continue
            for param in module.parameters(recurse=True):
                param_id = id(param)
                if param_id in seen:
                    continue
                seen.add(param_id)
                total += param.numel()
        return total

    @staticmethod
    def get_amount_of_parameters(model: nn.Module | fx.GraphModule) -> int:
        """Total number of parameters in FX graph call_module nodes (conv, linear, etc.)."""
        gm = model if isinstance(model, fx.GraphModule) else fx.symbolic_trace(model)
        return GraphStructureQuery._sum_graph_module_parameters(gm)

    @staticmethod
    def get_input_layers(layer_id: str, sequential_pairs: list[tuple[str, str]]) -> list[str]:
        """Predecessor layers of *layer_id* in *sequential_pairs* (see :meth:`module_sequential_pairs`)."""
        return list(dict.fromkeys(a for a, b in sequential_pairs if b == layer_id))

    @staticmethod
    def get_output_layers(layer_id: str, sequential_pairs: list[tuple[str, str]]) -> list[str]:
        """Successor layers of *layer_id* in *sequential_pairs* (see :meth:`module_sequential_pairs`)."""
        return list(dict.fromkeys(b for a, b in sequential_pairs if a == layer_id))

    @staticmethod
    def find_flatten_node_on_path_toward_source(
        path_destination_to_source: list[fx.Node],
        gm: fx.GraphModule,
    ) -> fx.Node | None:
        """Return the first flatten node walking a destination-to-source FX path, or None."""
        for node in path_destination_to_source:
            if NodeTypeChecker.is_flatten_node(node, gm):
                return node
        return None

    @staticmethod
    def find_pool_nodes_between_flatten_and_source(
        path_destination_to_source: list[fx.Node],
        flatten_node: fx.Node,
        gm: fx.GraphModule,
    ) -> list[fx.Node]:
        """Return pool nodes between flatten and source (source-ward of flatten on the path)."""
        flatten_index = path_destination_to_source.index(flatten_node)
        pools: list[fx.Node] = []
        for node in path_destination_to_source[flatten_index + 1 :]:
            if NodeTypeChecker.is_pool_node(node, gm):
                pools.append(node)
        return pools

    @staticmethod
    def conv_insert_after_node_before_flatten(
        path_destination_to_source: list[fx.Node],
        flatten_node: fx.Node,
        gm: fx.GraphModule,
    ) -> fx.Node:
        """
        Return the node a new conv should follow so it stays before a trailing global pool.

        Windowed pools stay upstream. Only adaptive pools that sit directly source-ward of
        flatten are skipped, so the conv runs at the pre-global-pool spatial size.
        """
        flatten_index = path_destination_to_source.index(flatten_node)
        idx = flatten_index + 1
        if idx >= len(path_destination_to_source):
            raise ValueError("Flatten has no predecessor on the sequential path.")
        while idx < len(path_destination_to_source):
            kind = NodeTypeChecker.two_d_pool_kind(path_destination_to_source[idx], gm)
            if kind not in ("adaptive_avg", "adaptive_max"):
                break
            idx += 1
        if idx >= len(path_destination_to_source):
            raise ValueError("Flatten has no non-pool predecessor on the sequential path.")
        return path_destination_to_source[idx]

    @staticmethod
    def path_has_dropout(
        gm: fx.GraphModule,
        from_id: str,
        to_id: str,
    ) -> bool:
        """
        True when Dropout/Dropout2d already sits on the FX path from *from_id* to *to_id*.

        Dropout is passthrough for editable sequential pairs, so endpoint checks alone miss
        stacked inserts on the same (ancestor, descendant) pair.
        """
        try:
            path = GraphConnectivity.path_between_layers(gm, from_id, to_id)
        except ValueError:
            return False
        if path is None:
            return False
        for node in path[1:-1]:
            if node.op == "call_module" and acts_as_dropout(
                    ModuleResolver.get_layer_module(node, gm), LayerShapeAnalyser.node_shape(node)):
                return True
        return False


class GraphConnectivity:
    """Reachability over FX graphs: ancestors, descendants and nodes that reach the output."""

    @staticmethod
    def in_graph_order(gm: fx.GraphModule, nodes: Collection[fx.Node]) -> list[fx.Node]:
        """*nodes* in the order they appear in the graph."""
        return [node for node in gm.graph.nodes if node in nodes]

    @staticmethod
    def ancestors(node: fx.Node) -> set[fx.Node]:
        """Every node *node* reads from, directly or through others."""
        return GraphConnectivity._walk(node.all_input_nodes, lambda current: current.all_input_nodes)

    @staticmethod
    def descendants(node: fx.Node) -> set[fx.Node]:
        """Every node that reads *node*, directly or through others."""
        return GraphConnectivity._walk(node.users, lambda current: current.users)

    @staticmethod
    def _walk(start, next_nodes) -> set[fx.Node]:
        result: set[fx.Node] = set()
        stack = list(start)
        while stack:
            current = stack.pop()
            if current not in result:
                result.add(current)
                stack.extend(next_nodes(current))
        return result

    @staticmethod
    def nodes_reachable_from_output(gm: fx.GraphModule) -> set[fx.Node]:
        """Return every FX node on a path to the graph output."""
        output_nodes = [node for node in gm.graph.nodes if node.op == "output"]
        if not output_nodes:
            return set(gm.graph.nodes)
        return GraphConnectivity._walk(output_nodes, lambda current: current.all_input_nodes)

    @staticmethod
    def every_path_to_the_output_passes(gm: fx.GraphModule, node: fx.Node) -> bool:
        """True when the network's output reads its input only through *node*. Sizes read from the
        input (``x.size(1)``) do not count: they carry no values. They are known after a recent
        :meth:`LayerShapeAnalyser.collect_layer_shapes`; before it they count as a path."""
        stack, seen = [other for other in gm.graph.nodes if other.op == "output"], {node}
        while stack:
            current = stack.pop()
            if current in seen:
                continue
            seen.add(current)
            if current.op == "placeholder":
                return False
            if not LayerShapeAnalyser.is_size(current):
                stack.extend(current.all_input_nodes)
        return True

    @staticmethod
    def path_dst_to_src(dst: fx.Node, src: fx.Node) -> list[fx.Node] | None:
        """Return FX path from *dst* back to *src* as [dst, ..., src], or None if unreachable.

        Depth-first over each node's inputs in argument order. A node that cannot reach *src* is
        explored only once, so the search stays linear in the graph size (residual graphs have
        exponentially many paths) and needs no recursion on deep graphs.
        """
        if dst is src:
            return [src]
        path, pending_inputs = [dst], [iter(dst.all_input_nodes)]
        cannot_reach_src: set[fx.Node] = set()
        while path:
            node = next(pending_inputs[-1], None)
            if node is None:
                cannot_reach_src.add(path.pop())
                pending_inputs.pop()
            elif node is src:
                return path + [src]
            elif node not in cannot_reach_src:
                path.append(node)
                pending_inputs.append(iter(node.all_input_nodes))
        return None

    @staticmethod
    def path_between_layers(gm: fx.GraphModule, layer_from_id: str, layer_to_id: str) -> list[fx.Node] | None:
        """FX path from layer *layer_to_id* back to layer *layer_from_id* (see :meth:`path_dst_to_src`),
        or None when there is none. ValueError when either layer is not in the graph."""
        src = ModuleResolver.find_call_module(gm.graph.nodes, layer_from_id)
        dst = ModuleResolver.find_call_module(gm.graph.nodes, layer_to_id)
        return GraphConnectivity.path_dst_to_src(dst, src)


class LayerShapeAnalyser:
    """Run ShapeProp and read per-layer input/output activation shapes."""

    @staticmethod
    def is_size(node: fx.Node) -> bool:
        """True for a node that gives a size (``x.size(1)``, ``x.shape``) and not a tensor, by its metadata."""
        return node.meta.get("type") in (int, torch.Size)

    @staticmethod
    def node_shape(node: fx.Node) -> tuple[int, ...] | None:
        """Extract the output shape from a node's metadata."""
        meta = node.meta
        val = meta.get("val")
        if val is not None and hasattr(val, "shape"):
            return tuple(int(x) for x in val.shape)
        tm = meta.get("tensor_meta")
        if tm is not None and hasattr(tm, "shape"):
            return tuple(int(x) for x in tm.shape)
        return None

    @staticmethod
    def make_probe(
        gm: nn.Module,
        input_shape: tuple[int, ...],
        input_dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Build a probe tensor for ShapeProp on the model's device.

        A floating-point probe is random and takes the parameters' dtype. An integer probe, such
        as token ids, is all zeros, which every embedding accepts.
        """
        try:
            p0 = next(gm.parameters())
            device, float_dtype = p0.device, p0.dtype
        except StopIteration:
            device, float_dtype = torch.device("cpu"), torch.float32
        if not input_dtype.is_floating_point:
            return torch.zeros(input_shape, device=device, dtype=input_dtype)
        return torch.randn(*input_shape, device=device, dtype=float_dtype)

    @staticmethod
    def input_shape_for_layer(node: fx.Node) -> tuple[int, ...] | None:
        """Read the activation shape entering a layer node from its first argument."""
        if not node.args:
            return None
        arg0 = node.args[0]
        if isinstance(arg0, fx.Node):
            return LayerShapeAnalyser.node_shape(arg0)
        return None

    @staticmethod
    def collect_layer_shapes(
        gm: fx.GraphModule,
        example: torch.Tensor | None = None,
        *,
        input_shape: tuple[int, ...] | None = None,
    ) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
        """Run ShapeProp and return (output_shapes, input_shapes) dicts keyed by module target."""
        outputs: dict[str, tuple[int, ...]] = {}
        inputs: dict[str, tuple[int, ...]] = {}
        if example is not None:
            probe = example
        elif input_shape is not None:
            probe = LayerShapeAnalyser.make_probe(gm, input_shape)
        else:
            raise ValueError("collect_layer_shapes requires example or input_shape")
        with evaluation_mode(gm):
            ShapeProp(gm).propagate(probe)
        for node in gm.graph.nodes:
            if node.op != "call_module" or not isinstance(node.target, str):
                continue
            out_shape = LayerShapeAnalyser.node_shape(node)
            if out_shape is not None:
                outputs[node.target] = out_shape
            in_shape = LayerShapeAnalyser.input_shape_for_layer(node)
            if in_shape is not None:
                inputs[node.target] = in_shape
        return outputs, inputs
