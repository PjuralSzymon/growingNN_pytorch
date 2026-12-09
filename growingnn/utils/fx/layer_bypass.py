"""Whether a layer can be removed by wiring the layers before it straight to the layers after it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch.fx as fx

from growingnn.utils.fx.graph_analysis import GraphStructureQuery, LayerShapeAnalyser
from growingnn.utils.fx.node_analysis import ModuleResolver
from growingnn.utils.fx.sum_nodes import is_merge_branch_layer, is_sum_node

if TYPE_CHECKING:
    from growingnn.core.traced_model import TracedModel


class LayerBypassFinder:
    """Bypassing a layer means deleting it and connecting the layers before it straight to the
    layers after it, so each layer after it still reads an output of the shape it reads now.
    These checks say whether that is possible and which layer before feeds each layer after."""

    @staticmethod
    def can_delete_layer_by_connecting_layers_before_to_layers_after(traced: TracedModel, layer_id: str) -> bool:
        """True when *layer_id* can be deleted and bypassed: a merge branch is removed from its sum;
        otherwise each layer after it needs a layer before it with a matching shape, or, with no
        layer after it, its one input must fit every reader."""
        output_shapes, input_shapes = traced.shapes()
        layer_node = ModuleResolver.find_call_module(traced.gm.graph.nodes, layer_id)
        if is_merge_branch_layer(layer_node):
            return bool(layer_node.all_input_nodes)
        input_layers = GraphStructureQuery.get_input_layers(layer_id, traced.sequential_pairs())
        output_layers = GraphStructureQuery.get_output_layers(layer_id, traced.sequential_pairs())
        if not input_layers:
            return False
        if not output_layers:
            return LayerBypassFinder.can_feed_layer_input_to_its_readers(layer_node, input_shapes)
        layer_before_for_each_layer_after = LayerBypassFinder.layer_before_for_each_layer_after(
            input_layers, output_layers, output_shapes, input_shapes)
        return layer_before_for_each_layer_after is not None

    @staticmethod
    def layer_before_for_each_layer_after(
        input_layers: list[str],
        output_layers: list[str],
        output_shapes: dict[str, tuple[int, ...]],
        input_shapes: dict[str, tuple[int, ...]],
    ) -> dict[str, str] | None:
        """Map each layer after (successor) to one layer before (predecessor) whose output shape it
        accepts, reusing predecessors as little as possible; None when a successor has none."""
        if not input_layers or not output_layers:
            return None
        matching: dict[str, str] = {}
        used_inputs: set[str] = set()
        for out_id in output_layers:
            successor_input_shape = input_shapes.get(out_id)
            if successor_input_shape is None:
                return None
            candidates = [in_id for in_id in input_layers
                          if LayerBypassFinder.output_can_feed_input_directly(
                              output_shapes.get(in_id), successor_input_shape)]
            if not candidates:
                return None
            picked = next((c for c in candidates if c not in used_inputs), candidates[0])
            matching[out_id] = picked
            used_inputs.add(picked)
        return matching

    @staticmethod
    def can_feed_layer_input_to_its_readers(layer_node: fx.Node, input_shapes: dict[str, tuple[int, ...]]) -> bool:
        """True when a layer without layers after it can be skipped through its one FX input."""
        inputs = list(layer_node.all_input_nodes)
        if len(inputs) != 1:
            return False
        replacement_shape = LayerShapeAnalyser.node_shape(inputs[0])
        if replacement_shape is None or not layer_node.users:
            return False
        for user in layer_node.users:
            if is_sum_node(user) or user.op != "call_module":
                return False
            reader_input_shape = input_shapes.get(str(user.target))
            if not LayerBypassFinder.output_can_feed_input_directly(replacement_shape, reader_input_shape):
                return False
        return True

    @staticmethod
    def output_can_feed_input_directly(
        output_shape: tuple[int, ...] | None,
        input_shape: tuple[int, ...] | None,
    ) -> bool:
        """True when an output can feed an input without a bridge layer: both known and equal."""
        return output_shape is not None and output_shape == input_shape
