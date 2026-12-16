"""Whether a layer can be removed by wiring the layers before it straight to the layers after it."""

from __future__ import annotations

from enum import Enum, auto
from typing import TYPE_CHECKING

import torch.fx as fx

from growingnn.utils.fx.graph_analysis import GraphStructureQuery, LayerShapeAnalyser
from growingnn.utils.fx.node_analysis import ModuleResolver
from growingnn.utils.fx.position_average import is_position_average
from growingnn.utils.fx.sum_nodes import is_merge_branch_layer, is_sum_node, other_terms

if TYPE_CHECKING:
    from growingnn.core.traced_model import TracedModel


class ModuleDeletion(Enum):
    """How a module is deleted; each way removes that module and nothing else. The way follows
    from where the module sits in the graph (``LayerBypassFinder.how_to_delete``); it is not a
    setting."""

    LEAVE_THE_SUMS = auto()
    """A layer that is a whole branch of a sum leaves the sum."""
    HAND_THE_INPUT_ON = auto()
    """Its readers read its one input instead: a module that keeps the shape of that input (a norm,
    a dropout, an activation, a square layer), or a last layer whose input fits every reader."""
    CONNECT_THE_LAYERS_AROUND_IT = auto()
    """Each layer after it reads a layer before it whose output has the shape it reads now."""


class LayerBypassFinder:
    """Bypassing a layer means deleting it and connecting the layers before it straight to the
    layers after it, so each layer after it still reads an output of the shape it reads now.
    These checks say whether that is possible and which layer before feeds each layer after."""

    @staticmethod
    def how_to_delete(traced: TracedModel, module_id: str) -> ModuleDeletion | None:
        """How the module *module_id* can be deleted alone, or None when it cannot. The one place
        that decides it: ``DelLayer`` offers what this allows, and ``delete_layer`` does what it
        says. A layer that ends a longer branch cannot go alone (``ResidualBlockAction`` removes
        whole branches), nor can a layer whose readers need the width it gives out."""
        output_shapes, input_shapes = traced.shapes()
        node = ModuleResolver.find_call_module(traced.gm.graph.nodes, module_id)
        if LayerBypassFinder.is_a_whole_branch_of_a_sum(traced, module_id):
            return ModuleDeletion.LEAVE_THE_SUMS
        if LayerBypassFinder.keeps_the_shape_of_its_one_input(traced, module_id):
            return ModuleDeletion.HAND_THE_INPUT_ON
        if module_id not in traced.layers() or is_merge_branch_layer(node):
            return None
        if any(is_position_average(reader) for reader in node.users):
            return None  # a query or a key: the other one has the same width
        if (input_shapes.get(module_id) != output_shapes.get(module_id)
                and not traced.layer_output_size_can_change(module_id)):
            return None
        input_layers = GraphStructureQuery.get_input_layers(module_id, traced.sequential_pairs())
        output_layers = GraphStructureQuery.get_output_layers(module_id, traced.sequential_pairs())
        if not input_layers:
            return None
        if not output_layers:
            return (ModuleDeletion.HAND_THE_INPUT_ON
                    if LayerBypassFinder.can_feed_layer_input_to_its_readers(node, input_shapes) else None)
        if LayerBypassFinder.layer_before_for_each_layer_after(input_layers, output_layers,
                                                               output_shapes, input_shapes) is None:
            return None
        return ModuleDeletion.CONNECT_THE_LAYERS_AROUND_IT

    @staticmethod
    def is_a_whole_branch_of_a_sum(traced: TracedModel, layer_id: str) -> bool:
        """True for a layer that only feeds sums and whose inputs are read elsewhere too, such as a
        residual layer that growth added: leaving its sums removes this layer and nothing else, and
        each sum keeps its shape through another term. (Attention's output projection is not: the
        attention before it would go with it. Nor is Qwen3.5's ``in_proj_a`` in ``a + dt_bias``:
        the sum would shrink to the parameter's shape.)"""
        traced.shapes()  # the shapes of the sums and their terms
        node = ModuleResolver.find_call_module(traced.gm.graph.nodes, layer_id)
        return (layer_id in traced.layers() and is_merge_branch_layer(node) and bool(node.all_input_nodes)
                and all(len(source.users) > 1 for source in node.all_input_nodes)
                and all(LayerBypassFinder._another_term_has_the_sum_shape(user, node) for user in node.users))

    @staticmethod
    def _another_term_has_the_sum_shape(sum_node: fx.Node, term: fx.Node) -> bool:
        shape = LayerShapeAnalyser.node_shape(sum_node)
        return shape is not None and any(isinstance(other, fx.Node) and LayerShapeAnalyser.node_shape(other) == shape
                                         for other in other_terms(sum_node, term))

    @staticmethod
    def keeps_the_shape_of_its_one_input(traced: TracedModel, module_id: str) -> bool:
        """True when *module_id* reads one tensor and gives out one of the same shape (a norm, a
        dropout, an activation, a layer as wide as its input). Deleting it hands that tensor to its
        readers, which then get the shape they get now, whatever comes before it."""
        return LayerBypassFinder.call_keeps_the_shape_of_its_one_input(
            traced, ModuleResolver.find_call_module(traced.gm.graph.nodes, module_id))

    @staticmethod
    def call_keeps_the_shape_of_its_one_input(traced: TracedModel, call: fx.Node) -> bool:
        """The same for one call of a module, which may be called in other places too."""
        traced.shapes()  # ShapeProp gives every node its shape
        shape = LayerShapeAnalyser.node_shape(call)
        return (len(call.all_input_nodes) == 1 and shape is not None
                and LayerShapeAnalyser.input_shape_for_layer(call) == shape)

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
