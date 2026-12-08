"""Traced FX model plus cached analysis for training and simulation."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.fx as fx
import torch.nn as nn

from growingnn.utils.fx.dry_run import output_shapes
from growingnn.utils.fx.graph_analysis import GraphStructureQuery, LayerShapeAnalyser
from growingnn.utils.fx.model_export import export_graph_module
from growingnn.utils.fx.op_roles import AxisEffect, OpRole, layer_modules
from growingnn.utils.fx.width_groups import WidthGroup, WidthGroups

# The export needs a batch of at least two, otherwise it fixes the batch size to one.
_EXPORT_BATCH_SIZE = 2


@dataclass
class TracedModel:
    gm: fx.GraphModule
    input_shape: tuple[int, ...]
    input_dtype: torch.dtype = torch.float32
    # What the whole network returns for the probe. No action may change it, so it is measured once
    # (in create) and invalidate() keeps it.
    network_output_shapes: tuple | None = field(default=None, repr=False)
    _out_shapes: dict[str, tuple[int, ...]] | None = field(default=None, repr=False)
    _in_shapes: dict[str, tuple[int, ...]] | None = field(default=None, repr=False)
    _sequential_pairs: list[tuple[str, str]] | None = field(default=None, repr=False)
    _dependency_pairs: list[tuple[str, str]] | None = field(default=None, repr=False)
    _hidden_modules: list[str] | None = field(default=None, repr=False)
    _param_count: int | None = field(default=None, repr=False)
    _width_groups: WidthGroups | None = field(default=None, repr=False)
    _layers: frozenset[str] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.input_shape = tuple(int(x) for x in self.input_shape)

    @classmethod
    def create(
        cls,
        model: nn.Module | fx.GraphModule,
        input_shape: tuple[int, ...],
        input_dtype: torch.dtype = torch.float32,
    ) -> TracedModel:
        """Capture *model* with torch.export (a GraphModule is used as it is).

        *input_dtype* is the dtype of the model input, e.g. ``torch.long`` for token ids.
        """
        if isinstance(model, fx.GraphModule):
            traced = cls(model, input_shape, input_dtype)
        else:
            example = LayerShapeAnalyser.make_probe(
                model, (_EXPORT_BATCH_SIZE, *input_shape[1:]), input_dtype
            )
            traced = cls(export_graph_module(model, example), input_shape, input_dtype)
        traced.network_output_shapes = output_shapes(traced.gm, traced.probe())
        return traced

    def probe(self) -> torch.Tensor:
        """Probe input with the declared shape and dtype, on the graph's device."""
        return LayerShapeAnalyser.make_probe(self.gm, self.input_shape, self.input_dtype)

    def update_shapes(self) -> None:
        """Run ShapeProp and refresh cached layer shape maps."""
        self._out_shapes, self._in_shapes = LayerShapeAnalyser.collect_layer_shapes(
            self.gm, self.probe()
        )

    def shapes(self) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
        """Return (output_shapes, input_shapes), computing once when needed."""
        if self._out_shapes is None or self._in_shapes is None:
            self.update_shapes()
        return self._out_shapes, self._in_shapes

    def sequential_pairs(self) -> list[tuple[str, str]]:
        if self._sequential_pairs is None:
            self._sequential_pairs = GraphStructureQuery.module_sequential_pairs(self.gm, self.layers())
        return self._sequential_pairs

    def dependency_pairs(self) -> list[tuple[str, str]]:
        if self._dependency_pairs is None:
            self._dependency_pairs = GraphStructureQuery.module_dependency_pairs(self.gm, self.layers())
        return self._dependency_pairs

    def hidden_modules(self) -> list[str]:
        if self._hidden_modules is None:
            self._hidden_modules = GraphStructureQuery.get_all_hidden_modules(self.gm)
        return self._hidden_modules

    def param_count(self) -> int:
        if self._param_count is None:
            self._param_count = GraphStructureQuery.get_amount_of_parameters(self.gm)
        return self._param_count

    def width_groups(self) -> WidthGroups:
        """Width groups of the graph, found by running its operations on the probe input."""
        if self._width_groups is None:
            self._width_groups = WidthGroups.analyse(self.gm, self.probe())
        return self._width_groups

    def layers(self) -> frozenset[str]:
        """Modules that act as layers, recognized by their roles (see ``op_roles.layer_modules``)."""
        if self._layers is None:
            self._layers = layer_modules(self.gm, self.width_groups().roles)
        return self._layers

    def read_axis(self, layer: str) -> int | None:
        """The input axis *layer* reads through its parameters (its input features), if one."""
        axes = {role.input.axis for role in self._roles_of(layer).axes
                if role.effect is AxisEffect.ABSORBS and role.params} if self._roles_of(layer) else set()
        return axes.pop() if len(axes) == 1 else None

    def made_axis(self, layer: str) -> int | None:
        """The output axis the parameters of *layer* create (its output features), if one."""
        op = self._roles_of(layer)
        axes = {production.output.axis for production in op.productions} if op else set()
        return axes.pop() if len(axes) == 1 else None

    def _roles_of(self, layer: str) -> OpRole | None:
        ops = self.width_groups().roles.ops
        return next((ops.get(node.name) for node in self.gm.graph.nodes if layer_name(node) == layer), None)

    def layer_output_group(self, layer: str) -> WidthGroup | None:
        """The width group the layer *layer* (see :func:`layer_name`) produces, if exactly one."""
        groups = self.width_groups()
        for node in self.gm.graph.nodes:
            if layer_name(node) == layer:
                return groups.output_group(node.name)
        return None

    def resizable_layers(self) -> dict[str, WidthGroup]:
        """Every resizable width group, keyed by the first layer in graph order that produces it."""
        groups = self.width_groups()
        found: dict[str, WidthGroup] = {}
        seen: set[int] = set()
        for node in self.gm.graph.nodes:
            group = groups.output_group(node.name)
            if group is not None and group.resizable and id(group) not in seen:
                seen.add(id(group))
                found[layer_name(node)] = group
        return found

    def resizable_layer_weights(self) -> list[tuple[str, WidthGroup, torch.Tensor]]:
        """(layer, width group, weight) for each layer that produces a resizable width, once, in
        graph order. The weight is the parameter that creates the width with the most axes: a
        matrix for a linear layer, written as a module or not, three or more axes for a
        convolution."""
        groups = self.width_groups()
        found: dict[str, tuple[str, WidthGroup, torch.Tensor]] = {}
        for node in self.gm.graph.nodes:
            layer, group = layer_name(node), groups.output_group(node.name)
            if layer in found or group is None or not group.resizable:
                continue
            weights = [self._parameter(param.name) for production in group.producers
                       if production.output.node == node.name for param in production.params]
            if weights:
                found[layer] = (layer, group, max(weights, key=lambda weight: weight.dim()))
        return list(found.values())

    def _parameter(self, name: str) -> torch.Tensor:
        try:
            return self.gm.get_parameter(name)
        except AttributeError:
            return self.gm.get_buffer(name)

    def invalidate(self) -> None:
        """Clear cached analysis after graph or width mutations."""
        self._out_shapes = None
        self._in_shapes = None
        self._sequential_pairs = None
        self._dependency_pairs = None
        self._hidden_modules = None
        self._param_count = None
        self._width_groups = None
        self._layers = None


def layer_name(node: fx.Node) -> str:
    """How actions name the operation *node*: its module path, or its node name."""
    return str(node.target) if node.op == "call_module" else node.name
