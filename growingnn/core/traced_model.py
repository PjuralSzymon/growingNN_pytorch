"""Traced FX model plus cached analysis for training and simulation."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.fx as fx
import torch.nn as nn

from growingnn.utils.fx.dry_run import output_shapes
from growingnn.utils.fx.graph_analysis import GraphStructureQuery, LayerShapeAnalyser
from growingnn.utils.fx.layer_outputs import LayerOutputs, layer_name  # noqa: F401 - layer_name re-exported
from growingnn.utils.fx.model_export import export_graph_module
from growingnn.utils.fx.op_roles import layer_modules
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
    _hidden_layers: list[str] | None = field(default=None, repr=False)
    _param_count: int | None = field(default=None, repr=False)
    _width_groups: WidthGroups | None = field(default=None, repr=False)
    _layers: frozenset[str] | None = field(default=None, repr=False)
    _layer_outputs: LayerOutputs | None = field(default=None, repr=False)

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

    def hidden_layers(self) -> list[str]:
        """Layers (see ``layers``) that sit strictly between the network input and output, in graph order."""
        if self._hidden_layers is None:
            self._hidden_layers = GraphStructureQuery.get_all_hidden_layers(self.gm, self.layers())
        return self._hidden_layers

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

    def layer_outputs(self) -> LayerOutputs:
        """Answers about each layer's input and output axes and width groups."""
        if self._layer_outputs is None:
            self._layer_outputs = LayerOutputs(self.gm, self.width_groups())
        return self._layer_outputs

    def read_axis(self, layer: str) -> int | None:
        return self.layer_outputs().read_axis(layer)

    def made_axis(self, layer: str) -> int | None:
        return self.layer_outputs().made_axis(layer)

    def layer_output_group(self, layer: str) -> WidthGroup | None:
        return self.layer_outputs().layer_output_group(layer)

    def layer_output_size_can_change(self, layer: str) -> bool:
        return self.layer_outputs().layer_output_size_can_change(layer)

    def resizable_layers(self) -> dict[str, WidthGroup]:
        return self.layer_outputs().resizable_layers()

    def resizable_layer_weights(self) -> list[tuple[str, WidthGroup, torch.Tensor]]:
        return self.layer_outputs().resizable_layer_weights()

    def invalidate(self) -> None:
        """Clear cached analysis after graph or width mutations."""
        self._out_shapes = None
        self._in_shapes = None
        self._sequential_pairs = None
        self._dependency_pairs = None
        self._hidden_layers = None
        self._param_count = None
        self._width_groups = None
        self._layers = None
        self._layer_outputs = None

