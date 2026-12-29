"""Answers about each layer's input and output, read from the width groups of one graph."""

from __future__ import annotations

import torch
import torch.fx as fx

from growingnn.utils.fx.op_roles import AxisEffect, OpRole, TensorAxis
from growingnn.utils.fx.width_groups import WidthGroup, WidthGroups


def layer_name(node: fx.Node) -> str:
    """How actions name the operation *node*: its module path, or its node name."""
    return str(node.target) if node.op == "call_module" else node.name


class LayerOutputs:
    """Which axis each layer reads and makes, and which width group each layer's output belongs to,
    for the graph module *gm* and its width groups."""

    def __init__(self, gm: fx.GraphModule, groups: WidthGroups):
        self.gm = gm
        self.groups = groups

    def read_axis(self, layer: str) -> int | None:
        """The input axis *layer* reads through its parameters (its input features), if one."""
        op = self._roles_of(layer)
        axes = {role.input.axis for role in op.axes
                if role.effect is AxisEffect.ABSORBS and role.params} if op else set()
        return axes.pop() if len(axes) == 1 else None

    def made_axis(self, layer: str) -> int | None:
        """The output axis the parameters of *layer* create (its output features), if one."""
        op = self._roles_of(layer)
        axes = {production.output.axis for production in op.productions} if op else set()
        return axes.pop() if len(axes) == 1 else None

    def feature_axis(self, node: fx.Node) -> int | None:
        """The axis of *node*'s output that holds the features: the one whose size parameters create
        (the others are positions), if one."""
        shape = self.groups.roles.shapes[node.name][0]
        axes = [axis for axis in range(1, len(shape))
                if shape[axis] > 1 and self.groups.group_of(TensorAxis(node.name, 0, axis)).producers]
        return axes[0] if len(axes) == 1 else None

    def layer_output_group(self, layer: str) -> WidthGroup | None:
        """The width group the layer *layer* (see :func:`layer_name`) produces, if exactly one."""
        for node in self.gm.graph.nodes:
            if layer_name(node) == layer:
                return self.groups.output_group(node.name)
        return None

    def layer_output_size_can_change(self, layer: str) -> bool:
        """True when the output of *layer* has one width group and the graph accepts another size
        for it (see :attr:`WidthGroup.size_can_change`)."""
        group = self.layer_output_group(layer)
        return group is not None and group.size_can_change

    def resizable_layers(self) -> dict[str, WidthGroup]:
        """Every resizable width group, keyed by the first layer in graph order that produces it."""
        found: dict[str, WidthGroup] = {}
        seen: set[int] = set()
        for node in self.gm.graph.nodes:
            group = self.groups.output_group(node.name)
            if group is not None and group.resizable and id(group) not in seen:
                seen.add(id(group))
                found[layer_name(node)] = group
        return found

    def resizable_layer_weights(self) -> list[tuple[str, WidthGroup, torch.Tensor]]:
        """(layer, width group, weight) for each layer that produces a resizable width, once, in
        graph order. The weight is the parameter that creates the width with the most axes: a
        matrix for a linear layer, written as a module or not, three or more axes for a
        convolution."""
        found: dict[str, tuple[str, WidthGroup, torch.Tensor]] = {}
        for node in self.gm.graph.nodes:
            layer, group = layer_name(node), self.groups.output_group(node.name)
            if layer in found or group is None or not group.resizable:
                continue
            weights = [self._parameter(param.name) for production in group.producers
                       if production.output.node == node.name for param in production.params]
            if weights:
                found[layer] = (layer, group, max(weights, key=lambda weight: weight.dim()))
        return list(found.values())

    def _roles_of(self, layer: str) -> OpRole | None:
        ops = self.groups.roles.ops
        return next((ops.get(node.name) for node in self.gm.graph.nodes if layer_name(node) == layer), None)

    def _parameter(self, name: str) -> torch.Tensor:
        try:
            return self.gm.get_parameter(name)
        except AttributeError:
            return self.gm.get_buffer(name)
