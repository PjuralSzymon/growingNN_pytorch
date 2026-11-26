from typing import List

import torch
from torch import fx, nn

from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import ModuleResolver
from growingnn.actions.utils.dry_run import output_shapes
from growingnn.actions.utils.amount import LayerStatistics, grow_factor
from growingnn.actions.utils.layer_resize import (
    can_resize_linear_output,
    grow_layer_output,
    largest_linear_output,
)
from growingnn.core import config
from .action import Action


def expand_layer_output(gm: nn.Module | fx.GraphModule, layer_id: str, ratio: float,
                        probe: torch.Tensor | None = None, new_width: int | None = None) -> fx.GraphModule:
    """Grow a Linear layer's output to *new_width* (or by *ratio*) and keep the network's function."""
    gm = gm if isinstance(gm, fx.GraphModule) else fx.symbolic_trace(gm)
    mod = ModuleResolver.get_layer_module(layer_id, gm)
    if not isinstance(mod, nn.Linear):
        raise TypeError(f"{layer_id} is not nn.Linear")
    new = new_width if new_width is not None else max(1, int(mod.out_features * ratio))
    if new <= mod.out_features or not can_resize_linear_output(gm, layer_id, new, probe):
        return gm
    return grow_layer_output(gm, layer_id, new)


class AddNeurons(Action):
    """params: [layer name, growth ratio, new width (optional; else width * ratio)]."""

    def _execute(self, traced: TracedModel):
        layer_id = self.params[0]
        ratio = self.params[1] if len(self.params) > 1 else config.DEFAULT_NEURONS_GROW_RATIO
        new_width = self.params[2] if len(self.params) > 2 else None
        probe = traced.probe()
        expected = output_shapes(traced.gm, probe)
        width_before = ModuleResolver.get_layer_module(layer_id, traced.gm).out_features
        expand_layer_output(traced.gm, layer_id, ratio, probe, new_width)
        if ModuleResolver.get_layer_module(layer_id, traced.gm).out_features == width_before:
            raise RuntimeError(f"{self} did not grow {layer_id}: the new width is not allowed")
        if output_shapes(traced.gm, probe) != expected:
            raise RuntimeError(f"{self} changed the network's output shape")

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def generate_all_actions(
        traced: TracedModel,
        ratio: float = config.DEFAULT_NEURONS_GROW_RATIO,
        statistics: dict[str, LayerStatistics] | None = None,
    ) -> List[Action]:
        """At most one action per hidden Linear layer.

        With layer statistics the factor comes from how full the layer is (`grow_factor`), and a
        layer with room left gets no action. Without them every layer grows by *ratio*.
        """
        gm = traced.gm
        probe = traced.probe()
        actions: List[Action] = []
        for layer_id in dict.fromkeys(traced.hidden_modules()):
            mod = ModuleResolver.get_layer_module(layer_id, gm)
            if not isinstance(mod, nn.Linear):
                continue
            factor = grow_factor((statistics or {}).get(layer_id))
            if factor is None:
                new_out = max(1, int(mod.out_features * ratio))
                if can_resize_linear_output(gm, layer_id, new_out, probe):
                    actions.append(AddNeurons([layer_id, ratio]))
                continue
            if factor < config.GROW_MIN_FACTOR:
                continue
            # A layer that should grow past the weight matrix limit grows up to the limit.
            new_out = min(int(mod.out_features * factor), largest_linear_output(mod))
            if new_out <= mod.out_features or not can_resize_linear_output(gm, layer_id, new_out, probe):
                continue
            actions.append(AddNeurons([layer_id, round(new_out / mod.out_features, 3), new_out]))
        return actions

    def __str__(self):
        return " ( Add Neurons Action: " + str(self.params) + " ) "
