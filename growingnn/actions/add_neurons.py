from typing import List

import torch
from torch import fx, nn

from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import ModuleResolver
from growingnn.actions.utils.dry_run import output_shapes
from growingnn.actions.utils.factor_finder import grow_factor, ratio_for_width, scaled_width, valid_range
from growingnn.actions.utils.layer_resize import (
    can_resize_linear_output,
    largest_linear_output,
    resize_layer_output,
)
from growingnn.core import config
from .action import Action


def expand_layer_output(gm: nn.Module | fx.GraphModule, layer_id: str, ratio: float,
                        probe: torch.Tensor | None = None) -> fx.GraphModule:
    """Grow a Linear layer's output by ratio and propagate shapes."""
    gm = gm if isinstance(gm, fx.GraphModule) else fx.symbolic_trace(gm)
    mod = ModuleResolver.get_layer_module(layer_id, gm)
    if not isinstance(mod, nn.Linear):
        raise TypeError(f"{layer_id} is not nn.Linear")
    new = max(1, int(mod.out_features * ratio))
    if not can_resize_linear_output(gm, layer_id, new, probe):
        return gm
    return resize_layer_output(gm, layer_id, new)


class AddNeurons(Action):
    def _execute(self, traced: TracedModel):
        layer_id = self.params[0]
        ratio = self.params[1] if len(self.params) > 1 else config.DEFAULT_NEURONS_GROW_RATIO
        probe = traced.probe()
        expected = output_shapes(traced.gm, probe)
        expand_layer_output(traced.gm, layer_id, ratio, probe)
        if output_shapes(traced.gm, probe) != expected:
            raise RuntimeError(f"{self} changed the network's output shape")

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def valid_factor_range(mod: nn.Linear,
                           factor_range: tuple[float, float] = config.ADD_NEURONS_FACTOR_RANGE,
                           ) -> tuple[float, float] | None:
        """The part of *factor_range* this layer can use: it must gain at least one neuron and stay
        within the weight matrix limit. None when no part of the range is allowed."""
        width = mod.out_features
        return valid_range(factor_range, (width + 1) / width, largest_linear_output(mod) / width)

    @staticmethod
    def generate_all_actions(
        traced: TracedModel,
        ratio: float | None = None,
        usage: dict[str, float] | None = None,
        factor_range: tuple[float, float] = config.ADD_NEURONS_FACTOR_RANGE,
    ) -> List[Action]:
        """One action per hidden Linear layer. Its ratio is *ratio* when given, else the factor
        finder's point in the layer's valid part of *factor_range* for its *usage* (the middle
        without one)."""
        gm = traced.gm
        probe = traced.probe()
        actions: List[Action] = []
        for layer_id in traced.hidden_modules():
            mod = ModuleResolver.get_layer_module(layer_id, gm)
            if not isinstance(mod, nn.Linear):
                continue
            if ratio is not None:
                layer_ratio, new_out = ratio, max(1, int(mod.out_features * ratio))
            else:
                valid = AddNeurons.valid_factor_range(mod, factor_range)
                if valid is None:
                    continue
                new_out = scaled_width(mod.out_features, grow_factor((usage or {}).get(layer_id), valid))
                layer_ratio = ratio_for_width(mod.out_features, new_out)
            if not can_resize_linear_output(gm, layer_id, new_out, probe):
                continue
            actions.append(AddNeurons([layer_id, layer_ratio]))
        return actions

    def __str__(self):
        return " ( Add Neurons Action: " + str(self.params) + " ) "
