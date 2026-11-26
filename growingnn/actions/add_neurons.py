from typing import List

import torch
from torch import fx, nn

from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import ModuleResolver
from growingnn.actions.utils.dry_run import output_shapes
from growingnn.actions.utils.amount import LayerStatistics, grow_factor
from growingnn.actions.utils.layer_resize import can_resize_linear_output, resize_layer_output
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
                factor = ratio
            elif factor < config.GROW_MIN_FACTOR:
                continue
            new_out = max(1, int(mod.out_features * factor))
            if not can_resize_linear_output(gm, layer_id, new_out, probe):
                continue
            actions.append(AddNeurons([layer_id, factor]))
        return actions

    def __str__(self):
        return " ( Add Neurons Action: " + str(self.params) + " ) "
