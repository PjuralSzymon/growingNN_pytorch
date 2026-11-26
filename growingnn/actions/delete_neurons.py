import copy
import zlib
from typing import List

import torch
from torch import fx, nn

from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import ModuleResolver
from growingnn.actions.utils.dry_run import output_shapes
from growingnn.actions.utils.amount import Calibration, LayerStatistics, smallest_passing
from growingnn.actions.utils.layer_resize import (
    can_resize_linear_output,
    prune_layer_output,
    resize_layer_output,
)
from growingnn.core import config
from .action import Action


def shrink_layer_output(gm: nn.Module | fx.GraphModule, layer_id: str, ratio: float,
                        probe: torch.Tensor | None = None) -> fx.GraphModule:
    """Shrink a Linear layer's output by ratio and propagate shapes."""
    gm = gm if isinstance(gm, fx.GraphModule) else fx.symbolic_trace(gm)
    mod = ModuleResolver.get_layer_module(layer_id, gm)
    if not isinstance(mod, nn.Linear):
        raise TypeError(f"{layer_id} is not nn.Linear")
    new = max(1, int(mod.out_features * ratio))
    if not can_resize_linear_output(gm, layer_id, new, probe):
        return gm
    return resize_layer_output(gm, layer_id, new)


def calibrated_keep(gm: fx.GraphModule, layer_id: str, importance: torch.Tensor,
                    calibration: Calibration, limit: float, min_saving: float) -> list[int] | None:
    """Neurons of *layer_id* to keep: the fewest most important ones with the loss within *limit*.

    Each measurement removes the neurons on a copy of the network. None when the layer cannot lose
    *min_saving* of its neurons within the limit, or cannot be pruned by index.
    """
    width = len(importance)
    order = importance.argsort(descending=True).tolist()
    most = int(width * (1.0 - min_saving))
    least = config.MINIMUM_MATRIX_SIZE_FOR_NEURONS_REMOVAL
    if most < least or most >= width:
        return None

    def passes(count: int) -> bool:
        candidate = copy.deepcopy(gm)
        prune_layer_output(candidate, layer_id, order[:count])
        return calibration.loss(candidate) <= limit

    try:
        if not passes(most):
            return None
        return sorted(order[:smallest_passing(least, most, passes)])
    except Exception:  # noqa: BLE001 - this layer's width cannot be pruned by index
        return None


class DelNeurons(Action):
    """params: [layer name, ratio of neurons kept, indices of the kept neurons (optional)].

    With indices the listed neurons are kept exactly and the others removed. Without them the
    layer is rescaled to the ratio by blending neighbouring neurons.
    """

    def _execute(self, traced: TracedModel):
        layer_id = self.params[0]
        ratio = self.params[1] if len(self.params) > 1 else config.DEFAULT_NEURONS_SHRINK_RATIO
        keep = self.params[2] if len(self.params) > 2 else None
        probe = traced.probe()
        expected = output_shapes(traced.gm, probe)
        if keep is not None:
            prune_layer_output(traced.gm, layer_id, keep)
        else:
            shrink_layer_output(traced.gm, layer_id, ratio, probe)
        if output_shapes(traced.gm, probe) != expected:
            raise RuntimeError(f"{self} changed the network's output shape")

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def generate_all_actions(
        traced: TracedModel,
        ratio: float = config.DEFAULT_NEURONS_SHRINK_RATIO,
        calibration: Calibration | None = None,
        statistics: dict[str, LayerStatistics] | None = None,
        tolerance: float = config.SHRINK_LOSS_TOLERANCE,
        min_saving: float = config.DEL_NEURONS_MIN_SAVING,
    ) -> List[Action]:
        """At most one action per hidden Linear layer.

        With a calibration batch and layer statistics: remove the least important neurons, as many
        as keep the loss within *tolerance*. Otherwise: rescale the layer to *ratio*.
        """
        gm = traced.gm
        probe = traced.probe()
        measured = calibration is not None and bool(statistics)
        limit = calibration.loss(gm) * (1.0 + tolerance) if measured else None
        actions: List[Action] = []
        for layer_id in dict.fromkeys(traced.hidden_modules()):
            mod = ModuleResolver.get_layer_module(layer_id, gm)
            if not isinstance(mod, nn.Linear):
                continue
            if measured and layer_id in statistics:
                if not can_resize_linear_output(gm, layer_id, mod.out_features - 1, probe):
                    continue
                keep = calibrated_keep(gm, layer_id, statistics[layer_id].importance,
                                       calibration, limit, min_saving)
                if keep is not None:
                    actions.append(DelNeurons([layer_id, len(keep) / mod.out_features, keep]))
                continue
            new_out = max(1, int(mod.out_features * ratio))
            if not can_resize_linear_output(gm, layer_id, new_out, probe):
                continue
            actions.append(DelNeurons([layer_id, ratio]))
        return actions

    def __str__(self):
        if len(self.params) > 2 and self.params[2] is not None:
            # The checksum identifies which neurons are kept, so a recorded description names one action.
            kept = zlib.crc32(",".join(map(str, self.params[2])).encode())
            return (f" ( Delete Neurons Action: [{self.params[0]!r}, keep {len(self.params[2])} neurons, "
                    f"set {kept:08x}] ) ")
        return " ( Delete Neurons Action: " + str(self.params) + " ) "
