from typing import Iterable, List

from torch import nn

from growingnn.actions.utils.layer_Factory import LinearFactory
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.utils.delayed_build import delay_build
from growingnn.utils.fx import ModuleResolver, ModelStructureEditor
from growingnn.core.logger import logger
from .action import Action, Layer_Type


def _residual_linear_sizes(traced: TracedModel, layer_from_id: str, layer_to_id: str,
                           out_shapes: dict[str, tuple[int, ...]]) -> tuple[int, int] | None:
    """(in, out) features of a linear branch from *layer_from_id*'s output to *layer_to_id*'s.

    The branch is an nn.Linear, so both layers must create their features on the last axis and
    their outputs must agree on every other axis.
    """
    source, target = out_shapes.get(layer_from_id), out_shapes.get(layer_to_id)
    if source is None or target is None or len(source) != len(target) or source[:-1] != target[:-1]:
        return None
    last = len(source) - 1
    if traced.made_axis(layer_from_id) != last or traced.made_axis(layer_to_id) != last:
        return None
    return int(source[-1]), int(target[-1])


class AddResLinearLayer(Action):

    def _execute(self, traced: TracedModel):
        ModelStructureEditor.add_new_residual_layer(traced.gm, self.params[0], self.params[1], self.params[2], self.params[3])

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def generate_all_actions(
        traced: TracedModel,
        layer_types: Iterable[Layer_Type] = Layer_Type,
    ) -> List[Action]:
        gm = traced.gm
        out_shapes, _ = traced.shapes()
        actions: List[Action] = []
        for layer_from_id, layer_to_id in traced.dependency_pairs():
            sizes = _residual_linear_sizes(traced, layer_from_id, layer_to_id, out_shapes)
            if sizes is None:
                logger.debug("AddResLinearLayer skip %s -> %s", layer_from_id, layer_to_id)
                continue
            if sizes[0] * sizes[1] > config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE:
                continue
            for layer_type in layer_types:
                name = ModuleResolver.unique_call_module_name(f"res_linear_{layer_type.name}", gm)
                layer = delay_build(lambda s=sizes: nn.Linear(s[0], s[1]),
                                    lambda s=sizes, t=layer_type: LinearFactory.create_linear(s[0], s[1], t))
                logger.debug("AddResLinearLayer %s -> %s: Linear(%d, %d) %s out=%s/%s", layer_from_id, layer_to_id, sizes[0], sizes[1], layer_type.name, out_shapes.get(layer_from_id), out_shapes.get(layer_to_id))
                actions.append(AddResLinearLayer([layer_from_id, layer_to_id, layer, name]))
        return actions

    def __str__(self):
        return " ( Add Res Linear Layer Action: " + str(self.params) + " ) "
