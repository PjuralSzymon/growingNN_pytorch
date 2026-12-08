from typing import List

from torch import nn

from growingnn.actions.utils.layer_Factory import LinearFactory
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.utils.delayed_build import delay_build
from growingnn.utils.fx import LayerBridgeFinder, ModuleResolver, ModelStructureEditor
from growingnn.core.logger import logger
from .action import Action, Layer_Type


class AddSeqLinearLayer(Action):
    """params: [from layer, to layer, new layer, name]. An identity linear layer right before *to*."""

    def _execute(self, traced: TracedModel):
        ModelStructureEditor.add_new_seq_layer(traced.gm, self.params[0], self.params[1], self.params[2], self.params[3])

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def generate_all_actions(traced: TracedModel) -> List[Action]:
        gm = traced.gm
        _, in_shapes = traced.shapes()
        actions: List[Action] = []
        for layer_from_id, layer_to_id in traced.sequential_pairs():
            sizes = LayerBridgeFinder.find_seq_linear_sizes(in_shapes.get(layer_to_id), traced.read_axis(layer_to_id))
            if sizes is None or sizes[0] * sizes[1] > config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE:
                logger.debug("AddSeqLinearLayer skip %s -> %s", layer_from_id, layer_to_id)
                continue
            name = ModuleResolver.unique_call_module_name("seq_linear", gm)
            layer = delay_build(lambda s=sizes: nn.Linear(s[0], s[1]),
                                lambda s=sizes: LinearFactory.create_linear(s[0], s[1], Layer_Type.EYE))
            actions.append(AddSeqLinearLayer([layer_from_id, layer_to_id, layer, name]))
        return actions

    def __str__(self):
        return " ( Add Seq Linear Layer Action: " + str(self.params) + " ) "
