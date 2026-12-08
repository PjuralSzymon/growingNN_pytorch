from typing import List

from growingnn.actions.utils.layer_output_resize import (
    can_resize_layer_output,
    layer_output_with_its_readers,
    resize_layer_output,
    size_scaled_by_ratio,
)
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx.dry_run import raise_if_network_output_shapes_changed
from growingnn.utils.fx.node_analysis import acts_as_dense_layer
from .action import Action


class DelNeurons(Action):
    """params: [layer, ratio]. Shrink a linear layer's output, and every layer that reads it."""

    def _execute(self, traced: TracedModel):
        layer_id = self.params[0]
        ratio = self.params[1] if len(self.params) > 1 else config.DEFAULT_NEURONS_SHRINK_RATIO
        layer_output = layer_output_with_its_readers(traced, layer_id)
        new_size = size_scaled_by_ratio(layer_output.size, ratio)
        resize_layer_output(traced.gm, layer_output, new_size)
        raise_if_network_output_shapes_changed(traced)

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def generate_all_actions(
        traced: TracedModel,
        ratio: float = config.DEFAULT_NEURONS_SHRINK_RATIO,
    ) -> List[Action]:
        """One action per hidden linear layer (weight is a matrix) whose output can be resized."""
        hidden = set(traced.hidden_modules())
        actions: List[Action] = []
        for layer_id, layer_output, weight in traced.resizable_layer_weights():
            new_size = size_scaled_by_ratio(layer_output.size, ratio)
            if layer_id in hidden and acts_as_dense_layer(weight) and can_resize_layer_output(layer_output, new_size):
                actions.append(DelNeurons([layer_id, ratio]))
        return actions

    def __str__(self):
        return " ( Delete Neurons Action: " + str(self.params) + " ) "
