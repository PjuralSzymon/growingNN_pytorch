from typing import List

from growingnn.actions.utils.layer_output_resize import (
    can_resize_layer_output,
    fits_linear_matrix_size_limit,
    layer_output_with_its_readers,
    resize_layer_output,
    size_scaled_by_ratio,
)
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx.dry_run import raise_if_network_output_shapes_changed
from growingnn.utils.fx.node_analysis import acts_as_dense_layer
from .action import Action


class AddNeurons(Action):
    """params: [layer, ratio]. Grow a linear layer's output, and every layer that reads it.

    *layer* is any layer whose weight is a matrix (``nn.Linear``, GPT-2's ``Conv1D``, a home-made
    dense layer). Every layer that reads the output grows with it. The weights are rescaled with
    the quasi-identity (see ``layer_output_resize.reproject_axis``), so the network computes almost
    what it did before. Ratio 2.0 makes two copies of every neuron, told apart by a small difference
    so that both can learn (see ``layer_output_resize.tell_copies_apart``).
    """

    def _execute(self, traced: TracedModel):
        layer_id = self.params[0]
        ratio = self.params[1] if len(self.params) > 1 else config.DEFAULT_NEURONS_GROW_RATIO
        layer_output = layer_output_with_its_readers(traced, layer_id)
        new_size = size_scaled_by_ratio(layer_output.size, ratio)
        resize_layer_output(traced.gm, layer_output, new_size)
        raise_if_network_output_shapes_changed(traced)

    @staticmethod
    def generate_all_actions(
        traced: TracedModel,
        ratio: float = config.DEFAULT_NEURONS_GROW_RATIO,
    ) -> List[Action]:
        """One action per hidden linear layer whose output can be resized."""
        hidden = set(traced.hidden_layers())
        actions: List[Action] = []
        for layer_id, layer_output, weight in traced.resizable_layer_weights():
            new_size = size_scaled_by_ratio(layer_output.size, ratio)
            if (layer_id in hidden and acts_as_dense_layer(weight) and can_resize_layer_output(layer_output, new_size)
                    and fits_linear_matrix_size_limit(layer_output.size, weight.numel(), new_size)):
                actions.append(AddNeurons([layer_id, ratio]))
        return actions

    def __str__(self):
        return " ( Add Neurons Action: " + str(self.params) + " ) "
