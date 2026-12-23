import random
from typing import List

from growingnn.actions.utils.best_difference import best_difference_for
from growingnn.core import config
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx.dry_run import raise_if_network_output_shapes_changed
from growingnn.utils.fx.layer_output_resize import (
    can_resize_layer_output,
    copy_features_of_layer_output,
    fits_linear_matrix_size_limit,
    layer_output_with_its_readers,
    size_scaled_by_ratio,
)
from growingnn.utils.fx.node_analysis import acts_as_dense_layer
from .action import Action


class AddNeurons(Action):
    """params: [layer, ratio, difference, seed]. Grow a linear layer's output, and every layer that reads it.

    *layer* is any layer whose weight is a matrix (``nn.Linear``, GPT-2's ``Conv1D``, a home-made
    dense layer). Every layer that reads the output grows with it. The new neurons are copies of old
    ones, read with an equal part of the old weight, so exact copies change nothing (see
    ``layer_output_resize.LayerOutputResizer.copy_features``). Every copy then gets a random change,
    *difference* times as long as its neuron, so that the copies can learn different things. The
    changes of the copies of one neuron cancel out, so the network computes almost what it did before.

    The difference is calculated for the network as the training left it (see ``best_difference``). *seed* draws
    the random changes; a fixed one makes replaying the same action reproduce the same weights.
    """

    def _execute(self, traced: TracedModel):
        layer_id = self.params[0]
        ratio = self.params[1] if len(self.params) > 1 else config.DEFAULT_NEURONS_GROW_RATIO
        difference = self.params[2] if len(self.params) > 2 else config.ADD_NEURONS_DIFFERENCE_WITHOUT_DATA
        seed = self.params[3] if len(self.params) > 3 else None
        layer_output = layer_output_with_its_readers(traced, layer_id)
        new_size = size_scaled_by_ratio(layer_output.size, ratio)
        copy_features_of_layer_output(traced.gm, layer_output, new_size, difference, seed)
        raise_if_network_output_shapes_changed(traced)

    @staticmethod
    def generate_all_actions(
        traced: TracedModel,
        ratio: float = config.DEFAULT_NEURONS_GROW_RATIO,
        running_config: RunningConfig | None = None,
    ) -> List[Action]:
        """One action per hidden linear layer whose output can be resized, each with the best difference for
        its layer. It needs the loss and the test examples of the training in *running_config*; without them
        every action gets ADD_NEURONS_DIFFERENCE_WITHOUT_DATA."""
        hidden = set(traced.hidden_layers())
        actions: List[Action] = []
        for layer_id, layer_output, weight in traced.resizable_layer_weights():
            new_size = size_scaled_by_ratio(layer_output.size, ratio)
            if not (layer_id in hidden and acts_as_dense_layer(weight) and can_resize_layer_output(layer_output, new_size)
                    and fits_linear_matrix_size_limit(layer_output.size, weight.numel(), new_size)):
                continue
            seed = random.randrange(2**32)
            difference = round(best_difference_for(traced.gm, layer_output, new_size, seed, running_config), 4)
            actions.append(AddNeurons([layer_id, ratio, difference, seed]))
        return actions

    def __str__(self):
        return " ( Add Neurons Action: " + str(self.params) + " ) "
