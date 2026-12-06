from typing import List

from growingnn.actions.utils.group_resize import (
    can_resize_group, produced_group, resize_group_checked, scaled_width, within_linear_matrix_limit,
)
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from .action import Action


class AddNeurons(Action):
    """params: [layer, ratio]. Grow the width a linear layer produces, everywhere that width is used.

    *layer* is any layer whose weight is a matrix (``nn.Linear``, GPT-2's ``Conv1D``, a home-made
    dense layer). Every layer the width reaches grows with it. New features get the layer's
    default initialization and zero outgoing weights, so the network computes what it did before.
    """

    def _execute(self, traced: TracedModel):
        layer_id = self.params[0]
        ratio = self.params[1] if len(self.params) > 1 else config.DEFAULT_NEURONS_GROW_RATIO
        group = produced_group(traced, layer_id)
        resize_group_checked(traced, group, scaled_width(group.size, ratio))

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def generate_all_actions(
        traced: TracedModel,
        ratio: float = config.DEFAULT_NEURONS_GROW_RATIO,
    ) -> List[Action]:
        """One action per hidden linear layer that produces a resizable width."""
        hidden = set(traced.hidden_modules())
        actions: List[Action] = []
        for layer_id, group, weight in traced.resizable_layer_weights():
            new_size = scaled_width(group.size, ratio)
            if (layer_id in hidden and weight.dim() == 2 and can_resize_group(group, new_size)
                    and within_linear_matrix_limit(group.size, weight.numel(), new_size)):
                actions.append(AddNeurons([layer_id, ratio]))
        return actions

    def __str__(self):
        return " ( Add Neurons Action: " + str(self.params) + " ) "
