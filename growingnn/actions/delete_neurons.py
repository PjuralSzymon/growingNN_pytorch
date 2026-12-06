from typing import List

from growingnn.actions.utils.group_resize import (
    can_resize_group, produced_group, resize_group_checked, scaled_width,
)
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from .action import Action


class DelNeurons(Action):
    """params: [layer, ratio]. Shrink the width a linear layer produces, everywhere that width is used."""

    def _execute(self, traced: TracedModel):
        layer_id = self.params[0]
        ratio = self.params[1] if len(self.params) > 1 else config.DEFAULT_NEURONS_SHRINK_RATIO
        group = produced_group(traced, layer_id)
        resize_group_checked(traced, group, scaled_width(group.size, ratio))

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def generate_all_actions(
        traced: TracedModel,
        ratio: float = config.DEFAULT_NEURONS_SHRINK_RATIO,
    ) -> List[Action]:
        """One action per hidden linear layer (weight is a matrix) that produces a resizable width."""
        hidden = set(traced.hidden_modules())
        return [DelNeurons([layer_id, ratio]) for layer_id, group, weight in traced.resizable_layer_weights()
                if layer_id in hidden and weight.dim() == 2 and can_resize_group(group, scaled_width(group.size, ratio))]

    def __str__(self):
        return " ( Delete Neurons Action: " + str(self.params) + " ) "
