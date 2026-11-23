from typing import List

from growingnn.actions.utils.group_resize import can_resize_group, resize_group, scaled_width
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from .action import Action


class AddNeurons(Action):
    """params: [layer, ratio]. Grow the width the layer produces, everywhere that width is used.

    *layer* names any operation that produces a resizable width group (a linear layer, a
    convolution, a home-made layer). New features get random incoming and zero outgoing weights,
    so the network computes what it did before.
    """

    def _execute(self, traced: TracedModel):
        layer_id = self.params[0]
        ratio = self.params[1] if len(self.params) > 1 else config.DEFAULT_NEURONS_GROW_RATIO
        group = traced.layer_output_group(layer_id)
        if group is None:
            raise ValueError(f"{layer_id} produces no single width group")
        resize_group(traced.gm, group, scaled_width(group.size, ratio))

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def generate_all_actions(
        traced: TracedModel,
        ratio: float = config.DEFAULT_NEURONS_GROW_RATIO,
    ) -> List[Action]:
        """One action per resizable width group, named after the first layer producing it."""
        return [AddNeurons([layer_id, ratio]) for layer_id, group in traced.resizable_layers().items()
                if can_resize_group(traced.gm, group, scaled_width(group.size, ratio))]

    def __str__(self):
        return " ( Add Neurons Action: " + str(self.params) + " ) "
