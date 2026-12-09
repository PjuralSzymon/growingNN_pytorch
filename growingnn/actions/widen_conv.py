"""Widen a convolution's output by a whole factor, rescaling its weights with the quasi-identity."""

from growingnn.actions.action import Action
from growingnn.actions.utils.layer_output_resize import (
    can_resize_layer_output,
    layer_output_with_its_readers,
    resize_layer_output,
)
from growingnn.utils.fx.dry_run import raise_if_network_output_shapes_changed
from growingnn.utils.fx.node_analysis import acts_as_convolution


class WidenConv(Action):
    """params: [layer name, new number of channels].

    Works on any convolution (a layer whose weight has three or more axes) that produces a
    resizable output; every layer that reads the output grows with it. The weights are rescaled
    with the quasi-identity (see ``layer_output_resize.reproject_axis``).
    """

    def _execute(self, traced):
        name, new_size = self.params[:2]
        layer_output = layer_output_with_its_readers(traced, name)
        if new_size <= layer_output.size:
            raise ValueError("widening must increase the number of channels")
        resize_layer_output(traced.gm, layer_output, new_size)
        raise_if_network_output_shapes_changed(traced)

    @staticmethod
    def generate_all_actions(traced, ratios=(2, 4), max_channels=256):
        """Offer each widening up to *max_channels* of each convolution that the network can take."""
        actions = []
        for name, layer_output, weight in traced.resizable_layer_weights():
            if not acts_as_convolution(weight):
                continue
            for ratio in ratios:
                new_size = layer_output.size * ratio
                if new_size <= max_channels and can_resize_layer_output(layer_output, new_size):
                    actions.append(WidenConv([name, new_size]))
        return actions

    def __str__(self):
        return f" ( Widen Conv Action: {self.params} ) "
