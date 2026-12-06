"""Widen a convolution's output by a whole factor without changing the network's outputs."""

import random

import torch

from growingnn.actions.action import Action
from growingnn.actions.utils.group_resize import can_resize_group, produced_group, resize_group_checked


class WidenConv(Action):
    """params: [layer name, new width, seed for the new channels' random weights].

    Works on any convolution (a layer whose weight has three or more axes) that produces a
    resizable width; every layer the width reaches grows with it.
    """

    def _execute(self, traced):
        name, width = self.params[:2]
        group = produced_group(traced, name)
        if width <= group.size:
            raise ValueError("widening must increase the width")
        if len(self.params) < 3:
            resize_group_checked(traced, group, width)
            return
        # A fixed seed makes replaying the same action reproduce the same weights.
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            torch.manual_seed(self.params[2])
            resize_group_checked(traced, group, width)

    @staticmethod
    def generate_all_actions(traced, ratios=(2, 4), max_channels=256):
        """Offer each widening up to *max_channels* of each convolution that the network can take."""
        actions = []
        for name, group, weight in traced.resizable_layer_weights():
            if weight.dim() < 3:
                continue
            for ratio in ratios:
                width = group.size * ratio
                if width <= max_channels and can_resize_group(group, width):
                    actions.append(WidenConv([name, width, random.randrange(2**32)]))
        return actions

    def __str__(self):
        return f" ( Widen Conv Action: {self.params} ) "
