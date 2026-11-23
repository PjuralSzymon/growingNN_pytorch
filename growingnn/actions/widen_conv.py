"""Widen a layer's output by a whole factor without changing the network's outputs."""

import random

import torch

from growingnn.actions.action import Action
from growingnn.actions.utils.group_resize import can_resize_group, resize_group


class WidenConv(Action):
    """params: [layer name, new width, seed for the new features' random weights].

    Works on any layer that produces a resizable width group; the name is kept for the
    experiments that enable it with ``ACTIONS_ENABLE_WIDEN_CONV``.
    """

    def _execute(self, traced):
        name, width = self.params[:2]
        group = traced.layer_output_group(name)
        if group is None:
            raise ValueError(f"{name} produces no single width group")
        if width <= group.size:
            raise ValueError("widening must increase the width")
        # A fixed seed makes replaying the same action reproduce the same weights.
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            if len(self.params) >= 3:
                torch.manual_seed(self.params[2])
            resize_group(traced.gm, group, width)

    @staticmethod
    def generate_all_actions(traced, ratios=(2, 4), max_channels=256):
        """Offer each widening up to *max_channels* that the network can take."""
        actions = []
        for name, group in traced.resizable_layers().items():
            for ratio in ratios:
                width = group.size * ratio
                if width <= max_channels and can_resize_group(traced.gm, group, width):
                    actions.append(WidenConv([name, width, random.randrange(2**32)]))
        return actions

    def __str__(self):
        return f" ( Widen Conv Action: {self.params} ) "
