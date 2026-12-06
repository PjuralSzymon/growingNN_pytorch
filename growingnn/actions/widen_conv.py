"""Widen an ungrouped convolution without changing the network's outputs."""

import random

import torch
from torch import nn

from growingnn.actions.action import Action
from growingnn.actions.utils.factor_finder import grow_factor, scaled_width, valid_range
from growingnn.actions.utils.layer_resize import can_resize_conv_output, resize_conv_output
from growingnn.core import config

MAX_CHANNELS = 256  # widest convolution the action offers


class WidenConv(Action):
    """params: [layer name, new channel count, seed for the new channels' random weights]."""

    def _execute(self, traced):
        name, channels = self.params[:2]
        if len(self.params) < 3:
            resize_conv_output(traced.gm, name, channels)
            return
        # A fixed seed makes replaying the same action reproduce the same weights.
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            torch.manual_seed(self.params[2])
            resize_conv_output(traced.gm, name, channels)

    @staticmethod
    def valid_factor_range(module, max_channels=MAX_CHANNELS, factor_range=config.WIDEN_CONV_FACTOR_RANGE):
        """The part of *factor_range* this convolution can use: it must gain at least one channel
        and stay within *max_channels*. None when no part of the range is allowed."""
        width = module.out_channels
        return valid_range(factor_range, (width + 1) / width, max_channels / width)

    @staticmethod
    def generate_all_actions(traced, ratios=None, max_channels=MAX_CHANNELS, usage=None,
                             factor_range=config.WIDEN_CONV_FACTOR_RANGE):
        """Offer each widening whose new width the following layers can absorb.

        One width per convolution: the factor finder's point in the layer's valid part of
        *factor_range* for its *usage* (the middle without one). With *ratios*, one width per ratio.
        """
        actions = []
        for name, module in traced.gm.named_modules():
            if not isinstance(module, nn.Conv2d) or not can_resize_conv_output(traced.gm, name):
                continue
            if ratios is not None:
                widths = [module.out_channels * ratio for ratio in ratios]
            else:
                valid = WidenConv.valid_factor_range(module, max_channels, factor_range)
                widths = [] if valid is None else [
                    scaled_width(module.out_channels, grow_factor((usage or {}).get(name), valid))]
            for width in widths:
                if module.out_channels < width <= max_channels:
                    actions.append(WidenConv([name, width, random.randrange(2**32)]))
        return actions

    def __str__(self):
        return f" ( Widen Conv Action: {self.params} ) "
