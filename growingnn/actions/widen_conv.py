from typing import List

import torch
import torch.fx as fx
import torch.nn.functional as F

from growingnn.actions.utils.layer_output_resize import (
    can_resize_layer_output,
    layer_output_with_its_readers,
    resize_layer_output,
)
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import ModelStructureEditor
from growingnn.utils.fx.dry_run import raise_if_network_output_shapes_changed
from growingnn.utils.fx.node_analysis import (
    acts_as_convolution,
    convolution_nodes,
    convolution_setting,
    convolution_weight_name,
)
from .action import Action

CHANNELS = "channels"
GROUPS = "groups"
KERNEL = "kernel"


class WidenConv(Action):
    """params: [layer, kind, value]. Give a convolution more parameters, on any number of spatial
    axes (``Conv1d/2d/3d``, or ``F.conv*`` called with a parameter as the weight).

    A convolution's weight is ``(out channels, in channels / groups, *kernel)``, so there are three
    kinds of widening:

    - ``channels``: *value* output channels. Every layer that reads the output grows with it; the
      weights are rescaled with the quasi-identity (see ``layer_output_resize.reproject_axis``).
    - ``groups``: *value* groups, fewer than before (depthwise -> grouped -> full). Each output
      channel keeps its kernel on its own inputs; the weights for the channels of the merged group
      start at zero, so the output stays exactly the same.
    - ``kernel``: a kernel of *value* (one size per spatial axis), the old kernel in its centre and
      zeros around it; the padding grows by the dilation, so the output stays exactly the same.
    """

    def _execute(self, traced: TracedModel):
        layer_id, kind, value = self.params
        if kind == CHANNELS:
            self._widen_channels(traced, layer_id, value)
        elif kind == GROUPS:
            self._merge_groups(traced.gm, convolution_nodes(traced.gm)[layer_id], value)
        elif kind == KERNEL:
            self._grow_kernel(traced.gm, convolution_nodes(traced.gm)[layer_id], value)
        else:
            raise ValueError(f"unknown kind of widening: {kind}")
        raise_if_network_output_shapes_changed(traced)

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def generate_all_actions(
        traced: TracedModel,
        kinds: tuple[str, ...] = (CHANNELS, GROUPS, KERNEL),
        ratios: tuple[int, ...] = (2, 4),
        max_channels: int = 256,
    ) -> List[Action]:
        """For each convolution: more channels (each ratio, up to *max_channels*), half the groups,
        and a kernel two larger (up to WIDEN_CONV_MAX_KERNEL_SIZE; not for causal convolutions)."""
        actions: List[Action] = []
        if CHANNELS in kinds:
            for layer_id, layer_output, weight in traced.resizable_layer_weights():
                if not acts_as_convolution(weight):
                    continue
                for ratio in ratios:
                    new_size = layer_output.size * ratio
                    if new_size <= max_channels and can_resize_layer_output(layer_output, new_size):
                        actions.append(WidenConv([layer_id, CHANNELS, new_size]))
        gm = traced.gm
        for layer_id, node in convolution_nodes(gm).items():
            groups = convolution_setting(gm, node, "groups")
            if GROUPS in kinds and groups > 1 and groups % 2 == 0:
                actions.append(WidenConv([layer_id, GROUPS, groups // 2]))
            new_kernel = tuple(size + 2 for size in gm.get_parameter(convolution_weight_name(node)).shape[2:])
            if (KERNEL in kinds and max(new_kernel) <= config.WIDEN_CONV_MAX_KERNEL_SIZE
                    and WidenConv._padding_can_grow(gm, node)):
                actions.append(WidenConv([layer_id, KERNEL, new_kernel]))
        return actions

    @staticmethod
    def _widen_channels(traced: TracedModel, layer_id: str, new_size: int) -> None:
        layer_output = layer_output_with_its_readers(traced, layer_id)
        if new_size <= layer_output.size:
            raise ValueError("widening must increase the number of channels")
        resize_layer_output(traced.gm, layer_output, new_size)

    @staticmethod
    def _merge_groups(gm: fx.GraphModule, node: fx.Node, new_groups: int) -> None:
        old_groups = convolution_setting(gm, node, "groups")
        if new_groups >= old_groups or old_groups % new_groups:
            raise ValueError(f"groups can only go from {old_groups} to a smaller divisor")
        weight = gm.get_parameter(convolution_weight_name(node))
        out_channels, old_inputs = weight.shape[:2]
        new_inputs = old_inputs * old_groups // new_groups
        out_per_new_group = out_channels // new_groups
        with torch.no_grad():
            merged = weight.new_zeros((out_channels, new_inputs, *weight.shape[2:]))
            for channel in range(out_channels):
                # The input channels this output read, counted inside its new, larger group.
                first_input = (channel * old_groups // out_channels) * old_inputs
                offset = first_input - (channel // out_per_new_group) * new_inputs
                merged[channel, offset:offset + old_inputs] = weight[channel]
        ModelStructureEditor.set_convolution(gm, node, merged, groups=new_groups)

    @staticmethod
    def _grow_kernel(gm: fx.GraphModule, node: fx.Node, new_kernel: tuple[int, ...]) -> None:
        weight = gm.get_parameter(convolution_weight_name(node))
        growth = [new - old for new, old in zip(new_kernel, weight.shape[2:])]
        if len(growth) != weight.dim() - 2 or any(step <= 0 or step % 2 for step in growth):
            raise ValueError(f"a kernel {tuple(weight.shape[2:])} grows by an even number on every axis")
        # F.pad takes (before, after) pairs starting from the last axis.
        pad = [side for step in reversed(growth) for side in (step // 2, step // 2)]
        with torch.no_grad():
            grown = F.pad(weight, pad)
        padding = convolution_setting(gm, node, "padding")
        if isinstance(padding, str):  # "same" pads for the new kernel by itself
            ModelStructureEditor.set_convolution(gm, node, grown)
            return
        dilation = convolution_setting(gm, node, "dilation")
        new_padding = tuple(size + rate * step // 2 for size, rate, step in zip(padding, dilation, growth))
        ModelStructureEditor.set_convolution(gm, node, grown, padding=new_padding)

    @staticmethod
    def _padding_can_grow(gm: fx.GraphModule, node: fx.Node) -> bool:
        """False for a causal convolution (padding == dilation * (kernel - 1), then cut): new
        positions on the future side would let it see ahead."""
        padding = convolution_setting(gm, node, "padding")
        if isinstance(padding, str):
            return padding == "same" and all(stride == 1 for stride in convolution_setting(gm, node, "stride"))
        kernel = gm.get_parameter(convolution_weight_name(node)).shape[2:]
        dilation = convolution_setting(gm, node, "dilation")
        return not all(size == rate * (side - 1) and side > 1 for size, rate, side in zip(padding, dilation, kernel))

    def __str__(self):
        return " ( Widen Conv Action: " + str(self.params) + " ) "
