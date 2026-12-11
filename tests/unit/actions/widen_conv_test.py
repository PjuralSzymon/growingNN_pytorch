"""WidenConv: more output channels, fewer groups or a larger kernel, on 1-D, 2-D and 3-D
convolutions, whether the model calls the module or the function."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import growingnn.core.config as config
from growingnn.actions.widen_conv import CHANNELS, GROUPS, KERNEL, WidenConv
from growingnn.actions.registry import generate_all_actions
from growingnn.core.traced_model import TracedModel

CONVOLUTION_CLASSES = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}
FUNCTIONS = {1: F.conv1d, 2: F.conv2d, 3: F.conv3d}


class ConvolutionNet(nn.Module):
    """stem -> the convolution under test -> head, on *dims* spatial axes."""

    def __init__(self, dims=2, groups=1, kernel_size=3, padding=1, stride=1, dilation=1,
                 padding_mode="zeros", functional=False, channels=8):
        super().__init__()
        conv = CONVOLUTION_CLASSES[dims]
        self.dims, self.functional = dims, functional
        self.stem = conv(3, channels, 1)
        self.middle = conv(channels, channels, kernel_size, stride=stride, padding=padding,
                           dilation=dilation, groups=groups, padding_mode=padding_mode)
        self.head = nn.Linear(channels, 4)

    def forward(self, x):
        h = torch.relu(self.stem(x))
        if self.functional:
            m = self.middle
            h = FUNCTIONS[self.dims](h, m.weight, m.bias, m.stride, m.padding, m.dilation, m.groups)
        else:
            h = self.middle(h)
        return self.head(h.flatten(2).mean(-1))


def _traced(dims=2, size=9, **settings):
    torch.manual_seed(0)
    return TracedModel.create(ConvolutionNet(dims, **settings), (1, 3) + (size,) * dims)


def _grow(traced, kind, value, name="middle"):
    x = torch.randn((2,) + traced.input_shape[1:])
    before_output, before_parameters = traced.gm(x), _parameters(traced)
    WidenConv([name, kind, value]).execute(traced)
    return before_output, traced.gm(x), before_parameters, _parameters(traced)


def _offered(traced, kind):
    return [action.params for action in WidenConv.generate_all_actions(traced, kinds=(kind,))]


def _parameters(traced):
    return sum(parameter.numel() for parameter in traced.gm.parameters())


@pytest.mark.parametrize("dims", [1, 2, 3])
@pytest.mark.parametrize("functional", [False, True])
def test_fewer_groups_keeps_the_output_exactly(dims, functional):
    traced = _traced(dims, groups=8, functional=functional)

    before, after, parameters_before, parameters_after = _grow(traced, GROUPS, 4)

    torch.testing.assert_close(after, before)
    assert traced.gm.middle.weight.shape[1] == 2
    assert parameters_after > parameters_before


@pytest.mark.parametrize("dims", [1, 2, 3])
@pytest.mark.parametrize("functional", [False, True])
def test_a_larger_kernel_keeps_the_output_exactly(dims, functional):
    traced = _traced(dims, functional=functional)

    before, after, parameters_before, parameters_after = _grow(traced, KERNEL, (5,) * dims)

    torch.testing.assert_close(after, before)
    assert tuple(traced.gm.middle.weight.shape[2:]) == (5,) * dims
    assert parameters_after > parameters_before


@pytest.mark.parametrize("settings", [
    {"stride": 2},
    {"dilation": 2, "padding": 2},
    {"padding": 0},
    {"padding": "same"},
    {"padding_mode": "reflect"},
    {"kernel_size": 1, "padding": 0},
], ids=lambda s: ",".join(f"{k}={v}" for k, v in s.items()))
def test_a_larger_kernel_keeps_the_output_with_other_settings(settings):
    traced = _traced(2, **settings)
    new_kernel = tuple(size + 2 for size in traced.gm.middle.weight.shape[2:])

    before, after, _, _ = _grow(traced, KERNEL, new_kernel)

    torch.testing.assert_close(after, before)


def test_depthwise_goes_to_full_in_steps():
    traced = _traced(2, groups=8)

    for groups in (4, 2, 1):
        before, after, _, _ = _grow(traced, GROUPS, groups)
        torch.testing.assert_close(after, before)

    assert traced.gm.middle.groups == 1
    assert _offered(traced, GROUPS) == []


def test_output_channels_kind_widens_like_widen_conv():
    traced = _traced(2)

    _grow(traced, CHANNELS, 16)

    assert traced.gm.middle.out_channels == 16
    assert traced.gm.head.in_features == 16


def test_the_grown_convolution_trains():
    traced = _traced(1, groups=8)
    WidenConv(["middle", GROUPS, 2]).execute(traced)
    WidenConv(["middle", KERNEL, (5,)]).execute(traced)
    optimizer = torch.optim.SGD(traced.gm.parameters(), lr=0.1)
    x, y = torch.randn(8, 3, 9), torch.randint(0, 4, (8,))

    loss = F.cross_entropy(traced.gm(x), y)
    loss.backward()
    new_weights_gradient = traced.gm.middle.weight.grad[:, :, 0]
    optimizer.step()

    assert new_weights_gradient.abs().sum() > 0  # the zero-initialized kernel positions learn


class CausalConvolution(nn.Module):
    """A language model's short convolution: padding kernel - 1 on both sides, then only the first
    positions kept, so position t sees positions t - 2 .. t. One output per position."""

    def __init__(self, functional=False):
        super().__init__()
        self.functional = functional
        self.stem = nn.Conv1d(3, 8, 1)
        self.middle = nn.Conv1d(8, 8, 3, padding=2, groups=8)
        self.head = nn.Linear(8, 4)

    def forward(self, x):
        h, length = self.stem(x), x.shape[-1]
        m = self.middle
        h = F.conv1d(h, m.weight, m.bias, padding=2, groups=8) if self.functional else m(h)
        return self.head(h[..., :length].transpose(1, 2))


def test_a_convolution_padded_on_both_sides_without_a_cut_gets_no_larger_kernel():
    """padding == dilation * (kernel - 1) and nothing cut: it may be meant as causal, so it is left alone."""
    traced = _traced(1, kernel_size=3, padding=2)

    assert ["middle", KERNEL, (5,)] not in _offered(traced, KERNEL)


@pytest.mark.parametrize("functional", [False, True])
def test_a_causal_convolution_grows_its_kernel_on_the_past_side_only(functional):
    """The output stays exactly the same, and after the new taps are trained no position sees a later one."""
    torch.manual_seed(0)
    traced = TracedModel.create(CausalConvolution(functional), (1, 3, 9))
    assert ["middle", KERNEL, (5,)] in _offered(traced, KERNEL)

    before, after, _, _ = _grow(traced, KERNEL, (5,))
    with torch.no_grad():
        traced.gm.get_parameter("middle.weight").normal_()
    x = torch.randn(1, 3, 9)
    changed_last_position = x.clone()
    changed_last_position[..., -1] += 1.0

    torch.testing.assert_close(after, before, rtol=0, atol=1e-6)
    torch.testing.assert_close(traced.gm(changed_last_position)[:, :-1], traced.gm(x)[:, :-1], rtol=0, atol=0)


def test_kernel_growth_stops_at_the_largest_size():
    traced = _traced(2, kernel_size=7, padding=3)

    assert all(params[0] != "middle" for params in _offered(traced, KERNEL))


def test_a_weight_reshaped_back_to_its_own_shape_is_edited_like_any_other():
    """LFM-style ``F.conv1d(x, w.squeeze(1).unsqueeze(1))``: the capture reads the parameter itself."""

    class ReshapedWeight(ConvolutionNet):
        def forward(self, x):
            h = torch.relu(self.stem(x))
            m = self.middle
            h = F.conv1d(h, m.weight.squeeze(1).unsqueeze(1), m.bias, padding=1, groups=m.groups)
            return self.head(h.flatten(2).mean(-1))

    torch.manual_seed(0)
    traced = TracedModel.create(ReshapedWeight(1, groups=8), (1, 3, 9))
    assert ["middle", GROUPS, 4] in _offered(traced, GROUPS)

    before, after, _, _ = _grow(traced, GROUPS, 4)

    torch.testing.assert_close(after, before, rtol=0, atol=1e-6)


def test_the_search_offers_every_kind():
    traced = _traced(2, groups=8)
    running = config.RunningConfig(generations=1, epochs=1)

    kinds = {action.params[1] for action in generate_all_actions(traced, running) if isinstance(action, WidenConv)}

    assert kinds == {CHANNELS, GROUPS, KERNEL}
    running.ACTIONS_ENABLE_WIDEN_CONV_GROUPS = running.ACTIONS_ENABLE_WIDEN_CONV_KERNEL = False
    kinds = {action.params[1] for action in generate_all_actions(traced, running) if isinstance(action, WidenConv)}
    assert kinds == {CHANNELS}


@pytest.mark.parametrize("ratio", [2, 4])
def test_widening_before_a_depthwise_convolution_keeps_the_output_and_lets_new_channels_learn(ratio):
    traced = _traced(2, groups=8)  # middle is depthwise and reads stem's output
    x = torch.randn(2, 3, 9, 9)
    before = traced.gm(x).detach()

    WidenConv(["stem", CHANNELS, 8 * ratio]).execute(traced)

    after = traced.gm(x)
    assert traced.gm.middle.weight.shape[0] == 8 * ratio
    torch.testing.assert_close(after, before, rtol=0, atol=1e-6)
    # The depthwise kernels of the new channels are not zero, so the head's weights for them get a gradient.
    after.square().mean().backward()
    assert torch.count_nonzero(traced.gm.middle.weight[8:]) > 0
    assert torch.count_nonzero(traced.gm.head.weight.grad[:, 8:]) > 0


def test_convolutions_are_recognized_by_their_signature_not_their_name():
    """``torch.convolution`` (aten.convolution, with a ``transposed`` flag) is a convolution;
    ``conv_transpose1d`` (with ``output_padding``) is not."""
    from growingnn.utils.fx.node_analysis import convolution_nodes

    class GeneralCalls(nn.Module):
        def __init__(self):
            super().__init__()
            self.plain = nn.Conv1d(4, 4, 3, padding=1, groups=4)
            self.transposed = nn.ConvTranspose1d(4, 4, 3, padding=1)

        def forward(self, x):
            h = torch.convolution(x, self.plain.weight, self.plain.bias, [1], [1], [1], False, [0], 4)
            return F.conv_transpose1d(h, self.transposed.weight, self.transposed.bias, padding=1)

    traced = TracedModel.create(GeneralCalls(), (1, 4, 9))

    assert set(convolution_nodes(traced.gm)) == {"plain"}
    assert _offered(traced, GROUPS) == [["plain", GROUPS, 2]]
    x = torch.randn(2, 4, 9)
    before = traced.gm(x)
    WidenConv(["plain", GROUPS, 2]).execute(traced)
    torch.testing.assert_close(traced.gm(x), before)
