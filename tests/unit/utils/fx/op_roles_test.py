"""Unit tests for ``growingnn.utils.fx.op_roles``: operation roles found by running operations."""

import torch
import torch.nn as nn

from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx.op_roles import AxisEffect, ParamAxis, TensorAxis, analyse_graph_roles
from tests.qwen_like_model import QwenLikeConfig, QwenLikeForCausalLM


class HomeMadeDense(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_out, n_in))
        self.b = nn.Parameter(torch.zeros(n_out))

    def forward(self, x):
        return x @ self.w.T + self.b


class TwoDense(nn.Module):
    def __init__(self):
        super().__init__()
        self.first, self.second = HomeMadeDense(8, 16), HomeMadeDense(16, 3)

    def forward(self, x):
        return self.second(torch.relu(self.first(x)))


class ConvTimeSeries(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(4, 16, 3, padding=1)

    def forward(self, x):
        return self.conv(x).mean(dim=-1)


class FunctionalScale(nn.Module):
    """A per-feature scale read through get_attr, not through a module call."""

    def __init__(self):
        super().__init__()
        self.inner = nn.Linear(6, 6)
        self.scale = nn.Parameter(torch.ones(6))

    def forward(self, x):
        return self.inner(x) * self.scale


def _roles(model, shape, dtype=torch.float32):
    traced = TracedModel.create(model, shape, dtype)
    return traced, analyse_graph_roles(traced.gm, traced.probe())


def _role(roles, node, axis):
    return roles.ops[node].role_of(TensorAxis(*_input_of(roles, node), axis))


def _input_of(roles, node):
    role = roles.ops[node].axes[0]
    return role.input.node, role.input.output


def test_home_made_dense_layer_absorbs_its_input_and_produces_its_output():
    traced, roles = _roles(TwoDense(), (1, 8))
    first = roles.ops["first"]

    assert [(r.input.axis, r.effect, r.params) for r in first.axes] == [
        (1, AxisEffect.ABSORBS, (ParamAxis("first.w", 1),))]
    assert [(p.params, p.output.axis) for p in first.productions] == [
        ((ParamAxis("first.w", 0), ParamAxis("first.b", 0)), 1)]


def test_activation_carries_every_axis():
    _, roles = _roles(TwoDense(), (1, 8))
    relu = next(op for name, op in roles.ops.items() if name.startswith("relu"))

    assert [(r.effect, r.output.axis) for r in relu.axes] == [(AxisEffect.CARRIES, 1)]


def test_conv1d_channels_are_a_width_and_time_is_carried():
    _, roles = _roles(ConvTimeSeries(), (1, 4, 32))
    conv = roles.ops["conv"]

    effects = {r.input.axis: r.effect for r in conv.axes}
    assert effects == {1: AxisEffect.ABSORBS, 2: AxisEffect.CARRIES}
    assert [p.output.axis for p in conv.productions] == [1]


def test_a_mean_over_time_absorbs_the_time_axis_and_carries_the_channels():
    _, roles = _roles(ConvTimeSeries(), (1, 4, 32))
    mean = next(op for name, op in roles.ops.items() if name.startswith("mean"))

    assert {r.input.axis: r.effect for r in mean.axes} == {1: AxisEffect.CARRIES, 2: AxisEffect.ABSORBS}


def test_per_feature_parameter_through_get_attr_grows_with_the_feature():
    _, roles = _roles(FunctionalScale(), (1, 6))
    mul = next(op for name, op in roles.ops.items() if name.startswith("mul"))

    role = mul.axes[0]
    assert role.effect is AxisEffect.CARRIES
    assert role.params == (ParamAxis("scale", 0),)
    assert dict(role.neutral) == {ParamAxis("scale", 0): 1.0}


def test_batchnorm_new_channels_get_identity_statistics():
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4))
    _, roles = _roles(model, (1, 3, 8, 8))
    bn = next(op for op in roles.ops.values() if any(p.name.endswith("running_var") for r in op.axes for p in r.params))

    neutral = {param.name.rsplit(".", 1)[1]: value for param, value in bn.axes[0].neutral}
    assert neutral == {"weight": 1.0, "bias": 0.0, "running_mean": 0.0, "running_var": 1.0}


def test_layernorm_needs_its_normalized_shape_to_grow():
    model = nn.Sequential(nn.Linear(4, 8), nn.LayerNorm(8))
    _, roles = _roles(model, (1, 4))
    norm = next(op for op in roles.ops.values() if op.axes and op.axes[0].constants)

    assert [(c.attr, c.index) for c in norm.axes[0].constants] == [("normalized_shape", 0)]


def test_concatenated_input_that_does_not_end_the_result_blocks():
    class Concat(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b = nn.Linear(4, 3), nn.Linear(4, 5)

        def forward(self, x):
            return torch.cat([self.a(x), self.b(x)], dim=1)

    _, roles = _roles(Concat(), (1, 4))
    cat = next(op for name, op in roles.ops.items() if name.startswith("cat"))

    effects = {r.input.node: r.effect for r in cat.axes}
    assert effects == {"a": AxisEffect.BLOCKS, "b": AxisEffect.CARRIES}


def test_attention_head_reshape_blocks_the_projection_width():
    traced, roles = _roles(QwenLikeForCausalLM(QwenLikeConfig(num_layers=1)), (1, 6), torch.long)
    k_proj = next(node.name for node in traced.gm.graph.nodes if node.target == "layers.0.self_attn.k_proj")
    view = next(iter(traced.gm.graph.find_nodes(op="call_module", target="layers.0.self_attn.k_proj"))).users

    reshape = roles.ops[next(iter(view)).name]
    assert reshape.role_of(TensorAxis(k_proj, 0, 2)).effect is AxisEffect.BLOCKS
