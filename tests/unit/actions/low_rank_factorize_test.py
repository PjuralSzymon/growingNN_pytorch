"""Unit tests for ``growingnn.actions.low_rank_factorize`` (truncated-SVD layer split)."""
import sys
from pathlib import Path

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from growingnn.actions.low_rank_factorize import (
    LowRankFactorize,
    factorize_module,
    rank_for_energy,
    singular_values,
)
from growingnn.actions.registry import generate_all_actions
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel


class ConvNet(nn.Module):
    """Conv -> BN -> ReLU -> residual conv block -> pool -> hidden linear -> classifier."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 32, 3, stride=2, padding=1)
        self.bn = nn.BatchNorm2d(32)
        self.block = nn.Conv2d(32, 32, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.hidden = nn.Linear(32, 64)
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.relu(self.bn(self.stem(x)))
        x = x + self.block(x)
        x = self.pool(x).flatten(1)
        return self.head(torch.relu(self.hidden(x)))


def _trained_like(model: nn.Module) -> nn.Module:
    torch.manual_seed(0)
    with torch.no_grad():
        model.bn.weight.uniform_(0.5, 1.5)
        model.bn.bias.uniform_(-0.2, 0.2)
        model.bn.running_mean.uniform_(-0.3, 0.3)
        model.bn.running_var.uniform_(0.5, 2.0)
    return model


def _traced(model: nn.Module) -> TracedModel:
    return TracedModel.create(fx.symbolic_trace(model), (1, 3, 16, 16))


def _low_rank_(module: nn.Module, rank: int):
    """Make *module*'s weight exactly rank *rank*, as trained layers often nearly are."""
    rows = module.weight.shape[0]
    cols = module.weight[0].numel()
    with torch.no_grad():
        w = torch.randn(rows, rank) @ torch.randn(rank, cols) / cols
        module.weight.copy_(w.reshape(module.weight.shape))


@pytest.mark.parametrize("layer", ["stem", "block", "hidden", "head"])
@pytest.mark.parametrize("mode", ["eval", "train"])
def test_full_rank_decomposition_preserves_output(layer, mode):
    model = _trained_like(ConvNet())
    traced = _traced(model)
    x = torch.randn(4, 3, 16, 16)
    getattr(traced.gm, mode)()
    with torch.no_grad():
        before = traced.gm(x)
    full = min(traced.gm.get_submodule(layer).weight.reshape(
        traced.gm.get_submodule(layer).weight.shape[0], -1).shape)

    LowRankFactorize([layer, full]).execute(traced)

    getattr(traced.gm, mode)()
    with torch.no_grad():
        after = traced.gm(x)
    assert torch.allclose(before, after, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("layer", ["block", "hidden"])
def test_decomposition_of_low_rank_layer_is_exact_and_smaller(layer):
    model = _trained_like(ConvNet()).eval()
    _low_rank_(getattr(model, layer), 4)
    traced = _traced(model)
    x = torch.randn(4, 3, 16, 16)
    with torch.no_grad():
        before = traced.gm(x)
    params_before = traced.param_count()

    LowRankFactorize([layer, 4]).execute(traced)

    with torch.no_grad():
        after = traced.gm(x)
    assert torch.allclose(before, after, atol=1e-5, rtol=1e-4)
    assert traced.param_count() < params_before


def test_truncation_error_matches_discarded_spectrum():
    torch.manual_seed(1)
    layer = nn.Linear(40, 30)
    rank = 10
    first, second = factorize_module(layer, rank)
    w_approx = second.weight @ first.weight
    sv = singular_values(layer)
    expected = float(sv[rank:].pow(2).sum().sqrt())
    assert float((layer.weight - w_approx).detach().norm()) == pytest.approx(expected, rel=1e-4)
    assert torch.equal(second.bias, layer.bias)
    assert first.bias is None


def test_conv_decomposition_keeps_geometry():
    conv = nn.Conv2d(8, 16, 5, stride=2, padding=2, dilation=1)
    first, second = factorize_module(conv, 3)
    assert (first.in_channels, first.out_channels) == (8, 3)
    assert first.kernel_size == (5, 5) and first.stride == (2, 2) and first.padding == (2, 2)
    assert (second.in_channels, second.out_channels, second.kernel_size) == (3, 16, (1, 1))
    x = torch.randn(2, 8, 17, 17)
    assert second(first(x)).shape == conv(x).shape


def test_grouped_conv_is_rejected():
    with pytest.raises(TypeError):
        factorize_module(nn.Conv2d(8, 8, 3, groups=2), 2)


def test_rank_for_energy():
    sv = torch.tensor([3.0, 2.0, 1.0, 0.0])  # squared: 9, 4, 1 -> total 14
    assert rank_for_energy(sv, 0.6) == 1
    assert rank_for_energy(sv, 0.9) == 2
    assert rank_for_energy(sv, 1.0) == 3
    assert rank_for_energy(torch.zeros(3), 0.9) == 1


def test_candidates_only_when_they_save_parameters():
    model = ConvNet()
    _low_rank_(model.block, 2)
    traced = _traced(model)

    actions = LowRankFactorize.generate_all_actions(traced)

    targets = {a.params[0] for a in actions}
    assert "block" in targets
    for action in actions:
        assert 1 <= action.params[1]
    # A random 3->32 stem has no rank that saves 20% of its weights.
    assert "stem" not in targets


def test_lowrank_layers_stay_editable():
    """After the split, the bottleneck is a normal Linear that other actions can resize."""
    model = ConvNet()
    _low_rank_(model.hidden, 3)
    traced = _traced(model)
    LowRankFactorize(["hidden", 3]).execute(traced)

    assert isinstance(traced.gm.hidden, nn.Linear) and traced.gm.hidden.out_features == 3
    actions = generate_all_actions(traced, RunningConfig(generations=1, epochs=1))
    assert any(a.params and a.params[0] == "hidden" for a in actions)
    out = traced.gm(torch.randn(2, 3, 16, 16))
    assert out.shape == (2, 10)


def test_registry_flag_controls_decompose_candidates():
    model = ConvNet()
    _low_rank_(model.block, 2)
    traced = _traced(model)
    on = RunningConfig(generations=1, epochs=1)
    off = RunningConfig(generations=1, epochs=1)
    off.update_shrink_actions(False)

    assert any(isinstance(a, LowRankFactorize) for a in generate_all_actions(traced, on))
    assert not any(isinstance(a, LowRankFactorize) for a in generate_all_actions(traced, off))
