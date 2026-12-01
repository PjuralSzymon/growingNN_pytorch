"""Unit tests for ``growingnn.actions.low_rank_factorize`` (layer split into two smaller layers)."""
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
    decompose,
    factorization_targets,
    find_target,
)
from growingnn.actions.registry import generate_all_actions
from growingnn.actions.utils.factor_finder import keep_fraction, measure_layers
from growingnn.core import config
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
    assert find_target(traced.gm, layer).second_id.startswith(f"{layer}_lowrank")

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
    weight = torch.randn(30, 40, dtype=torch.float64)
    bias = torch.randn(30, dtype=torch.float64)
    rank = 10
    first, second, second_bias = decompose(weight, bias, rank)
    sv = torch.linalg.svdvals(weight)
    expected = float(sv[rank:].pow(2).sum().sqrt())
    assert float((weight - second @ first).norm()) == pytest.approx(expected, rel=1e-6)
    assert torch.equal(second_bias, bias)
    # Balanced split: both factors carry the square root of the kept singular values.
    assert float(first.norm()) == pytest.approx(float(second.norm()), rel=1e-9)


def test_conv_decomposition_keeps_geometry():
    model = ConvNet()
    model.block = nn.Conv2d(32, 32, 5, stride=1, padding=4, dilation=2)
    traced = _traced(model)
    x = torch.randn(2, 3, 16, 16)
    LowRankFactorize(["block", 3]).execute(traced)
    first, second = traced.gm.block, traced.gm.get_submodule(find_target(traced.gm, "block").second_id)
    assert (first.in_channels, first.out_channels) == (32, 3)
    assert first.kernel_size == (5, 5) and first.padding == (4, 4) and first.dilation == (2, 2)
    assert (second.in_channels, second.out_channels, second.kernel_size) == (3, 32, (1, 1))
    assert traced.gm(x).shape == (2, 10)


def test_grouped_and_shared_layers_are_not_targets():
    class Shared(nn.Module):
        def __init__(self):
            super().__init__()
            self.grouped = nn.Conv2d(8, 8, 3, padding=1, groups=2)
            self.twice = nn.Linear(8, 8)
            self.head = nn.Linear(8, 2)

        def forward(self, x):
            x = self.grouped(x).mean((2, 3))
            return self.head(self.twice(self.twice(x)))

    gm = fx.symbolic_trace(Shared())
    assert [t.layer_id for t in factorization_targets(gm)] == ["head"]


def _kept_share(action: LowRankFactorize, model: nn.Module) -> float:
    trial = _traced(model)
    before = sum(p.numel() for p in trial.gm.get_submodule(action.params[0]).parameters())
    total_before = trial.param_count()
    action.execute(trial)
    return 1.0 - (total_before - trial.param_count()) / before


def _assert_keeps(action: LowRankFactorize, model: nn.Module, expected: float):
    """The pair keeps *expected* of the layer's parameters, less at most one rank (rounded down)."""
    rows, cols = find_target(fx.symbolic_trace(model), action.params[0]).shape
    step = (rows + cols) / (rows * cols + rows)
    assert expected - step <= _kept_share(action, model) <= expected + 1e-9


def test_without_a_measure_each_layer_keeps_the_middle_of_the_range():
    traced = _traced(ConvNet())
    actions = LowRankFactorize.generate_all_actions(traced)

    assert {a.params[0] for a in actions} == {"stem", "block", "hidden", "head"}
    assert all(len(a.params) == 2 for a in actions)  # [layer name, rank], like the other actions
    low, high = config.LOW_RANK_KEEP_RANGE
    for action in actions:
        _assert_keeps(action, ConvNet(), (low + high) / 2)


def test_factorizing_again_shrinks_the_pair_instead_of_stacking():
    model = _trained_like(ConvNet()).eval()
    _low_rank_(model.hidden, 3)
    traced = _traced(model)
    LowRankFactorize(["hidden", 8]).execute(traced)
    nodes_before = len(traced.gm.graph.nodes)
    target = find_target(traced.gm, "hidden")
    second_id = target.second_id
    assert second_id.startswith("hidden_lowrank")
    assert second_id not in [t.layer_id for t in factorization_targets(traced.gm)]
    x = torch.randn(4, 3, 16, 16)
    with torch.no_grad():
        before = traced.gm(x)

    LowRankFactorize(["hidden", 3]).execute(traced)

    assert len(traced.gm.graph.nodes) == nodes_before
    assert traced.gm.hidden.out_features == 3 and traced.gm.get_submodule(second_id).in_features == 3
    with torch.no_grad():
        assert torch.allclose(traced.gm(x), before, atol=1e-5, rtol=1e-4)  # the product had rank 3


def _sample(n=256):
    torch.manual_seed(4)
    return torch.randn(n, 3, 16, 16)


def test_measured_candidates_keep_less_of_an_emptier_layer_and_repeat_the_same():
    model = _trained_like(ConvNet()).eval()
    _low_rank_(model.hidden, 4)  # its outputs use 4 of 64 directions
    traced = _traced(model)
    usage = measure_layers(traced.gm, _sample())

    actions = LowRankFactorize.generate_all_actions(traced, usage=usage)

    assert actions and all(len(a.params) == 2 for a in actions)
    again = LowRankFactorize.generate_all_actions(traced, usage=measure_layers(traced.gm, _sample()))
    assert [str(a) for a in actions] == [str(a) for a in again]
    for action in actions:
        expected = keep_fraction(usage[action.params[0]], config.LOW_RANK_KEEP_RANGE)
        _assert_keeps(action, ConvNet(), expected)
    shares = {a.params[0]: _kept_share(a, ConvNet()) for a in actions}
    assert shares["hidden"] < shares["block"]


def test_listing_does_no_weight_math():
    """Like the other actions, listing only names a layer and a rank: a network whose weights
    are not finite still gets its candidates; the split happens in execute."""
    model = ConvNet()
    with torch.no_grad():
        model.block.weight.fill_(float("nan"))
    traced = _traced(model)

    actions = LowRankFactorize.generate_all_actions(traced, usage=measure_layers(traced.gm, _sample(32)))

    assert {a.params[0] for a in actions} == {"stem", "block", "hidden", "head"}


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


def test_candidates_must_remove_enough_of_the_whole_network():
    model = ConvNet()
    _low_rank_(model.block, 2)
    traced = _traced(model)
    assert LowRankFactorize.generate_all_actions(traced, min_model_saving=0.0)
    assert not LowRankFactorize.generate_all_actions(traced, min_model_saving=0.9)
