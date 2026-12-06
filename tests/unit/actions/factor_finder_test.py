"""Unit tests for ``growingnn.actions.utils.factor_finder``: one size per layer, inside a range, fast."""
import sys
import time
from pathlib import Path

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from growingnn.actions.add_neurons import AddNeurons
from growingnn.actions.delete_neurons import DelNeurons
from growingnn.actions.low_rank_factorize import LowRankFactorize, find_target, valid_keep_range
from growingnn.actions.registry import generate_all_actions
from growingnn.actions.utils.factor_finder import (
    grow_factor,
    in_range,
    keep_fraction,
    measure_layers,
    ratio_for_width,
    sample_inputs,
    scaled_width,
    usage_of,
    valid_range,
)
from growingnn.actions.utils.layer_resize import (
    _within_linear_matrix_limit,
    largest_linear_output,
    resize_layer_output,
)
from growingnn.actions.widen_conv import WidenConv
from growingnn.core import config
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel


class Net(nn.Module):
    """Conv -> BN -> ReLU -> conv -> pool -> two hidden linears -> classifier."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.conv2 = nn.Conv2d(16, 16, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.full = nn.Linear(16, 16)
        self.narrow = nn.Linear(16, 64)
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.conv2(x))
        x = self.pool(x).flatten(1)
        x = torch.relu(self.full(x))
        return self.head(torch.relu(self.narrow(x)))


def _net() -> Net:
    torch.manual_seed(0)
    model = Net()
    with torch.no_grad():
        # 'narrow' uses 4 of its 64 output directions; 'full' uses nearly all of its 16.
        model.narrow.weight.copy_(torch.randn(64, 4) @ torch.randn(4, 16) / 16)
    return model.eval()


def _traced(model: nn.Module) -> TracedModel:
    return TracedModel.create(fx.symbolic_trace(model), (1, 3, 8, 8))


def _sample(n=256) -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randn(n, 3, 8, 8)


# ----------------------------------------------------------------------------- size from a value


def test_sizes_never_leave_the_range():
    for usage in (None, -1.0, 0.0, 0.3, 1.0, 5.0):
        assert 1.1 <= grow_factor(usage, (1.1, 2.0)) <= 2.0
        assert 0.1 <= keep_fraction(usage, (0.1, 0.9)) <= 0.9
    assert in_range(0.5, (2.0, 4.0)) == 3.0
    with pytest.raises(ValueError):
        in_range(0.5, (4.0, 2.0))


def test_fuller_layers_grow_more_and_keep_more():
    assert grow_factor(0.0, (2.0, 4.0)) == 2.0
    assert grow_factor(1.0, (2.0, 4.0)) == 4.0
    assert grow_factor(0.2, (2.0, 4.0)) < grow_factor(0.8, (2.0, 4.0))
    assert keep_fraction(0.0, (0.1, 0.9)) == pytest.approx(0.1)
    assert keep_fraction(1.0, (0.1, 0.9)) == pytest.approx(0.9)
    assert keep_fraction(0.2, (0.1, 0.9)) < keep_fraction(0.8, (0.1, 0.9))


def test_without_a_measure_the_size_is_the_middle_of_the_range():
    assert grow_factor(None, (2.0, 4.0)) == 3.0
    assert keep_fraction(None, (0.1, 0.9)) == pytest.approx(0.5)


# ----------------------------------------------------------------------------- measuring


def _moments(rows: torch.Tensor):
    rows = rows.double()
    return rows.mean(0), rows.T @ rows / len(rows)


def test_usage_is_the_share_of_directions_the_outputs_use():
    torch.manual_seed(2)
    independent = torch.randn(4000, 10)
    assert usage_of(*_moments(independent)) == 1.0
    three = torch.randn(4000, 3) @ torch.randn(3, 10)
    assert usage_of(*_moments(three)) == pytest.approx(0.3)
    # Standardized: one loud output does not hide the others.
    scaled = independent * torch.tensor([1000.0] + [1.0] * 9)
    assert usage_of(*_moments(scaled)) == 1.0
    # Outputs that never vary count as unused.
    dead = torch.cat([torch.randn(4000, 5), torch.zeros(4000, 5)], 1)
    assert usage_of(*_moments(dead)) == pytest.approx(0.5)
    assert usage_of(*_moments(torch.zeros(10, 4))) == 0.0


def test_measure_layers_runs_the_model_once_and_leaves_it_unchanged():
    model = _net().train()
    gm = fx.symbolic_trace(model)
    state = {k: v.clone() for k, v in gm.state_dict().items()}
    calls = []
    gm.register_forward_pre_hook(lambda _m, args: calls.append(len(args[0])))

    usage = measure_layers(gm, _sample(300))

    assert sum(calls) == 300  # one pass over the sample, in chunks
    assert gm.training
    assert all(torch.equal(state[k], v) for k, v in gm.state_dict().items())
    assert set(usage) == {"conv1", "conv2", "full", "narrow", "head"}
    assert usage["narrow"] == pytest.approx(4 / 64)
    assert usage["full"] > 0.5


def test_convolutions_are_sampled_at_a_few_positions():
    gm = fx.symbolic_trace(_net())

    sampled = measure_layers(gm, _sample(64), positions=4)
    exact = measure_layers(gm, _sample(64), positions=10_000)

    # Same usage up to sampling.
    for name in ("conv1", "conv2"):
        assert abs(sampled[name] - exact[name]) <= 0.25


def test_measures_repeat_exactly():
    gm = fx.symbolic_trace(_net())
    assert measure_layers(gm, _sample()) == measure_layers(gm, _sample())


def test_a_layer_with_non_finite_outputs_gets_no_measurement():
    """Its actions then take the middle of their range instead of treating the layer as unused."""
    model = _net()
    with torch.no_grad():
        model.conv2.weight.fill_(float("nan"))

    usage = measure_layers(fx.symbolic_trace(model), _sample(64))

    assert set(usage) == {"conv1"} and 0.0 < usage["conv1"] <= 1.0


def test_sample_inputs_takes_the_training_loader_and_is_cached():
    cfg = RunningConfig(generations=1, epochs=1)
    assert sample_inputs(cfg) is None
    data = TensorDataset(torch.randn(1000, 3, 8, 8), torch.zeros(1000, dtype=torch.long))
    small = TensorDataset(torch.randn(32, 3, 8, 8), torch.zeros(32, dtype=torch.long))
    cfg.set_simulation_loaders(DataLoader(small, batch_size=16), DataLoader(small, batch_size=16))
    assert len(sample_inputs(cfg)) == 32
    cfg.set_calibration_loader(DataLoader(data, batch_size=100))
    sample = sample_inputs(cfg)
    assert len(sample) == config.FACTOR_FINDER_SAMPLES
    assert sample_inputs(cfg) is sample


# ----------------------------------------------------------------------------- the actions


def test_each_action_offers_one_size_per_layer_inside_its_range():
    traced = _traced(_net())
    usage = measure_layers(traced.gm, _sample())

    add = AddNeurons.generate_all_actions(traced, usage=usage)
    delete = DelNeurons.generate_all_actions(traced, usage=usage)
    widen = WidenConv.generate_all_actions(traced, usage=usage)
    low_rank = LowRankFactorize.generate_all_actions(traced, usage=usage)

    for actions in (add, delete, widen, low_rank):
        names = [a.params[0] for a in actions]
        assert len(names) == len(set(names))
    add_ratio = {a.params[0]: a.params[1] for a in add}
    keep_ratio = {a.params[0]: a.params[1] for a in delete}
    assert set(add_ratio) == set(keep_ratio) == {"full", "narrow"}
    low, high = config.ADD_NEURONS_FACTOR_RANGE
    assert all(low <= r <= high for r in add_ratio.values())
    low, high = config.DEL_NEURONS_KEEP_RANGE
    assert all(low <= r <= high for r in keep_ratio.values())
    # The emptier layer grows less and keeps less.
    assert add_ratio["narrow"] < add_ratio["full"]
    assert keep_ratio["narrow"] < keep_ratio["full"]
    low, high = config.WIDEN_CONV_FACTOR_RANGE
    for action in widen:
        assert low * 16 <= action.params[1] <= high * 16


def test_an_explicit_ratio_still_works_as_before():
    traced = _traced(_net())
    assert {a.params[1] for a in AddNeurons.generate_all_actions(traced, ratio=1.5)} == {1.5}
    assert {a.params[1] for a in DelNeurons.generate_all_actions(traced, ratio=0.9)} == {0.9}
    assert sorted(a.params[1] for a in WidenConv.generate_all_actions(traced, ratios=(2, 4))) == [32, 32, 64, 64]


# ----------------------------------------------------------------------------- valid range per layer


class Mlp(nn.Module):
    """Linear(8 -> 12) -> ReLU -> Linear(12 -> hidden) -> ReLU -> Linear(hidden -> 10)."""

    def __init__(self, hidden: int):
        super().__init__()
        self.first = nn.Linear(8, 12)
        self.hidden = nn.Linear(12, hidden)
        self.head = nn.Linear(hidden, 10)

    def forward(self, x):
        return self.head(torch.relu(self.hidden(torch.relu(self.first(x)))))


def _mlp(hidden: int) -> TracedModel:
    torch.manual_seed(0)
    return TracedModel.create(fx.symbolic_trace(Mlp(hidden)), (1, 8))


def test_valid_range_is_the_allowed_part_of_the_configured_range():
    assert valid_range((2.0, 4.0), 1.01, 2.5) == (2.0, 2.5)      # the limit cuts the top
    assert valid_range((0.1, 0.9), 0.25, 0.99) == (0.25, 0.9)    # the limit raises the bottom
    assert valid_range((2.0, 4.0), 1.01, 8.0) == (2.0, 4.0)      # no limit inside the range
    assert valid_range((2.0, 4.0), 1.01, 2.0) == (2.0, 2.0)      # a single allowed size
    assert valid_range((2.0, 4.0), 1.01, 1.5) is None            # nothing of the range is allowed


def test_a_ratio_always_gives_back_the_chosen_width():
    for old in range(1, 300):
        for new in range(1, 2 * old + 2):
            assert int(old * ratio_for_width(old, new)) == new
            assert scaled_width(old, new / old) == new


def test_del_neurons_keeps_at_least_the_minimum_width_instead_of_dropping_the_layer():
    """A little-used 30-neuron layer: the configured low end (0.1 -> 3 neurons) is not allowed, so
    the range starts at 5 neurons and the layer still gets a candidate."""
    traced = _mlp(30)
    minimum = config.MINIMUM_MATRIX_SIZE_FOR_NEURONS_REMOVAL
    low, high = DelNeurons.valid_keep_range(traced.gm.hidden)
    assert low == pytest.approx(minimum / 30) and high == config.DEL_NEURONS_KEEP_RANGE[1]

    for usage, expected in ((0.0, minimum), (1.0, 27)):
        trial = _mlp(30)
        (action,) = DelNeurons.generate_all_actions(trial, usage={"hidden": usage})
        action.execute(trial)
        assert trial.gm.hidden.out_features == expected
    mid = _mlp(30)
    (action,) = DelNeurons.generate_all_actions(mid, usage={"hidden": 0.5})
    action.execute(mid)
    assert minimum < mid.gm.hidden.out_features < 27


def test_del_neurons_offers_nothing_only_when_no_size_is_allowed():
    assert DelNeurons.valid_keep_range(_mlp(5).gm.hidden) is None  # cannot go below 5 neurons
    assert DelNeurons.generate_all_actions(_mlp(5), usage={"hidden": 0.0}) == []
    # 6 neurons: exactly one allowed size (5), whatever the usage.
    for usage in (0.0, 0.5, 1.0):
        trial = _mlp(6)
        (action,) = DelNeurons.generate_all_actions(trial, usage={"hidden": usage})
        action.execute(trial)
        assert trial.gm.hidden.out_features == 5


def test_add_neurons_stops_at_the_weight_matrix_limit_instead_of_dropping_the_layer(monkeypatch):
    """Limit 900 weights: a 20-neuron layer may grow to 30 at most, so the range is (1.1, 1.5)."""
    monkeypatch.setattr(config, "MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE", 900)
    traced = _mlp(20)
    assert largest_linear_output(traced.gm.hidden) == 30
    assert AddNeurons.valid_factor_range(traced.gm.hidden) == (1.1, 1.5)

    for usage, expected in ((0.0, 22), (1.0, 30), (None, 26)):
        trial = _mlp(20)
        (action,) = AddNeurons.generate_all_actions(trial, usage={} if usage is None else {"hidden": usage})
        action.execute(trial)
        assert trial.gm.hidden.out_features == expected

    # 28 neurons: x1.1 already passes the limit of 30, so no part of the range is allowed.
    assert AddNeurons.valid_factor_range(_mlp(28).gm.hidden) is None
    assert AddNeurons.generate_all_actions(_mlp(28), usage={"hidden": 1.0}) == []


def test_add_neurons_always_adds_at_least_one_neuron():
    """6 neurons x1.1 rounds down to 6: the range starts at 7 neurons instead."""
    trial = _mlp(6)
    (action,) = AddNeurons.generate_all_actions(trial, usage={"hidden": 0.0})
    action.execute(trial)
    assert trial.gm.hidden.out_features == 7


def test_largest_linear_output_matches_the_existing_limit_check(monkeypatch):
    for limit, in_features, out_features in ((900, 8, 20), (1_000_000, 4096, 200), (1_000_000, 16, 64)):
        monkeypatch.setattr(config, "MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE", limit)
        layer = nn.Linear(in_features, out_features)
        largest = largest_linear_output(layer)
        assert _within_linear_matrix_limit(layer, largest)
        assert not _within_linear_matrix_limit(layer, largest + 1)


def test_widen_conv_uses_the_part_of_the_range_under_the_channel_limit():
    """16 channels, limit 40: the range (2, 4) becomes (2, 2.5), so widths run from 32 to 40."""
    traced = _traced(_net())
    assert WidenConv.valid_factor_range(traced.gm.conv1, max_channels=40) == (2.0, 2.5)
    for usage, width in ((0.0, 32), (0.5, 36), (1.0, 40)):
        both = {name: usage for name in ("conv1", "conv2")}
        assert {a.params[1] for a in WidenConv.generate_all_actions(traced, usage=both, max_channels=40)} == {width}
    # Limit 32: only x2 is allowed. Limit 31: nothing of the range is.
    full = {name: 1.0 for name in ("conv1", "conv2")}
    assert {a.params[1] for a in WidenConv.generate_all_actions(traced, usage=full, max_channels=32)} == {32}
    assert WidenConv.generate_all_actions(traced, usage=full, max_channels=31) == []


def test_low_rank_keeps_at_least_rank_one_instead_of_dropping_a_small_layer():
    """Linear(12 -> 6), 78 parameters: rank 1 keeps 24 of them (31%). A little-used layer would get
    25%, which is below rank 1; the range starts at 31% instead."""
    traced = _mlp(6)
    target = find_target(traced.gm, "hidden")
    low, high = valid_keep_range(target)
    assert low == pytest.approx(24 / 78) and high == config.LOW_RANK_KEEP_RANGE[1]
    usage = measure_layers(traced.gm, torch.zeros(16, 8))  # constant input: usage 0
    assert usage["hidden"] == 0.0

    actions = LowRankFactorize.generate_all_actions(traced, usage=usage, min_model_saving=0.0)

    assert [a.params[1] for a in actions if a.params[0] == "hidden"] == [1]


def test_add_neurons_still_rescales_the_old_weights():
    """Only the ratio is chosen differently: the weights are those of `resize_layer_output`."""
    traced = _traced(_net())
    action = next(a for a in AddNeurons.generate_all_actions(traced, usage={"full": 0.7})
                  if a.params[0] == "full")
    reference = fx.symbolic_trace(_net())
    torch.manual_seed(5)
    resize_layer_output(reference, "full", int(16 * action.params[1]))

    torch.manual_seed(5)
    action.execute(traced)

    for name, param in reference.state_dict().items():
        assert torch.equal(traced.gm.state_dict()[name], param), name


# ----------------------------------------------------------------------------- registry: fast


def _config(n=512) -> RunningConfig:
    cfg = RunningConfig(generations=1, epochs=1, criterion=nn.CrossEntropyLoss())
    data = TensorDataset(torch.randn(n, 3, 8, 8), torch.randint(0, 10, (n,)))
    cfg.set_simulation_loaders(DataLoader(data, batch_size=64), DataLoader(data, batch_size=64))
    cfg.set_calibration_loader(DataLoader(data, batch_size=64))
    return cfg


def test_listing_candidates_runs_the_model_over_the_sample_once():
    traced = _traced(_net())
    cfg = _config()
    generate_all_actions(traced, cfg)  # builds the cached sample
    seen = []
    handle = traced.gm.register_forward_pre_hook(lambda _m, args: seen.append(len(args[0])))
    try:
        generate_all_actions(traced, cfg)
    finally:
        handle.remove()
    # The probe runs of the actions' shape checks use a single example; the sample runs once.
    assert sum(n for n in seen if n > 1) == config.FACTOR_FINDER_SAMPLES


def test_listing_candidates_stays_fast():
    traced = _traced(_net())
    cfg = _config()
    generate_all_actions(traced, cfg)
    without = RunningConfig(generations=1, epochs=1)

    def best_of(runs, fn):
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            fn()
            times.append(time.perf_counter() - start)
        return min(times)

    measured = best_of(5, lambda: generate_all_actions(traced, cfg))
    unmeasured = best_of(5, lambda: generate_all_actions(traced, without))
    # Measuring adds one pass over 512 small images and a few tiny eigendecompositions.
    assert measured - unmeasured < 0.25, (measured, unmeasured)


def test_listing_candidates_is_deterministic():
    traced = _traced(_net())
    cfg = _config()
    first = [str(a) for a in generate_all_actions(traced, cfg) if not isinstance(a, WidenConv)]
    second = [str(a) for a in generate_all_actions(traced, cfg) if not isinstance(a, WidenConv)]
    assert first == second
