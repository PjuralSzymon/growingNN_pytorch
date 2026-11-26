"""Unit tests for measured action amounts (``growingnn.actions.utils.amount`` and its users)."""
import collections
import copy
import sys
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
from growingnn.actions.low_rank_factorize import LowRankFactorize
from growingnn.actions.registry import generate_all_actions
from growingnn.actions.utils.amount import (
    Calibration,
    LayerStatistics,
    grow_factor,
    layer_statistics,
    smallest_passing,
)
from growingnn.actions.utils.layer_resize import prune_layer_output
from growingnn.actions.widen_conv import WidenConv
from growingnn.core import config
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel


class Mlp(nn.Module):
    """in -> l1 -> BN -> ReLU -> (l2 + skip) -> ReLU -> head, so pruning l1 reaches a sum."""

    def __init__(self, width: int = 24):
        super().__init__()
        self.l1 = nn.Linear(12, width)
        self.bn = nn.BatchNorm1d(width)
        self.l2 = nn.Linear(width, width)
        self.head = nn.Linear(width, 3)

    def forward(self, x):
        h = torch.relu(self.bn(self.l1(x)))
        return self.head(torch.relu(h + self.l2(h)))


class Chain(nn.Module):
    def __init__(self, width: int = 32):
        super().__init__()
        self.l1 = nn.Linear(12, width)
        self.l2 = nn.Linear(width, width)
        self.head = nn.Linear(width, 3)

    def forward(self, x):
        return self.head(torch.relu(self.l2(torch.relu(self.l1(x)))))


class ConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.relu = nn.ReLU(inplace=True)
        self.block = nn.Conv2d(8, 8, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.hidden = nn.Linear(8, 16)
        self.head = nn.Linear(16, 3)

    def forward(self, x):
        x = self.relu(self.bn(self.stem(x)))
        x = x + self.block(x)
        x = self.relu(x)
        return self.head(torch.relu(self.hidden(self.pool(x).flatten(1))))


def _data(n: int = 256, features: int = 12):
    torch.manual_seed(0)
    x = torch.randn(n, features)
    return x, (x[:, 0] + x[:, 1] > 0).long() + (x[:, 2] > 1).long()


def _train(model: nn.Module, x, y, steps: int = 150) -> nn.Module:
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    return model.eval()


def _calibration(x, y) -> Calibration:
    return Calibration(x, y, nn.CrossEntropyLoss())


def test_smallest_passing_finds_the_threshold():
    assert smallest_passing(1, 100, lambda k: k >= 37) == 37
    assert smallest_passing(5, 5, lambda k: True) == 5
    assert smallest_passing(1, 10, lambda k: True) == 1


def test_calibration_from_config_needs_loader_and_criterion():
    x, y = _data(64)
    cfg = RunningConfig(generations=1, epochs=1, criterion=nn.CrossEntropyLoss())
    assert Calibration.from_config(cfg) is None
    loader = DataLoader(TensorDataset(x, y), batch_size=16)
    cfg.set_simulation_loaders(loader, loader)
    calibration = Calibration.from_config(cfg)
    assert len(calibration.inputs) == 64
    assert Calibration.from_config(cfg) is calibration  # cached per loader
    cfg.criterion = None
    assert Calibration.from_config(cfg) is None


def test_calibration_loss_keeps_training_mode():
    x, y = _data()
    gm = fx.symbolic_trace(Mlp()).train()
    loss = _calibration(x, y).loss(gm)
    assert gm.training and loss > 0


def test_layer_statistics_measures_every_layer_with_inplace_relu():
    torch.manual_seed(0)
    gm = fx.symbolic_trace(ConvNet())
    x = torch.randn(64, 3, 8, 8)
    y = torch.randint(0, 3, (64,))
    statistics = layer_statistics(gm, _calibration(x, y))
    assert set(statistics) == {"stem", "block", "hidden", "head"}
    for name, stats in statistics.items():
        assert stats.width == gm.get_submodule(name).weight.shape[0]
        assert len(stats.importance) == stats.width
        assert stats.pressure >= 0
    assert 0 < statistics["stem"].fullness <= 1
    # 64 samples for a 16-wide dense layer: enough; no parameter gradients are left behind.
    assert statistics["hidden"].fullness is not None
    assert all(p.grad is None for p in gm.parameters())


def test_fullness_is_low_for_a_layer_with_redundant_neurons():
    torch.manual_seed(0)
    model = Chain(width=32)
    with torch.no_grad():  # every neuron of l1 is a copy of one of four
        model.l1.weight.copy_(model.l1.weight[:4].repeat(8, 1))
        model.l1.bias.copy_(model.l1.bias[:4].repeat(8))
    x, y = _data()
    statistics = layer_statistics(fx.symbolic_trace(model), _calibration(x, y))
    assert statistics["l1"].fullness <= 4 / 32 + 1e-6
    assert statistics["l2"].fullness > statistics["l1"].fullness


def test_too_few_observations_give_no_fullness():
    x, y = _data(40)
    statistics = layer_statistics(fx.symbolic_trace(Chain(width=32)), _calibration(x, y))
    assert statistics["l1"].fullness is None


def test_grow_factor_formula():
    importance = torch.zeros(1)
    assert grow_factor(None) is None
    assert grow_factor(LayerStatistics(10, None, 1.0, importance)) is None
    assert grow_factor(LayerStatistics(10, 0.4, 1.0, importance)) == pytest.approx(1.0)
    assert grow_factor(LayerStatistics(10, 0.75, 1.0, importance)) == pytest.approx(1.5)
    assert grow_factor(LayerStatistics(10, 0.75, 0.5, importance)) == pytest.approx(1.25)
    assert grow_factor(LayerStatistics(10, 0.75, 3.0, importance)) == pytest.approx(1.5)
    assert grow_factor(LayerStatistics(10, 1.0, 1.0, importance)) == pytest.approx(config.GROW_MAX_FACTOR)


@pytest.mark.parametrize("mode", ["eval", "train"])
def test_prune_layer_output_equals_removing_the_neurons(mode):
    torch.manual_seed(0)
    model = Mlp(width=24)
    with torch.no_grad():
        model.bn.weight.uniform_(0.5, 1.5)
        model.bn.bias.uniform_(-0.2, 0.2)
        model.bn.running_mean.uniform_(-0.3, 0.3)
        model.bn.running_var.uniform_(0.5, 2.0)
    keep = [0, 2, 3, 7, 8, 11, 12, 15, 16, 20, 21, 23]
    removed = [i for i in range(24) if i not in keep]
    reference = copy.deepcopy(model)
    with torch.no_grad():  # a removed unit of the sum contributes nothing to its readers
        reference.l2.weight[:, removed] = 0
        reference.head.weight[:, removed] = 0
    gm = fx.symbolic_trace(model)
    x = torch.randn(16, 12)
    getattr(reference, mode)()
    with torch.no_grad():
        expected = reference(x)

    prune_layer_output(gm, "l1", keep)

    getattr(gm, mode)()
    with torch.no_grad():
        actual = gm(x)
    assert gm.l1.out_features == gm.l2.out_features == gm.head.in_features == 12
    assert torch.allclose(expected, actual, atol=1e-5)


def test_del_neurons_removes_dead_neurons_first_and_stays_within_tolerance():
    x, y = _data()
    torch.manual_seed(0)
    model = _train(Chain(width=32), x, y)
    dead = [1, 5, 9, 13, 17, 21, 25, 29]
    with torch.no_grad():
        model.l2.weight[dead] = 0
        model.l2.bias[dead] = -1.0
    traced = TracedModel.create(fx.symbolic_trace(model), (1, 12))
    calibration = _calibration(x, y)
    before = calibration.loss(traced.gm)
    statistics = layer_statistics(traced.gm, calibration)

    actions = DelNeurons.generate_all_actions(traced, calibration=calibration, statistics=statistics)

    per_layer = collections.Counter(a.params[0] for a in actions)
    assert per_layer and max(per_layer.values()) == 1
    # l1 reads the input, so it is not a hidden layer and gets no neuron action.
    action = next(a for a in actions if a.params[0] == "l2")
    assert not set(dead) & set(action.params[2])
    action.execute(traced)
    assert traced.gm.l2.out_features == traced.gm.head.in_features == len(action.params[2]) <= 24
    assert calibration.loss(traced.gm) <= before * (1 + config.SHRINK_LOSS_TOLERANCE) + 1e-6


def test_del_neurons_without_calibration_keeps_the_ratio_behaviour():
    traced = TracedModel.create(fx.symbolic_trace(Chain(width=32)), (1, 12))
    actions = DelNeurons.generate_all_actions(traced, ratio=0.5)
    assert actions and all(len(a.params) == 2 and a.params[1] == 0.5 for a in actions)
    actions[0].execute(traced)
    assert traced.gm(torch.randn(2, 12)).shape == (2, 3)


def test_low_rank_factorize_picks_the_rank_the_loss_allows():
    x, y = _data()
    torch.manual_seed(0)
    model = _train(Chain(width=32), x, y)
    with torch.no_grad():  # l2 only uses 3 directions
        u, s, vh = torch.linalg.svd(model.l2.weight)
        model.l2.weight.copy_((u[:, :3] * s[:3]) @ vh[:3])
    model = _train(model, x, y, steps=0)
    traced = TracedModel.create(fx.symbolic_trace(model), (1, 12))
    calibration = _calibration(x, y)
    before = calibration.loss(traced.gm)
    weights_before = {k: v.clone() for k, v in traced.gm.state_dict().items()}

    actions = LowRankFactorize.generate_all_actions(traced, calibration=calibration)

    assert all(torch.equal(v, traced.gm.state_dict()[k]) for k, v in weights_before.items())
    assert isinstance(traced.gm.l2, nn.Linear)  # the layer is restored after measuring
    per_layer = collections.Counter(a.params[0] for a in actions)
    assert max(per_layer.values()) == 1
    action = next(a for a in actions if a.params[0] == "l2")
    assert action.params[1] <= 3
    action.execute(traced)
    assert calibration.loss(traced.gm) <= before * (1 + config.SHRINK_LOSS_TOLERANCE) + 1e-6


def test_grow_actions_use_fullness():
    importance = torch.zeros(1)
    traced = TracedModel.create(fx.symbolic_trace(Chain(width=32)), (1, 12))
    roomy = {"l2": LayerStatistics(32, 0.3, 1.0, importance)}
    assert AddNeurons.generate_all_actions(traced, statistics=roomy) == []
    full = {"l2": LayerStatistics(32, 0.9, 1.0, importance)}
    actions = AddNeurons.generate_all_actions(traced, statistics=full)
    assert [a.params[0] for a in actions] == ["l2"]
    assert actions[0].params[1:] == [round(57 / 32, 3), 57]  # int(32 * 1.8) neurons, as an integer
    actions[0].execute(traced)
    assert traced.gm.l2.out_features == 57

    conv = TracedModel.create(fx.symbolic_trace(ConvNet()), (1, 3, 8, 8))
    widened = WidenConv.generate_all_actions(
        conv, statistics={"stem": LayerStatistics(8, 0.75, 1.0, importance),
                          "block": LayerStatistics(8, 0.2, 1.0, importance)})
    assert {a.params[0]: a.params[1] for a in widened} == {"stem": 12}
    capped = WidenConv.generate_all_actions(
        conv, max_channels=10, statistics={"stem": LayerStatistics(8, 0.75, 1.0, importance)})
    assert [a.params[1] for a in capped] == [10]  # grows up to the cap instead of being dropped
    # Without statistics: one width per ratio, as before.
    assert len(WidenConv.generate_all_actions(conv, ratios=(2, 4))) == 4


def test_registry_offers_one_amount_per_layer():
    x, y = _data(600)
    torch.manual_seed(0)
    model = _train(Chain(width=32), x, y)
    traced = TracedModel.create(fx.symbolic_trace(model), (1, 12))
    cfg = RunningConfig(generations=1, epochs=1, criterion=nn.CrossEntropyLoss())
    plain = generate_all_actions(traced, cfg)
    loader = DataLoader(TensorDataset(x, y), batch_size=64)
    cfg.set_simulation_loaders(loader, loader)
    measured = generate_all_actions(traced, cfg)

    for actions in (plain, measured):
        counts = collections.Counter(
            (type(a).__name__, a.params[0]) for a in actions
            if isinstance(a, (AddNeurons, DelNeurons, WidenConv, LowRankFactorize)))
        assert counts and max(counts.values()) == 1
    assert any(isinstance(a, DelNeurons) and len(a.params) == 3 for a in measured)
    assert all(len(a.params) == 2 for a in plain if isinstance(a, DelNeurons))


def test_small_batch_does_not_pick_shrink_amounts():
    x, y = _data(config.AMOUNT_MIN_CALIBRATION_SAMPLES - 1)
    torch.manual_seed(0)
    traced = TracedModel.create(fx.symbolic_trace(_train(Chain(width=32), x, y)), (1, 12))
    cfg = RunningConfig(generations=1, epochs=1, criterion=nn.CrossEntropyLoss())
    loader = DataLoader(TensorDataset(x, y), batch_size=64)
    cfg.set_simulation_loaders(loader, loader)

    actions = generate_all_actions(traced, cfg)

    assert not Calibration.from_config(cfg).enough_to_measure_cuts()
    assert all(len(a.params) == 2 for a in actions if isinstance(a, DelNeurons))


def test_calibration_prefers_the_calibration_loader():
    x, y = _data(64)
    big_x, big_y = _data(700)
    cfg = RunningConfig(generations=1, epochs=1, criterion=nn.CrossEntropyLoss())
    small = DataLoader(TensorDataset(x, y), batch_size=16)
    cfg.set_simulation_loaders(small, small)
    cfg.set_calibration_loader(DataLoader(TensorDataset(big_x, big_y), batch_size=100))
    calibration = Calibration.from_config(cfg)
    assert len(calibration.inputs) == 700 and calibration.enough_to_measure_cuts()


@pytest.mark.parametrize("mode", ["eval", "train"])
def test_add_neurons_keeps_the_network_function(mode):
    torch.manual_seed(0)
    model = Mlp(width=24)
    with torch.no_grad():
        model.bn.weight.uniform_(0.5, 1.5)
        model.bn.bias.uniform_(-0.2, 0.2)
        model.bn.running_mean.uniform_(-0.3, 0.3)
        model.bn.running_var.uniform_(0.5, 2.0)
    traced = TracedModel.create(fx.symbolic_trace(model), (1, 12))
    x = torch.randn(16, 12)
    getattr(traced.gm, mode)()
    with torch.no_grad():
        before = traced.gm(x)
    old_l2 = traced.gm.l2.weight.detach().clone()

    AddNeurons(["l2", 1.5]).execute(traced)

    getattr(traced.gm, mode)()
    with torch.no_grad():
        after = traced.gm(x)
    assert traced.gm.l2.out_features == 36
    assert torch.allclose(before, after, atol=1e-5)
    # Old neurons are untouched, new ones start random with zero weights where they are read.
    assert torch.equal(traced.gm.l2.weight[:24, :24], old_l2)
    assert traced.gm.l2.weight[24:, :24].abs().sum() > 0
    assert traced.gm.head.weight[:, 24:].abs().sum() == 0


def test_add_neurons_grows_up_to_the_matrix_limit_and_never_silently_skips():
    importance = torch.zeros(1)

    class Wide(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(8, 5000)
            self.l2 = nn.Linear(5000, 150)
            self.head = nn.Linear(150, 3)

        def forward(self, x):
            return self.head(torch.relu(self.l2(torch.relu(self.l1(x)))))

    traced = TracedModel.create(fx.symbolic_trace(Wide()), (1, 8))
    limit = config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE // 5000  # 200 neurons
    actions = AddNeurons.generate_all_actions(traced, statistics={"l2": LayerStatistics(150, 1.0, 1.0, importance)})
    assert [a.params[2] for a in actions if a.params[0] == "l2"] == [limit]
    with pytest.raises(RuntimeError, match="did not grow"):
        AddNeurons(["l2", 2.0]).execute(traced)


def test_del_neurons_description_names_the_kept_neurons():
    first = str(DelNeurons(["l2", 0.5, [0, 1, 2, 3]]))
    assert first == str(DelNeurons(["l2", 0.5, [0, 1, 2, 3]]))
    assert first != str(DelNeurons(["l2", 0.5, [0, 1, 2, 4]]))
    assert "keep 4 neurons" in first
