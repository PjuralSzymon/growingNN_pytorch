"""Unit tests for ``growingnn.actions.add_neurons``: grow the width a layer produces."""

import copy
import sys
from pathlib import Path

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import growingnn.actions.add_neurons as add_neurons_module
from growingnn.actions.add_neurons import AddNeurons
from growingnn.core import config
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel
from tests.model_factory import ModelFactory


class LinearConvAdd(nn.Module):
    """A convolution and a linear layer whose outputs meet in a sum."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 10, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.linear_hidden = nn.Linear(10, 10)
        self.fc = nn.Linear(10, 5)

    def forward(self, x):
        conv_out = self.pool(self.conv(x)).flatten(1)
        lin_out = self.linear_hidden(conv_out)
        return self.fc(lin_out + conv_out)


class HomeMadeDense(nn.Module):
    """A dense layer written with a matrix product instead of nn.Linear."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_out, n_in) * 0.3)
        self.b = nn.Parameter(torch.zeros(n_out))

    def forward(self, x):
        return x @ self.w.T + self.b


class HomeMadeMlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = HomeMadeDense(8, 16)
        self.second = HomeMadeDense(16, 3)

    def forward(self, x):
        return self.second(torch.tanh(self.first(x)))


class TimeSeriesConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv1d(4, 16, 3, padding=1)
        self.c2 = nn.Conv1d(16, 16, 3, padding=1)
        self.head = nn.Linear(16, 3)

    def forward(self, x):
        x = torch.relu(self.c2(torch.relu(self.c1(x))))
        return self.head(x.mean(dim=-1))


class SequenceMlp(nn.Module):
    """Linear layers on (batch, length, features), as in a transformer block."""

    def __init__(self):
        super().__init__()
        self.up = nn.Linear(8, 32)
        self.down = nn.Linear(32, 8)
        self.norm = nn.LayerNorm(8)

    def forward(self, x):
        return self.norm(x + self.down(torch.relu(self.up(x))))


def _grow_and_check_the_network_still_runs(model, input_shape, layer_id):
    """Grow *layer_id* by 1.5: the network still gives finite outputs of the same shape and has
    more parameters. The copies differ a little, so values are not compared."""
    torch.manual_seed(0)
    traced = TracedModel.create(model, input_shape)
    traced.gm.eval()
    x = torch.randn(4, *input_shape[1:])
    with torch.no_grad():
        before = traced.gm(x)
    parameters = traced.param_count()
    AddNeurons([layer_id, 1.5]).execute(traced)
    with torch.no_grad():
        after = traced.gm(x)
    assert after.shape == before.shape
    assert torch.isfinite(after).all()
    assert traced.param_count() > parameters
    return traced


def test_add_neurons_execute_grows_hidden_layer_and_its_reader():
    gm = fx.symbolic_trace(ModelFactory.simple_chain_3(neurons=10))

    AddNeurons(["l2", 1.5]).execute(TracedModel.create(gm, (1, 4)))

    assert gm.l2.out_features == 15
    assert gm.l3.in_features == 15
    assert gm(torch.randn(2, 4)).shape == (2, 10)


def test_ratio_that_keeps_the_width_offers_nothing():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))

    assert AddNeurons.generate_all_actions(traced, ratio=1.0) == []


def test_generate_actions_skips_layer_when_matrix_limit_exceeded(monkeypatch):
    monkeypatch.setattr(config, "MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE", 1_000_000)
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=1000), (1, 4))

    actions = AddNeurons.generate_all_actions(traced)

    assert all(action.params[0] != "l2" for action in actions)


def test_only_linear_layers_are_offered_even_when_a_convolution_shares_the_width():
    """Convolutions grow through WidenConv; AddNeurons is offered on layers whose weight is a matrix."""
    traced = TracedModel.create(LinearConvAdd(), (1, 3, 8, 8))

    layers = [action.params[0] for action in AddNeurons.generate_all_actions(traced)]

    assert layers == ["linear_hidden"]


@pytest.mark.parametrize("layer_id", ["conv", "linear_hidden"])
def test_growing_either_producer_of_a_sum_grows_both(layer_id):
    traced = _grow_and_check_the_network_still_runs(LinearConvAdd(), (1, 3, 8, 8), layer_id)

    assert traced.gm.linear_hidden.out_features == 15
    assert traced.gm.conv.out_channels == 15
    assert traced.gm.linear_hidden.in_features == 15
    assert traced.gm.fc.in_features == 15


def test_grow_residual_branch_updates_skip_and_fork_inputs():
    traced = _grow_and_check_the_network_still_runs(ModelFactory.complex_residual_many_widths(), (1, 4), "r4_b")

    assert traced.gm.r4_b.out_features == 16
    assert traced.gm.merge.out_features == 16
    assert traced.gm.r4_a.in_features == 16
    assert traced.gm.head.in_features == 16


@pytest.mark.parametrize("ratio", [1.1, 1.5, 2.0, 3.0])
@pytest.mark.parametrize("model, input_shape, layer_id", [
    (ModelFactory.simple_chain_3(neurons=10), (1, 4), "l2"), (LinearConvAdd(), (1, 3, 8, 8), "linear_hidden"),
    (HomeMadeMlp(), (1, 8), "first"), (TimeSeriesConv(), (1, 4, 32), "c1"), (SequenceMlp(), (1, 6, 8), "up"),
    (ModelFactory.complex_residual_many_widths(), (1, 4), "r4_b"),
])
def test_exact_copies_do_not_change_the_answers(model, input_shape, layer_id, ratio):
    traced = TracedModel.create(copy.deepcopy(model), input_shape)
    inputs = torch.randn(8, *input_shape[1:])
    with torch.no_grad():
        before = traced.gm(inputs)

    AddNeurons([layer_id, ratio, 0.0]).execute(traced)

    with torch.no_grad():
        torch.testing.assert_close(traced.gm(inputs), before, rtol=1e-4, atol=1e-5)


def test_new_neurons_are_different_copies_that_learn():
    """
    15 neurons from 10: half of the old ones get a second copy. The two copies of a neuron move away from
    it in opposite directions by a tenth of its length, the others keep their weights, and every new
    weight gets a gradient.
    """
    # Arrange
    model = ModelFactory.simple_chain_3(neurons=10)
    old_rows, old_bias, old_columns = (model.l2.weight.detach().clone(), model.l2.bias.detach().clone(), model.l3.weight.detach().clone())
    traced = TracedModel.create(model, (1, 4))

    # Act
    AddNeurons(["l2", 1.5, 0.1, 7]).execute(traced)
    traced.gm(torch.randn(4, 4)).square().mean().backward()

    # Assert
    rows, columns = traced.gm.l2.weight.detach(), traced.gm.l3.weight.detach()
    copied_from = torch.cdist(rows, old_rows).argmin(1)
    copies = torch.bincount(copied_from, minlength=10)
    assert sorted(copies.tolist()) == [1] * 5 + [2] * 5
    distances = (rows - old_rows[copied_from]).norm(dim=1) / old_rows[copied_from].norm(dim=1)
    torch.testing.assert_close(distances, 0.1 * (copies[copied_from] == 2).float())
    sums = torch.zeros_like(old_rows).index_add_(0, copied_from, rows)
    torch.testing.assert_close(sums / copies[:, None], old_rows)
    torch.testing.assert_close(columns * copies[copied_from], old_columns[:, copied_from])
    torch.testing.assert_close(traced.gm.l2.bias.detach(), old_bias[copied_from])
    assert (traced.gm.l2.weight.grad.norm(dim=1) > 0).all()
    assert (traced.gm.l3.weight.grad.norm(dim=0) > 0).all()


def test_the_same_seed_gives_the_same_network():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))
    action, again, other = copy.deepcopy(traced), copy.deepcopy(traced), copy.deepcopy(traced)

    AddNeurons(["l2", 1.5, 0.1, 7]).execute(action)
    AddNeurons(["l2", 1.5, 0.1, 7]).execute(again)
    AddNeurons(["l2", 1.5, 0.1, 8]).execute(other)

    assert torch.equal(action.gm.l2.weight, again.gm.l2.weight) and torch.equal(action.gm.l3.weight, again.gm.l3.weight)
    assert not torch.equal(action.gm.l2.weight, other.gm.l2.weight)


def _difference_from_the_new_size(gm, layer_output, new_size, seed, running_config):
    return new_size / 1000 if running_config is not None else 0.1


def test_every_candidate_gets_the_difference_that_is_calculated_for_its_layer(monkeypatch):
    """Executing the candidate later needs no data: its difference and seed are in its parameters."""
    monkeypatch.setattr(add_neurons_module, "best_difference_for", _difference_from_the_new_size)
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))

    with_data = AddNeurons.generate_all_actions(traced, ratio=1.5, running_config=RunningConfig(generations=1, epochs=1))
    without_data = AddNeurons.generate_all_actions(traced, ratio=1.5)

    assert [action.params[:3] for action in with_data] == [["l2", 1.5, 0.015]]
    assert [action.params[:3] for action in without_data] == [["l2", 1.5, config.ADD_NEURONS_DIFFERENCE_WITHOUT_DATA]]


def test_doubled_neurons_keep_the_output_and_learn_to_differ():
    """
    Ratio 2.0 turns 4 neurons into 8, two copies of each. Right after the action the network computes
    almost what it did before, and a short training makes all 8 neurons independent.
    """
    # Arrange
    torch.manual_seed(0)
    traced = TracedModel.create(nn.Sequential(nn.Linear(16, 4), nn.LayerNorm(4), nn.Linear(4, 16)), (1, 16))
    inputs, targets = torch.randn(64, 16), torch.randn(64, 16)
    with torch.no_grad():
        before = traced.gm(inputs)

    # Act
    AddNeurons(["0", 2.0]).execute(traced)
    with torch.no_grad():
        after = traced.gm(inputs)
    optimizer = torch.optim.Adam(traced.gm.parameters(), lr=0.01)
    for _ in range(50):
        optimizer.zero_grad()
        nn.functional.mse_loss(traced.gm(inputs), targets).backward()
        optimizer.step()

    # Assert
    assert (after - before).abs().mean() < 0.02 * before.abs().mean()
    assert torch.linalg.matrix_rank(traced.gm.get_submodule("0").weight.detach(), rtol=0.01) == 8


def test_home_made_dense_layer_is_grown_like_a_linear_layer():
    traced = _grow_and_check_the_network_still_runs(HomeMadeMlp(), (1, 8), "first")

    assert traced.gm.first.w.shape == (24, 8)
    assert traced.gm.first.b.shape == (24,)
    assert traced.gm.second.w.shape == (3, 24)


def test_conv1d_channels_are_grown():
    traced = _grow_and_check_the_network_still_runs(TimeSeriesConv(), (1, 4, 32), "c1")

    assert traced.gm.c1.out_channels == 24
    assert traced.gm.c2.in_channels == 24


def test_linear_on_sequences_grows_the_last_axis():
    traced = _grow_and_check_the_network_still_runs(SequenceMlp(), (1, 6, 8), "up")

    assert traced.gm.up.out_features == 48
    assert traced.gm.down.in_features == 48


def test_batchnorm_after_a_grown_convolution_keeps_its_statistics_in_range():
    class ConvBn(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 8, 3, padding=1)
            self.bn = nn.BatchNorm2d(8)
            self.head = nn.Linear(8, 2)

        def forward(self, x):
            return self.head(torch.relu(self.bn(self.conv(x))).mean(dim=(2, 3)))

    model = ConvBn()
    with torch.no_grad():
        model.bn.running_mean.normal_()
        model.bn.running_var.uniform_(0.5, 2.0)
    traced = _grow_and_check_the_network_still_runs(model, (1, 3, 8, 8), "conv")

    # Each new statistic is a weighted average of the old ones, so it stays in their range.
    assert traced.gm.bn.num_features == 12
    assert traced.gm.bn.running_var.min() >= 0.5 and traced.gm.bn.running_var.max() <= 2.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_grow_hidden_on_cuda_cifar_style_net():
    class TinyCifar(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 64, 3, padding=1)
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.flatten = nn.Flatten()
            self.hidden = nn.Linear(64, 512)
            self.output = nn.Linear(512, 10)

        def forward(self, x):
            x = self.conv1(x)
            x = self.flatten(self.pool(x))
            return self.output(self.hidden(x))

    traced = TracedModel.create(TinyCifar().cuda(), (1, 3, 32, 32))

    AddNeurons(["hidden", 1.5]).execute(traced)

    assert traced.gm.hidden.out_features == 768
    assert traced.gm.output.in_features == 768
    assert next(traced.gm.hidden.parameters()).is_cuda
    assert next(traced.gm.output.parameters()).is_cuda
    assert traced.gm(torch.randn(2, 3, 32, 32, device="cuda")).shape == (2, 10)
