import copy

import pytest
import torch
from torch import nn

from growingnn.actions.add_seq_activation_layer import AddSeqActivationLayer
from growingnn.actions.delete_layer import DelLayer
from growingnn.actions.registry import generate_all_actions
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel

SEQUENCE = (4, 6, 5)
IMAGE = (4, 3, 8, 8)


class TwoLinearLayers(nn.Module):
    """Two linear layers with *between* on the path from the first to the second one."""

    def __init__(self, between: nn.Module):
        super().__init__()
        self.first = nn.Linear(5, 8)
        self.between = between
        self.head = nn.Linear(8, 3)

    def forward(self, x):
        return self.head(self.between(self.first(x)))


class ConvolutionThenLinear(nn.Module):
    def __init__(self, pool: nn.Module, pooled_size: int):
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.pool = pool
        self.head = nn.Linear(4 * pooled_size, 3)

    def forward(self, x):
        return self.head(self.pool(self.conv(x)).flatten(1))


class LinearWithSkip(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(5, 8)
        self.second = nn.Linear(8, 8)
        self.head = nn.Linear(8, 3)

    def forward(self, x):
        x = self.first(x)
        return self.head(x + self.second(x))


class EmbeddingThenLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(20, 8)
        self.head = nn.Linear(8, 20)

    def forward(self, tokens):
        return self.head(self.embed(tokens))


def _capture(model, shape, dtype=torch.float32):
    return TracedModel.create(model, (1, *shape[1:]), dtype)


def _layers_offered(traced):
    return [action.params[0] for action in AddSeqActivationLayer.generate_all_actions(traced)]


@pytest.mark.parametrize('between, followed', [
    (nn.Identity(), 'first'),
    (nn.Dropout(0.2), 'first'),
    (nn.Dropout(0.0), 'first'),
    (nn.ReLU(), None),
    (nn.PReLU(), None),
    (nn.LayerNorm(8), None),
], ids=str)
def test_offered_only_when_nothing_bends_the_path_between_two_layers(between, followed):
    traced = _capture(TwoLinearLayers(between), SEQUENCE)
    assert _layers_offered(traced) == ([followed] if followed else [])


@pytest.mark.parametrize('pool, pooled_size, offered', [
    (nn.AvgPool2d(2), 16, ['conv']),
    (nn.AdaptiveAvgPool2d(1), 1, ['conv']),
    (nn.MaxPool2d(2), 16, []),
], ids=lambda value: type(value).__name__)
def test_looks_past_an_average_pooling_and_a_flatten_but_not_past_a_max_pooling(pool, pooled_size, offered):
    assert _layers_offered(_capture(ConvolutionThenLinear(pool, pooled_size), IMAGE)) == offered


def test_not_offered_before_a_sum_nor_after_an_embedding():
    assert _layers_offered(_capture(LinearWithSkip(), SEQUENCE)) == []
    assert _layers_offered(_capture(EmbeddingThenLinear(), (4, 6), torch.long)) == []


def test_follows_the_batch_norm_of_the_layer():
    traced = _capture(TwoLinearLayers(nn.BatchNorm1d(8)), (4, 5))
    assert _layers_offered(traced) == ['between']


@pytest.mark.parametrize('model, shape', [
    (TwoLinearLayers(nn.Dropout(0.0)), SEQUENCE),
    (TwoLinearLayers(nn.BatchNorm1d(8)), (4, 5)),
    (ConvolutionThenLinear(nn.AvgPool2d(2), 16), IMAGE),
], ids=['sequence', 'batch_norm', 'image'])
@pytest.mark.parametrize('training', [False, True], ids=['evaluation', 'training'])
def test_new_activation_keeps_the_output_and_learns(model, shape, training):
    torch.manual_seed(0)
    model = copy.deepcopy(model)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm1d):
            nn.init.normal_(module.weight)
            nn.init.normal_(module.bias)
    traced = _capture(model, shape)
    inputs = torch.randn(*shape)
    traced.gm.train(training)
    before = traced.gm(inputs).detach()
    parameters = traced.param_count()

    action = AddSeqActivationLayer.generate_all_actions(traced)[0]
    action.execute(traced)
    traced.gm.train(training)

    torch.testing.assert_close(traced.gm(inputs), before)
    assert traced.param_count() == parameters + 1
    traced.gm(inputs).square().mean().backward()
    assert traced.gm.get_submodule(action.params[2]).weight.grad.abs() > 0


def test_the_network_is_no_longer_linear_once_the_slope_has_moved():
    torch.manual_seed(0)
    traced = _capture(TwoLinearLayers(nn.Identity()), SEQUENCE)
    action = AddSeqActivationLayer.generate_all_actions(traced)[0]
    action.execute(traced)
    a, b = torch.randn(2, *SEQUENCE)
    zero = torch.zeros(SEQUENCE)
    assert torch.allclose(traced.gm(a + b) + traced.gm(zero), traced.gm(a) + traced.gm(b), atol=1e-5)
    nn.init.constant_(traced.gm.get_submodule(action.params[2]).weight, 0.2)
    assert not torch.allclose(traced.gm(a + b) + traced.gm(zero), traced.gm(a) + traced.gm(b), atol=1e-2)


def test_offered_once_per_layer_and_deletable():
    torch.manual_seed(0)
    traced = _capture(TwoLinearLayers(nn.Identity()), SEQUENCE)
    inputs = torch.randn(*SEQUENCE)
    before = traced.gm(inputs).detach()
    action = AddSeqActivationLayer.generate_all_actions(traced)[0]
    action.execute(traced)
    assert _layers_offered(traced) == []
    next(a for a in DelLayer.generate_all_actions(traced) if a.params == [action.params[2]]).execute(traced)
    torch.testing.assert_close(traced.gm(inputs), before)
    assert _layers_offered(traced) == ['first']


def test_registry_offers_it_by_default_and_the_switch_turns_it_off():
    traced = _capture(TwoLinearLayers(nn.Identity()), SEQUENCE)
    config = RunningConfig(generations=1, epochs=1)
    assert any(isinstance(a, AddSeqActivationLayer) for a in generate_all_actions(traced, config))
    config.ACTIONS_ENABLE_ADD_SEQ_ACTIVATION = False
    assert not any(isinstance(a, AddSeqActivationLayer) for a in generate_all_actions(traced, config))
