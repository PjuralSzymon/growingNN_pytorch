import copy

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from growingnn.actions.add_neurons import AddNeurons
from growingnn.actions.add_res_feed_forward_layer import AddResFeedForwardLayer
from growingnn.actions.registry import generate_all_actions
from growingnn.actions.residual_block import ResidualBlockAction
from growingnn.core import config as limits
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel

TOKENS = (4, 12)
VECTORS = (4, 5)
IMAGE = (4, 3, 8, 8)
WIDTH = 8


class LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(20, WIDTH)
        self.mix = nn.Linear(WIDTH, WIDTH)
        self.head = nn.Linear(WIDTH, 20)

    def forward(self, tokens):
        x = self.embed(tokens)
        x = x + self.mix(x)
        return self.head(x)


class VectorMlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(5, WIDTH)
        self.head = nn.Linear(WIDTH, 3)

    def forward(self, x):
        return self.head(self.first(x))


class ImageClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.head = nn.Linear(8 * 64, 5)

    def forward(self, x):
        return self.head(F.relu(self.conv(x)).flatten(1))


CASES = [
    (LanguageModel, TOKENS, ['embed', 'add']),
    (VectorMlp, VECTORS, ['first']),
    (ImageClassifier, IMAGE, []),  # the features of an image are not on the last axis
]


def _inputs(shape):
    return torch.randint(0, 20, shape) if shape == TOKENS else torch.randn(*shape)


def _capture(model_type, shape):
    torch.manual_seed(0)
    return TracedModel.create(model_type(), (1, *shape[1:]), torch.long if shape == TOKENS else torch.float32)


def _offers(traced):
    return [action.params[0] for action in AddResFeedForwardLayer.generate_all_actions(traced)]


def _network_with_trained_like_step(model_type=LanguageModel, shape=TOKENS):
    """*model_type* with a feed-forward step whose output layer is no longer zero."""
    traced = _capture(model_type, shape)
    AddResFeedForwardLayer.generate_all_actions(traced)[0].execute(traced)
    with torch.no_grad():
        for parameter in traced.gm.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    return traced


@pytest.mark.parametrize('model_type, shape, expected', CASES, ids=lambda value: getattr(value, '__name__', None))
def test_offered_at_the_points_of_the_main_path_with_features_on_the_last_axis(model_type, shape, expected):
    assert _offers(_capture(model_type, shape)) == expected


@pytest.mark.parametrize('model_type, shape, expected', CASES[:2], ids=lambda value: getattr(value, '__name__', None))
@pytest.mark.parametrize('training', [False, True], ids=['evaluation', 'training'])
def test_new_step_keeps_the_output_and_learns(model_type, shape, expected, training):
    for node_name in expected:
        traced = _capture(model_type, shape)
        inputs = _inputs(shape)
        traced.gm.train(training)
        before = traced.gm(inputs).detach()
        parameters = traced.param_count()

        action = next(a for a in AddResFeedForwardLayer.generate_all_actions(traced) if a.params[0] == node_name)
        action.execute(traced)
        traced.gm.train(training)
        inner, output = traced.gm.get_submodule(action.params[3]), traced.gm.get_submodule(action.params[1])

        torch.testing.assert_close(traced.gm(inputs), before, rtol=0, atol=0)
        inner_width = limits.FEED_FORWARD_WIDTH_RATIO * WIDTH
        assert (inner.out_features, output.in_features) == (inner_width, inner_width)
        assert traced.param_count() == parameters + (WIDTH * inner_width + inner_width) + (inner_width * WIDTH + WIDTH)
        assert inner.weight.abs().sum() > 0  # the side that is not zero, so that the output layer can learn
        traced.gm(inputs).square().mean().backward()
        assert output.weight.grad.abs().sum() > 0


def test_the_step_is_not_linear():
    """Without the activation the step would compute what one linear layer can."""
    traced = _network_with_trained_like_step(VectorMlp, VECTORS)
    step = nn.Sequential(traced.gm.feed_forward_inner_0, traced.gm.feed_forward_activation_0, traced.gm.res_feed_forward_0)
    a, b = torch.randn(4, WIDTH), torch.randn(4, WIDTH)
    assert not torch.allclose(step(a + b) + step(torch.zeros(4, WIDTH)), step(a) + step(b), atol=1e-3)


def test_the_new_sum_is_a_point_too_and_nothing_inside_the_step_is():
    traced = _capture(LanguageModel, TOKENS)
    next(a for a in AddResFeedForwardLayer.generate_all_actions(traced) if a.params[0] == 'embed').execute(traced)
    assert set(_offers(traced)) == {'embed', 'nary_add', 'add'}


def test_a_second_step_gets_names_of_its_own():
    traced = _capture(LanguageModel, TOKENS)
    AddResFeedForwardLayer.generate_all_actions(traced)[0].execute(traced)
    second = AddResFeedForwardLayer.generate_all_actions(traced)[0]
    assert (second.params[3], second.params[5], second.params[1]) == ('feed_forward_inner_1', 'feed_forward_activation_1',
                                                                      'res_feed_forward_1')


def test_not_offered_when_the_inner_layer_would_be_too_large(monkeypatch):
    inner_weights = WIDTH * limits.FEED_FORWARD_WIDTH_RATIO * WIDTH
    monkeypatch.setattr(limits, 'MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE', inner_weights)
    assert len(_offers(_capture(LanguageModel, TOKENS))) == 2
    monkeypatch.setattr(limits, 'MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE', inner_weights - 1)
    assert _offers(_capture(LanguageModel, TOKENS)) == []


def test_a_wider_inner_layer_keeps_the_output():
    """The inner layer is a hidden layer like any other: AddNeurons widens it."""
    traced = _network_with_trained_like_step()
    inputs = _inputs(TOKENS)
    before = traced.gm(inputs).detach()
    widen = next(a for a in AddNeurons.generate_all_actions(traced, ratio=2.0) if a.params[0] == 'feed_forward_inner_0')
    widen.params[2] = 0.0  # exact copies

    widen.execute(traced)

    assert traced.gm.feed_forward_inner_0.out_features == 2 * limits.FEED_FORWARD_WIDTH_RATIO * WIDTH
    torch.testing.assert_close(traced.gm(inputs), before, rtol=1e-4, atol=1e-5)


def test_a_copied_step_keeps_the_output():
    traced = _network_with_trained_like_step()
    inputs = _inputs(TOKENS)
    before = traced.gm(inputs).detach()
    duplicate = next(a for a in ResidualBlockAction.generate_all_actions(traced)
                     if a.params[:3] == ['duplicate', 'embed', 'nary_add'])
    duplicate.execute(traced)
    torch.testing.assert_close(traced.gm(inputs), before)
    assert hasattr(traced.gm, 'feed_forward_inner_0_block_0')


@pytest.mark.parametrize('model_type, shape', [(LanguageModel, TOKENS), (VectorMlp, VECTORS)],
                         ids=['language model', 'vectors'])
def test_every_action_offered_after_it_runs(model_type, shape):
    traced = _network_with_trained_like_step(model_type, shape)
    config = RunningConfig(generations=1, epochs=1)
    config.ACTIONS_ENABLE_ADD_RES_ATTENTION = True
    config.ACTIONS_ENABLE_ADD_RES_FEED_FORWARD = True
    output_shape = traced.gm(_inputs(shape)).shape
    for action in generate_all_actions(traced, config):
        changed = copy.deepcopy(traced)
        copy.deepcopy(action).execute(changed)
        assert changed.gm(_inputs(shape)).shape == output_shape, str(action)


def test_registry_offers_it_only_when_its_switch_is_on():
    traced = _capture(LanguageModel, TOKENS)
    config = RunningConfig(generations=1, epochs=1)
    assert not any(isinstance(a, AddResFeedForwardLayer) for a in generate_all_actions(traced, config))
    config.ACTIONS_ENABLE_ADD_RES_FEED_FORWARD = True
    assert any(isinstance(a, AddResFeedForwardLayer) for a in generate_all_actions(traced, config))
