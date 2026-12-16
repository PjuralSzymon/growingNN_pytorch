import pytest
import torch
from torch import nn
import torch.nn.functional as F

from growingnn.actions.add_res_position_average_layer import AddResPositionAverageLayer
from growingnn.actions.registry import generate_all_actions
from growingnn.core import config as limits
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel

TOKENS = (4, 12)
IMAGE = (4, 3, 8, 8)


class LanguageModel(nn.Module):
    """One output per token: it must not read the tokens it predicts."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(20, 8)
        self.up = nn.Linear(8, 16)
        self.down = nn.Linear(16, 8)
        self.head = nn.Linear(8, 20)

    def forward(self, tokens):
        x = self.embed(tokens)
        x = x + self.down(F.relu(self.up(x)))
        return self.head(x)


class TextClassifier(nn.Module):
    """Reads its last token only, so the other tokens reach the output through the average alone."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(20, 8)
        self.head = nn.Linear(8, 3)

    def forward(self, tokens):
        return self.head(self.embed(tokens)[:, 0])


class ImageClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.head = nn.Linear(8 * 64, 5)

    def forward(self, x):
        return self.head(F.relu(self.conv(x)).flatten(1))


class VectorMlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(5, 8)
        self.head = nn.Linear(8, 3)

    def forward(self, x):
        return self.head(F.relu(self.first(x)))


CASES = [
    (LanguageModel, TOKENS, {'embed': (2, True), 'add': (2, True)}),
    (TextClassifier, TOKENS, {'embed': (2, False)}),
    (ImageClassifier, IMAGE, {'conv': (1, False)}),
    (VectorMlp, (4, 5), {}),
]


def _inputs(shape):
    return torch.randint(0, 20, shape) if shape == TOKENS else torch.randn(*shape)


def _capture(model_type, shape):
    torch.manual_seed(0)
    return TracedModel.create(model_type(), (1, *shape[1:]), torch.long if shape == TOKENS else torch.float32)


def _offers(traced):
    """Graph node -> (feature axis, only earlier positions)."""
    return {action.params[0]: tuple(action.params[3:]) for action in AddResPositionAverageLayer.generate_all_actions(traced)}


def _add_average_with_random_weights(model_type):
    traced = _capture(model_type, TOKENS)
    action = AddResPositionAverageLayer.generate_all_actions(traced)[0]
    action.execute(traced)
    nn.init.normal_(traced.gm.get_submodule(action.params[2]).weight)
    return traced.gm.eval()


@pytest.mark.parametrize('model_type, shape, expected', CASES, ids=lambda value: getattr(value, '__name__', None))
def test_offered_at_the_points_of_the_main_path_that_have_positions(model_type, shape, expected):
    assert _offers(_capture(model_type, shape)) == expected


@pytest.mark.parametrize('model_type, shape, expected', CASES[:3], ids=lambda value: getattr(value, '__name__', None))
@pytest.mark.parametrize('training', [False, True], ids=['evaluation', 'training'])
def test_new_layer_keeps_the_output_and_learns(model_type, shape, expected, training):
    for node_name in expected:
        traced = _capture(model_type, shape)
        inputs = _inputs(shape)
        traced.gm.train(training)
        before = traced.gm(inputs).detach()
        parameters = traced.param_count()

        action = next(a for a in AddResPositionAverageLayer.generate_all_actions(traced) if a.params[0] == node_name)
        action.execute(traced)
        traced.gm.train(training)

        torch.testing.assert_close(traced.gm(inputs), before, rtol=0, atol=0)
        assert traced.param_count() == parameters + 8 * 8 + 8
        traced.gm(inputs).square().mean().backward()
        assert traced.gm.get_submodule(action.params[2]).weight.grad.abs().sum() > 0


def test_a_language_model_reads_every_earlier_token_and_no_later_one():
    gm = _add_average_with_random_weights(LanguageModel)
    tokens = _inputs(TOKENS)
    before = gm(tokens)
    for position in range(TOKENS[1]):
        changed = tokens.clone()
        changed[:, position] = (changed[:, position] + 1) % 20
        difference = (gm(changed) - before).abs().amax(dim=(0, 2))
        assert (difference[:position] == 0).all()
        assert (difference[position:] > 0).all()


def test_a_classifier_reads_the_tokens_on_both_sides():
    gm = _add_average_with_random_weights(TextClassifier)
    tokens = _inputs(TOKENS)
    last_changed = tokens.clone()
    last_changed[:, -1] = (last_changed[:, -1] + 1) % 20
    assert (gm(last_changed) - gm(tokens)).abs().max() > 0


def test_the_new_sum_is_a_point_too_and_nothing_inside_the_branches_is():
    traced = _capture(LanguageModel, TOKENS)
    next(a for a in AddResPositionAverageLayer.generate_all_actions(traced) if a.params[0] == 'embed').execute(traced)
    assert set(_offers(traced)) == {'embed', 'nary_add', 'add'}


def test_not_offered_when_the_square_layer_would_be_too_large(monkeypatch):
    monkeypatch.setattr(limits, 'MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE', 8 * 8 - 1)
    assert _offers(_capture(LanguageModel, TOKENS)) == {}


def test_registry_offers_it_by_default_and_the_switch_turns_it_off():
    traced = _capture(LanguageModel, TOKENS)
    config = RunningConfig(generations=1, epochs=1)
    assert any(isinstance(a, AddResPositionAverageLayer) for a in generate_all_actions(traced, config))
    config.ACTIONS_ENABLE_ADD_RES_POSITION_AVERAGE = False
    assert not any(isinstance(a, AddResPositionAverageLayer) for a in generate_all_actions(traced, config))
