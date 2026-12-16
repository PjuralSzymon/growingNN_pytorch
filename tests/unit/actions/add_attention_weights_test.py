import copy

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from growingnn.actions.add_attention_weights import AddAttentionWeights
from growingnn.actions.add_neurons import AddNeurons
from growingnn.actions.add_res_position_average_layer import AddResPositionAverageLayer
from growingnn.actions.delete_layer import DelLayer
from growingnn.actions.registry import generate_all_actions
from growingnn.actions.residual_block import ResidualBlockAction
from growingnn.core import config as limits
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel

TOKENS = (4, 12)
IMAGE = (4, 3, 8, 8)


class LanguageModel(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.embed = nn.Embedding(20, width)
        self.head = nn.Linear(width, 20)

    def forward(self, tokens):
        return self.head(self.embed(tokens))


class ImageClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3, padding=1)
        self.head = nn.Linear(16 * 64, 5)

    def forward(self, x):
        return self.head(F.relu(self.conv(x)).flatten(1))


CASES = [(LanguageModel, TOKENS), (ImageClassifier, IMAGE)]


def _inputs(shape):
    return torch.randint(0, 20, shape) if shape == TOKENS else torch.randn(*shape)


def _randomize(gm):
    with torch.no_grad():
        for parameter in gm.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))


def _network_with_an_average(model, shape):
    """*model* with a trained-like average over positions: the layer after it is no longer zero."""
    torch.manual_seed(0)
    traced = TracedModel.create(model, (1, *shape[1:]), torch.long if shape == TOKENS else torch.float32)
    AddResPositionAverageLayer.generate_all_actions(traced)[0].execute(traced)
    _randomize(traced.gm)
    return traced


def _network_with_attention():
    traced = _network_with_an_average(LanguageModel(), TOKENS)
    AddAttentionWeights.generate_all_actions(traced)[0].execute(traced)
    _randomize(traced.gm)
    return traced


@pytest.mark.parametrize('model_type, shape', CASES, ids=['tokens', 'image'])
@pytest.mark.parametrize('training', [False, True], ids=['evaluation', 'training'])
def test_new_weights_keep_the_output_and_the_query_learns(model_type, shape, training):
    traced = _network_with_an_average(model_type(), shape)
    inputs = _inputs(shape)
    traced.gm.train(training)
    before = traced.gm(inputs).detach()
    parameters = traced.param_count()

    action = AddAttentionWeights.generate_all_actions(traced)[0]
    action.execute(traced)
    traced.gm.train(training)

    torch.testing.assert_close(traced.gm(inputs), before, rtol=1e-5, atol=1e-5)
    assert traced.param_count() == parameters + 2 * (16 * 4 + 4)
    traced.gm(inputs).square().mean().backward()
    query, key = (traced.gm.get_submodule(action.params[i]) for i in (2, 4))
    assert query.weight.grad.abs().sum() > 0
    assert key.weight.abs().sum() > 0  # the side that is not zero, so that the query can learn


def test_offered_once_per_average():
    traced = TracedModel.create(LanguageModel(), (1, 12), torch.long)
    assert AddAttentionWeights.generate_all_actions(traced) == []
    AddResPositionAverageLayer.generate_all_actions(traced)[0].execute(traced)
    actions = AddAttentionWeights.generate_all_actions(traced)
    assert len(actions) == 1
    actions[0].execute(traced)
    assert AddAttentionWeights.generate_all_actions(traced) == []


def test_not_offered_for_more_positions_than_the_limit(monkeypatch):
    traced = _network_with_an_average(LanguageModel(), TOKENS)
    monkeypatch.setattr(limits, 'MAX_POSITIONS_FOR_ATTENTION', TOKENS[1])
    assert len(AddAttentionWeights.generate_all_actions(traced)) == 1
    monkeypatch.setattr(limits, 'MAX_POSITIONS_FOR_ATTENTION', TOKENS[1] - 1)
    assert AddAttentionWeights.generate_all_actions(traced) == []


def test_trained_weights_never_read_a_later_token():
    gm = _network_with_attention().gm.eval()
    tokens = _inputs(TOKENS)
    changed = tokens.clone()
    changed[:, -1] = (changed[:, -1] + 1) % 20
    difference = (gm(changed) - gm(tokens)).abs().amax(dim=(0, 2))
    assert (difference[:-1] == 0).all()
    assert difference[-1] > 0


@pytest.mark.parametrize('width', [4, 16])
def test_query_and_key_have_one_width_that_grows_for_both(width):
    """Width 4 gives the smallest query and key, which must still be seen as one width."""
    traced = _network_with_an_average(LanguageModel(width), TOKENS)
    AddAttentionWeights.generate_all_actions(traced)[0].execute(traced)
    group = next(g for g in traced.resizable_layers().values() if 'query_0' in g.producer_nodes)
    assert sorted(group.producer_nodes) == ['key_0', 'query_0']
    next(a for a in AddNeurons.generate_all_actions(traced) if a.params[0] in ('query_0', 'key_0')).execute(traced)
    assert traced.gm.query_0.out_features == traced.gm.key_0.out_features > max(2, width // 4)
    assert traced.gm(_inputs(TOKENS)).shape == (4, 12, 20)


def test_query_and_key_cannot_be_deleted_alone():
    deletable = [action.params[0] for action in DelLayer.generate_all_actions(_network_with_attention())]
    assert 'res_position_average_0' in deletable
    assert not {'query_0', 'key_0'} & set(deletable)


def test_a_copied_block_with_attention_keeps_the_output():
    traced = _network_with_attention()
    inputs = _inputs(TOKENS)
    before = traced.gm(inputs).detach()
    duplicate = next(a for a in ResidualBlockAction.generate_all_actions(traced) if a.params[0] == 'duplicate')
    duplicate.execute(traced)
    torch.testing.assert_close(traced.gm(inputs), before)
    assert hasattr(traced.gm, 'query_0_block_0')


@pytest.mark.parametrize('model_type, shape', CASES, ids=['tokens', 'image'])
def test_every_action_offered_after_it_runs(model_type, shape):
    traced = _network_with_an_average(model_type(), shape)
    AddAttentionWeights.generate_all_actions(traced)[0].execute(traced)
    actions = generate_all_actions(traced, RunningConfig(generations=1, epochs=1))
    output_shape = traced.gm(_inputs(shape)).shape
    for action in actions:
        changed = copy.deepcopy(traced)
        copy.deepcopy(action).execute(changed)
        assert changed.gm(_inputs(shape)).shape == output_shape, str(action)


def test_registry_offers_it_by_default_and_the_switch_turns_it_off():
    traced = _network_with_an_average(LanguageModel(), TOKENS)
    config = RunningConfig(generations=1, epochs=1)
    assert any(isinstance(a, AddAttentionWeights) for a in generate_all_actions(traced, config))
    config.ACTIONS_ENABLE_ADD_ATTENTION_WEIGHTS = False
    assert not any(isinstance(a, AddAttentionWeights) for a in generate_all_actions(traced, config))
