import copy

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from growingnn.actions.add_neurons import AddNeurons
from growingnn.actions.add_res_attention_layer import AddResAttentionLayer
from growingnn.actions.delete_layer import DelLayer
from growingnn.actions.delete_neurons import DelNeurons
from growingnn.actions.registry import generate_all_actions
from growingnn.actions.residual_block import ResidualBlockAction
from growingnn.core import config as limits
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx.position_attention import is_attention_over_positions

TOKENS = (4, 12)
IMAGE = (4, 3, 8, 8)
WIDTH = 8


class LanguageModel(nn.Module):
    """One output per token: it must not read the tokens it predicts."""

    def __init__(self, width=WIDTH):
        super().__init__()
        self.embed = nn.Embedding(20, width)
        self.up = nn.Linear(width, 2 * width)
        self.down = nn.Linear(2 * width, width)
        self.head = nn.Linear(width, 20)

    def forward(self, tokens):
        x = self.embed(tokens)
        x = x + self.down(F.relu(self.up(x)))
        return self.head(x)


class TextClassifier(nn.Module):
    """Reads its first token only, so the other tokens reach the output through the attention alone."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(20, WIDTH)
        self.head = nn.Linear(WIDTH, 3)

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


# Graph node -> only earlier positions, for each network.
CASES = [
    (LanguageModel, TOKENS, {'embed': True, 'add': True}),
    (TextClassifier, TOKENS, {'embed': False}),
    (ImageClassifier, IMAGE, {}),  # an image has no order of positions that the rotation could use
    (VectorMlp, (4, 5), {}),
]


def _inputs(shape):
    return torch.randint(0, 20, shape) if shape == TOKENS else torch.randn(*shape)


def _capture(model_type, shape=TOKENS):
    torch.manual_seed(0)
    return TracedModel.create(model_type(), (1, *shape[1:]), torch.long if shape == TOKENS else torch.float32)


def _offers(traced):
    return {action.params[0]: action.params[7] for action in AddResAttentionLayer.generate_all_actions(traced)}


def _randomize(gm):
    with torch.no_grad():
        for parameter in gm.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))


def _network_with_trained_like_attention(model_type=LanguageModel):
    """*model_type* with an attention step whose layers are no longer zero."""
    traced = _capture(model_type)
    AddResAttentionLayer.generate_all_actions(traced)[0].execute(traced)
    _randomize(traced.gm)
    return traced


@pytest.mark.parametrize('model_type, shape, expected', CASES, ids=lambda value: getattr(value, '__name__', None))
def test_offered_at_the_points_of_the_main_path_that_hold_a_sequence(model_type, shape, expected):
    assert _offers(_capture(model_type, shape)) == expected


@pytest.mark.parametrize('model_type, expected', [(LanguageModel, ['embed', 'add']), (TextClassifier, ['embed'])],
                         ids=['language model', 'classifier'])
@pytest.mark.parametrize('training', [False, True], ids=['evaluation', 'training'])
def test_new_step_keeps_the_output_and_learns(model_type, expected, training):
    for node_name in expected:
        traced = _capture(model_type)
        inputs = _inputs(TOKENS)
        traced.gm.train(training)
        before = traced.gm(inputs).detach()
        parameters = traced.param_count()

        action = next(a for a in AddResAttentionLayer.generate_all_actions(traced) if a.params[0] == node_name)
        action.execute(traced)
        traced.gm.train(training)
        query, key, output = (traced.gm.get_submodule(action.params[i]) for i in (3, 5, 1))

        torch.testing.assert_close(traced.gm(inputs), before, rtol=0, atol=0)
        width = limits.ATTENTION_HEAD_WIDTH
        assert query.out_features == key.out_features == width
        assert traced.param_count() == parameters + 2 * (WIDTH * width + width) + WIDTH * WIDTH + WIDTH
        traced.gm(inputs).square().mean().backward()
        assert output.weight.grad.abs().sum() > 0  # the layer that starts at zero learns first
        assert key.weight.abs().sum() > 0  # the side that is not zero, so that the query can learn


def test_query_learns_once_the_output_layer_is_not_zero():
    traced = _capture(LanguageModel)
    action = AddResAttentionLayer.generate_all_actions(traced)[0]
    action.execute(traced)
    query, output = traced.gm.get_submodule(action.params[3]), traced.gm.get_submodule(action.params[1])
    nn.init.normal_(output.weight)

    traced.gm(_inputs(TOKENS)).square().mean().backward()

    assert query.weight.grad.abs().sum() > 0


def test_a_language_model_reads_every_earlier_token_and_no_later_one():
    gm = _network_with_trained_like_attention().gm.eval()
    tokens = _inputs(TOKENS)
    before = gm(tokens)
    for position in range(TOKENS[1]):
        changed = tokens.clone()
        changed[:, position] = (changed[:, position] + 1) % 20
        difference = (gm(changed) - before).abs().amax(dim=(0, 2))
        assert (difference[:position] == 0).all()
        assert (difference[position:] > 0).all()


def test_a_classifier_reads_the_tokens_on_both_sides():
    gm = _network_with_trained_like_attention(TextClassifier).gm.eval()
    tokens = _inputs(TOKENS)
    last_changed = tokens.clone()
    last_changed[:, -1] = (last_changed[:, -1] + 1) % 20
    assert (gm(last_changed) - gm(tokens)).abs().max() > 0


def test_the_order_of_the_tokens_changes_the_output():
    """Without positions, attention gives the last token the same answer for any order of the tokens before it."""
    gm = _network_with_trained_like_attention().gm.eval()
    tokens = _inputs(TOKENS)
    swapped = tokens.clone()
    swapped[:, 2], swapped[:, 5] = tokens[:, 5], tokens[:, 2]
    assert (tokens[:, 2] != tokens[:, 5]).any()
    assert (gm(swapped)[:, -1] - gm(tokens)[:, -1]).abs().max() > 1e-4


def test_the_new_sum_is_a_point_too_and_nothing_inside_the_branches_is():
    traced = _capture(LanguageModel)
    next(a for a in AddResAttentionLayer.generate_all_actions(traced) if a.params[0] == 'embed').execute(traced)
    assert set(_offers(traced)) == {'embed', 'nary_add', 'add'}


def test_a_second_step_gets_names_of_its_own():
    traced = _capture(LanguageModel)
    AddResAttentionLayer.generate_all_actions(traced)[0].execute(traced)
    second = AddResAttentionLayer.generate_all_actions(traced)[0]
    assert (second.params[3], second.params[5], second.params[1]) == ('attention_query_1', 'attention_key_1',
                                                                      'res_attention_1')


def test_not_offered_for_more_positions_than_the_limit(monkeypatch):
    monkeypatch.setattr(limits, 'MAX_POSITIONS_FOR_ATTENTION', TOKENS[1])
    assert len(_offers(_capture(LanguageModel))) == 2
    monkeypatch.setattr(limits, 'MAX_POSITIONS_FOR_ATTENTION', TOKENS[1] - 1)
    assert _offers(_capture(LanguageModel)) == {}


def test_not_offered_when_the_square_layer_would_be_too_large(monkeypatch):
    monkeypatch.setattr(limits, 'MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE', WIDTH * WIDTH - 1)
    assert _offers(_capture(LanguageModel)) == {}


def test_query_and_key_cannot_be_deleted_alone():
    deletable = [action.params[0] for action in DelLayer.generate_all_actions(_network_with_trained_like_attention())]
    assert not {'attention_query_0', 'attention_key_0'} & set(deletable)


def test_removing_the_block_takes_the_whole_step_away():
    traced = _network_with_trained_like_attention()
    remove = next(a for a in ResidualBlockAction.generate_all_actions(traced) if a.params[:3] == ['remove', 'embed', 'nary_add'])

    remove.execute(traced)

    assert not any(is_attention_over_positions(node) for node in traced.gm.graph.nodes)
    assert not {'attention_query_0', 'attention_key_0', 'res_attention_0'} & {name for name, _ in traced.gm.named_children()}
    assert traced.gm(_inputs(TOKENS)).shape == (4, 12, 20)


@pytest.mark.parametrize('width', [8, limits.ATTENTION_HEAD_WIDTH, 24], ids=['narrower', 'as wide as the head', 'wider'])
def test_a_wider_token_vector_keeps_the_output_and_the_width_of_the_head(width):
    torch.manual_seed(0)
    traced = TracedModel.create(LanguageModel(width), (1, TOKENS[1]), torch.long)
    AddResAttentionLayer.generate_all_actions(traced)[0].execute(traced)
    _randomize(traced.gm)
    inputs = _inputs(TOKENS)
    before = traced.gm(inputs).detach()
    widen = next(a for a in AddNeurons.generate_all_actions(traced, ratio=2.0) if a.params[0] == 'res_attention_0')
    widen.params[2] = 0.0  # exact copies

    widen.execute(traced)

    assert traced.gm.embed.embedding_dim == 2 * width
    assert traced.gm.res_attention_0.in_features == traced.gm.res_attention_0.out_features == 2 * width
    assert traced.gm.attention_query_0.out_features == traced.gm.attention_key_0.out_features == limits.ATTENTION_HEAD_WIDTH
    torch.testing.assert_close(traced.gm(inputs), before, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize('width', [8, limits.ATTENTION_HEAD_WIDTH], ids=['narrower', 'as wide as the head'])
def test_query_and_key_are_never_resized(width):
    torch.manual_seed(0)
    traced = TracedModel.create(LanguageModel(width), (1, TOKENS[1]), torch.long)
    AddResAttentionLayer.generate_all_actions(traced)[0].execute(traced)
    _randomize(traced.gm)
    resized = {action.params[0] for ratio in (1.1, 1.5, 2.0) for action in AddNeurons.generate_all_actions(traced, ratio=ratio)}
    resized |= {action.params[0] for ratio in (0.1, 0.5) for action in DelNeurons.generate_all_actions(traced, ratio=ratio)}
    assert 'res_attention_0' in resized
    assert not {'attention_query_0', 'attention_key_0'} & resized


def test_the_other_actions_leave_query_and_key_alone():
    """A query or a key is not a layer to the other actions: nothing is added at it, behind it or
    into it, so a head adds few candidates to the search."""
    traced = _network_with_trained_like_attention()
    config = RunningConfig(generations=1, epochs=1)
    config.update_shrink_actions(True)

    named = {parameter for action in generate_all_actions(traced, config)
             for parameter in action.params if isinstance(parameter, str)}

    assert not {'attention_query_0', 'attention_key_0'} & traced.layers()
    assert 'res_attention_0' in traced.layers()
    assert not {'attention_query_0', 'attention_key_0'} & named
    assert 'res_attention_0' in named  # the output layer of the step stays a layer like any other


def test_a_copied_block_with_attention_keeps_the_output():
    traced = _network_with_trained_like_attention()
    inputs = _inputs(TOKENS)
    before = traced.gm(inputs).detach()
    duplicates = [a for a in ResidualBlockAction.generate_all_actions(traced) if a.params[0] == 'duplicate']
    for duplicate in duplicates:
        copied = copy.deepcopy(traced)
        copy.deepcopy(duplicate).execute(copied)
        torch.testing.assert_close(copied.gm(inputs), before)
    names = {name for duplicate in duplicates for name, _ in _modules_after(traced, duplicate)}
    assert any(name.startswith('attention_query_0_block') for name in names)


def _modules_after(traced, action):
    copied = copy.deepcopy(traced)
    copy.deepcopy(action).execute(copied)
    return list(copied.gm.named_modules())


@pytest.mark.parametrize('model_type', [LanguageModel, TextClassifier], ids=['language model', 'classifier'])
def test_every_action_offered_after_it_runs(model_type):
    traced = _network_with_trained_like_attention(model_type)
    config = RunningConfig(generations=1, epochs=1)
    config.ACTIONS_ENABLE_ADD_RES_ATTENTION = True
    config.ACTIONS_ENABLE_ADD_RES_FEED_FORWARD = True
    output_shape = traced.gm(_inputs(TOKENS)).shape
    for action in generate_all_actions(traced, config):
        changed = copy.deepcopy(traced)
        copy.deepcopy(action).execute(changed)
        assert changed.gm(_inputs(TOKENS)).shape == output_shape, str(action)


def test_registry_offers_it_only_when_its_switch_is_on():
    traced = _capture(LanguageModel)
    config = RunningConfig(generations=1, epochs=1)
    assert not any(isinstance(a, AddResAttentionLayer) for a in generate_all_actions(traced, config))
    config.ACTIONS_ENABLE_ADD_RES_ATTENTION = True
    assert any(isinstance(a, AddResAttentionLayer) for a in generate_all_actions(traced, config))
