import copy
from types import SimpleNamespace

import pytest

from growingnn.simulation.sim_action_filters import (
    GroupBanFilter,
    NoActionFilter,
    SimActionFilter,
    action_group,
    action_type,
)
from growingnn.simulation.simulation_algorithms import montecarlo_alg_2 as search


class Action:
    def __init__(self, name, place=None):
        self.name = name
        if place:
            self.params = [place, 0]  # like the real actions: the place first, then other settings

    def execute(self, model):
        model.gm.append(self.name)

    def __str__(self):
        return self.name


class Conv(Action):
    pass


class Widen(Action):
    pass


class Dropout(Action):
    pass


class Linear(Action):
    pass


class Other(Action):
    pass


def test_base_class_is_abstract_and_no_filter_keeps_everything():
    with pytest.raises(TypeError):
        SimActionFilter()
    actions = [Conv('c'), Widen('w')]
    assert NoActionFilter().filter(actions, None) == actions
    assert action_group(Conv('c')) == 'Conv'


def test_action_group_is_the_type_and_the_place_it_acts_on():
    from torch import nn
    from growingnn.actions.add_normalization import AddNormalization
    from growingnn.actions.add_seq_conv_layer import AddSeqConvLayer
    from growingnn.actions.residual_block import ResidualBlockAction
    from growingnn.actions.widen_conv import WidenConv

    # Variants of one change at one place share a group: widths, seeds, new-layer names, flags.
    assert action_group(WidenConv(['conv1', 32, 7])) == action_group(WidenConv(['conv1', 64, 9])) == 'WidenConv conv1'
    conv = nn.Conv2d(8, 8, 3)
    assert (action_group(AddSeqConvLayer(['conv1', 'block_conv', conv, 'seq_conv_0', False, True, True]))
            == action_group(AddSeqConvLayer(['conv1', 'block_conv', conv, 'seq_conv_1', False]))
            == 'AddSeqConvLayer conv1 block_conv')
    assert action_group(AddNormalization(['conv1', 'batch', 8, 'norm_0'])) == 'AddNormalization conv1 batch'
    assert action_group(ResidualBlockAction(['duplicate', 'relu', 'add'])) == 'ResidualBlockAction duplicate relu add'
    assert action_group(WidenConv(['conv2', 32, 7])) != action_group(WidenConv(['conv1', 32, 7]))
    assert action_type(WidenConv(['conv1', 32, 7])) == 'WidenConv'


def test_generated_actions_of_the_mnist_starter_group_by_type_and_place():
    # The real generators must keep the layers an action works on first in its params, as text.
    from experiments.train_mnist_exp002_initial_architectures import Medium1Conv2LinearMnistNet
    from growingnn.actions.registry import generate_all_actions
    from growingnn.core.config import RunningConfig
    from growingnn.core.traced_model import TracedModel

    traced = TracedModel.create(Medium1Conv2LinearMnistNet(channels=4, hidden_linear_size=16), (1, 1, 28, 28))
    actions = generate_all_actions(traced, RunningConfig(generations=1, epochs=1))
    groups = {}
    for action in actions:
        groups.setdefault(action_group(action), []).append(action)
    assert {group: len(members) for group, members in groups.items()} == {
        'WidenConv conv1': 2,
        'AddNormalization conv1 BatchNorm2d': 1,
        'AddNormalization linear BatchNorm1d': 1,
        'AddResConvLayer conv1 linear': 1,
        'AddSeqLinearLayer conv1 linear': 1,
        'AddSeqLinearLayer linear linear2': 1,
        'AddSeqConvLayer conv1 linear': 2,
        'AddSeqDropoutLayer linear linear2': 3,
        'AddNeurons linear': 3,
        'DelNeurons linear': 2,
    }
    assert all(len({action_type(a) for a in members}) == 1 for members in groups.values())


def test_first_search_keeps_every_action():
    actions = [Conv('c0'), Widen('w0'), Dropout('d0')]
    assert GroupBanFilter().filter(actions, None) == actions


def test_default_bans_the_worst_places_inside_each_type_and_never_a_whole_type():
    f = GroupBanFilter()  # worst half of a type's places, for 3 searches, at most 60% of its places at once
    scores = [(Conv('c1', 'conv1'), 0.9), (Conv('c2', 'conv2'), 0.3), (Conv('c3', 'conv3'), 0.2),
              (Conv('c4', 'conv4'), 0.1),
              (Widen('w1', 'conv1'), 0.05),  # the lowest score of all, but its type has one place
              (Dropout('d1', 'fc1'), 0.8), (Dropout('d2', 'fc2'), 0.7)]
    f.observe(scores, None)
    assert f.banned == {'Conv conv4': 3, 'Conv conv3': 3, 'Dropout fc2': 3}
    kept = f.filter([action for action, _ in scores], None)
    assert [a.name for a in kept] == ['c1', 'c2', 'w1', 'd1']  # every type can still be tried
    assert f.banned_last_search == {'Conv conv4', 'Conv conv3', 'Dropout fc2'}
    assert f.describe()['rankWithin'] == 'action_type'


def test_a_type_with_nothing_left_to_try_comes_back_whole():
    f = GroupBanFilter()
    f.observe([(Conv('c1', 'conv1'), 0.9), (Conv('c2', 'conv2'), 0.1), (Widen('w1', 'conv1'), 0.5)], None)
    assert f.banned == {'Conv conv2': 3}
    # conv1 has left the network: the banned place is the only Conv place now, so it is searched anyway.
    actions = [Conv('c2', 'conv2'), Widen('w1', 'conv1')]
    assert f.filter(actions, None) == actions
    assert f.banned_last_search == set() and f.actions_after == 2


def test_cap_counts_the_banned_places_of_each_type_on_its_own():
    f = GroupBanFilter(ban_fraction=0.5, ban_searches=3, max_banned_fraction=0.6)
    actions = [Conv(f'c{i}', f'conv{i}') for i in range(5)] + [Widen('w', 'conv0')]
    scores = {'c0': 0.9, 'c1': 0.8, 'c2': 0.7, 'c3': 0.2, 'c4': 0.1, 'w': 0.0}
    searched = []
    for _ in range(3):
        kept = f.filter(actions, None)
        searched.append([a.name for a in kept])
        f.observe([(a, scores[a.name]) for a in kept], None)
    # Conv: search 1 bans 2 of its 5 places, search 2 one more (3 of 5 is the cap), search 3 none.
    assert searched == [['c0', 'c1', 'c2', 'c3', 'c4', 'w'], ['c0', 'c1', 'c2', 'w'], ['c0', 'c1', 'w']]
    assert f.banned == {'Conv conv3': 1, 'Conv conv4': 1, 'Conv conv2': 2}


def test_bans_worst_half_of_scored_groups_by_mean():
    f = GroupBanFilter(ban_fraction=0.5, aggregate='mean', rank_within=None)
    f.observe([(Conv('c0'), 0.9), (Conv('c1'), 0.1),   # mean 0.5
               (Widen('w0'), 0.6),                      # mean 0.6
               (Dropout('d0'), 0.2),                    # mean 0.2
               (Linear('l0'), 0.4)], None)              # mean 0.4
    assert f.banned == {'Dropout': 3, 'Linear': 3}  # each for the next 3 searches
    kept = f.filter([Conv('c2'), Widen('w1'), Dropout('d1'), Linear('l1')], None)
    assert [a.name for a in kept] == ['c2', 'w1']


def test_max_aggregate_keeps_a_group_with_one_strong_action():
    scores = [(Conv('c0'), 0.9), (Conv('c1'), 0.1), (Widen('w0'), 0.6)]
    by_mean = GroupBanFilter(0.5, aggregate='mean', rank_within=None)
    by_max = GroupBanFilter(0.5, aggregate='max', rank_within=None)
    by_mean.observe(scores, None)
    by_max.observe(scores, None)
    assert set(by_mean.banned) == {'Conv'}  # mean 0.5 < 0.6
    assert set(by_max.banned) == {'Widen'}  # max 0.9 > 0.6


def test_banned_group_stays_out_for_ban_searches_and_then_returns():
    f = GroupBanFilter(ban_fraction=0.5, ban_searches=2, rank_within=None)
    actions = [Conv('c'), Widen('w')]
    f.observe([(Conv('c'), 0.9), (Widen('w'), 0.1)], None)
    for _ in range(2):  # Widen is out of the next two searches, whatever Conv scores in them
        kept = f.filter(actions, None)
        assert [a.name for a in kept] == ['c']
        f.observe([(a, 0.5) for a in kept], None)  # only Conv has a score: nothing new to ban
    assert f.banned == {}
    assert f.filter(actions, None) == actions


def test_one_search_ban_by_type_without_a_cap():
    # The first version of this filter: worst half of the types, banned for the next search only.
    f = GroupBanFilter(ban_fraction=0.5, ban_searches=1, max_banned_fraction=None, group_by=action_type,
                       rank_within=None)
    f.observe([(Conv('c'), 0.9), (Widen('w'), 0.1)], None)
    assert f.banned == {'Widen': 1}
    f.observe([(a, 0.5) for a in f.filter([Conv('c'), Widen('w')], None)], None)
    assert f.banned == {}


def test_at_most_max_banned_fraction_of_all_groups_is_banned_at_once():
    f = GroupBanFilter(ban_fraction=0.5, ban_searches=3, max_banned_fraction=0.6, rank_within=None)
    actions = [Conv('c'), Widen('w'), Dropout('d'), Linear('l'), Other('o')]
    scores = {'c': 0.9, 'w': 0.8, 'd': 0.7, 'l': 0.2, 'o': 0.1}
    searched = []
    for _ in range(3):
        kept = f.filter(actions, None)
        searched.append([a.name for a in kept])
        f.observe([(a, scores[a.name]) for a in kept], None)
    # Search 1 bans 2 of 5 groups. Search 2 would ban 1 of its 3, and 3 of 5 banned is still allowed.
    # Search 3 would ban 1 of its 2, but that would make 4 of 5: nothing more is banned.
    assert searched == [['c', 'w', 'd', 'l', 'o'], ['c', 'w', 'd'], ['c', 'w']]
    assert f.banned == {'Linear': 1, 'Other': 1, 'Dropout': 2}

    uncapped = GroupBanFilter(ban_fraction=0.5, ban_searches=3, max_banned_fraction=None, rank_within=None)
    for _ in range(3):
        kept = uncapped.filter(actions, None)
        uncapped.observe([(a, scores[a.name]) for a in kept], None)
    assert len(uncapped.filter(actions, None)) == 1


def test_never_bans_every_action():
    f = GroupBanFilter(ban_fraction=0.9, max_banned_fraction=None, rank_within=None)
    f.observe([(Conv('c'), 0.1), (Widen('w'), 0.2), (Dropout('d'), 0.9)], None)
    assert set(f.banned) == {'Conv', 'Widen'}
    only_banned = [Conv('c'), Widen('w')]
    assert f.filter(only_banned, None) == only_banned


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        GroupBanFilter(ban_fraction=1.0)
    with pytest.raises(ValueError):
        GroupBanFilter(aggregate='median')
    with pytest.raises(ValueError):
        GroupBanFilter(ban_searches=0)
    with pytest.raises(ValueError):
        GroupBanFilter(max_banned_fraction=0.0)


class FakeScore:
    def __init__(self, score):
        self.score = score

    def score_and_train(self, gm, cfg):
        return self.score(gm, cfg), copy.deepcopy(gm)


class Model:
    def __init__(self):
        self.gm = []
        self.input_shape = (1,)

    def param_count(self):
        return 1


def _config(monkeypatch, scores, board=None):
    from growingnn.core.config import RunningConfig

    config = RunningConfig(generations=1, epochs=1,
                           enable_experiment_board=board is not None, experiment_board=board)
    config.simulation_scheduler = SimpleNamespace(simulation_time=0)
    scored = []
    config.simulation_score = FakeScore(lambda gm, cfg: scored.append(list(gm)) or scores[gm[0]])
    monkeypatch.setattr(search, 'generate_all_actions',
                        lambda model, cfg: [Conv('c'), Widen('w'), Dropout('d'), Linear('l')]
                        if model.gm == [] else [])
    monkeypatch.setattr(search, 'clear_reshepers_cache', lambda: None)
    monkeypatch.setattr(search.project_config, 'MCTS_ROLLOUT_DEPTH', 0)
    monkeypatch.setattr(search.project_config, 'MCTS_MEASUREMENTS_BEFORE_EXPAND', 1)
    monkeypatch.setattr(search.project_config, 'SIMULATION_MIN_ALGORITHM_ITERATION_RUNS', 1)
    return config, scored


def test_montecarlo2_searches_only_kept_groups_and_updates_the_filter(monkeypatch):
    scores = {'c': 0.9, 'w': 0.7, 'd': 0.2, 'l': 0.1}
    f = GroupBanFilter(ban_fraction=0.5, rank_within=None)
    config, scored = _config(monkeypatch, scores)

    first, _, _ = search.get_action(Model(), config, action_filter=f)
    assert sorted(scored) == [['c'], ['d'], ['l'], ['w']]  # first search sees everything
    assert first.name == 'c' and set(f.banned) == {'Dropout', 'Linear'}

    scored.clear()
    search.get_action(Model(), config, action_filter=f)
    assert sorted(scored) == [['c'], ['w']]  # banned groups are never built or scored
    assert f.banned == {'Dropout': 2, 'Linear': 2}  # half of all groups are still out: no new ban


def test_montecarlo2_without_filter_is_unchanged(monkeypatch):
    config, scored = _config(monkeypatch, {'c': 0.9, 'w': 0.7, 'd': 0.2, 'l': 0.1})
    search.get_action(Model(), config)
    search.get_action(Model(), config)
    assert len(scored) == 8


def test_board_records_the_filter_state(monkeypatch):
    from experiments.train_cifar10_exp014_action_replay import Phase3Board

    seen = []

    class RecordingBoard(Phase3Board):
        def on_simulation_finished(self, generation, **kwargs):
            seen.append(kwargs.get('action_filter'))
            return super().on_simulation_finished(generation, **kwargs)

    f = GroupBanFilter(ban_fraction=0.5, rank_within=None)
    config, _ = _config(monkeypatch, {'c': 0.9, 'w': 0.7, 'd': 0.2, 'l': 0.1}, board=RecordingBoard())
    search.get_action(Model(), config, action_filter=f)
    search.get_action(Model(), config, action_filter=f)

    assert seen[0]['actionsBefore'] == 4 and seen[0]['actionsAfter'] == 4
    assert seen[0]['bannedThisSearch'] == [] and seen[0]['bannedForNextSearch'] == ['Dropout', 'Linear']
    assert seen[1]['actionsAfter'] == 2 and seen[1]['bannedThisSearch'] == ['Dropout', 'Linear']


def test_trainer_passes_the_run_filter_to_every_simulation():
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    from growingnn.core.config import RunningConfig
    from growingnn.simulation.simulation_schedulers import AlwaysSimulationScheduler
    from growingnn.training.trainer import train_generations

    seen = []
    alg = SimpleNamespace(get_action=lambda traced, cfg, **kwargs: seen.append(kwargs) or (None, 0, 0))
    data = DataLoader(TensorDataset(torch.randn(8, 4), torch.randint(0, 2, (8,))), batch_size=4)
    f = GroupBanFilter()
    config = RunningConfig(generations=3, epochs=1, simulation_alg=alg, sim_action_filter=f,
                           simulation_scheduler=AlwaysSimulationScheduler(),
                           criterion=nn.CrossEntropyLoss(), quiet=True, device='cpu')
    train_generations(nn.Sequential(nn.Linear(4, 2)), data, data, config)
    assert seen == [{'action_filter': f}, {'action_filter': f}]  # last generation never simulates

    seen.clear()
    config.sim_action_filter = None
    train_generations(nn.Sequential(nn.Linear(4, 2)), data, data, config)
    assert seen == [{}, {}]  # algorithms without filter support get the old call
