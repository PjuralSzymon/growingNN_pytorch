import copy
from types import SimpleNamespace

import pytest

from growingnn.simulation.sim_action_filters import (
    GroupBanFilter,
    NoActionFilter,
    SimActionFilter,
    action_group,
)
from growingnn.simulation.simulation_algorithms import montecarlo_alg_2 as search


class Action:
    def __init__(self, name):
        self.name = name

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


def test_base_class_is_abstract_and_no_filter_keeps_everything():
    with pytest.raises(TypeError):
        SimActionFilter()
    actions = [Conv('c'), Widen('w')]
    assert NoActionFilter().filter(actions, None) == actions
    assert action_group(Conv('c')) == 'Conv'


def test_first_search_keeps_every_action():
    actions = [Conv('c0'), Widen('w0'), Dropout('d0')]
    assert GroupBanFilter().filter(actions, None) == actions


def test_bans_worst_half_of_scored_groups_by_mean():
    f = GroupBanFilter(ban_fraction=0.5, aggregate='mean')
    f.observe([(Conv('c0'), 0.9), (Conv('c1'), 0.1),   # mean 0.5
               (Widen('w0'), 0.6),                      # mean 0.6
               (Dropout('d0'), 0.2),                    # mean 0.2
               (Linear('l0'), 0.4)], None)              # mean 0.4
    assert f.banned == {'Dropout', 'Linear'}
    kept = f.filter([Conv('c2'), Widen('w1'), Dropout('d1'), Linear('l1')], None)
    assert [a.name for a in kept] == ['c2', 'w1']


def test_max_aggregate_keeps_a_group_with_one_strong_action():
    scores = [(Conv('c0'), 0.9), (Conv('c1'), 0.1), (Widen('w0'), 0.6)]
    by_mean, by_max = GroupBanFilter(aggregate='mean'), GroupBanFilter(aggregate='max')
    by_mean.observe(scores, None)
    by_max.observe(scores, None)
    assert by_mean.banned == {'Conv'}  # mean 0.5 < 0.6
    assert by_max.banned == {'Widen'}  # max 0.9 > 0.6


def test_banned_group_returns_after_one_search():
    f = GroupBanFilter(ban_fraction=0.5)
    f.observe([(Conv('c'), 0.9), (Widen('w'), 0.1)], None)
    assert f.banned == {'Widen'}
    # Next search only measures Conv, so only Conv has a score: nothing can be banned.
    kept = f.filter([Conv('c'), Widen('w')], None)
    f.observe([(a, 0.5) for a in kept], None)
    assert f.banned == set()
    assert [a.name for a in f.filter([Conv('c'), Widen('w')], None)] == ['c', 'w']


def test_never_bans_every_action():
    f = GroupBanFilter(ban_fraction=0.9)
    f.observe([(Conv('c'), 0.1), (Widen('w'), 0.2), (Dropout('d'), 0.9)], None)
    assert f.banned == {'Conv', 'Widen'}
    only_banned = [Conv('c'), Widen('w')]
    assert f.filter(only_banned, None) == only_banned


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        GroupBanFilter(ban_fraction=1.0)
    with pytest.raises(ValueError):
        GroupBanFilter(aggregate='median')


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
    f = GroupBanFilter(ban_fraction=0.5)
    config, scored = _config(monkeypatch, scores)

    first, _, _ = search.get_action(Model(), config, action_filter=f)
    assert sorted(scored) == [['c'], ['d'], ['l'], ['w']]  # first search sees everything
    assert first.name == 'c' and f.banned == {'Dropout', 'Linear'}

    scored.clear()
    search.get_action(Model(), config, action_filter=f)
    assert sorted(scored) == [['c'], ['w']]  # banned groups are never built or scored
    assert f.banned == {'Widen'}  # ranked among the two groups measured this time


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

    f = GroupBanFilter(ban_fraction=0.5)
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
