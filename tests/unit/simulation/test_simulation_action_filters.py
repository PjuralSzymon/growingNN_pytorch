import copy
from types import SimpleNamespace

import pytest

from growingnn.simulation.simulation_action_filters import (
    ActionBudgetFilter,
    ActionTypeBanFilter,
    GroupBanFilter,
    PlaceBanFilter,
    PlaceBanWithinTypeFilter,
    SimulationActionFilter,
    action_type,
    action_type_and_place,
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


def test_base_class_is_abstract():
    with pytest.raises(TypeError):
        SimulationActionFilter()
    assert action_type_and_place(Conv('c')) == 'Conv'


def test_group_ban_rule_needs_to_be_told_what_a_group_is():
    with pytest.raises(TypeError):
        GroupBanFilter()
    custom = GroupBanFilter(group_by=lambda action: action.name[0], rank_within=None)
    custom.observe([(Conv('a1'), 0.9), (Conv('b1'), 0.1)], None)
    assert custom.banned == {'b': 3}


def test_each_ban_filter_has_the_grouping_and_settings_it_was_tested_with():
    def settings(f):
        return f.ban_fraction, f.ban_searches, f.max_banned_fraction, f.group_by, f.rank_within

    assert settings(PlaceBanWithinTypeFilter()) == (0.5, 3, 0.6, action_type_and_place, action_type)
    assert settings(PlaceBanFilter()) == (0.4, 3, 0.6, action_type_and_place, None)
    assert settings(ActionTypeBanFilter()) == (0.5, 1, None, action_type, None)
    assert PlaceBanFilter(ban_searches=5).ban_searches == 5
    # the board file of a run says which filter ran and how it grouped
    described = PlaceBanFilter().describe()
    assert (described['filter'], described['groupBy'], described['rankWithin']) == (
        'PlaceBanFilter', 'action_type_and_place', None)
    assert ActionTypeBanFilter().describe()['groupBy'] == 'action_type'


def test_action_type_and_place_names_the_type_and_the_place_it_acts_on():
    from torch import nn
    from growingnn.actions.add_normalization import AddNormalization
    from growingnn.actions.add_seq_conv_layer import AddSeqConvLayer
    from growingnn.actions.residual_block import ResidualBlockAction
    from growingnn.actions.widen_conv import WidenConv

    # Variants of one change at one place share a group: widths, seeds, new-layer names, flags.
    assert (action_type_and_place(WidenConv(['conv1', 'channels', 32])) == action_type_and_place(WidenConv(['conv1', 'channels', 64]))
            == 'WidenConv conv1 channels')
    assert action_type_and_place(WidenConv(['conv1', 'kernel', (5, 5)])) == 'WidenConv conv1 kernel'
    conv = nn.Conv2d(8, 8, 3)
    assert (action_type_and_place(AddSeqConvLayer(['conv1', 'block_conv', conv, 'seq_conv_0', False, True, True]))
            == action_type_and_place(AddSeqConvLayer(['conv1', 'block_conv', conv, 'seq_conv_1', False]))
            == 'AddSeqConvLayer conv1 block_conv')
    assert action_type_and_place(AddNormalization(['conv1', 'batch', 8, 'norm_0'])) == 'AddNormalization conv1 batch'
    assert action_type_and_place(ResidualBlockAction(['duplicate', 'relu', 'add'])) == 'ResidualBlockAction duplicate relu add'
    assert action_type_and_place(WidenConv(['conv2', 'channels', 32])) != action_type_and_place(WidenConv(['conv1', 'channels', 32]))
    assert action_type(WidenConv(['conv1', 'channels', 32])) == 'WidenConv'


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
        groups.setdefault(action_type_and_place(action), []).append(action)
    assert {group: len(members) for group, members in groups.items()} == {
        'WidenConv conv1 channels': 2,  # two widths
        'WidenConv conv1 kernel': 1,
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
    for f in (PlaceBanWithinTypeFilter(), PlaceBanFilter(), ActionTypeBanFilter(), ActionBudgetFilter()):
        assert f.filter(actions, None) == actions


def test_default_bans_the_worst_places_inside_each_type_and_never_a_whole_type():
    f = PlaceBanWithinTypeFilter()  # worst half of a type's places, for 3 searches, at most 60% of them at once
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


def test_places_with_the_same_score_are_banned_in_name_order_whatever_order_the_search_measured_them_in():
    scores = [(Conv('c3', 'conv3'), 0.5), (Conv('c1', 'conv1'), 0.5), (Conv('c4', 'conv4'), 0.5),
              (Conv('c2', 'conv2'), 0.5)]
    for measured in (scores, scores[::-1]):
        f = PlaceBanWithinTypeFilter()
        f.observe(measured, None)
        assert set(f.banned) == {'Conv conv1', 'Conv conv2'}


def test_a_type_with_nothing_left_to_try_comes_back_whole():
    f = PlaceBanWithinTypeFilter()
    f.observe([(Conv('c1', 'conv1'), 0.9), (Conv('c2', 'conv2'), 0.1), (Widen('w1', 'conv1'), 0.5)], None)
    assert f.banned == {'Conv conv2': 3}
    # conv1 has left the network: the banned place is the only Conv place now, so it is searched anyway.
    actions = [Conv('c2', 'conv2'), Widen('w1', 'conv1')]
    assert f.filter(actions, None) == actions
    assert f.banned_last_search == set() and f.actions_after == 2


def test_cap_counts_the_banned_places_of_each_type_on_its_own():
    f = PlaceBanWithinTypeFilter(ban_fraction=0.5, ban_searches=3, max_banned_fraction=0.6)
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


def test_one_ranking_bans_the_worst_half_of_all_scored_groups_by_mean():
    f = PlaceBanFilter(ban_fraction=0.5)
    f.observe([(Conv('c0'), 0.9), (Conv('c1'), 0.1),   # mean 0.5
               (Widen('w0'), 0.6),                      # mean 0.6
               (Dropout('d0'), 0.2),                    # mean 0.2
               (Linear('l0'), 0.4)], None)              # mean 0.4
    assert f.banned == {'Dropout': 3, 'Linear': 3}  # each for the next 3 searches
    kept = f.filter([Conv('c2'), Widen('w1'), Dropout('d1'), Linear('l1')], None)
    assert [a.name for a in kept] == ['c2', 'w1']


def test_banned_group_stays_out_for_ban_searches_and_then_returns():
    f = PlaceBanFilter(ban_fraction=0.5, ban_searches=2)
    actions = [Conv('c'), Widen('w')]
    f.observe([(Conv('c'), 0.9), (Widen('w'), 0.1)], None)
    for _ in range(2):  # Widen is out of the next two searches, whatever Conv scores in them
        kept = f.filter(actions, None)
        assert [a.name for a in kept] == ['c']
        f.observe([(a, 0.5) for a in kept], None)  # only Conv has a score: nothing new to ban
    assert f.banned == {}
    assert f.filter(actions, None) == actions


def test_action_type_ban_takes_whole_types_out_of_the_next_search_only():
    # The first filter of this work: worst half of the types, banned for the next search, no limit.
    f = ActionTypeBanFilter()
    f.observe([(Conv('c1', 'conv1'), 0.9), (Conv('c2', 'conv2'), 0.7), (Widen('w1', 'conv1'), 0.1),
               (Widen('w2', 'conv2'), 0.3)], None)
    assert f.banned == {'Widen': 1}  # every place of the type at once
    actions = [Conv('c1', 'conv1'), Widen('w1', 'conv1'), Widen('w2', 'conv2')]
    kept = f.filter(actions, None)
    assert [a.name for a in kept] == ['c1']
    f.observe([(a, 0.5) for a in kept], None)
    assert f.banned == {}


def test_at_most_max_banned_fraction_of_all_groups_is_banned_at_once():
    f = PlaceBanFilter(ban_fraction=0.5, ban_searches=3, max_banned_fraction=0.6)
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

    uncapped = PlaceBanFilter(ban_fraction=0.5, ban_searches=3, max_banned_fraction=None)
    for _ in range(3):
        kept = uncapped.filter(actions, None)
        uncapped.observe([(a, scores[a.name]) for a in kept], None)
    assert len(uncapped.filter(actions, None)) == 1


def test_never_bans_every_action():
    f = PlaceBanFilter(ban_fraction=0.9, max_banned_fraction=None)
    f.observe([(Conv('c'), 0.1), (Widen('w'), 0.2), (Dropout('d'), 0.9)], None)
    assert set(f.banned) == {'Conv', 'Widen'}
    only_banned = [Conv('c'), Widen('w')]
    assert f.filter(only_banned, None) == only_banned


def test_invalid_settings_are_rejected():
    with pytest.raises(ValueError):
        PlaceBanWithinTypeFilter(ban_fraction=1.0)
    with pytest.raises(ValueError):
        PlaceBanFilter(ban_searches=0)
    with pytest.raises(ValueError):
        ActionTypeBanFilter(max_banned_fraction=0.0)
    with pytest.raises(ValueError):
        ActionBudgetFilter(max_actions=0)
    with pytest.raises(ValueError):
        ActionBudgetFilter(best_scored_share=1.0)  # would never search a place again that scored badly once


def _places(count, kind=Conv, letter='c'):
    return [kind(f'{letter}{i}', f'conv{i}') for i in range(count)]


def test_budget_shares_the_first_search_among_the_types_and_spreads_it_over_the_network():
    actions = _places(8) + _places(2, Widen, 'w') + [Dropout('d0', 'fc0')]
    f = ActionBudgetFilter(max_actions=6)
    kept = f.filter(actions, None)
    # Each type in turn: Conv gets 3 of its 8 places (the first, the middle, a quarter), Widen both, Dropout its one.
    assert [a.name for a in kept] == ['c0', 'c2', 'c4', 'w0', 'w1', 'd0']
    described = f.describe()
    assert (described['filter'], described['maxActions']) == ('ActionBudgetFilter', 6)
    assert (described['actionsBefore'], described['actionsAfter']) == (11, 6)
    assert (described['placesBefore'], described['placesAfter']) == (11, 6)


def test_budget_counts_actions_and_keeps_the_actions_of_one_place_together():
    variants = [Conv(f'c{place}{variant}', f'conv{place}') for place in range(3) for variant in 'abc']
    kept = ActionBudgetFilter(max_actions=5).filter(variants + [Widen('w', 'conv0')], None)
    assert [a.name for a in kept] == ['c0a', 'c0b', 'c0c', 'w']  # a second Conv place would make 7 actions


def test_budget_keeps_one_place_of_every_type_even_when_that_is_more_than_the_budget():
    actions = [Conv('c0', 'conv0'), Conv('c1', 'conv1'), Widen('w0', 'conv0'), Dropout('d0', 'fc0')]
    assert [a.name for a in ActionBudgetFilter(max_actions=1).filter(actions, None)] == ['c0', 'w0', 'd0']


def _searched_in_each_search(f, actions, scores, searches):
    searched = []
    for _ in range(searches):
        kept = f.filter(actions, None)
        searched.append([a.name for a in kept])
        f.observe([(a, scores[len(searched) - 1][a.name]) for a in kept], None)
    return searched


def test_budget_takes_the_longest_waiting_and_the_best_scored_places_in_turn():
    scores = [{'c0': 0.2, 'c4': 0.9, 'c2': 0.5}, {'c1': 0.3, 'c4': 0.1, 'c5': 0.7}, {'c3': 0.5, 'c5': 0.5, 'c0': 0.5}]
    searched = _searched_in_each_search(ActionBudgetFilter(max_actions=3), _places(6), scores, searches=3)
    assert searched == [
        ['c0', 'c2', 'c4'],  # no scores yet: spread over the network
        ['c1', 'c4', 'c5'],  # two places never searched, and c4, the best of the first search
        ['c0', 'c3', 'c5'],  # c3, the last one never searched; c5, the best known; c0, searched longest ago
    ]


def test_budget_without_a_share_for_scores_is_a_rotation_through_the_places():
    scores = [{f'c{i}': i / 10 for i in range(6)}] * 3
    f = ActionBudgetFilter(max_actions=3, best_scored_share=0.0)
    assert _searched_in_each_search(f, _places(6), scores, searches=3) == [
        ['c0', 'c2', 'c4'], ['c1', 'c3', 'c5'], ['c0', 'c2', 'c4']]


def test_budget_searches_every_place_again_however_badly_it_scored():
    # 20 places, 4 a search: two of them are always the two that waited longest, so no place waits
    # longer than 10 searches, even the ones that always score worst.
    actions = _places(20)
    scores = [{a.name: int(a.name[1:]) / 20 for a in actions}] * 40
    searched = _searched_in_each_search(ActionBudgetFilter(max_actions=4), actions, scores, searches=40)
    assert all(len(names) == 4 for names in searched)
    for action in actions:
        turns = [-1] + [i for i, names in enumerate(searched) if action.name in names] + [40]
        assert max(later - earlier for earlier, later in zip(turns, turns[1:])) <= 10
    assert sum('c19' in names for names in searched) > sum('c0' in names for names in searched)  # the best more often


def test_budget_remembers_a_place_by_its_rank_in_its_search_not_by_its_raw_score():
    # c1 was the worst of search 1 with 0.6; c3 the best of search 2 with 0.3, after the scores fell.
    f = ActionBudgetFilter(max_actions=2)
    f.observe([(Conv('c0', 'conv0'), 0.9), (Conv('c1', 'conv1'), 0.6)], None)
    f.observe([(Conv('c2', 'conv2'), 0.1), (Conv('c3', 'conv3'), 0.3)], None)
    assert f.rank_within_type == {'Conv conv0': 0.75, 'Conv conv1': 0.25, 'Conv conv2': 0.25, 'Conv conv3': 0.75}
    # Search 3: c0 waited longest; then the best known: c0 and c3 are equal, c0 is taken already, so c3.
    assert [a.name for a in f.filter(_places(4), None)] == ['c0', 'c3']


class FakeScore:
    def __init__(self, score):
        self.score = score

    def score_and_train(self, gm, cfg):
        return self.score(gm, cfg), copy.deepcopy(gm)


class Model:
    def __init__(self):
        self.gm = []
        self.input_shape = (1,)
        self.input_dtype = None
        self.network_output_shapes = None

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
    monkeypatch.setattr(search.project_config, 'MCTS_FINALISTS', 0)  # no re-measured finalists: count search scores only
    return config, scored


def test_montecarlo2_searches_only_kept_groups_and_updates_the_filter(monkeypatch):
    scores = {'c': 0.9, 'w': 0.7, 'd': 0.2, 'l': 0.1}
    f = PlaceBanFilter(ban_fraction=0.5)
    config, scored = _config(monkeypatch, scores)
    config.simulation_action_filter = f

    first, _, _ = search.get_action(Model(), config)
    assert sorted(scored) == [['c'], ['d'], ['l'], ['w']]  # first search sees everything
    assert first.name == 'c' and set(f.banned) == {'Dropout', 'Linear'}

    scored.clear()
    search.get_action(Model(), config)
    assert sorted(scored) == [['c'], ['w']]  # banned groups are never built or scored
    assert f.banned == {'Dropout': 2, 'Linear': 2}  # half of all groups are still out: no new ban


def test_montecarlo2_searches_only_the_actions_in_the_budget(monkeypatch):
    f = ActionBudgetFilter(max_actions=2)
    config, scored = _config(monkeypatch, {'c0': 0.9, 'c1': 0.5, 'c2': 0.1, 'c3': 0.7})
    config.simulation_action_filter = f
    monkeypatch.setattr(search, 'generate_all_actions', lambda model, cfg: _places(4) if model.gm == [] else [])

    search.get_action(Model(), config)
    assert sorted(scored) == [['c0'], ['c2']]  # spread over the four places
    scored.clear()
    search.get_action(Model(), config)
    assert sorted(scored) == [['c0'], ['c1']]  # c1 was never searched; c0 was the better of the first search
    assert f.searches_observed == 2


def test_montecarlo2_without_filter_is_unchanged(monkeypatch):
    config, scored = _config(monkeypatch, {'c': 0.9, 'w': 0.7, 'd': 0.2, 'l': 0.1})
    search.get_action(Model(), config)
    search.get_action(Model(), config)
    assert len(scored) == 8


def test_board_records_the_filter_state(monkeypatch):
    from experiments.train_cifar10_exp013_action_replay import Phase3Board

    seen = []

    class RecordingBoard(Phase3Board):
        def on_simulation_finished(self, generation, **kwargs):
            seen.append(kwargs.get('action_filter'))
            return super().on_simulation_finished(generation, **kwargs)

    f = PlaceBanFilter(ban_fraction=0.5)
    config, _ = _config(monkeypatch, {'c': 0.9, 'w': 0.7, 'd': 0.2, 'l': 0.1}, board=RecordingBoard())
    config.simulation_action_filter = f
    search.get_action(Model(), config)
    search.get_action(Model(), config)

    assert seen[0]['actionsBefore'] == 4 and seen[0]['actionsAfter'] == 4
    assert seen[0]['bannedThisSearch'] == [] and seen[0]['bannedForNextSearch'] == ['Dropout', 'Linear']
    assert seen[1]['actionsAfter'] == 2 and seen[1]['bannedThisSearch'] == ['Dropout', 'Linear']
