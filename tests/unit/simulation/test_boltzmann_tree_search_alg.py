import json
import math
import random
import statistics
from types import SimpleNamespace

import pytest
import torch
import torch.fx as fx
import torch.nn as nn

from growingnn.simulation.simulation_algorithms import boltzmann_tree_search_alg as search


class Model:
    """Stands in for TracedModel: `gm` records the names of the applied actions."""

    def __init__(self):
        self.gm = []
        self.parameters = 100

    def param_count(self):
        return self.parameters

    def layers(self):
        return frozenset({"conv1", "conv2", "fc"})


class Action:
    def __init__(self, name, layers=(), added_parameters=0):
        self.name = name
        self.params = [*layers, 1.5]
        self.added_parameters = added_parameters

    def execute(self, model):
        model.gm.append(self.name)
        model.parameters += self.added_parameters


class WidenAction(Action):
    pass


class DeleteAction(Action):
    pass


class FakeScore:
    """Stands in for SimulationScore: scores a model by `score_of_model` and records what it scored."""

    def __init__(self, score_of_model=lambda gm: 0.5, weights=None):
        self.score_of_model = score_of_model
        self.scored_models = []
        self.weights = weights or {"weight_countW": 0.0}

    def score(self, gm, config):
        self.scored_models.append(list(gm))
        return self.score_of_model(gm)


def _config(score=None):
    return SimpleNamespace(simulation_score=score or FakeScore(), experiment_board=None,
                           simulation_action_filter=None)


def _actions_named(names):
    return lambda model, config: [Action(name) for name in names]


def _numbered_actions(count):
    """*count* actions for any model; an action's name says which model it was listed for."""
    return lambda model, config: [Action(f"{'/'.join(model.gm)}#{i}") for i in range(count)]


def _search(**settings):
    return search.BoltzmannTreeSearchAlgorithm(**settings)


# --- the numbers of the choice ---------------------------------------------------------------------


def test_a_scored_candidate_counts_fully_up_to_the_patience_and_then_falls_by_the_decay_per_visit():
    counts = [math.exp(search.log_strength_of_scored_candidate(0.4, 0.4, visits, 0.045, visit_patience=3,
                                                                 visit_decay=0.5))
              for visits in (1, 3, 4, 5, 6)]

    assert counts == pytest.approx([1.0, 1.0, 0.5, 0.25, 0.125])


def test_very_many_visits_do_not_break_the_strength_of_a_scored_candidate():
    log_strength = search.log_strength_of_scored_candidate(0.4, 0.4, 5000, 0.045, visit_patience=3, visit_decay=0.1)

    assert math.isfinite(log_strength) and log_strength < -10_000  # 0.1 ** 4997 itself would round to zero


def test_weight_of_new_candidates_follows_the_mean_score_as_strongly_as_level_influence_says():
    at_half = search.weight_of_new_candidates(0.5, explore_weight=3.0, level_influence=2.0)
    at_low = search.weight_of_new_candidates(0.2, explore_weight=3.0, level_influence=2.0)
    at_high = search.weight_of_new_candidates(0.9, explore_weight=3.0, level_influence=2.0)

    assert at_half == pytest.approx(3.0)
    assert at_low == pytest.approx(7.68) and at_high == pytest.approx(0.12)
    for mean_score in (0.0, 0.2, 0.9, 1.0):
        assert search.weight_of_new_candidates(mean_score, explore_weight=3.0, level_influence=0.0) == 3.0


def test_probability_of_a_new_candidate_is_its_weight_against_the_strengths_of_the_scored():
    # Two scored candidates with the mean score and one visit count 1 each; the new ones count 3 together.
    log_strengths = [search.log_strength_of_scored_candidate(0.4, 0.4, 1, 0.045, 3, 0.5)] * 2

    assert search.probability_of_a_new_candidate(log_strengths, 3.0) == pytest.approx(3.0 / 5.0)
    assert search.probability_of_a_new_candidate([], 3.0) == 1.0
    assert search.probability_of_a_new_candidate(log_strengths, 0.0) == 0.0


def test_a_very_small_temperature_gives_finite_probabilities():
    log_strengths = [search.log_strength_of_scored_candidate(score, 0.5, 1, 0.0004, 3, 0.5)
                     for score in (0.1, 0.5, 0.9)]

    probability = search.probability_of_a_new_candidate(log_strengths, 3.0)

    assert 0.0 <= probability <= 1.0 and math.isfinite(probability)
    assert search.index_drawn_by_log_weights(log_strengths) == 2  # the best one outweighs the others completely


def test_softmax_draw_follows_the_values():
    random.seed(0)
    draws = [search.index_drawn_by_softmax([0.0, 0.1], temperature=0.1) for _ in range(4000)]

    # exp(1) = 2.72 times more likely: 73% of the draws.
    assert statistics.fmean(draws) == pytest.approx(math.e / (1 + math.e), abs=0.03)


def test_the_number_of_actions_that_are_not_scored_does_not_change_how_often_a_new_one_is_tried(monkeypatch):
    def scored_root_actions(number_of_actions):
        monkeypatch.setattr(search, "generate_all_actions", _numbered_actions(number_of_actions))
        random.seed(0)
        counts = []
        for _ in range(12):
            algorithm = _search(max_rollouts=60, level_influence=0.0)
            score = FakeScore()
            algorithm.get_action(Model(), _config(score))
            counts.append(sum(1 for scored in score.scored_models if len(scored) == 1))
        return statistics.fmean(counts)

    assert scored_root_actions(100) == pytest.approx(scored_root_actions(2000), abs=2.5)


def test_a_search_scores_about_as_many_root_actions_as_the_analysis_simulated(monkeypatch):
    """Design note: 1,000 actions, 100 rollouts, equal scores, level_influence 0 -> about 26 root actions."""
    monkeypatch.setattr(search, "generate_all_actions", _numbered_actions(1000))
    random.seed(0)
    counts = []
    for _ in range(12):
        score = FakeScore()
        _search(max_rollouts=100, level_influence=0.0).get_action(Model(), _config(score))
        counts.append(sum(1 for scored in score.scored_models if len(scored) == 1))

    assert statistics.fmean(counts) == pytest.approx(26, abs=3)


# --- one search ----------------------------------------------------------------------------------------


def test_every_rollout_scores_exactly_one_candidate(monkeypatch):
    monkeypatch.setattr(search, "generate_all_actions", _numbered_actions(50))
    random.seed(0)
    score = FakeScore()

    action, max_depth, rollouts = _search(max_rollouts=30).get_action(Model(), _config(score))

    assert rollouts == 30 and len(score.scored_models) == 30
    assert len({tuple(scored) for scored in score.scored_models}) == 30  # no candidate is scored twice
    assert action is not None and max_depth == max(len(scored) for scored in score.scored_models)


def test_a_child_is_scored_as_the_root_model_with_both_actions_and_nothing_trained(monkeypatch):
    monkeypatch.setattr(search, "generate_all_actions", _actions_named(["a"]))
    random.seed(0)
    score = FakeScore()
    root_model = Model()

    _search(max_rollouts=3, rollouts_per_root_action=3).get_action(root_model, _config(score))

    # One action per candidate: the search can only go down. Each model is built again from the root.
    assert score.scored_models == [["a"], ["a", "a"], ["a", "a", "a"]]
    assert root_model.gm == []


def _candidate_scored_below(parent, score):
    candidate = search.Candidate(parent, "action")
    candidate.score = candidate.own_score = score
    candidate.visits = 1
    parent.scored_candidates.append(candidate)
    return candidate


def _action_after_its_children(scores_of_children, own_score=0.60, **settings):
    """A root action whose children were scored one after another."""
    algorithm = _search(**settings)
    action = _candidate_scored_below(search.Candidate(None, None), own_score)
    for score in scores_of_children:
        _candidate_scored_below(action, score)
        algorithm._update_scores_above([action])
    return action


def test_normal_children_do_not_change_the_score_of_an_action():
    # Every child scores 0.02 lower than the action, so that is what a normal child does here.
    action = _action_after_its_children([0.58, 0.58, 0.58, 0.58])

    assert action.score == pytest.approx(0.60)
    assert (action.own_score, action.visits) == (0.60, 5)


def test_one_terrible_child_lowers_an_action_by_no_more_than_the_limit():
    # Differences to the action: -0.01, 0, -0.02, -0.30. Normal is -0.015, the typical distance from it 0.01.
    action = _action_after_its_children([0.59, 0.60, 0.58, 0.30], child_score_weight=0.25, bad_child_limit=3.0)

    surprises = 0.005 + 0.015 - 0.005 - 3 * 0.01  # the last one is really -0.285
    assert action.score == pytest.approx(0.60 + 0.25 * surprises / (1 + 4 * 0.25))


def test_a_very_good_child_counts_fully():
    action = _action_after_its_children([0.59, 0.60, 0.58, 0.90], child_score_weight=0.25, bad_child_limit=3.0)

    # Normal is -0.005 now, and 0.90 is 0.305 better than that.
    surprises = -0.005 + 0.005 - 0.015 + 0.305
    assert action.score == pytest.approx(0.60 + 0.25 * surprises / (1 + 4 * 0.25))


def test_many_bad_children_lower_an_action_more_than_one():
    normal_action = [0.59, 0.60, 0.58, 0.59, 0.60, 0.58, 0.59]

    with_one = _action_after_its_children([*normal_action, 0.30])
    with_three = _action_after_its_children([*normal_action, 0.30, 0.30, 0.30])

    assert with_three.score < with_one.score < 0.60


def test_the_child_settings_say_how_much_children_count():
    children = [0.59, 0.60, 0.58, 0.30]

    assert _action_after_its_children(children, child_score_weight=0.0).score == 0.60
    assert _action_after_its_children(children, bad_child_limit=0.0).score > 0.60  # only the good ones count
    assert (_action_after_its_children(children, bad_child_limit=20.0).score
            < _action_after_its_children(children, bad_child_limit=3.0).score)
    assert (_action_after_its_children(children, child_score_weight=1.0).score
            < _action_after_its_children(children, child_score_weight=0.25).score)


def test_the_order_of_the_children_does_not_matter():
    children = [0.59, 0.30, 0.62, 0.58, 0.60]

    assert (_action_after_its_children(children).score
            == pytest.approx(_action_after_its_children(children[::-1]).score))


def test_a_child_whose_training_failed_is_only_a_bad_child():
    action = _action_after_its_children([0.59, 0.60, 0.58, float("nan")])

    assert 0.59 < action.score < 0.60


def test_a_score_goes_up_the_tree_from_parent_to_parent():
    algorithm = _search(child_score_weight=0.5)
    root = search.Candidate(None, None)
    action = _candidate_scored_below(root, 0.60)
    child = _candidate_scored_below(action, 0.60)
    for _ in range(3):  # normal here: a child scores what its parent scores
        _candidate_scored_below(child, 0.60)
    grandchild = _candidate_scored_below(child, 0.90)

    algorithm._update_scores_above([action, child])

    assert child.score == pytest.approx(0.60 + 0.5 * 0.30 / (1 + 4 * 0.5))
    assert action.score == pytest.approx(0.60 + 0.5 * (child.score - 0.60) / (1 + 0.5))  # only through the child
    assert (action.visits, child.visits, grandchild.visits) == (2, 2, 1)
    assert (action.own_score, child.own_score) == (0.60, 0.60)


def test_a_child_scored_by_the_search_changes_the_action_above_it(monkeypatch):
    monkeypatch.setattr(search, "generate_all_actions", _actions_named(["a"]))
    random.seed(0)
    scores = {1: 0.6, 2: 0.6, 3: 0.6, 4: 0.6, 5: 0.9}
    algorithm = _search(child_score_weight=0.5)
    root = search.Candidate(None, None)
    algorithm._root_model, algorithm._running_config = Model(), _config(FakeScore(lambda gm: scores[len(gm)]))
    algorithm._search_seed = 0

    action, *_below = [algorithm._run_one_rollout(root) for _ in range(5)]

    assert action.visits == 5
    assert action.score > action.own_score == 0.6


def test_a_candidate_without_actions_is_closed_and_the_rollout_starts_again(monkeypatch):
    # The root allows two actions; no model after an action allows a further one.
    monkeypatch.setattr(search, "generate_all_actions",
                        lambda model, config: [Action("a"), Action("b")] if not model.gm else [])
    random.seed(0)
    score = FakeScore(lambda gm: {"a": 0.3, "b": 0.7}[gm[0]])

    action, max_depth, rollouts = _search(max_rollouts=10).get_action(Model(), _config(score))

    # Both root actions are scored, then both are closed and the search ends before the budget.
    assert sorted(score.scored_models) == [["a"], ["b"]]
    assert (rollouts, max_depth) == (2, 1)
    assert action.name == "b"  # a closed root action can still be chosen


def test_the_result_is_the_scored_root_action_with_the_highest_score(monkeypatch):
    names = [f"action{i}" for i in range(6)]
    monkeypatch.setattr(search, "generate_all_actions",
                        lambda model, config: [Action(name) for name in names] if not model.gm else [])
    random.seed(0)
    score = FakeScore(lambda gm: names.index(gm[0]) / 10)

    action, _, rollouts = _search(max_rollouts=6).get_action(Model(), _config(score))

    assert rollouts == 6 and action.name == "action5"


def test_a_root_action_whose_training_failed_is_the_worst(monkeypatch):
    names = ["failed", "good", "bad"]
    monkeypatch.setattr(search, "generate_all_actions",
                        lambda model, config: [Action(name) for name in names] if not model.gm else [])
    random.seed(0)
    score = FakeScore(lambda gm: {"failed": float("nan"), "good": 0.6, "bad": 0.1}[gm[0]])
    algorithm = _search(max_rollouts=3)

    action, _, rollouts = algorithm.get_action(Model(), _config(score))

    assert rollouts == 3 and action.name == "good"
    assert algorithm.previous_search_scores.rank_of_action_type  # the failed one did not empty the memory


def test_no_actions_returns_no_action(monkeypatch):
    monkeypatch.setattr(search, "generate_all_actions", lambda model, config: [])

    assert _search().get_action(Model(), _config()) == (None, 0, 0)


def test_the_budget_is_a_multiple_of_the_root_actions_up_to_the_cap():
    algorithm = _search(max_rollouts=50, rollouts_per_root_action=1.5)

    assert algorithm._number_of_rollouts(10) == 15
    assert algorithm._number_of_rollouts(11) == 17  # rounded up
    assert algorithm._number_of_rollouts(1000) == 50


def test_an_action_filter_is_refused(monkeypatch):
    monkeypatch.setattr(search, "generate_all_actions", _actions_named(["a"]))
    config = _config()
    config.simulation_action_filter = object()

    with pytest.raises(ValueError, match="action filter"):
        _search().get_action(Model(), config)


def test_all_scorings_of_one_search_set_the_same_seed(monkeypatch):
    monkeypatch.setattr(search, "generate_all_actions", _numbered_actions(20))
    random.seed(0)
    seeds = []
    set_seed = torch.manual_seed
    monkeypatch.setattr(search.torch, "manual_seed", lambda seed: (seeds.append(seed), set_seed(seed))[1])

    _search(max_rollouts=8).get_action(Model(), _config())

    assert len(set(seeds)) == 1 and len(seeds) >= 16  # once for building and once for scoring, per candidate


def test_settings_that_are_not_allowed_are_refused_with_a_reason():
    for settings in ({"temperature": 0.0}, {"visit_decay": 0.0}, {"visit_decay": 1.5}, {"max_rollouts": 0},
                     {"explore_weight": 0.0}, {"child_score_weight": 2.0}, {"bad_child_limit": -1.0},
                     {"prescore_layer": -0.1}):
        with pytest.raises(ValueError):
            _search(**settings)


def test_defaults_are_read_from_the_config_when_the_search_is_made(monkeypatch):
    monkeypatch.setattr(search.project_config, "BTS_TEMPERATURE", 0.2)
    monkeypatch.setattr(search.project_config, "BTS_VISIT_PATIENCE", 7)

    algorithm = _search(explore_weight=1.0)

    assert (algorithm.temperature, algorithm.visit_patience, algorithm.explore_weight) == (0.2, 7, 1.0)


# --- the board ---------------------------------------------------------------------------------------------


def test_a_search_reports_its_scored_candidates_and_its_tree_to_the_board(monkeypatch, tmp_path):
    from growingnn.board.experiment_board import ExperimentBoard

    monkeypatch.setattr(search, "generate_all_actions", _numbered_actions(30))
    random.seed(0)
    config = _config()
    config.experiment_board = ExperimentBoard(tmp_path)

    action, max_depth, rollouts = _search(max_rollouts=20).get_action(Model(), config)

    report = json.loads((tmp_path / "simulations" / "simulation_gen_0.json").read_text())
    assert (report["rollouts"], report["maxDepth"], report["actionChosen"]) == (20, max_depth, str(action))
    candidates = report["candidates"]
    assert [row["score"] for row in candidates] == sorted((row["score"] for row in candidates), reverse=True)
    assert [row["action"] for row in candidates if row["chosen"]] == [str(action)]
    assert all({"prescore", "ownScore", "closed", "visits", "paramCount"} <= set(row) for row in candidates)

    def scored_candidates_below(node):
        return sum(1 + scored_candidates_below(child) for child in node["children"])

    tree = report["searchTree"]
    assert scored_candidates_below(tree) == 20 and tree["visits"] == 20
    assert len(tree["children"]) == len(candidates)  # one row for every scored root action
    assert sum(row["visits"] for row in candidates) == 20  # every rollout went through one root action


def test_the_board_names_the_search_by_its_class(tmp_path):
    from growingnn.board.experiment_board import ExperimentBoard
    from growingnn.core.config import RunningConfig
    from growingnn.simulation.simulation_algorithms import montecarlo_alg_2

    board = ExperimentBoard(tmp_path)

    board.bind_config(RunningConfig(generations=1, epochs=1, simulation_alg=_search()))
    name_of_the_object = board._config_snapshot["simulationAlgorithm"]
    board.bind_config(RunningConfig(generations=1, epochs=1, simulation_alg=montecarlo_alg_2))

    assert name_of_the_object == "BoltzmannTreeSearchAlgorithm"
    assert board._config_snapshot["simulationAlgorithm"] == montecarlo_alg_2.__name__


# --- prescore and memory ---------------------------------------------------------------------------------


def _only_ranks(**settings):
    """A search whose prescore has no random part, so the prescores show the ranks alone."""
    return _search(prescore_random=0.0, prescore_parameters=0.0, **settings)


def test_in_the_first_search_every_action_has_the_middle_ranks(monkeypatch):
    actions = [WidenAction("w", ["conv1"]), DeleteAction("d", ["fc"])]
    algorithm = _only_ranks(prescore_action_type=0.1, prescore_layer=0.3)
    algorithm._running_config = _config()

    prescores = algorithm._prescores_of_actions(actions, Model())

    assert list(prescores) == pytest.approx([0.1 * 0.5 + 0.3 * 0.5] * 2)


def test_after_a_search_the_ranks_follow_the_mean_scores_of_types_and_layers():
    previous = search.PreviousSearchScores()

    previous.remember(
        [(WidenAction("w1", ["conv1"]), 0.6), (WidenAction("w2", ["conv2"]), 0.8),
         (DeleteAction("d1", ["conv1", "channels"]), 0.2)],
        layer_names=frozenset({"conv1", "conv2", "fc"}),
    )

    # Types: Delete 0.2 is the worse of two, Widen 0.7 the better.
    assert previous.rank_for_action_type(DeleteAction("x")) == 0.25
    assert previous.rank_for_action_type(WidenAction("x")) == 0.75
    assert previous.rank_for_action_type(Action("x")) == 0.5  # a type the search did not measure
    # Layers: conv1 has the mean 0.4, conv2 has 0.8; "channels" is not a layer; fc was not measured.
    assert previous.rank_for_layers(Action("x", ["conv1"]), {"conv1", "conv2", "fc"}) == 0.25
    assert previous.rank_for_layers(Action("x", ["conv1", "conv2"]), {"conv1", "conv2", "fc"}) == 0.5
    assert previous.rank_for_layers(Action("x", ["fc"]), {"conv1", "conv2", "fc"}) == 0.5
    assert "channels" not in previous.rank_of_layer


def test_a_search_remembers_its_root_actions_for_the_next_one_and_forgets_the_one_before(monkeypatch):
    first_list = [WidenAction("w", ["conv1"]), DeleteAction("d", ["fc"])]
    second_list = [Action("plain", ["conv2"])]
    lists = iter([first_list, second_list])
    current = {}

    def root_actions_then_none(model, config):
        if not model.gm:
            current["actions"] = next(lists)
            return current["actions"]
        return []

    monkeypatch.setattr(search, "generate_all_actions", root_actions_then_none)
    random.seed(0)
    algorithm = _search(max_rollouts=5)
    score = FakeScore(lambda gm: {"w": 0.9, "d": 0.1, "plain": 0.5}[gm[0]])

    algorithm.get_action(Model(), _config(score))
    after_first = dict(algorithm.previous_search_scores.rank_of_action_type)
    algorithm.get_action(Model(), _config(score))

    assert after_first == {"DeleteAction": 0.25, "WidenAction": 0.75}
    assert algorithm.previous_search_scores.rank_of_action_type == {"Action": 0.5}
    assert algorithm.previous_search_scores.rank_of_layer == {"conv2": 0.5}


def test_the_parameter_part_lowers_the_prescore_of_actions_that_add_parameters(monkeypatch):
    actions = [Action("small", added_parameters=10), Action("double", added_parameters=100),
               Action("huge", added_parameters=900), Action("shrink", added_parameters=-50)]
    algorithm = _search(prescore_action_type=0.0, prescore_layer=0.0, prescore_random=0.0,
                        prescore_parameters=0.2)
    algorithm._running_config = _config(FakeScore(weights={"weight_countW": 0.5}))

    prescores = algorithm._prescores_of_actions(actions, Model())

    # 0.2 * 0.5 * share of added parameters, the share cut to the range 0 to 1.
    assert list(prescores) == pytest.approx([-0.01, -0.1, -0.1, 0.0])


def test_the_parameter_part_is_left_out_without_a_parameter_weight_and_for_long_lists(monkeypatch):
    applied = []
    actions = [Action(f"a{i}", added_parameters=100) for i in range(4)]
    for action in actions:
        action.execute = lambda model, name=action.name: applied.append(name)
    algorithm = _search(prescore_action_type=0.0, prescore_layer=0.0, prescore_random=0.0,
                        prescore_parameters=0.2)

    algorithm._running_config = _config(FakeScore(weights={"weight_countW": 0.0}))
    without_parameter_weight = algorithm._prescores_of_actions(actions, Model())
    monkeypatch.setattr(search.project_config, "BTS_PARAMETER_PRESCORE_MAX_CANDIDATES", 3)
    algorithm._running_config = _config(FakeScore(weights={"weight_countW": 0.5}))
    for_a_long_list = algorithm._prescores_of_actions(actions, Model())

    assert list(without_parameter_weight) == [0.0] * 4 and list(for_a_long_list) == [0.0] * 4
    assert applied == []  # no action was applied to a copy


# --- with the real actions -----------------------------------------------------------------------------


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.fc = nn.Linear(4 * 8 * 8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv(x))
        x = torch.nn.functional.adaptive_avg_pool2d(x, (8, 8))
        return self.fc(x.flatten(1))


def test_building_a_candidate_twice_gives_the_same_layers_and_the_same_weights():
    """The search keeps no model: it applies a candidate's actions to the root model again whenever it
    needs the model. That is right only if the same actions give the same network every time."""
    from growingnn.actions.registry import generate_all_actions
    from growingnn.core.config import RunningConfig
    from growingnn.core.traced_model import TracedModel

    torch.manual_seed(0)
    random.seed(0)
    config = RunningConfig(generations=1, epochs=1, criterion=nn.CrossEntropyLoss())
    root_model = TracedModel.create(fx.symbolic_trace(_TinyNet()), (1, 3, 8, 8))
    algorithm = _search()
    algorithm._root_model, algorithm._running_config, algorithm._search_seed = root_model, config, 1234
    root = search.Candidate(None, None)

    first_action_of_each_type = {}
    for action in generate_all_actions(root_model, config):
        first_action_of_each_type.setdefault(type(action), action)
    assert len(first_action_of_each_type) >= 3

    checked = 0
    for first_action in first_action_of_each_type.values():
        first_action_as_listed = str(first_action.params)
        parent = search.Candidate(root, first_action)
        second_action_of_each_type = {}
        for action in generate_all_actions(algorithm._build_model(parent), config):
            second_action_of_each_type.setdefault(type(action), action)
        for second_action in second_action_of_each_type.values():
            child = search.Candidate(parent, second_action)
            torch.manual_seed(checked)  # whatever the random state is before, the build gives the same model
            once = algorithm._build_model(child)
            torch.manual_seed(checked + 1000)
            again = algorithm._build_model(child)
            once.probe(), again.probe()  # both networks run
            weights_once, weights_again = once.gm.state_dict(), again.gm.state_dict()
            assert list(weights_once) == list(weights_again), (first_action, second_action)
            for name in weights_once:
                assert torch.equal(weights_once[name], weights_again[name]), (first_action, second_action, name)
            checked += 1
        # An action holds its new layer; building models with it must not change that layer.
        assert str(first_action.params) == first_action_as_listed
    assert checked >= 9


def test_models_built_with_the_same_action_do_not_share_a_layer():
    """An action puts the layer object it holds into the model. Two models built from one action
    would share that layer, and a change in one would reach the other, so a copy is applied."""
    from growingnn.actions.registry import generate_all_actions
    from growingnn.core.config import RunningConfig
    from growingnn.core.traced_model import TracedModel

    torch.manual_seed(0)
    random.seed(0)
    config = RunningConfig(generations=1, epochs=1, criterion=nn.CrossEntropyLoss())
    root_model = TracedModel.create(fx.symbolic_trace(_TinyNet()), (1, 3, 8, 8))
    algorithm = _search()
    algorithm._root_model, algorithm._running_config, algorithm._search_seed = root_model, config, 1234
    actions_with_a_new_layer = [action for action in generate_all_actions(root_model, config)
                                if any(isinstance(parameter, nn.Module) for parameter in action.params)]
    assert actions_with_a_new_layer

    for action in actions_with_a_new_layer[:5]:
        candidate = search.Candidate(search.Candidate(None, None), action)
        first, second = algorithm._build_model(candidate), algorithm._build_model(candidate)  # both kept alive
        layers_of_first = {id(module) for module in first.gm.modules()}
        layers_of_second = {id(module) for module in second.gm.modules()}
        layers_held_by_action = {id(parameter) for parameter in action.params if isinstance(parameter, nn.Module)}

        assert not layers_of_first & layers_of_second
        assert not layers_of_first & layers_held_by_action
