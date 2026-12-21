import json
import math
import random
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

import growingnn as gnn
from growingnn.simulation.simulation_algorithms import boltzmann_search_alg as search


class Model:
    """Stands in for TracedModel: `gm` records the names of the applied actions."""

    def __init__(self):
        self.gm = []

    def param_count(self):
        return 100 + len(self.gm)

    def layers(self):
        return frozenset({"conv1", "conv2"})


class Action:
    def __init__(self, name, layers=()):
        self.name = name
        self.params = [*layers, 1.5]

    def execute(self, model):
        torch.rand(1)  # new weights use random numbers
        model.gm.append(self.name)


class WidenAction(Action):
    pass


class Scores:
    """Stands in for SimulationScore: an action gets the next of its scores every time it is measured (the last one
    again when there are no more)."""

    def __init__(self, scores_of_action):
        self.scores_of_action = scores_of_action
        self.measured = []  # the name of the action and the first random number of its training

    def score(self, gm, config):
        [name] = gm
        scores = self.scores_of_action[name]
        score = scores[min(self.times_measured()[name], len(scores) - 1)]
        self.measured.append((name, torch.rand(1).item()))
        return score

    def times_measured(self):
        return Counter(name for name, _ in self.measured)


def _algorithm(**settings):
    """The search with the library's defaults and *settings*."""
    return gnn.BoltzmannSearch(**settings)._running_config_settings()["simulation_alg"]


def _run(monkeypatch, scores_of_action, actions=None, algorithm=None, seed=0, **settings):
    """One search; returns its result, what it measured, and the search object."""
    actions = actions or [Action(name) for name in scores_of_action]
    monkeypatch.setattr(search, "generate_all_actions", lambda model, config: actions)
    random.seed(seed)
    algorithm = algorithm or _algorithm(**settings)
    scores = Scores(scores_of_action)
    result = algorithm.get_action(Model(), SimpleNamespace(simulation_score=scores, experiment_board=None))
    return result, scores, algorithm


def test_a_lucky_action_loses_its_lead_when_it_is_measured_again(monkeypatch):
    scores = {"lucky": [0.70, 0.50], "good": [0.64, 0.63, 0.65, 0.64], "bad": [0.40]}

    for seed in range(10):
        (action, depth, rollouts), _, _ = _run(monkeypatch, scores, seed=seed, rollouts_per_action=6, temperature=0.05)

        assert (action.name, depth, rollouts) == ("good", 1, 18)


def test_an_action_measured_once_wins_only_when_none_was_measured_again():
    once, twice = search.Candidate("once", 0.0), search.Candidate("twice", 0.0)
    once.scores, twice.scores = [0.70], [0.68, 0.62]
    best = search.BoltzmannSearchAlgorithm._best_candidate

    assert best([once, twice]) is twice
    twice.scores = [0.65]
    assert best([once, twice]) is once


def test_the_search_ends_after_its_rollouts(monkeypatch):
    equal_scores = {str(number): [0.5] for number in range(10)}

    for settings, expected_rollouts in (({}, 70), ({"rollouts_per_action": 1.25}, 13), ({"max_rollouts": 7}, 7)):
        (_, _, rollouts), scores, _ = _run(monkeypatch, equal_scores, **settings)

        assert rollouts == len(scores.measured) == expected_rollouts


def test_a_good_action_is_measured_more_often_without_a_limit_and_no_action_is_forgotten(monkeypatch):
    scores = {"good": [0.60], **{f"bad {number}": [0.55] for number in range(9)}}

    _, measured, _ = _run(monkeypatch, scores, rollouts_per_action=7, max_rollouts=1000)

    times = measured.times_measured()
    assert times["good"] > 10 and min(times.values()) >= 1


def test_every_action_gets_the_same_training_seeds_in_the_same_order(monkeypatch):
    _, scores, _ = _run(monkeypatch, {"a": [0.5], "b": [0.5]}, rollouts_per_action=4)

    first_numbers = {name: [number for measured, number in scores.measured if measured == name] for name in "ab"}
    assert first_numbers["a"] == first_numbers["b"]
    assert len(set(first_numbers["a"])) == 4


def test_the_model_and_the_listed_actions_stay_untouched(monkeypatch):
    model, action = Model(), Action("a")
    monkeypatch.setattr(search, "generate_all_actions", lambda model, config: [action])
    random_state = torch.get_rng_state()

    chosen, _, _ = _algorithm().get_action(
        model, SimpleNamespace(simulation_score=Scores({"a": [0.5]}), experiment_board=None))

    assert chosen is action and model.gm == []
    assert torch.equal(torch.get_rng_state(), random_state)


def _drawn(algorithm, candidates, draws=6000):
    random.seed(0)
    return Counter(algorithm._draw_candidate(candidates).action for _ in range(draws))


def test_candidates_are_drawn_with_the_written_probabilities():
    algorithm = _algorithm(temperature=0.1, explore_weight=2.0)
    candidates = [search.Candidate(name, prescore) for name, prescore in
                  (("better", 0), ("worse", 0), ("new", 0.0), ("new with a high prescore", 0.1))]
    candidates[0].scores, candidates[1].scores = [0.6, 0.6], [0.5]
    weights = [math.exp(0.5), math.exp(-0.5), 2 / (1 + math.e), 2 * math.e / (1 + math.e)]

    drawn = _drawn(algorithm, candidates)

    for candidate, weight in zip(candidates, weights):
        assert drawn[candidate.action] / 6000 == pytest.approx(weight / sum(weights), abs=0.02), candidate.action


def test_every_measurement_past_the_patience_multiplies_the_chance_by_the_decay():
    algorithm = _algorithm(visit_patience=2, visit_decay=0.5)
    often, seldom = search.Candidate("often", 0), search.Candidate("seldom", 0)
    often.scores, seldom.scores = [0.5] * 4, [0.5] * 2  # two measurements past the patience: a quarter of the chance

    assert _drawn(algorithm, [often, seldom])["often"] / 6000 == pytest.approx(0.2, abs=0.02)


def test_a_tiny_temperature_and_a_failed_training_are_no_problem(monkeypatch):
    scores = {"a": [float("nan")], "b": [0.9], "c": [0.1]}

    (action, _, _), _, _ = _run(monkeypatch, scores, temperature=1e-9, rollouts_per_action=4)

    assert action.name != "a"


def test_very_many_measurements_do_not_break_the_strength_of_a_measured_action():
    log_strength = search.log_strength_of_measured_action(0.4, 0.4, 5000, 0.0025, visit_patience=3, visit_decay=0.1)

    assert math.isfinite(log_strength) and log_strength < -10_000  # 0.1 ** 4997 itself would round to zero


class DeleteAction(Action):
    pass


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


def test_in_the_first_search_every_action_has_the_middle_ranks(monkeypatch):
    actions = [WidenAction("w", ["conv1"]), DeleteAction("d", ["fc"])]
    monkeypatch.setattr(search, "generate_all_actions", lambda model, config: actions)

    candidates = _algorithm(prescore_weight=0.01)._list_candidates(Model(), None)

    assert [candidate.prescore for candidate in candidates] == pytest.approx([0.01 * (0.5 + 0.5)] * 2)


def test_the_next_search_prefers_the_types_and_layers_that_did_well(monkeypatch):
    actions = [WidenAction("good", ["conv1"]), Action("bad", ["conv2"])]
    _, _, algorithm = _run(monkeypatch, {"good": [0.9], "bad": [0.1]}, actions, rollouts_per_action=4,
                           prescore_weight=0.01)

    good, bad = algorithm._list_candidates(Model(), None)

    assert good.prescore == pytest.approx(0.01 * (0.75 + 0.75))
    assert bad.prescore == pytest.approx(0.01 * (0.25 + 0.25))


def test_no_possible_action_gives_no_action(monkeypatch):
    monkeypatch.setattr(search, "generate_all_actions", lambda model, config: [])

    assert _algorithm().get_action(Model(), SimpleNamespace(experiment_board=None)) == (None, 0, 0)


def test_settings_that_are_not_allowed_are_refused():
    for settings in ({"max_rollouts": 0}, {"visit_patience": -1}, {"visit_decay": 0.0}, {"visit_decay": 1.1},
                     {"rollouts_per_action": 0}, {"temperature": 0.0},
                     {"explore_weight": 0.0}, {"prescore_weight": -0.1}):
        with pytest.raises(ValueError):
            _algorithm(**settings)


def test_the_board_gets_every_measured_action_and_all_its_scores(monkeypatch, tmp_path):
    from growingnn.board.experiment_board import ExperimentBoard

    monkeypatch.setattr(search, "generate_all_actions", lambda model, config: [Action("a"), Action("b")])
    random.seed(0)
    config = SimpleNamespace(simulation_score=Scores({"a": [0.5, 0.7], "b": [0.4]}),
                             experiment_board=ExperimentBoard(tmp_path))

    algorithm = _algorithm(rollouts_per_action=2, visit_patience=1, visit_decay=1e-9, temperature=1.0)  # each twice
    action, _, rollouts = algorithm.get_action(Model(), config)

    report = json.loads((tmp_path / "simulations" / "simulation_gen_0.json").read_text())
    first, second = report["candidates"]
    assert (report["rollouts"], report["actionChosen"], rollouts) == (4, str(action), 4)
    assert (first["action"], first["chosen"], second["chosen"]) == (str(action), True, False)
    assert (first["measuredScores"], first["visits"]) == ([0.5, 0.7], 2)
    assert first["score"] == first["compositeScore"] == pytest.approx(0.6)
    assert report["searchTree"]["children"][0]["finalScore"] == pytest.approx(0.6)
