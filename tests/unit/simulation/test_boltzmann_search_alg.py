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
        self.epochs = []  # how long each of these trainings was

    def score(self, gm, config):
        [name] = gm
        scores = self.scores_of_action[name]
        score = scores[min(self.times_measured()[name], len(scores) - 1)]
        self.measured.append((name, torch.rand(1).item()))
        self.epochs.append(config.simulation_scheduler.simulation_epochs)
        return score

    def times_measured(self):
        return Counter(name for name, _ in self.measured)


def _config(scores, board=None):
    return SimpleNamespace(simulation_score=scores, experiment_board=board,
                           simulation_scheduler=SimpleNamespace(simulation_epochs=10))


def _measured(action, scores, epochs=10):
    """A candidate with these scores; *epochs* is one number for all of them or one for each."""
    candidate = search.Candidate(action, prescore=0.0)
    candidate.scores = scores
    candidate.scoring_epochs = [epochs] * len(scores) if isinstance(epochs, int) else epochs
    return candidate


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
    result = algorithm.get_action(Model(), _config(scores))
    return result, scores, algorithm


def test_a_lucky_action_loses_its_lead_when_it_is_measured_again(monkeypatch):
    scores = {"lucky": [0.70, 0.50], "good": [0.64, 0.63, 0.65, 0.64], "bad": [0.40]}

    for seed in range(10):
        (action, depth, rollouts), _, _ = _run(monkeypatch, scores, seed=seed, rollouts_per_action=6, temperature=0.05)

        assert (action.name, depth, rollouts) == ("good", 1, 18)


def test_an_action_measured_once_wins_only_when_none_was_measured_again():
    once, twice = _measured("once", [0.70]), _measured("twice", [0.68, 0.62])
    final_scores = _algorithm()._scores_of_the_final_choice

    assert final_scores([once, twice]) == {twice: pytest.approx(0.65)}
    assert final_scores([once, _measured("also once", [0.65])])[once] == 0.70


def test_the_final_choice_takes_the_mean_or_the_maximum():
    steady, lucky, once = _measured("steady", [0.62, 0.63]), _measured("lucky", [0.50, 0.70]), _measured("once", [0.9])

    by_mean = _algorithm()._scores_of_the_final_choice([steady, lucky, once])
    by_maximum = _algorithm(final_choice="maximum")._scores_of_the_final_choice([steady, lucky, once])

    assert by_mean == {steady: pytest.approx(0.625), lucky: pytest.approx(0.60)}
    assert by_maximum == {steady: 0.63, lucky: 0.70}


def test_the_maximum_does_not_change_which_actions_are_measured(monkeypatch):
    scores = {"steady": [0.62], "lucky": [0.60, 0.70, 0.60], "bad": [0.50]}
    (by_mean, _, _), measured_with_mean, _ = _run(monkeypatch, scores, temperature=0.05)
    (by_maximum, _, _), measured_with_maximum, _ = _run(monkeypatch, scores, temperature=0.05, final_choice="maximum")

    assert [name for name, _ in measured_with_mean.measured] == [name for name, _ in measured_with_maximum.measured]
    assert (by_mean.name, by_maximum.name) == ("steady", "lucky")


def test_later_rollouts_train_longer_in_equal_parts(monkeypatch):
    _, scores, _ = _run(monkeypatch, {"a": [0.5], "b": [0.5]}, rollouts_per_action=6, scoring_epochs=(5, 10, 20))
    assert scores.epochs == [5] * 4 + [10] * 4 + [20] * 4

    _, scores, _ = _run(monkeypatch, {"a": [0.5], "b": [0.5]}, rollouts_per_action=2, scoring_epochs=7)
    assert scores.epochs == [7] * 4


def test_scoring_epochs_from_3_to_17_train_at_most_7_epochs_less_than_10_in_every_rollout(monkeypatch):
    from_3_to_17 = tuple(range(3, 18))  # 15 lengths, 10 on average
    # (possible actions, max_rollouts, rollouts of the search, epochs it trains less than 10 in every rollout)
    searches = ((15, 1000, 105, 0), (30, 1000, 210, 0),  # the rollouts divide by 15: the same training
                (20, 1000, 140, 5), (9, 1000, 63, 6), (4, 1000, 28, 7), (22, 1000, 154, 7),
                (30, 100, 100, 5),  # cut by max_rollouts
                (1, 1000, 7, 7))  # fewer rollouts than lengths: 3, 5, ..., 15

    for possible_actions, max_rollouts, expected_rollouts, epochs_less in searches:
        equal_scores = {str(number): [0.5] for number in range(possible_actions)}

        (_, _, rollouts), scores, _ = _run(monkeypatch, equal_scores, scoring_epochs=from_3_to_17,
                                           max_rollouts=max_rollouts)

        rollouts_of_length = Counter(scores.epochs).values()
        assert rollouts == len(scores.epochs) == expected_rollouts
        assert scores.epochs == sorted(scores.epochs) and scores.epochs[0] == 3
        assert max(rollouts_of_length) - min(rollouts_of_length) <= 1
        assert 10 * rollouts - sum(scores.epochs) == epochs_less == (15 - math.gcd(15, rollouts)) / 2


def test_the_final_choice_does_not_favour_an_action_that_was_measured_late():
    # 20 epochs add 0.10 to every score. The plain means would be 0.55 (early) and 0.59 (late).
    early = _measured("early", [0.53, 0.53, 0.53, 0.63], [5, 5, 5, 20])
    late = _measured("late", [0.50, 0.60, 0.60, 0.60], [5, 20, 20, 20])

    final_scores = _algorithm(scoring_epochs=(5, 20))._scores_of_the_final_choice([early, late])
    highest = _algorithm(scoring_epochs=(5, 20), final_choice="maximum")._scores_of_the_final_choice([early, late])

    assert final_scores[early] - final_scores[late] == pytest.approx(0.03, abs=0.01)
    assert highest[early] > highest[late]


def test_scores_of_different_lengths_are_compared_on_one_scale():
    # 20 epochs add 0.10 to every score, and mostly the good action was measured with 20.
    good = _measured("good", [0.52, 0.62, 0.62, 0.62], [5, 20, 20, 20])
    average = _measured("average", [0.50, 0.50, 0.60], [5, 5, 20])
    bad = _measured("bad", [0.48, 0.48], [5, 5])

    means = search.mean_scores_on_one_scale([good, average, bad])

    assert means[good] - means[average] == pytest.approx(0.02, abs=0.01)
    assert means[average] - means[bad] == pytest.approx(0.02, abs=0.01)
    assert means[good] == pytest.approx(0.62, abs=0.01)  # on the scale of the longest trainings


def test_an_action_first_measured_in_a_longer_part_does_not_look_better_because_of_it():
    measured_short = [_measured(str(number), [0.50]) for number in range(5)]
    new = _measured("new", [0.60], 20)

    means = search.mean_scores_on_one_scale([*measured_short, new])

    assert means[new] == pytest.approx(means[measured_short[0]])


def test_growing_scoring_epochs_find_the_good_action_among_noisy_scores(monkeypatch):
    noise = random.Random(1)
    actions = {f"action {number}": [0.5 + 0.004 * number + noise.gauss(0, 0.01) for _ in range(60)]
               for number in range(10)}

    found = [int(_run(monkeypatch, actions, seed=seed, scoring_epochs=(5, 10, 15, 20))[0][0].name.split()[1])
             for seed in range(20)]

    assert sum(found) / len(found) > 7  # a random action would be 4.5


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

    config = _config(Scores({"a": [0.5]}))
    chosen, _, _ = _algorithm(scoring_epochs=(5, 20)).get_action(model, config)

    assert chosen is action and model.gm == []
    assert config.simulation_scheduler.simulation_epochs == 10
    assert torch.equal(torch.get_rng_state(), random_state)


def _drawn(algorithm, candidates, draws=6000):
    random.seed(0)
    return Counter(algorithm._draw_candidate(candidates).action for _ in range(draws))


def test_candidates_are_drawn_with_the_written_probabilities():
    algorithm = _algorithm(temperature=0.1, explore_weight=2.0)
    candidates = [_measured("better", [0.6, 0.6]), _measured("worse", [0.5]), search.Candidate("new", 0.0),
                  search.Candidate("new with a high prescore", 0.1)]
    weights = [math.exp(0.5), math.exp(-0.5), 2 / (1 + math.e), 2 * math.e / (1 + math.e)]

    drawn = _drawn(algorithm, candidates)

    for candidate, weight in zip(candidates, weights):
        assert drawn[candidate.action] / 6000 == pytest.approx(weight / sum(weights), abs=0.02), candidate.action


def test_every_measurement_past_the_patience_multiplies_the_chance_by_the_decay():
    algorithm = _algorithm(visit_patience=2, visit_decay=0.5)
    often, seldom = _measured("often", [0.5] * 4), _measured("seldom", [0.5] * 2)
    # Often has two measurements past the patience: a quarter of the chance.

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
                     {"explore_weight": 0.0}, {"prescore_weight": -0.1}, {"scoring_epochs": 0},
                     {"scoring_epochs": ()}, {"scoring_epochs": (10, 5)}, {"scoring_epochs": (5, 5)},
                     {"final_choice": "median"}):
        with pytest.raises(ValueError):
            _algorithm(**settings)


def test_the_board_gets_every_measured_action_and_all_its_scores(monkeypatch, tmp_path):
    from growingnn.board.experiment_board import ExperimentBoard

    monkeypatch.setattr(search, "generate_all_actions", lambda model, config: [Action("a"), Action("b")])
    random.seed(0)
    config = _config(Scores({"a": [0.5, 0.7], "b": [0.4]}), ExperimentBoard(tmp_path))

    algorithm = _algorithm(rollouts_per_action=2, visit_patience=1, visit_decay=1e-9, temperature=1.0)  # each twice
    action, _, rollouts = algorithm.get_action(Model(), config)

    report = json.loads((tmp_path / "simulations" / "simulation_gen_0.json").read_text())
    first, second = report["candidates"]
    assert (report["rollouts"], report["actionChosen"], rollouts) == (4, str(action), 4)
    assert (first["action"], first["chosen"], second["chosen"]) == (str(action), True, False)
    assert (first["measuredScores"], first["visits"]) == ([0.5, 0.7], 2)
    assert first["score"] == first["compositeScore"] == first["finalChoiceScore"] == pytest.approx(0.6)
    assert first["scoringEpochs"] == [10, 10]
    assert report["searchTree"]["children"][0]["finalScore"] == pytest.approx(0.6)
