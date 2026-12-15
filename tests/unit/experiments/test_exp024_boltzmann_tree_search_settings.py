"""Experiment 024 checks one setting after another by rules fixed before the run, trains exactly as the
CIFAR-10 growth regression does, and publishes its results while it runs."""

import json
from dataclasses import replace

import pytest

import experiments.exp024_boltzmann_tree_search_settings as experiment
import growingnn as gnn

START = experiment.START_SETTINGS


class _FakeTraining:
    """Stands in for ``train_run``: a run ends with the accuracy *accuracy_of(settings, seed)*."""

    def __init__(self, monkeypatch, accuracy_of, stop_after=None):
        self.accuracy_of, self.stop_after, self.trained = accuracy_of, stop_after, []
        monkeypatch.setattr(experiment, "train_run", self.train_run)

    def train_run(self, settings, seed, folder):
        if len(self.trained) == self.stop_after:
            raise KeyboardInterrupt
        self.trained.append((settings, seed))
        return {"settings": experiment.asdict(settings), "seed": seed, "training": experiment.training_recipe(),
                "validation_accuracy": self.accuracy_of(settings, seed), "final_test_accuracy": 0.5,
                "parameters": 1000, "seconds": 1}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_best_value_of_every_setting_is_kept_for_the_next_one(monkeypatch, tmp_path):
    best = replace(START, temperature=0.08, child_score_weight=0.0, rollouts_per_action=2.0, prescore_layer=0.2)

    def accuracy_of(settings, seed):
        same = sum(getattr(settings, name) == getattr(best, name) for name in experiment.CHECKED_VALUES)
        return 0.5 + 0.01 * same + 0.001 * seed

    training = _FakeTraining(monkeypatch, accuracy_of)

    current = experiment.Experiment(tmp_path, [1, 2])
    final = current.check_all_settings()
    current.publish("complete")

    assert final == best
    assert len(training.trained) == experiment.number_of_runs([1, 2]) == 34
    assert len(set(training.trained)) == 34  # the current value is never trained again
    summary = _read(tmp_path / "summary.json")
    assert [check["setting"] for check in summary["checks"]] == list(experiment.CHECKED_VALUES)
    assert (summary["status"], summary["done"], summary["total"]) == ("complete", 34, 34)
    assert summary["final_settings"] == experiment.asdict(best)


def test_the_mean_over_the_seeds_decides_and_a_choice_the_seeds_disagree_on_is_marked(monkeypatch, tmp_path):
    accuracies = {(0.015, 1): 0.90, (0.015, 2): 0.40, (0.2, 1): 0.70, (0.2, 2): 0.70}
    _FakeTraining(monkeypatch, lambda settings, seed: accuracies.get((settings.temperature, seed), 0.5))
    current = experiment.Experiment(tmp_path, [1, 2])

    kept = current.check_setting("temperature", START)

    assert kept.temperature == 0.2  # mean 0.70 against 0.65
    assert current.checks[0]["best_on_every_seed"] is False  # seed 1 alone prefers 0.015


def test_a_tie_keeps_the_current_value(monkeypatch, tmp_path):
    _FakeTraining(monkeypatch, lambda settings, seed: 0.5)

    assert experiment.Experiment(tmp_path, [1, 2]).check_all_settings() == START


def test_an_interrupted_experiment_has_published_its_runs_and_goes_on_where_it_stopped(monkeypatch, tmp_path):
    _FakeTraining(monkeypatch, lambda settings, seed: 0.5 + settings.temperature, stop_after=3)
    with pytest.raises(KeyboardInterrupt):
        experiment.Experiment(tmp_path, [1, 2]).check_all_settings()

    progress, summary = _read(tmp_path / "progress.json"), _read(tmp_path / "summary.json")
    assert (progress["status"], progress["done"], progress["total"]) == ("running", 3, 34)
    assert [row["seeds_finished"] for row in summary["checks"][0]["values"]] == [2, 1, 0, 0]
    assert summary["checks"][0]["kept_value"] is None
    assert summary["final_settings"] is None

    second = _FakeTraining(monkeypatch, lambda settings, seed: 0.5 + settings.temperature)
    final = experiment.Experiment(tmp_path, [1, 2]).check_all_settings()
    assert len(second.trained) == 31
    assert final.temperature == 0.2


def test_runs_of_another_training_recipe_are_refused(monkeypatch, tmp_path):
    _FakeTraining(monkeypatch, lambda settings, seed: 0.5)
    experiment.Experiment(tmp_path, [1]).run(START, 1)
    monkeypatch.setattr(experiment.regression, "EPOCHS", 1)

    with pytest.raises(ValueError, match="another training recipe"):
        experiment.Experiment(tmp_path, [1]).run(START, 1)


def test_the_checked_values_contain_the_start_settings_and_every_combination_has_its_own_folder():
    combinations = {START}
    for name, values in experiment.CHECKED_VALUES.items():
        assert getattr(START, name) in values
        combinations |= {replace(START, **{name: value}) for value in values}

    assert len({settings.folder_name for settings in combinations}) == len(combinations) == 17


def test_every_setting_reaches_the_search():
    settings = experiment.SearchSettings(temperature=0.08, child_score_weight=0.25, explore_weight=10.0,
                                         level_influence=0.0, rollouts_per_action=1.5, prescore_action_type=0.2,
                                         prescore_layer=0.0, prescore_random=0.1)

    search = settings.search()
    algorithm = search.running_config_settings()["simulation_alg"]

    assert (algorithm.temperature, algorithm.child_score_weight, algorithm.explore_weight) == (0.08, 0.25, 10.0)
    assert (algorithm.level_influence, algorithm.rollouts_per_root_action, algorithm.max_rollouts) == (0.0, 1.5, 30)
    assert (algorithm.prescore_action_type, algorithm.prescore_layer, algorithm.prescore_random,
            algorithm.prescore_parameters) == (0.2, 0.0, 0.1, 0.0)
    assert (algorithm.visit_patience, algorithm.visit_decay) == (3, 0.5)
    # Scored as the regression scores its candidates.
    regression_search = experiment.regression.regression_search()
    assert (search.scoring_epochs, search.score) == (regression_search.scoring_epochs, regression_search.score)


def test_only_the_search_differs_from_the_regression(monkeypatch, tmp_path):
    calls = []

    class _Stop(Exception):
        pass

    def train_generations(*arguments, **settings):
        calls.append(settings)
        raise _Stop

    regression = experiment.regression
    loaders = tuple(object() for _ in range(4))
    monkeypatch.setattr(regression, "cifar10_loaders", lambda: loaders)
    monkeypatch.setattr(regression.gnn, "train_generations", train_generations)
    with pytest.raises(_Stop):
        regression.train_seed(1, tmp_path)
    with pytest.raises(_Stop):
        experiment.train_run(START, 1, tmp_path)

    of_regression, of_experiment = calls
    assert of_regression["search"] == gnn.MonteCarlo(
        seconds=1500.0, scoring_epochs=10, ucb_c=1.0, rollout_depth=0,
        score=gnn.Score(accuracy=1.0, parameters=0.0, average_last_epochs=2))
    assert of_experiment["search"] == START.search()
    for name in ("generations", "epochs", "learning_rate", "simulation_set", "actions", "test", "max_grad_norm"):
        assert of_experiment[name] == of_regression[name]
    assert of_experiment["optimizer"].defaults == of_regression["optimizer"].defaults


def test_a_search_is_described_by_its_width_its_depth_and_its_choice():
    def candidate(depth, own_score, chosen=False, visits=1, children=()):
        return {"depth": depth, "ownScore": own_score, "chosen": chosen, "visits": visits, "children": list(children)}

    below = candidate(2, 0.7, children=[candidate(3, 0.6)])
    tree = candidate(0, None, children=[candidate(1, 0.4, chosen=True, visits=3, children=[below]), candidate(1, 0.5)])
    simulation = {"generation": 0, "durationSec": 2.0, "rollouts": 4, "actionChosen": "A", "searchTree": tree}

    described = experiment.describe_search(simulation)

    assert described["rollouts_at_depth"] == {"1": 2, "2": 1, "3": 1}
    assert (described["root_actions_scored"], described["most_visits_of_a_root_action"]) == (2, 3)
    assert (described["chosen_own_score"], described["best_own_score"]) == (0.4, 0.5)
