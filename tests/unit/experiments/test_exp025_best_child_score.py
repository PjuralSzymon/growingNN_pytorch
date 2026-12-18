"""Experiment 025 trains the CIFAR-10 growth regression with the search of Experiment 024, changed only in
the rule for the scores below an action, and publishes its results while it runs."""

import json
from dataclasses import replace

import pytest

import experiments.exp025_best_child_score as experiment


class _FakeTraining:
    """Stands in for ``train_run``: a run ends with the accuracy 0.5 + its seed / 10."""

    def __init__(self, monkeypatch, stop_after=None):
        self.stop_after, self.trained = stop_after, []
        monkeypatch.setattr(experiment, "train_run", self.train_run)

    def train_run(self, seed, folder, search):
        if len(self.trained) == self.stop_after:
            raise KeyboardInterrupt
        self.trained.append(seed)
        return {"seed": seed, "validation_accuracy": 0.5 + seed / 10, "final_test_accuracy": 0.5,
                "parameters": 1000, "seconds": 1}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_only_the_child_score_rule_differs_from_the_search_experiment_024_ended_with():
    final_settings = replace(experiment.exp024.START_SETTINGS, temperature=0.2)

    assert experiment.SEARCH == replace(final_settings.search(), child_score_rule="best")


def test_the_recorded_old_rule_runs_are_those_of_the_report_data():
    report = _read(experiment.ROOT / "documentation/website/data/experiments/"
                                     "experiment-022-boltzmann-tree-search-settings.json")
    folder = replace(experiment.exp024.START_SETTINGS, temperature=0.2).folder_name

    for seed, accuracy in experiment.OLD_RULE_VALIDATION_ACCURACY.items():
        assert report["runs"][f"{folder} seed {seed}"]["validation_accuracy"] == pytest.approx(accuracy, abs=1e-4)


def test_a_stopped_experiment_has_published_its_runs_and_goes_on_where_it_stopped(monkeypatch, tmp_path):
    _FakeTraining(monkeypatch, stop_after=2)
    with pytest.raises(KeyboardInterrupt):
        experiment.train_all_seeds(tmp_path, [1, 2, 3], experiment.SEARCH)

    summary = _read(tmp_path / "summary.json")
    assert (summary["status"], summary["done"], summary["total"]) == ("failed", 2, 3)
    assert summary["validation_accuracy_of_seed"] == {"1": 0.6, "2": 0.7}

    second = _FakeTraining(monkeypatch)
    experiment.train_all_seeds(tmp_path, [1, 2, 3], experiment.SEARCH)

    assert second.trained == [3]
    summary, progress = _read(tmp_path / "summary.json"), _read(tmp_path / "progress.json")
    assert (progress["status"], progress["done"], progress["running"]) == ("complete", 3, None)
    assert summary["mean_validation_accuracy"] == pytest.approx(0.7)


def test_the_results_are_published_while_a_seed_is_running(monkeypatch, tmp_path):
    seen = []

    def train_run(seed, folder, search):
        seen.append(_read(tmp_path / "progress.json"))
        return {"seed": seed, "validation_accuracy": 0.5, "final_test_accuracy": 0.5, "parameters": 1, "seconds": 1}

    monkeypatch.setattr(experiment, "train_run", train_run)
    experiment.train_all_seeds(tmp_path, [1, 2], experiment.SEARCH)

    assert [(one["status"], one["done"], one["running"]) for one in seen] == [("running", 0, 1), ("running", 1, 2)]


def test_a_run_is_the_training_of_the_regression_with_the_new_rule(monkeypatch, tmp_path):
    calls = []

    class _Stop(Exception):
        pass

    def train_seed(seed, folder, **settings):
        calls.append((seed, folder, settings))
        raise _Stop

    monkeypatch.setattr(experiment.regression, "train_seed", train_seed)
    with pytest.raises(_Stop):
        experiment.train_run(2, tmp_path, experiment.SEARCH)

    [(seed, folder, settings)] = calls
    assert (seed, folder, settings["search"]) == (2, tmp_path, experiment.SEARCH)
    assert set(settings) == {"search", "name", "experiment_id"}
