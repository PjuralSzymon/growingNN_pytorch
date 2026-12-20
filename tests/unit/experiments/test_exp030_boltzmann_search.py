"""Experiments 030 and 031 run the CIFAR-10 growth regression with the Boltzmann search and compare it with older
results."""

import json

import pytest

import experiments.exp030_boltzmann_search as experiment
import experiments.exp031_boltzmann_search_more_rollouts as more_rollouts
import growingnn as gnn


@pytest.fixture
def trained(monkeypatch, tmp_path):
    """Stands in for the training of the regression and notes every call; output goes to a temporary folder."""
    calls = []

    def train_seed(seed, folder, search, name, experiment_id):
        calls.append((seed, search))
        if seed == 13:
            raise RuntimeError("stopped")
        return {"seed": seed, "final_validation_accuracy": 0.8 + seed / 100, "final_test_accuracy": 0.8,
                "parameters": 1000 * seed}

    monkeypatch.setattr(experiment.regression, "train_seed", train_seed)
    monkeypatch.setattr(experiment.exp024, "write_code_version", lambda output: None)
    monkeypatch.setattr(experiment, "OUTPUT", tmp_path)
    monkeypatch.setattr(more_rollouts, "OUTPUT", tmp_path / "more_rollouts")
    return calls


def _run(monkeypatch, *arguments):
    monkeypatch.setattr(experiment.sys, "argv", ["exp030", *arguments])
    experiment.run_experiment("", "030", experiment.OUTPUT, search_settings={}, older_results=experiment.OLD_RESULTS)


def test_it_trains_three_seeds_with_the_default_boltzmann_search(monkeypatch, trained, tmp_path, capsys):
    _run(monkeypatch)

    defaults = gnn.BoltzmannSearch(scoring_epochs=10, score=experiment.regression.candidate_score())
    assert trained == [(1, defaults), (2, defaults), (3, defaults)]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert (summary["status"], summary["done"], summary["total"]) == ("complete", 3, 3)
    printed = capsys.readouterr().out
    assert "81.2% (307,928)" in printed and "83.0% (3,000)" in printed


def test_a_stopped_experiment_keeps_its_results_and_a_rerun_skips_them(monkeypatch, trained, tmp_path):
    with pytest.raises(RuntimeError, match="stopped"):
        _run(monkeypatch, "--seeds", "1", "13")
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert (summary["status"], list(summary["runs"])) == ("failed", ["1"])

    _run(monkeypatch, "--seeds", "1", "2")

    assert [seed for seed, _ in trained] == [1, 13, 2]


def test_experiment_031_has_more_rollouts_and_shows_the_results_of_experiment_030(monkeypatch, trained, tmp_path, capsys):
    _run(monkeypatch, "--seeds", "1")
    trained.clear()
    monkeypatch.setattr(experiment.sys, "argv", ["exp031"])
    more_rollouts.main()

    search = gnn.BoltzmannSearch(rollouts_per_action=4.0, max_rollouts=200, scoring_epochs=10,
                                 score=experiment.regression.candidate_score())
    assert trained == [(1, search), (2, search), (3, search)]
    assert len(list((tmp_path / "more_rollouts").glob("seed_*/run.json"))) == 3
    [row_of_030] = [line for line in capsys.readouterr().out.splitlines() if "(Experiment 030)" in line]
    assert "81.0% (1,000)" in row_of_030
