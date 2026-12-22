"""Experiment 035 runs the CIFAR-10 growth regression with the default Boltzmann search and compares it with Monte
Carlo 2."""

import json
from functools import partial

import pytest
import torch

import experiments.exp035_boltzmann_search_regression as experiment
import growingnn as gnn


def _train_seed(calls, seed, folder, search, name, experiment_id, save_graphs):
    """Stands in for the regression's training: notes the call and writes a history whose last epochs are known."""
    calls.append((seed, search))
    if seed == 13:
        raise RuntimeError("stopped")
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"val_acc": [0.1] * 5 + [0.8 + seed / 100] * 10}, folder / "history.pt")
    return {"seed": seed, "final_validation_accuracy": 0.8 + seed / 100, "final_test_accuracy": 0.8,
            "parameters": 1000 * seed}


@pytest.fixture
def trained(monkeypatch, tmp_path):
    """The training of every seed, with output in a temporary folder."""
    calls = []
    monkeypatch.setattr(experiment.regression, "train_seed", partial(_train_seed, calls))
    monkeypatch.setattr(experiment, "write_code_version", lambda output: None)
    monkeypatch.setattr(experiment, "OUTPUT", tmp_path)
    return calls


def _run(monkeypatch, *arguments):
    monkeypatch.setattr(experiment.sys, "argv", ["exp035", *arguments])
    experiment.main()


def test_it_trains_three_seeds_with_the_default_boltzmann_search(monkeypatch, trained, tmp_path, capsys):
    _run(monkeypatch)

    expected = gnn.BoltzmannSearch(scoring_epochs=10, score=experiment.regression.candidate_score())
    assert trained == [(1, expected), (2, expected), (3, expected)]
    assert expected.rollouts_per_action == 7.0 and expected.temperature == 0.0025
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert (summary["status"], summary["done"], summary["total"]) == ("complete", 3, 3)
    assert summary["runs"]["2"]["validation_accuracy_of_the_last_epochs"] == pytest.approx(0.82)
    assert summary["difference_to_monte_carlo_2"] == {"1": pytest.approx(0.81 - 0.8052),
                                                      "2": pytest.approx(0.82 - 0.8021)}
    printed = capsys.readouterr().out
    assert "80.5% (307,928)" in printed and "83.0% (3,000)" in printed


def test_a_stopped_experiment_keeps_its_results_and_a_rerun_skips_them(monkeypatch, trained, tmp_path):
    with pytest.raises(RuntimeError, match="stopped"):
        _run(monkeypatch, "--seeds", "1", "13")
    progress = json.loads((tmp_path / "progress.json").read_text())
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert (progress["status"], progress["done"], list(summary["runs"])) == ("failed", 1, ["1"])

    _run(monkeypatch, "--seeds", "1", "2")

    assert [seed for seed, _ in trained] == [1, 13, 2]


def test_the_quick_check_trains_one_short_seed_into_its_own_folder(monkeypatch, trained, tmp_path):
    monkeypatch.setattr(experiment.regression, "SCORING_EPOCHS", experiment.regression.SCORING_EPOCHS)
    for name in experiment.QUICK_CHECK_TRAINING:
        monkeypatch.setattr(experiment.regression, name, getattr(experiment.regression, name))

    _run(monkeypatch, "--quick-check")

    [(seed, search)] = trained
    assert (seed, search.scoring_epochs, experiment.regression.GENERATIONS) == (1, 1, 3)
    assert (tmp_path.with_name(tmp_path.name + "_quick_check") / "seed_1" / "run.json").is_file()
