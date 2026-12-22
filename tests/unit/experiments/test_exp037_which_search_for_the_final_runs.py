"""Experiment 037 trains the CIFAR-10 growth regression with four searches and compares them seed by seed."""

import json
from functools import partial
from types import SimpleNamespace

import pytest
import torch

import experiments.exp037_which_search_for_the_final_runs as experiment
import growingnn as gnn

ACCURACY = {"A": 0.80, "B": 0.84, "C": 0.84, "D": 0.70}


def _train_seed(calls, seed, folder, search, name, experiment_id, save_graphs, classes, dataset):
    """Stands in for the regression's training: notes the call and writes a history and a search as a real run does."""
    arm = experiment_id.split("_")[1]
    calls.append(SimpleNamespace(arm=arm, seed=seed, search=search, classes=classes, dataset=dataset))
    if seed == 13:
        raise RuntimeError("stopped")
    accuracy = ACCURACY[arm] + seed / 1000 * (1 if arm == "A" else 2)
    torch.save({"val_acc": [0.1] * 5 + [accuracy] * 10}, folder / "history.pt")
    experiment.regression.write_json(folder / "board/simulations/simulation_gen_0.json", _saved_search())
    return {"seed": seed, "final_validation_accuracy": accuracy, "final_test_accuracy": 0.8,
            "parameters": 1000 * seed, "actions": ["WidenConv conv1 ->"]}


def _saved_search():
    chosen = {"action": "widen", "chosen": True, "visits": 4, "score": 0.6, "measuredScores": [0.4, 0.5, 0.6, 0.62],
              "scoringEpochs": [5, 5, 20, 20], "finalChoiceScore": 0.61}
    other = {"action": "add", "chosen": False, "visits": 1, "score": 0.3, "measuredScores": [0.3],
             "scoringEpochs": [10], "finalChoiceScore": None}
    return {"generation": 0, "actionChosen": "widen", "durationSec": 12.5, "candidates": [chosen, other]}


@pytest.fixture
def trained(monkeypatch, tmp_path):
    """The training of every run, with output in a temporary folder and without git."""
    calls = []
    monkeypatch.setattr(experiment.regression, "train_seed", partial(_train_seed, calls))
    monkeypatch.setattr(experiment, "git_output", lambda *arguments: "abc123" if arguments[0] == "rev-parse" else "")
    monkeypatch.setattr(experiment, "OUTPUT", tmp_path / "exp037")
    monkeypatch.setattr(experiment.regression, "cifar10_loaders", None)
    return calls


def _run(monkeypatch, *arguments):
    monkeypatch.setattr(experiment.sys, "argv", ["exp037", *arguments])
    experiment.main()


def _summary(tmp_path):
    return json.loads((tmp_path / "exp037/summary.json").read_text())


def test_only_the_search_differs_between_the_arms():
    score = experiment.regression.candidate_score()
    default = gnn.BoltzmannSearch(scoring_epochs=10, score=score)

    assert experiment.search_of("A") == experiment.regression.regression_search()
    assert experiment.search_of("B") == default
    assert (default.rollouts_per_action, default.temperature, default.max_rollouts) == (7.0, 0.0025, 1000)
    assert experiment.search_of("C") == gnn.BoltzmannSearch(scoring_epochs=10, score=score, final_choice="maximum")
    assert experiment.search_of("D") == gnn.BoltzmannSearch(scoring_epochs=(5, 10, 15, 20), score=score)


def test_without_arguments_the_runs_follow_the_launch_order(monkeypatch, trained, tmp_path):
    _run(monkeypatch)

    order = [(call.arm, call.seed) for call in trained]
    assert order[:4] == [("A", 1), ("B", 1), ("A", 2), ("B", 2)]
    assert order[10:] == [("C", seed) for seed in range(1, 6)] + [("D", seed) for seed in range(1, 6)]
    assert {(call.dataset, call.classes) for call in trained} == {("cifar10", 10)}
    assert _summary(tmp_path)["done"] == 20


def test_one_job_trains_one_arm_and_seed_and_saves_everything_the_analysis_needs(monkeypatch, trained, tmp_path):
    _run(monkeypatch, "--arms", "D", "--seeds", "3")

    folder = tmp_path / "exp037/cifar10/D_boltzmann_longer_scoring/seed_3"
    run = json.loads((folder / "run.json").read_text())
    assert run["validation_accuracy_of_the_last_epochs"] == pytest.approx(0.706)
    assert (run["final_test_accuracy"], run["parameters"], run["first_action"]) == (0.8, 3000, "widen")
    assert (run["commit"], run["uncommitted_changes"]) == ("abc123", False)
    [search] = run["searches"]
    assert (search["measurements"], search["seconds"], search["scoring_epochs"]) == (5, 12.5, 60)
    assert search["measurements_by_scoring_epochs"] == {"5": 2, "10": 1, "20": 2}
    chosen = search["chosen"]
    assert (chosen["measurements"], chosen["maximum"], chosen["measurements_with_the_most_epochs"]) == (4, 0.62, 2)
    assert (chosen["mean"], chosen["mean_with_the_most_epochs"]) == (pytest.approx(0.53), pytest.approx(0.61))
    assert json.loads((folder / "progress.json").read_text())["status"] == "complete"
    assert "abc123" in (folder / "code_version.txt").read_text()


def test_a_search_of_monte_carlo_2_counts_the_measurements_of_its_finalists():
    chosen = {"action": "widen", "chosen": True, "visits": 3, "score": 0.6, "finalistScores": [0.61, 0.63]}
    other = {"action": "add", "chosen": False, "visits": 2, "score": 0.5}

    summary = experiment.summary_of_a_search(
        {"generation": 2, "actionChosen": "widen", "durationSec": 1.0, "candidates": [chosen, other]})

    assert (summary["measurements"], summary["scoring_epochs"]) == (7, 70)
    assert summary["chosen"] == {"measurements": 3, "mean": 0.6, "finalist_scores": [0.61, 0.63]}


def test_a_stopped_run_keeps_the_others_and_a_rerun_skips_them(monkeypatch, trained, tmp_path):
    with pytest.raises(RuntimeError, match="stopped"):
        _run(monkeypatch, "--arms", "A", "--seeds", "1", "13")
    states = {state["seed"]: state["status"] for state in _summary(tmp_path)["started"]}
    assert states == {1: "complete", 13: "failed"}

    _run(monkeypatch, "--arms", "A", "--seeds", "1", "2")

    assert [call.seed for call in trained] == [1, 13, 2]
    assert not list((tmp_path / "exp037").glob("summary_*"))


def test_the_arms_are_compared_seed_by_seed(monkeypatch, trained, tmp_path, capsys):
    _run(monkeypatch, "--seeds", "1", "2", "3")

    found = {(result["arm"], result["compared_with"]): result for result in _summary(tmp_path)["comparisons"]}
    assert found["B", "A"]["differences"] == {"1": 0.041, "2": 0.042, "3": 0.043}
    assert {pair: result["verdict"] for pair, result in found.items()} == {
        ("B", "A"): "better", ("C", "B"): "no difference shown", ("D", "B"): "worse"}
    assert "B against A: +4.2 +- 0.1 points, wins 3 of 3 seeds: better" in capsys.readouterr().out


def test_a_difference_within_two_standard_errors_and_a_single_seed_show_nothing():
    assert experiment.compared_by_seed({1: 0.80, 2: 0.86, 3: 0.81}, {1: 0.81, 2: 0.80, 3: 0.80})["verdict"] == \
        "no difference shown"
    assert experiment.compared_by_seed({1: 0.9, 2: 0.9}, {1: 0.8})["verdict"] is None


def test_the_quick_check_trains_every_arm_shortly_into_its_own_folder(monkeypatch, trained, tmp_path):
    for name in experiment.QUICK_CHECK_TRAINING:
        monkeypatch.setattr(experiment.regression, name, getattr(experiment.regression, name))

    _run(monkeypatch, "--quick-check")
    _run(monkeypatch, "--quick-check", "--arms", "D")  # a second check trains again

    assert [(call.arm, call.seed) for call in trained] == [("A", 1), ("B", 1), ("C", 1), ("D", 1), ("D", 1)]
    assert (trained[1].search.scoring_epochs, trained[1].search.max_rollouts) == (1, 24)
    assert trained[3].search.scoring_epochs == (1, 2, 3, 4)
    assert experiment.regression.GENERATIONS == 3 and not (tmp_path / "exp037").exists()


def test_cifar100_trains_a_and_b_on_three_seeds_with_its_own_loaders_and_classes(monkeypatch, trained, tmp_path):
    _run(monkeypatch, "--dataset", "cifar100")

    assert [(call.arm, call.seed) for call in trained] == [("A", 1), ("B", 1), ("A", 2), ("B", 2), ("A", 3), ("B", 3)]
    assert {(call.dataset, call.classes) for call in trained} == {("cifar100", 100)}
    assert experiment.regression.cifar10_loaders is experiment.cifar100_loaders
    assert _summary(tmp_path)["comparisons"][0]["dataset"] == "cifar100"


def test_an_arm_that_is_not_planned_on_a_dataset_is_refused(monkeypatch, trained):
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--arms", "C", "--dataset", "cifar100")

    assert trained == []


def test_the_start_network_gets_the_classes_of_its_dataset():
    for classes, parameters in ((10, 904), (100, 904 + 8 * 90)):
        network = experiment.regression.ResidualStarter(classes)

        assert sum(parameter.numel() for parameter in network.parameters()) == parameters
