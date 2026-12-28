"""Experiment 045 trains the CIFAR-10 growth regression with constant and with growing scoring epochs: one job for
every seed, which trains both arms, each into its own folder."""

import json
import statistics
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
import torch

import experiments.exp045_growing_scoring_epochs as experiment

ACCURACY = {"B": 0.80, "E": 0.84}
GIT_ANSWERS = {"rev-parse --abbrev-ref HEAD": "work/branch", "rev-parse HEAD": "abc123"}  # a clean checkout


def _train_seed(calls, seed, folder, search, name, experiment_id, save_graphs):
    """Stands in for the regression's training: notes the call and what the folder holds when the training starts,
    and writes a history and a search as a real run does."""
    arm = experiment_id.split("_")[1]
    calls.append(SimpleNamespace(arm=arm, seed=seed, search=search, generations=experiment.regression.GENERATIONS,
                                 status=json.loads((folder / "progress.json").read_text())["status"],
                                 code_version=(folder / "code_version.txt").read_text()))
    if seed == 13:
        raise RuntimeError("stopped")
    accuracy = ACCURACY[arm] + seed / 1000 * (1 if arm == "B" else 2)
    torch.save({"val_acc": [0.1] * 5 + [accuracy] * 10}, folder / "history.pt")
    experiment.regression.write_json(folder / "board/simulations/simulation_gen_0.json", _saved_search())
    return {"seed": seed, "final_validation_accuracy": accuracy, "final_test_accuracy": 0.8,
            "parameters": 1000 * seed, "actions": ["WidenConv conv1 ->"]}


def _git_output(*arguments):
    return GIT_ANSWERS.get(" ".join(arguments), "")


def _saved_search():
    chosen = {"action": "widen", "chosen": True, "visits": 4, "score": 0.6, "measuredScores": [0.4, 0.5, 0.6, 0.62],
              "scoringEpochs": [3, 4, 16, 17], "finalChoiceScore": 0.61}
    other = {"action": "add", "chosen": False, "visits": 1, "score": 0.3, "measuredScores": [0.3],
             "scoringEpochs": [10], "finalChoiceScore": None}
    return {"generation": 0, "actionChosen": "widen", "durationSec": 12.5, "candidates": [chosen, other]}


@pytest.fixture
def trained(monkeypatch, tmp_path):
    """The training of every job, with output in a temporary folder and without git."""
    calls = []
    monkeypatch.setattr(experiment.regression, "train_seed", partial(_train_seed, calls))
    monkeypatch.setattr(experiment.exp037, "git_output", _git_output)
    monkeypatch.setattr(experiment, "OUTPUT", tmp_path / "exp045")
    monkeypatch.setattr(experiment.regression, "cifar10_loaders", None)
    for name in experiment.QUICK_CHECK_TRAINING:
        monkeypatch.setattr(experiment.regression, name, getattr(experiment.regression, name))
    return calls


def _run(monkeypatch, *arguments):
    monkeypatch.setattr(experiment.sys, "argv", ["exp045", *arguments])
    experiment.main()


def test_only_the_scoring_epochs_differ_between_the_arms():
    constant, growing = experiment.search_of("B"), experiment.search_of("E")

    assert constant == experiment.exp037.search_of("B") and constant.scoring_epochs == 10
    assert growing == replace(constant, scoring_epochs=growing.scoring_epochs)
    assert growing.scoring_epochs == (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17)
    assert statistics.fmean(growing.scoring_epochs) == constant.scoring_epochs


def test_one_job_trains_both_arms_of_its_seed_b_first_each_into_its_own_folder(monkeypatch, trained, tmp_path):
    _run(monkeypatch, "--seed", "2")

    assert [(call.arm, call.seed, call.search) for call in trained] == [
        ("B", 2, experiment.search_of("B")), ("E", 2, experiment.search_of("E"))]
    folders = [tmp_path / "exp045/cifar10" / arm / "seed_2" for arm in ("B_constant_scoring", "E_growing_scoring")]
    assert sorted(path.parent for path in (tmp_path / "exp045").rglob("run.json")) == folders
    for arm, folder in zip("BE", folders):
        assert json.loads((folder / "run.json").read_text())["arm"] == arm
        log = (folder / "output.log").read_text()
        assert f"START {arm}" in log and f"DONE {arm}, seed 2" in log and len(log.splitlines()) == 2


def test_a_run_saves_everything_the_analysis_needs_and_writes_only_into_its_own_folder(monkeypatch, trained, tmp_path):
    _run(monkeypatch, "--seed", "3", "--arm", "E")

    folder = tmp_path / "exp045/cifar10/E_growing_scoring/seed_3"
    assert [path for path in (tmp_path / "exp045").rglob("*") if path.is_file() and folder not in path.parents] == []
    [call] = trained
    assert (call.arm, call.seed, call.search, call.status) == ("E", 3, experiment.search_of("E"), "running")
    assert call.code_version.startswith("branch work/branch\ncommit abc123\n")
    run = json.loads((folder / "run.json").read_text())
    assert run["validation_accuracy_of_the_last_epochs"] == pytest.approx(0.846)
    assert (run["final_test_accuracy"], run["parameters"], run["actions"]) == (0.8, 3000, ["WidenConv conv1 ->"])
    assert (run["arm"], run["branch"], run["commit"]) == ("E", "work/branch", "abc123")
    assert run["uncommitted_changes"] is False
    [search] = run["searches"]
    assert (search["measurements"], search["seconds"], search["scoring_epochs"]) == (5, 12.5, 50)
    assert search["measurements_by_scoring_epochs"] == {"3": 1, "4": 1, "10": 1, "16": 1, "17": 1}
    assert json.loads((folder / "progress.json").read_text())["status"] == "complete"
    log = (folder / "output.log").read_text()
    assert "START E" in log and "on branch work/branch, commit abc123" in log and "DONE E, seed 3" in log


def test_a_job_that_finds_a_folder_of_its_runs_stops_and_changes_nothing(monkeypatch, trained, tmp_path):
    _run(monkeypatch, "--seed", "1", "--arm", "B")
    output = tmp_path / "exp045"
    files_before = {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}

    with pytest.raises(SystemExit, match="seed_1 exists"):
        _run(monkeypatch, "--seed", "1")

    assert [call.arm for call in trained] == ["B"]  # arm E was not started either
    assert {path: path.read_bytes() for path in output.rglob("*") if path.is_file()} == files_before


def test_a_run_that_fails_says_so_in_its_folder_and_leaves_the_other_runs(monkeypatch, trained, tmp_path):
    _run(monkeypatch, "--seed", "1", "--arm", "B")

    with pytest.raises(RuntimeError, match="stopped"):
        _run(monkeypatch, "--seed", "13")

    failed = tmp_path / "exp045/cifar10/B_constant_scoring/seed_13"
    assert json.loads((failed / "progress.json").read_text())["status"] == "failed"
    assert not (failed / "run.json").exists()
    assert [run["seed"] for run in experiment.exp037.finished_runs(tmp_path / "exp045")] == [1]


def test_the_results_show_every_run_the_scoring_epochs_and_e_compared_with_b(monkeypatch, trained, capsys):
    for seed in (1, 2, 3):
        _run(monkeypatch, "--seed", str(seed))
    capsys.readouterr()

    _run(monkeypatch, "--results")

    printed = capsys.readouterr().out
    assert len(trained) == 6
    assert sum(line.startswith("cifar10") for line in printed.splitlines()) == 6
    assert "B: 150 scoring epochs in 15 measurements, 10.00 for each" in printed
    assert "E against B: +4.2 +- 0.1 points, wins 3 of 3 seeds: better" in printed


def test_one_seed_of_both_arms_shows_no_verdict(monkeypatch, trained, capsys):
    _run(monkeypatch, "--seed", "1")
    capsys.readouterr()

    _run(monkeypatch, "--results")

    assert "against" not in capsys.readouterr().out


def test_a_job_without_its_seed_is_refused(monkeypatch, trained):
    with pytest.raises(SystemExit):
        _run(monkeypatch, "--arm", "E")

    assert trained == []


def test_the_quick_check_trains_shortly_into_its_own_folder_and_can_be_repeated(monkeypatch, trained, tmp_path,
                                                                                capsys):
    _run(monkeypatch, "--seed", "1", "--quick-check")
    _run(monkeypatch, "--seed", "1", "--quick-check")  # a second check trains again
    capsys.readouterr()
    _run(monkeypatch, "--results", "--quick-check")

    assert [(call.arm, call.generations) for call in trained] == [("B", 3), ("E", 3), ("B", 3), ("E", 3)]
    assert (trained[0].search.scoring_epochs, trained[0].search.max_rollouts) == (10, 24)
    assert (trained[1].search.scoring_epochs, trained[1].search.max_rollouts) == (tuple(range(3, 18)), 24)
    assert (tmp_path / "exp045_quick_check/cifar10/E_growing_scoring/seed_1/run.json").is_file()
    assert not (tmp_path / "exp045").exists()
    assert sum(line.startswith("cifar10") for line in capsys.readouterr().out.splitlines()) == 2
