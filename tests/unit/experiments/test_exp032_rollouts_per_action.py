"""Experiment 032 replays searches with 1 to 7 rollouts per action and 4 temperatures, and trains the CIFAR-10
regression with some of them."""

import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

import experiments.exp032_rollouts_per_action as experiment
import growingnn as gnn
from experiments.exp032_rollouts_per_action import AS_IN_031, SETTINGS_TO_REPLAY, SETTINGS_TO_TRAIN, USUAL, Setting
from growingnn.simulation.simulation_algorithms.boltzmann_search_alg import BoltzmannSearchAlgorithm, Candidate

ACTIONS = 6


# --- the settings ----------------------------------------------------------------------------------------------


class _SearchThatCounts(BoltzmannSearchAlgorithm):
    """The library's search on actions whose scores are drawn instead of trained."""

    def _list_candidates(self, traced, running_config):
        self.candidates = [Candidate(action, 0.0) for action in range(ACTIONS)]
        return self.candidates

    def _measure(self, candidate, traced, running_config, seed):
        candidate.scores.append(random.gauss(0.01 * candidate.action, 0.01))


def _measurements_of_each_action(setting: Setting) -> list[int]:
    random.seed(0)
    search = _SearchThatCounts(**setting.search_settings, explore_weight=30.0, prescore_weight=0.0)
    search.get_action(SimpleNamespace(layers=tuple), SimpleNamespace(experiment_board=None))
    return [len(candidate.scores) for candidate in search.candidates]


@pytest.mark.parametrize("rollouts", [4, 5, 6, 7])
def test_all_rollouts_are_done_and_the_best_action_gets_most_of_them(rollouts):
    measured = _measurements_of_each_action(Setting(rollouts))

    assert sum(measured) == rollouts * ACTIONS
    assert measured[-1] == max(measured) > rollouts  # the last action is the best one


def test_experiment_031_measured_every_action_exactly_4_times():
    assert _measurements_of_each_action(AS_IN_031) == [4] * ACTIONS


def test_a_higher_temperature_spreads_the_rollouts_more_evenly():
    low, high = (_measurements_of_each_action(Setting(6, temperature)) for temperature in (0.0025, 0.02))

    assert max(high) - min(high) < max(low) - min(low)


def test_the_settings_are_complete_for_the_library():
    search = gnn.BoltzmannSearch(**Setting(6, 0.01).search_settings)

    assert (search.rollouts_per_action, search.temperature) == (6.0, 0.01) and search.max_rollouts > 100_000
    assert (search.visit_patience, search.visit_decay) == (USUAL.visit_patience, USUAL.visit_decay) == (3, 0.5)


# --- part 1 ----------------------------------------------------------------------------------------------------


def _curve(accuracy):
    return [{"train_loss": 1.0, "accuracy": [accuracy] * 3, "loss": [2 - accuracy] * 3}] * 30


def _score(action, seed, accuracy):
    return {"kind": "score", "action": action, "seed": seed, "child": None, "curve": _curve(accuracy)}


def _value(action):
    return 0.5 + 0.02 * action


@pytest.fixture
def measured(tmp_path):
    """A network as Experiment 028 saves it: action 5 is the best, the scores say it only roughly."""
    folder, rng = tmp_path / "measured/network_1/generation_1", np.random.default_rng(0)
    folder.mkdir(parents=True)
    lines = [{"kind": "value", "action": action, "seed": 0, "child": None, "curve": _curve(_value(action))} for action in range(ACTIONS)]
    for action in range(ACTIONS):
        lines += [_score(action, seed, _value(action) + rng.normal(0, 0.05)) for seed in range(4)]
        lines.append({"kind": "child", "action": action, "seed": 0, "child": 0, "curve": _curve(0.5)})
    (folder / "measurements.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    actions = [{"type": "Widen", "action": str(action), "parameters": 100 * action} for action in range(ACTIONS)]
    (folder / "network.json").write_text(json.dumps({"parameters": 900, "allowed_actions": 9, "actions": actions}))
    return folder


def _add_more_scores(folder, output, seeds, actions=range(ACTIONS)):
    path = experiment.file_of_more_scores(folder, output)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    with open(path, "a", encoding="utf-8") as file:
        for seed in seeds:
            for action in actions:
                file.write(json.dumps(_score(action, seed, _value(action) + rng.normal(0, 0.05))) + "\n")


def test_a_seed_that_not_every_action_has_yet_is_left_out(measured, tmp_path):
    _add_more_scores(measured, tmp_path, seeds=(4, 5))
    _add_more_scores(measured, tmp_path, seeds=(6,), actions=range(3))

    assert experiment.NetworkWithMoreScores(measured, tmp_path).scores_of_each_action == 6


def test_the_replayed_searches_are_compared_with_the_usual_one(measured, tmp_path):
    _add_more_scores(measured, tmp_path, seeds=range(4, 20))
    networks = [experiment.NetworkWithMoreScores(measured, tmp_path)]

    rows = {row["setting"]: row for row in experiment.replayed_searches(networks, replays=100, processes=1)}

    assert len(rows) == len(SETTINGS_TO_REPLAY) == 29
    assert rows[USUAL.name]["more_than_usual"]["mean"] == 0
    gains = [rows[Setting(rollouts).name]["gain"]["mean"] for rollouts in (1, 7)]
    assert 0 < gains[0] < gains[1] <= _value(ACTIONS - 1) - np.mean([_value(action) for action in range(ACTIONS)]) + 1e-9


# --- part 2 ----------------------------------------------------------------------------------------------------


def _write_board(folder, accuracy, rollouts):
    (folder / "board/metrics").mkdir(parents=True)
    (folder / "board/simulations").mkdir()
    epochs = [{"valAcc": 0.1}] * 5 + [{"valAcc": accuracy}] * 10
    (folder / "board/metrics/training.json").write_text(json.dumps({"epochs": epochs}))
    for generation, number in enumerate(rollouts):
        (folder / f"board/simulations/simulation_gen_{generation}.json").write_text(
            json.dumps({"rollouts": number, "durationSec": 10.0}))


@pytest.fixture
def trained(monkeypatch, tmp_path):
    """Stands in for the trainings and notes every call: 5 rollouts are better by 0.02, 7 are worse."""
    calls = []

    def train_one(seed, folder, search_settings, name):
        rollouts = search_settings["rollouts_per_action"]
        calls.append((seed, rollouts, search_settings["temperature"]))
        _write_board(folder, 0.8 + seed / 100 + {5: 0.02, 7: -0.02}.get(rollouts, 0), rollouts=[64, 92])
        return {"seed": seed, "final_validation_accuracy": 0.8, "final_test_accuracy": 0.8, "parameters": 1000, "seconds": 3600}

    monkeypatch.setattr(experiment.exp030, "train", train_one)
    monkeypatch.setattr(experiment.exp030.exp024, "write_code_version", lambda output: None)
    monkeypatch.setattr(experiment, "OUTPUT", tmp_path / "exp032")
    monkeypatch.setattr(experiment.exp031, "OUTPUT", tmp_path / "exp031")
    return calls


def _finished_run_of_031(tmp_path, seed, rollouts):
    folder = tmp_path / f"exp031/seed_{seed}"
    _write_board(folder, 0.8 + seed / 100, rollouts)
    (folder / "run.json").write_text(json.dumps(
        {"seed": seed, "final_validation_accuracy": 0.8, "final_test_accuracy": 0.8, "parameters": 1000, "seconds": 3600}))


def _run(monkeypatch, *arguments):
    monkeypatch.setattr(experiment.sys, "argv", ["exp032", "trainings", *arguments])
    experiment.main()


def test_every_setting_is_trained_with_seed_1_before_seed_2(monkeypatch, trained):
    _run(monkeypatch)

    settings = [(setting.rollouts_per_action, setting.temperature) for setting in SETTINGS_TO_TRAIN]
    assert settings == [(4, 0.005), (5, 0.005), (6, 0.005), (7, 0.005), (4, 0.0025), (4, 0.01)]
    assert trained == [(seed, *setting) for seed in (1, 2, 3) for setting in settings]


def test_the_seeds_of_experiment_031_stand_next_to_the_trained_ones(monkeypatch, trained, tmp_path):
    for seed in (1, 2):
        _finished_run_of_031(tmp_path, seed, rollouts=[64, 92])

    _run(monkeypatch, "--settings", USUAL.folder)

    assert [seed for seed, *_ in trained] == [1, 2, 3]
    rows = {row["folder"]: row for row in json.loads((tmp_path / "exp032/trainings/summary.json").read_text())["settings"]}
    assert list(rows["experiment_031"]["runs"]) == ["1", "2"]
    assert rows["experiment_031"]["compared_with_usual"]["differences"] == pytest.approx([0, 0])


def test_a_rerun_goes_on_and_the_summary_compares_the_same_seeds(monkeypatch, trained, tmp_path, capsys):
    _run(monkeypatch, "--seeds", "1")
    _run(monkeypatch, "--seeds", "1", "2", "3")

    assert len(trained) == len(set(trained)) == 18
    summary = json.loads((tmp_path / "exp032/trainings/summary.json").read_text())
    assert (summary["status"], summary["done"], summary["total"]) == ("complete", 18, 18)
    verdicts = {row["folder"]: row["compared_with_usual"]["verdict"] for row in summary["settings"]}
    assert verdicts[Setting(5).folder] == "better" and verdicts[Setting(7).folder] == "worse"
    assert verdicts[Setting(6).folder] == "no difference"
    assert "83.0%, 84.0%, 85.0%" in capsys.readouterr().out  # 5 rollouts, the mean of the last 10 epochs
