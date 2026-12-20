"""Experiment 034 tunes temperature, rollouts and scoring epochs one after another, in two passes, on two seeds."""

import json

import pytest

import experiments.exp034_boltzmann_search_tuning as experiment
from experiments.exp034_boltzmann_search_tuning import START, Settings

# Fake results: temperature 0.00125 is best, then 10 rollouts, then 20 scoring epochs; seed 2 is 2 points lower.
BEST = {"temperature": 0.00125, "rollouts_per_action": 10.0, "scoring_epochs": 20}


def _accuracy(settings: Settings, seed: int) -> float:
    return 0.7 + sum(0.01 for name, value in BEST.items() if getattr(settings, name) == value) - 0.02 * (seed - 1)


@pytest.fixture
def trained(monkeypatch):
    """Stands in for the process of one run; notes what it trained and writes run.json."""
    runs = []

    def train(folder, seed, output, quick_check):
        runs.append((folder, seed))
        if folder == "stop":
            raise RuntimeError("stopped")
        path = output / folder / f"seed_{seed}"
        path.mkdir(parents=True, exist_ok=True)
        accuracy = _accuracy(Settings.from_folder(folder), seed)
        experiment.with_retries(experiment.regression.write_json, path / "run.json",
                                {"accuracy_of_the_last_epochs": accuracy, "parameters": 1000, "seconds": 1})

    monkeypatch.setattr(experiment, "train_in_its_own_process", train)
    return runs


def _experiment(tmp_path, runs_at_the_same_time=2):
    return experiment.Experiment(tmp_path, START, experiment.CHECKED_VALUES, [1, 2], 2, runs_at_the_same_time)


def test_a_combination_has_a_folder_and_back():
    settings = Settings(0.00125, 7.0, 20)

    assert settings.folder == "t0.00125_r7_e20"
    assert Settings.from_folder(settings.folder) == settings
    assert settings.search_settings == {"temperature": 0.00125, "rollouts_per_action": 7.0, "scoring_epochs": 20,
                                        "max_rollouts": experiment.NO_MAXIMUM}


def test_the_settings_are_checked_one_after_another_and_the_best_value_is_kept(trained, tmp_path):
    final = _experiment(tmp_path).check_all_settings()

    assert final == Settings(0.00125, 10.0, 20)
    # pass 1: the start and 2 other values of each setting, 7 combinations. Pass 2 checks every setting again with the
    # values kept so far: 2 new combinations for the temperature and 2 for the rollouts; the scoring epochs were already
    # checked with these values. All on 2 seeds.
    assert len(trained) == len(set(trained)) == 2 * (7 + 4)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["status"] == "complete"
    assert [check["kept_value"] for check in summary["checks"]] == [0.00125, 10.0, 20, 0.00125, 10.0, 20]
    assert all(check["best_on_every_seed"] for check in summary["checks"])
    assert summary["final_settings"] == {"temperature": 0.00125, "rollouts_per_action": 10.0, "scoring_epochs": 20}


def test_on_a_tie_the_current_value_stays(monkeypatch, trained, tmp_path):
    monkeypatch.setitem(BEST, "temperature", None)
    monkeypatch.setitem(BEST, "rollouts_per_action", None)
    monkeypatch.setitem(BEST, "scoring_epochs", None)

    assert _experiment(tmp_path).check_all_settings() == START


def test_a_rerun_trains_only_what_is_missing(trained, tmp_path):
    _experiment(tmp_path).check_all_settings()
    trained.clear()

    _experiment(tmp_path, runs_at_the_same_time=1).check_all_settings()

    assert trained == []
