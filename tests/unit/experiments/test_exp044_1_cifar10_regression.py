"""Experiment 044.1 runs main's CIFAR-10 growth regression unchanged on the attention branch and judges the mean of
three seeds against Experiment 045."""

import json
from functools import partial

import pytest
import torch

import experiments.exp044_1_cifar10_regression as experiment


def _train_seed(calls, accuracy, seed, folder):
    """Stands in for the regression's training: notes the call and writes a history whose last epochs are known."""
    calls.append((seed, folder.parent.name))
    if seed == 13:
        raise RuntimeError("stopped")
    folder.mkdir(parents=True, exist_ok=True)
    torch.save({"val_acc": [0.1] * 5 + [accuracy[seed]] * 10}, folder / "history.pt")
    return {"seed": seed, "final_validation_accuracy": accuracy[seed], "final_test_accuracy": 0.8,
            "parameters": 1000 * seed, "actions": ["WidenConv conv1 -> 32", "AddResConvLayer a -> b"]}


def _write_no_code_version(job_folder):
    """Stands in for write_code_version, which calls git."""


@pytest.fixture
def calls(monkeypatch, tmp_path):
    """The seeds trained, with output in a temporary folder."""
    monkeypatch.setattr(experiment, "write_code_version", _write_no_code_version)
    monkeypatch.setattr(experiment, "OUTPUT", tmp_path)
    return []


def _seeds_end_at(monkeypatch, calls, accuracy):
    """Every seed's training ends at *accuracy*[seed]."""
    monkeypatch.setattr(experiment.regression, "train_seed", partial(_train_seed, calls, accuracy))


def _run(monkeypatch, *arguments):
    monkeypatch.setattr(experiment.sys, "argv", ["exp044_1", *arguments])
    experiment.main()


def _summary(tmp_path):
    return json.loads((tmp_path / "summary.json").read_text())


def test_the_branch_must_reach_the_reference_mean_minus_twice_the_standard_error():
    assert experiment.allowed_loss() == pytest.approx(2 * 0.038 * (2 / 3) ** 0.5)
    assert experiment.lowest_passing_mean() == pytest.approx((0.788 + 0.750 + 0.819) / 3 - 0.0621, abs=1e-4)


def test_the_verdict_waits_for_all_three_seeds_and_then_judges_their_mean(monkeypatch, calls, tmp_path, capsys):
    _seeds_end_at(monkeypatch, calls, {1: 0.80, 2: 0.70, 3: 0.75})  # mean 75.0%, above 72.4%, although seed 2 alone is low
    _run(monkeypatch, "--job", "seed1", "--seeds", "1")
    _run(monkeypatch, "--job", "seed2", "--seeds", "2")

    summary = _summary(tmp_path)
    assert calls == [(1, "seed1"), (2, "seed2")]
    assert (summary["status"], summary["done"], summary["branch_passes"]) == ("running", 2, None)
    assert summary["difference_to_the_reference"] == {"1": pytest.approx(0.012), "2": pytest.approx(-0.05)}
    assert summary["runs"]["1"]["new_actions_chosen"] == 0
    assert set(summary["jobs"]) == {"seed1", "seed2"}

    _run(monkeypatch, "--job", "seed3", "--seeds", "3")
    summary = _summary(tmp_path)
    assert (summary["status"], summary["mean_validation_accuracy"], summary["branch_passes"]) == ("complete", 0.75, True)
    assert "+1.2" in capsys.readouterr().out


def test_a_mean_more_than_six_points_below_the_reference_fails(monkeypatch, calls, tmp_path):
    _seeds_end_at(monkeypatch, calls, {1: 0.72, 2: 0.71, 3: 0.73})

    _run(monkeypatch)

    assert _summary(tmp_path)["branch_passes"] is False


def test_a_stopped_job_keeps_its_results_and_a_rerun_skips_them(monkeypatch, calls, tmp_path):
    _seeds_end_at(monkeypatch, calls, {1: 0.8, 13: 0.0})
    with pytest.raises(RuntimeError, match="stopped"):
        _run(monkeypatch, "--job", "both", "--seeds", "1", "13")
    progress = json.loads((tmp_path / "both/progress.json").read_text())
    assert (progress["status"], progress["done"]) == ("failed", 1)

    calls.clear()
    _run(monkeypatch, "--job", "both", "--seeds", "1")
    assert calls == []


def test_the_quick_check_trains_seed_1_briefly_into_its_own_folder(monkeypatch, calls, tmp_path):
    for name in experiment.QUICK_CHECK_TRAINING:
        monkeypatch.setattr(experiment.regression, name, getattr(experiment.regression, name))
    _seeds_end_at(monkeypatch, calls, {1: 0.5})

    _run(monkeypatch, "--quick-check", "--seeds", "2", "3")

    assert calls == [(1, "all_seeds")]
    assert (tmp_path / "quick_check/all_seeds/seed_1/run.json").is_file()
    assert (experiment.regression.GENERATIONS, experiment.regression.SIMULATION_SET_FRACTION) == (3, 0.01)
