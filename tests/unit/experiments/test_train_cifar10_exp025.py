"""Experiment 025 runs the CIFAR-10 growth regression with and without the three new actions."""

import json

import pytest

import experiments.train_cifar10_exp025_regression_check_for_attention_actions as experiment
import growingnn as gnn

RESULT = {"final_validation_accuracy": 0.5, "best_validation_accuracy": 0.5, "final_test_accuracy": 0.4,
          "parameters": 1000, "actions": ["AddResPositionAverageLayer conv1 -> layer", "AddNeurons conv1 -> 2.0"]}


class FakeTraining:
    """Stands in for the regression's training: records its calls and can fail at one of them."""

    def __init__(self, fails_at=None):
        self.calls, self.fails_at = [], fails_at

    def __call__(self, seed, folder, actions):
        if len(self.calls) == self.fails_at:
            raise RuntimeError("stopped")
        self.calls.append((seed, actions))
        better = 0.1 if actions == experiment.ARMS[experiment.WITH] else 0.0
        return {**RESULT, "seed": seed, "final_test_accuracy": 0.4 + better}


def _run(monkeypatch, output, training, seeds=("1", "2")):
    monkeypatch.setattr(experiment.regression, "train_seed", training)
    monkeypatch.setattr("sys.argv", ["experiment", "--seeds", *seeds, "--output", str(output)])
    experiment.main()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_arms_differ_only_in_the_new_actions():
    captured = gnn.capture_model(experiment.regression.ResidualStarter(), (1, 3, 32, 32))
    average = next(a for a in gnn.list_candidate_actions(captured) if type(a).__name__ == "AddResPositionAverageLayer")
    average.execute(captured)

    offered = {arm: [type(a).__name__ for a in gnn.list_candidate_actions(captured, actions)]
               for arm, actions in experiment.ARMS.items()}

    others = [name for name in offered[experiment.WITH] if name not in experiment.NEW_ACTIONS]
    assert {"AddResPositionAverageLayer", "AddAttentionWeights"} <= set(offered[experiment.WITH])
    assert offered[experiment.WITHOUT] == others


def test_a_run_compares_both_arms_within_each_seed(monkeypatch, tmp_path):
    training = FakeTraining()
    _run(monkeypatch, tmp_path, training)

    summary = _read(tmp_path / "summary.json")
    assert [seed for seed, _ in training.calls] == [1, 1, 2, 2]
    assert (summary["status"], summary["done"], summary["total"]) == ("complete", 4, 4)
    assert summary["with_minus_without"]["mean_final_test_accuracy"] == pytest.approx(0.1)
    assert [one["seed"] for one in summary["with_minus_without"]["seeds"]] == [1, 2]
    run = _read(tmp_path / experiment.WITH / "seed_1" / "run.json")
    assert run["new_actions_chosen"] == {"AddSeqActivationLayer": 0, "AddResPositionAverageLayer": 1,
                                         "AddAttentionWeights": 0}


def test_a_stopped_run_keeps_its_results_and_a_rerun_skips_them(monkeypatch, tmp_path):
    with pytest.raises(RuntimeError, match="stopped"):
        _run(monkeypatch, tmp_path, FakeTraining(fails_at=1))
    progress = _read(tmp_path / "progress.json")
    assert (progress["status"], progress["done"], progress["total"]) == ("failed", 1, 4)
    assert _read(tmp_path / "summary.json")["with_minus_without"]["seeds"] == []

    rest = FakeTraining()
    _run(monkeypatch, tmp_path, rest)
    assert len(rest.calls) == 3
    assert _read(tmp_path / "progress.json")["status"] == "complete"


def test_results_are_published_while_the_next_training_runs(monkeypatch, tmp_path):
    seen = []

    class ReadsProgress(FakeTraining):
        def __call__(self, seed, folder, actions):
            seen.append(_read(tmp_path / "summary.json"))
            return super().__call__(seed, folder, actions)

    _run(monkeypatch, tmp_path, ReadsProgress(), seeds=("1",))
    assert [(one["status"], one["done"]) for one in seen] == [("running", 0), ("running", 1)]
