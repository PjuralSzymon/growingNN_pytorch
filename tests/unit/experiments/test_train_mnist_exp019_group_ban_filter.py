import json

import pytest

from experiments import train_mnist_exp019_group_ban_filter as exp019


def _fake_result(arm, seed):
    return {"arm": arm, "seed": seed, "seconds": 1.0, "best_val_acc": 0.9 + seed / 100,
            "final_val_acc": 0.9, "final_test_acc": 0.89, "params_before": 100, "params_after": 120,
            "actions_taken": ["X"], "search_seconds": 10.0 if arm == "mc2" else 6.0,
            "actions_generated": 20, "actions_searched": 20 if arm == "mc2" else 13, "searches": []}


def test_partial_run_already_publishes_finished_units(tmp_path):
    calls = []

    def run_one(arm, seed, run_dir):
        if len(calls) == 3:
            raise RuntimeError("stopped")
        calls.append((arm, seed))
        return _fake_result(arm, seed)

    with pytest.raises(RuntimeError):
        exp019.run_experiment(tmp_path, seeds=(0, 1), run_one=run_one)

    progress = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert calls == [("mc2", 0), ("mc2_group_ban_50", 0), ("mc2", 1)]
    assert progress["status"] == "failed" and progress["done"] == 3 and progress["total"] == 4
    assert summary["status"] == "failed" and summary["done"] == 3
    assert summary["arms"]["mc2"]["runs"] == 2 and summary["arms"]["mc2_group_ban_50"]["runs"] == 1
    assert summary["arms"]["mc2_group_ban_50"]["share_cut"] == pytest.approx(7 / 20)


def test_rerun_skips_finished_units_and_completes(tmp_path):
    def stop_after_seed_0(arm, seed, run_dir):
        if seed == 1:
            raise RuntimeError("stopped")
        return _fake_result(arm, seed)

    with pytest.raises(RuntimeError):
        exp019.run_experiment(tmp_path, seeds=(0, 1), run_one=stop_after_seed_0)
    second = []
    summary = exp019.run_experiment(tmp_path, seeds=(0, 1),
                                    run_one=lambda a, s, d: second.append((a, s)) or _fake_result(a, s))
    assert second == [("mc2", 1), ("mc2_group_ban_50", 1)]
    assert summary["status"] == "complete" and summary["done"] == 4
    assert json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))["status"] == "complete"


def test_changed_settings_need_a_new_output_directory(tmp_path, monkeypatch):
    exp019.run_experiment(tmp_path, seeds=(), run_one=None)
    monkeypatch.setitem(exp019.SETTINGS, "generations", 99)
    with pytest.raises(ValueError):
        exp019.run_experiment(tmp_path, seeds=(), run_one=None)
