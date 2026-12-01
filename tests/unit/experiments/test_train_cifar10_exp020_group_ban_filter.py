import json
from types import SimpleNamespace

import pytest

from experiments import train_cifar10_exp020_group_ban_filter as exp020
from growingnn.simulation.sim_action_filters import GroupBanFilter


def _fake_result(arm, seed):
    return {"arm": arm, "seed": seed, "seconds": 1.0, "best_val_acc": 0.8, "final_val_acc": 0.8,
            "final_test_acc": 0.79, "best_test_acc": 0.8, "params_after": 1000, "actions_taken": ["X"],
            "search_seconds": 10.0, "actions_generated": 20, "actions_searched": 20 if arm == "mc2" else 14,
            "searches": []}


def test_partial_run_publishes_finished_units(tmp_path):
    def run_one(arm, seed, run_dir):
        if seed == 2:
            raise RuntimeError("stopped")
        return _fake_result(arm, seed)

    with pytest.raises(RuntimeError):
        exp020.run_experiment(tmp_path, seeds=(1, 2), run_one=run_one)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "failed" and summary["done"] == 2
    assert summary["arms"]["mc2_group_ban_50"]["share_cut"] == pytest.approx(0.3)


def test_low_gpu_memory_stops_the_run_and_keeps_finished_units(tmp_path):
    calls = []

    def run_one(arm, seed, run_dir):
        calls.append((arm, seed))
        if len(calls) == 2:
            raise exp020.GpuMemoryError("before a search: 100 MiB of GPU memory free")
        return _fake_result(arm, seed)

    with pytest.raises(exp020.GpuMemoryError):
        exp020.run_experiment(tmp_path, seeds=(1,), run_one=run_one)
    progress = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    assert progress["status"] == "stopped_gpu_memory" and progress["done"] == 1
    assert "100 MiB" in progress["stop_reason"]

    summary = exp020.run_experiment(tmp_path, seeds=(1,), run_one=lambda a, s, d: _fake_result(a, s))
    assert summary["status"] == "complete" and summary["done"] == 2


def test_cuda_out_of_memory_counts_as_a_gpu_memory_stop(tmp_path):
    def run_one(arm, seed, run_dir):
        raise exp020.torch.cuda.OutOfMemoryError("CUDA out of memory")

    with pytest.raises(exp020.GpuMemoryError):
        exp020.run_experiment(tmp_path, seeds=(1,), run_one=run_one)
    assert json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))["status"] == "stopped_gpu_memory"


def test_require_gpu_memory_raises_below_the_limit(monkeypatch):
    monkeypatch.setattr(exp020, "free_gpu_mb", lambda: 500.0)
    with pytest.raises(exp020.GpuMemoryError):
        exp020.require_gpu_memory("test", minimum_mb=1000)
    exp020.require_gpu_memory("test", minimum_mb=400)


class Conv:
    pass


class Widen:
    pass


def test_search_budget_counts_only_the_actions_left_after_the_filter(monkeypatch):
    seen = {}
    monkeypatch.setattr(exp020, "require_gpu_memory", lambda where: None)
    monkeypatch.setattr(exp020, "generate_all_actions", lambda traced, config: [Conv()] * 12 + [Widen()] * 8)
    monkeypatch.setattr(exp020.montecarlo_alg_2, "get_action",
                        lambda traced, config, **kwargs: seen.update(kwargs) or (None, 0, 0))
    config = SimpleNamespace(update_shrink_actions=lambda value: None, simulation_score=SimpleNamespace(),
                             simulation_scheduler=SimpleNamespace(simulation_time=0.0))

    exp020.FilteredGrowthSearch(None).get_action(None, config)
    assert config.simulation_scheduler.simulation_time == 20 * exp020.SECONDS_PER_CANDIDATE and seen == {}

    f = GroupBanFilter(rank_within=None)
    f.banned = {"Conv": 1}
    exp020.FilteredGrowthSearch(f).get_action(None, config)
    assert config.simulation_scheduler.simulation_time == exp020.MINIMUM_SECONDS  # 8 x 30 s < 300 s
    assert seen == {"action_filter": f}
