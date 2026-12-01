import json

import pytest

from experiments import train_cifar10_exp020_group_ban_filter as exp020
from experiments import train_cifar10_exp021_place_ban_filter as exp021
from growingnn.simulation.sim_action_filters import GroupBanFilter, action_group


def _fake_result(arm, seed):
    return {"arm": arm, "seed": seed, "seconds": 1.0, "best_val_acc": 0.8, "final_val_acc": 0.8,
            "final_test_acc": 0.79, "best_test_acc": 0.8, "params_after": 1000, "actions_taken": ["X"],
            "search_seconds": 10.0, "actions_generated": 20, "actions_searched": 20 if arm == "mc2" else 12,
            "searches": []}


def test_new_arm_is_the_place_ban_with_one_ranking_over_all_groups():
    f = exp021.ARMS["mc2_place_ban"]()
    assert isinstance(f, GroupBanFilter) and f.group_by is action_group
    assert (f.ban_fraction, f.ban_searches, f.max_banned_fraction, f.rank_within) == (0.4, 3, 0.6, None)
    assert set(exp021.ARMS) == {"mc2", "mc2_group_ban_50", "mc2_place_ban"}


def test_finished_exp020_runs_are_reused_and_only_missing_units_run(tmp_path):
    source, output = tmp_path / "exp020", tmp_path / "exp021"
    for arm, seed in (("mc2", 1), ("mc2_group_ban_50", 1), ("mc2", 2)):  # seed 2 of the old filter is missing
        exp020.write_json(source / arm / f"seed_{seed}" / "result.json", _fake_result(arm, seed))

    adopted = exp021.adopt_exp020_runs(output, source=source, seeds=(1, 2))
    assert adopted == ["mc2 seed=1", "mc2 seed=2", "mc2_group_ban_50 seed=1"]
    assert exp021.adopt_exp020_runs(output, source=source, seeds=(1, 2)) == []  # nothing is copied twice

    calls = []

    def run_one(arm, seed, run_dir):
        calls.append((arm, seed))
        if len(calls) == 3:
            raise RuntimeError("stopped")
        return _fake_result(arm, seed)

    with pytest.raises(RuntimeError):
        exp020.run_experiment(output, seeds=(1, 2), arms=tuple(exp021.ARMS), run_one=run_one,
                              settings=exp021.SETTINGS, experiment=exp021.EXPERIMENT)
    assert calls == [("mc2_place_ban", 1), ("mc2_group_ban_50", 2), ("mc2_place_ban", 2)]

    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    progress = json.loads((output / "progress.json").read_text(encoding="utf-8"))
    assert summary["experiment"] == "021_place_ban_filter" and summary["status"] == "failed"
    assert progress["done"] == 5 and progress["total"] == 6
    assert {arm: row["runs"] for arm, row in summary["arms"].items()} == {
        "mc2": 2, "mc2_group_ban_50": 2, "mc2_place_ban": 1}
    assert summary["arms"]["mc2_place_ban"]["share_cut"] == pytest.approx(0.4)
    reused = [r for r in summary["runs"] if r.get("reused_from")]
    assert len(reused) == 3 and all(r["reused_from"] == "Experiment 020 v1" for r in reused)
