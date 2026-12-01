import json

import pytest

from experiments import train_mnist_exp022_place_ban_many_seeds as exp022
from growingnn.simulation.sim_action_filters import GroupBanFilter, action_group, action_type


def _fake_result(arm, seed):
    return {"arm": arm, "seed": seed, "seconds": 1.0, "best_val_acc": 0.9, "final_val_acc": 0.9,
            "final_test_acc": 0.89, "params_before": 100, "params_after": 120, "actions_taken": ["X"],
            "search_seconds": 10.0 if arm == "mc2" else 6.0, "actions_generated": 20,
            "actions_searched": 20 if arm == "mc2" else 12, "searches": []}


def test_arms_are_no_filter_the_first_filter_and_the_place_ban():
    assert exp022.ARMS["mc2"]() is None
    old, new = exp022.ARMS["mc2_group_ban_50"](), exp022.ARMS["mc2_place_ban"]()
    assert (old.group_by, old.ban_fraction, old.ban_searches, old.max_banned_fraction, old.rank_within) == (
        action_type, 0.5, 1, None, None)
    assert isinstance(new, GroupBanFilter) and new.group_by is action_group
    assert (new.ban_fraction, new.ban_searches, new.max_banned_fraction, new.rank_within) == (0.4, 3, 0.6, None)


def test_partial_run_publishes_finished_units_and_a_rerun_completes(tmp_path):
    calls = []

    def run_one(arm, seed, run_dir):
        if len(calls) == 4:
            raise RuntimeError("stopped")
        calls.append((arm, seed))
        return _fake_result(arm, seed)

    with pytest.raises(RuntimeError):
        exp022.run_experiment(tmp_path, seeds=(0, 1), run_one=run_one, workers=1)
    progress = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert calls == [("mc2", 0), ("mc2_group_ban_50", 0), ("mc2_place_ban", 0), ("mc2", 1)]
    assert progress["status"] == "failed" and progress["done"] == 4 and progress["total"] == 6
    assert summary["experiment"] == "022_place_ban_many_seeds" and summary["done"] == 4
    assert {arm: row["runs"] for arm, row in summary["arms"].items()} == {
        "mc2": 2, "mc2_group_ban_50": 1, "mc2_place_ban": 1}
    assert summary["arms"]["mc2_place_ban"]["share_cut"] == pytest.approx(0.4)

    second = []
    summary = exp022.run_experiment(tmp_path, seeds=(0, 1), workers=1,
                                    run_one=lambda a, s, d: second.append((a, s)) or _fake_result(a, s))
    assert second == [("mc2_group_ban_50", 1), ("mc2_place_ban", 1)]
    assert summary["status"] == "complete" and summary["done"] == 6
