import json

import pytest

from experiments import train_cifar10_exp021_filter_paired as exp021
from experiments import train_cifar10_exp022_filter_proof as exp022

RECIPE = {"generations": 4, "epochs": 1, "scoring_epochs": 1}


def _states(tmp_path, seeds=(1,), generations=3):
    for seed in seeds:
        for g in range(generations):
            exp021.write_json(tmp_path / "reference" / f"seed_{seed}" / "states" / f"gen_{g}.json",
                              {"generation": g, "global_epoch": g + 1, "actions": [], "scores": {},
                               "chosen": "A", "chosen_key": "A"})
    return tmp_path


def _row(g, val, chosen="A"):
    return {"generation": g, "actions_generated": 10, "actions_searched": 6, "search_seconds": 60.0, "rollouts": 5,
            "chosen": chosen, "train_acc": val, "val_acc": val, "val_acc_last2": val, "test_acc": val,
            "params": 100, "train_seconds": 1.0}


def _fake_branch(u, states_dir, unit_dir, data, recipe, reuse=None):
    # the filter loses 0.2 points per generation; it picks another action on repeat 1
    drop = 0.002 if u["arm"] == "within_type" else 0.0
    chosen = "B" if u["arm"] == "within_type" and u["repeat"] == 1 else "A"
    rows = [_row(u["state"] + k, 0.5 - drop * (k + 1), chosen) for k in range(u["generations"])]
    return {**u, "reference_chosen": "A", "seconds": 1.0, "generations_done": rows, "first": rows[0],
            "last": rows[-1]}


def test_units_put_part_b_first_and_keep_both_arms_together(tmp_path):
    groups = exp022.units(_states(tmp_path), (1,), RECIPE, repeats=2, part_b_state=1)
    assert [len(g) for g in groups] == [2] * 6
    assert all([u["arm"] for u in g] == ["no_filter", "within_type"] for g in groups)
    assert [(g[0]["state"], g[0]["generations"]) for g in groups[:2]] == [(1, 2), (1, 2)]  # to the last generation
    assert {g[0]["generations"] for g in groups[2:]} == {1}


def test_summary_pairs_the_arms_and_publishes_while_running(tmp_path):
    states = _states(tmp_path / "states")
    out = tmp_path / "out"
    calls = []

    def stop_after_three(*args, **kwargs):
        calls.append(1)
        if len(calls) == 4:
            raise RuntimeError("stopped")
        return _fake_branch(*args, **kwargs)
    with pytest.raises(RuntimeError):
        exp022.run_experiment(out, states, None, seeds=(1,), recipe=RECIPE, repeats=2, part_b_state=1,
                              branch=stop_after_three)
    progress = json.loads((out / "progress.json").read_text())
    summary = json.loads((out / "summary.json").read_text())
    assert progress["status"] == "failed" and progress["done"] == 3 and summary["part_b"]["pairs"] == 1

    summary = exp022.run_experiment(out, states, None, seeds=(1,), recipe=RECIPE, repeats=2, part_b_state=1,
                                    branch=_fake_branch)
    assert summary["status"] == "complete" and summary["done"] == summary["total"] == 12
    a, b = summary["part_a"], summary["part_b"]
    assert a["states"] == 3 and a["pairs"] == 6 and a["repeats_per_state"] == 2
    assert a["change_points_by_state"]["val_acc_last2"]["mean"] == pytest.approx(-0.2)
    assert a["passes"] is True and a["same_choice"] == 3
    assert b["pairs"] == 2 and b["change_points_end_of_run"]["val_acc_last2"]["mean"] == pytest.approx(-0.4)
    assert set(b["val_change_by_generation"]) == {"1", "2"}
    assert summary["search"]["within_type"]["searches"] == 2 * 2 + 4


def test_workers_split_the_groups(tmp_path):
    states = _states(tmp_path / "states")
    seen = {0: [], 1: []}
    for w in (0, 1):
        def record(u, *args, w=w, **kwargs):
            seen[w].append((u["state"], u["repeat"], u["arm"]))
            return _fake_branch(u, *args, **kwargs)
        exp022.run_experiment(tmp_path / f"out{w}", states, None, seeds=(1,), recipe=RECIPE, repeats=2,
                              part_b_state=1, worker=w, workers=2, branch=record)
    assert len(seen[0]) == len(seen[1]) == 6 and not set(seen[0]) & set(seen[1])
