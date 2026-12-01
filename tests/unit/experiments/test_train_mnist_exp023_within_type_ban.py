import json

from experiments import train_mnist_exp019_group_ban_filter as exp019
from experiments import train_mnist_exp022_place_ban_many_seeds as exp022
from experiments import train_mnist_exp023_within_type_ban as exp023
from growingnn.simulation.sim_action_filters import GroupBanFilter, action_group, action_type


def _fake_result(arm, seed):
    return {"arm": arm, "seed": seed, "seconds": 1.0, "best_val_acc": 0.9, "final_val_acc": 0.9,
            "final_test_acc": 0.89, "params_before": 100, "params_after": 120, "actions_taken": ["X"],
            "search_seconds": 10.0 if arm == "mc2" else 6.0, "actions_generated": 20,
            "actions_searched": 20 if arm == "mc2" else 12, "searches": []}


def test_new_arm_is_the_filter_default_ranked_inside_each_action_type():
    f = exp023.ARMS["mc2_within_type"]()
    assert isinstance(f, GroupBanFilter) and f.group_by is action_group and f.rank_within is action_type
    assert (f.ban_fraction, f.ban_searches, f.max_banned_fraction) == (0.5, 3, 0.6)
    assert set(exp023.ARMS) == {*exp022.ARMS, "mc2_within_type"}
    assert exp023.ARMS["mc2_place_ban"]().rank_within is None  # the Experiment 022 arm keeps its one ranking


def test_finished_exp022_runs_are_reused_and_only_the_new_arm_runs(tmp_path):
    source, output = tmp_path / "exp022", tmp_path / "exp023"
    for arm in exp022.ARMS:
        for seed in (0, 1):
            exp019.write_json(source / arm / f"seed_{seed}" / "result.json", _fake_result(arm, seed))

    adopted = exp023.adopt_exp022_runs(output, source=source, seeds=(0, 1))
    assert len(adopted) == 6 and adopted[0] == "mc2 seed=0"
    reused = json.loads((output / "mc2" / "seed_0" / "result.json").read_text(encoding="utf-8"))
    assert reused["reused_from"] == "Experiment 022 v1"
    assert exp023.adopt_exp022_runs(output, source=source, seeds=(0, 1)) == []  # nothing is copied twice

    ran = []
    summary = exp022.run_experiment(output, seeds=(0, 1), arms=tuple(exp023.ARMS), workers=1,
                                    settings=exp023.SETTINGS, experiment=exp023.EXPERIMENT,
                                    run_one=lambda a, s, d: ran.append((a, s)) or _fake_result(a, s))
    assert ran == [("mc2_within_type", 0), ("mc2_within_type", 1)]
    assert summary["experiment"] == "023_within_type_ban" and summary["status"] == "complete"
    assert {arm: row["runs"] for arm, row in summary["arms"].items()} == {arm: 2 for arm in exp023.ARMS}
