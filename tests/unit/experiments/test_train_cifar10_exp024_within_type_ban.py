from experiments import train_cifar10_exp020_group_ban_filter as exp020
from experiments import train_cifar10_exp021_place_ban_filter as exp021
from experiments import train_cifar10_exp024_within_type_ban as exp024
from growingnn.simulation.sim_action_filters import GroupBanFilter, action_group, action_type


def _fake_result(arm, seed):
    return {"arm": arm, "seed": seed, "seconds": 1.0, "best_val_acc": 0.8, "final_val_acc": 0.8,
            "final_test_acc": 0.79, "best_test_acc": 0.8, "params_after": 1000, "actions_taken": ["X"],
            "search_seconds": 10.0, "actions_generated": 20, "actions_searched": 20 if arm == "mc2" else 12,
            "searches": []}


def test_new_arm_is_the_filter_default_ranked_inside_each_action_type():
    f = exp024.ARMS["mc2_within_type"]()
    assert isinstance(f, GroupBanFilter) and f.group_by is action_group and f.rank_within is action_type
    assert (f.ban_fraction, f.ban_searches, f.max_banned_fraction) == (0.5, 3, 0.6)
    assert set(exp024.ARMS) == {"mc2", "mc2_group_ban_50", "mc2_within_type"}
    assert exp024.SEEDS == exp020.SEEDS and exp024.SETTINGS["arms"].keys() == exp024.ARMS.keys()


def test_exp020_runs_are_reused_and_only_the_new_arm_runs(tmp_path):
    source, output = tmp_path / "exp020", tmp_path / "exp024"
    for arm in exp020.ARMS:
        for seed in (1, 2):
            exp020.write_json(source / arm / f"seed_{seed}" / "result.json", _fake_result(arm, seed))
    assert len(exp021.adopt_exp020_runs(output, source=source, seeds=(1, 2))) == 4

    ran = []
    summary = exp020.run_experiment(output, seeds=(1, 2), arms=tuple(exp024.ARMS), settings=exp024.SETTINGS,
                                    experiment=exp024.EXPERIMENT,
                                    run_one=lambda a, s, d: ran.append((a, s)) or _fake_result(a, s))
    assert ran == [("mc2_within_type", 1), ("mc2_within_type", 2)]
    assert summary["experiment"] == "024_within_type_ban" and summary["status"] == "complete"
    assert {arm: row["runs"] for arm, row in summary["arms"].items()} == {arm: 2 for arm in exp024.ARMS}


def test_runs_on_the_cpu_in_its_own_output_folder():
    assert exp024.SETTINGS["device"] == "cpu" and exp024.OUTPUT.name == "v2_cpu"
    assert {k: v for k, v in exp024.SETTINGS.items() if k not in ("device", "torch_threads", "arms", "reused_runs")}         == {k: v for k, v in exp020.SETTINGS.items() if k not in ("device", "arms")}
