from experiments import train_mnist_exp022_place_ban_many_seeds as exp022
from experiments import train_mnist_exp025_within_type_more_seeds as exp025
from growingnn.simulation.sim_action_filters import GroupBanFilter, action_group, action_type


def _fake_result(arm, seed):
    return {"arm": arm, "seed": seed, "seconds": 1.0, "best_val_acc": 0.9, "final_val_acc": 0.9,
            "final_test_acc": 0.89, "params_before": 100, "params_after": 120, "actions_taken": ["X"],
            "search_seconds": 10.0 if arm == "mc2" else 6.0, "actions_generated": 20,
            "actions_searched": 20 if arm == "mc2" else 12, "searches": []}


def test_arms_are_the_unfiltered_search_and_the_filter_default_on_new_seeds():
    assert list(exp025.ARMS) == ["mc2", "mc2_within_type"] and exp025.ARMS["mc2"]() is None
    f = exp025.ARMS["mc2_within_type"]()
    assert isinstance(f, GroupBanFilter) and f.group_by is action_group and f.rank_within is action_type
    assert (f.ban_fraction, f.ban_searches, f.max_banned_fraction) == (0.5, 3, 0.6)
    assert exp025.SEEDS == tuple(range(16, 32)) and not set(exp025.SEEDS) & set(exp022.SEEDS)
    assert exp025.SETTINGS["arms"].keys() == exp025.ARMS.keys()
    assert exp025.SETTINGS["generations"] == exp022.GENERATIONS and exp025.SETTINGS["seeds"] == list(exp025.SEEDS)


def test_runs_every_unit_with_the_two_arms_of_a_seed_side_by_side(tmp_path):
    ran = []
    summary = exp022.run_experiment(tmp_path, seeds=(16, 17), arms=tuple(exp025.ARMS), workers=1,
                                    settings=exp025.SETTINGS, experiment=exp025.EXPERIMENT,
                                    run_one=lambda a, s, d: ran.append((a, s)) or _fake_result(a, s))
    assert ran == [("mc2", 16), ("mc2_within_type", 16), ("mc2", 17), ("mc2_within_type", 17)]
    assert summary["experiment"] == "025_within_type_more_seeds" and summary["status"] == "complete"
    assert {arm: row["runs"] for arm, row in summary["arms"].items()} == {arm: 2 for arm in exp025.ARMS}
