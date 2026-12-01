from experiments import train_mnist_exp022_place_ban_many_seeds as exp022
from experiments import train_mnist_exp025_within_type_more_seeds as exp025
from experiments import train_mnist_exp026_within_type_third_block as exp026


def _fake_result(arm, seed):
    return {"arm": arm, "seed": seed, "seconds": 1.0, "best_val_acc": 0.9, "final_val_acc": 0.9,
            "final_test_acc": 0.89, "params_before": 100, "params_after": 120, "actions_taken": ["X"],
            "search_seconds": 10.0 if arm == "mc2" else 6.0, "actions_generated": 20,
            "actions_searched": 20 if arm == "mc2" else 12, "searches": []}


def test_same_arms_and_recipe_as_experiment_025_on_new_seeds():
    assert exp026.ARMS is exp025.ARMS and exp026.OUTPUT != exp025.OUTPUT
    assert exp026.SEEDS == tuple(range(32, 48))
    assert not set(exp026.SEEDS) & (set(exp025.SEEDS) | set(exp022.SEEDS))
    assert exp026.SETTINGS == {**exp025.SETTINGS, "seeds": list(exp026.SEEDS)}


def test_runs_every_unit_with_the_two_arms_of_a_seed_side_by_side(tmp_path):
    ran = []
    summary = exp022.run_experiment(tmp_path, seeds=(32, 33), arms=tuple(exp026.ARMS), workers=1,
                                    settings=exp026.SETTINGS, experiment=exp026.EXPERIMENT,
                                    run_one=lambda a, s, d: ran.append((a, s)) or _fake_result(a, s))
    assert ran == [("mc2", 32), ("mc2_within_type", 32), ("mc2", 33), ("mc2_within_type", 33)]
    assert summary["experiment"] == "026_within_type_third_block" and summary["status"] == "complete"
    assert {arm: row["runs"] for arm, row in summary["arms"].items()} == {arm: 2 for arm in exp026.ARMS}
