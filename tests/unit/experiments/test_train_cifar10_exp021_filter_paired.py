import pytest
import json

from experiments import train_cifar10_exp021_filter_paired as exp021
from growingnn.simulation.simulation_action_filters import GroupBanFilter

RECIPE = {"generations": 3, "epochs": 1, "scoring_epochs": 1}


def _state(g, chosen="A[c1]"):
    actions = [["A[c1]", "A c1", "A", "A[c1]"], ["A[c2]", "A c2", "A", "A[c2]"], ["B[c1]", "B c1", "B", "B[c1]"],
               ["B[c2]", "B c2", "B", "B[c2]"]]
    scores = {"A[c1]": 0.9, "A[c2]": 0.1, "B[c1]": 0.5, "B[c2]": 0.2}
    return {"generation": g, "global_epoch": g + 1, "actions": actions, "scores": scores, "chosen": chosen,
            "chosen_key": chosen}


def _fake_reference(seed, run_dir, data, recipe):
    for g in range(recipe["generations"] - 1):
        exp021.write_json(run_dir / "states" / f"gen_{g}.json", _state(g))
    return {"seed": seed, "final_val_acc": 0.5, "final_test_acc": 0.5, "search_seconds": 1.0}


def _fake_search(seed, state, states, arm, unit_dir, output, data, recipe):
    chosen = "B[c1]" if arm == "place_ban" else state["chosen"]
    return {"seed": seed, "generation": state["generation"], "arm": arm, "actions_generated": 4,
            "actions_searched": 4 if arm == "no_filter_repeat" else 2, "reference_chosen": state["chosen"],
            "reference_chosen_generated": True, "reference_chosen_kept": arm != "place_ban",
            "chosen": chosen, "same_as_reference": chosen == state["chosen"], "chosen_reference_rank": 1,
            "search_seconds": 10.0, "rollouts": 4, "mean_visits": 1.0}


def _fake_check(seed, state, rows, output, data, recipe):
    outcomes = {"A[c1]": {"train_acc": 0.6, "val_acc": 0.6, "val_acc_last2": 0.6, "test_acc": 0.6},
                "B[c1]": {"train_acc": 0.5, "val_acc": 0.5, "val_acc_last2": 0.5, "test_acc": 0.5}}
    return {"seed": seed, "generation": state["generation"],
            "chosen_by_arm": {"reference": state["chosen"], **{r["arm"]: r["chosen"] for r in rows}},
            "outcomes": outcomes}


def test_arms_are_no_filter_and_two_group_ban_settings():
    assert exp021.SEARCH_ARMS == ("no_filter_repeat", "within_type", "place_ban")
    w, p = (exp021.FILTERS[k]() for k in ("within_type", "place_ban"))
    assert isinstance(w, GroupBanFilter) and (w.ban_fraction, w.ban_searches, w.max_banned_fraction) == (0.5, 3, 0.6)
    assert isinstance(p, GroupBanFilter) and p.ban_fraction == 0.4 and p.rank_within is None
    assert exp021.SETTINGS["device"] == "cpu" and exp021.OUTPUT.name == "v1_cpu"


def test_history_replay_lets_the_filter_see_only_what_it_kept():
    f = exp021.FILTERS["within_type"]()
    exp021.replay_history(f, [_state(0), _state(1)], generation=1)
    # after search 0 the worse place of each type is banned for 3 searches
    assert set(f.banned) == {"A c2", "B c2"}
    kept = f.filter([exp021.Recorded(*row[:3]) for row in _state(1)["actions"]], None)
    assert [str(a) for a in kept] == ["A[c1]", "B[c1]"]


def test_runs_every_unit_publishes_partial_results_and_resumes(tmp_path):
    summary = exp021.run_experiment(tmp_path, None, seeds=(1,), recipe=RECIPE, reference=_fake_reference,
                                    search=_fake_search, check=_fake_check)
    assert summary["status"] == "complete" and summary["done"] == summary["total"] == 1 + 2 * 4
    arms = summary["arms"]
    assert arms["no_filter_repeat"]["share_cut"] == 0 and arms["within_type"]["share_cut"] == 0.5
    assert arms["place_ban"]["reference_choice_cut"] == 2 and arms["place_ban"]["same_choice_as_reference"] == 0
    assert arms["place_ban"]["accuracy_change_points"]["val_acc"]["mean"] == pytest.approx(-10.0)
    assert arms["place_ban"]["accuracy_change_vs_no_filter_repeat_points"]["val_acc"]["mean"] == pytest.approx(-10.0)
    assert arms["within_type"]["accuracy_change_points"]["val_acc"]["mean"] == 0.0
    assert arms["no_filter_repeat"]["accuracy_change_vs_no_filter_repeat_points"] is None
    assert arms["place_ban"]["safe"] is False and arms["within_type"]["safe"] is True
    progress = json.loads((tmp_path / "progress.json").read_text())
    assert progress["status"] == "complete" and progress["done"] == 9

    def fail(*args):
        raise AssertionError("a finished unit ran again")
    again = exp021.run_experiment(tmp_path, None, seeds=(1,), recipe=RECIPE, reference=fail, search=fail,
                                  check=fail)
    assert again["done"] == 9


def test_a_stopped_run_already_shows_its_finished_units(tmp_path):
    calls = []

    def stop_at_third_search(*args):
        calls.append(args[3])
        if len(calls) == 3:
            raise RuntimeError("stopped")
        return _fake_search(*args)
    try:
        exp021.run_experiment(tmp_path, None, seeds=(1,), recipe=RECIPE, reference=_fake_reference,
                              search=stop_at_third_search, check=_fake_check)
    except RuntimeError:
        pass
    progress = json.loads((tmp_path / "progress.json").read_text())
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert progress["status"] == "failed" and progress["done"] == 3  # reference + 2 searches
    assert summary["arms"]["no_filter_repeat"]["states"] == 1 and summary["arms"]["within_type"]["states"] == 1


def test_widen_conv_key_leaves_out_its_random_seed():
    class WidenConv:
        def __init__(self, params):
            self.params = params

        def __str__(self):
            return f"( Widen Conv Action: {self.params} )"
    assert exp021.key(WidenConv(["conv1", 16, 1])) == exp021.key(WidenConv(["conv1", 16, 2])) == "WidenConv conv1 16"
    assert exp021.key(WidenConv(["conv1", 32, 1])) != exp021.key(WidenConv(["conv1", 16, 1]))
