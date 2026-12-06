"""Unit tests for Experiment 019 (shrinking that can stop): candidates per arm, the recorded search, live results.

No CIFAR training: the units and the search are replaced by fakes, and the candidate lists use tiny
CPU networks.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.fx as fx

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments import train_cifar10_exp019_shrink_with_stop as exp  # noqa: E402
from growingnn.core.config import RunningConfig  # noqa: E402
from growingnn.core.traced_model import TracedModel  # noqa: E402
from growingnn.simulation.score_functions.simulation_score import SimulationScore  # noqa: E402

_GENERATOR = _REPO_ROOT / "documentation/website/scripts/generate_experiment_019_report.py"


def _generator():
    spec = importlib.util.spec_from_file_location("generate_experiment_019_report", _GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _traced(model) -> TracedModel:
    return TracedModel.create(fx.symbolic_trace(model), (1, 3, 32, 32))


def _top05_like() -> TracedModel:
    torch.manual_seed(0)
    return _traced(exp.exp018.Exp011Net(conv1=12, conv2=4, hidden=40))


def _config(size_weight: float = 0.0) -> RunningConfig:
    return RunningConfig(generations=1, epochs=1,
                         simulation_score=SimulationScore(weight_acc=1.0, weight_countW=size_weight))


def _types(actions) -> list[str]:
    return [type(a).__name__ for a in actions]


# ----------------------------------------------------------------------------- candidates per arm


def test_forced_arms_list_only_cuts_of_their_action():
    lowrank = exp.candidates(exp.ARMS["lowrank_forced"])(_top05_like(), _config())
    delete = exp.candidates(exp.ARMS["del_forced"])(_top05_like(), _config())

    assert lowrank and set(_types(lowrank)) == {"LowRankFactorize"}
    assert _types(delete) == ["DelNeurons"]


@pytest.mark.parametrize("arm, cuts", [("lowrank_w10", {"LowRankFactorize"}), ("del_w50", {"DelNeurons"}),
                                       ("both_w10", {"LowRankFactorize", "DelNeurons"})])
def test_stopping_arms_add_one_keep_candidate_after_their_cuts(arm, cuts):
    actions = exp.candidates(exp.ARMS[arm])(_top05_like(), _config())

    assert _types(actions)[-1] == "Keep" and set(_types(actions[:-1])) == cuts


def test_no_candidates_when_nothing_can_be_cut():
    """Keep alone is not a search: without a cut the list is empty and the search is skipped."""
    torch.manual_seed(0)
    tiny = _traced(exp.cifar.MinimalCifarNet(channels=2, hidden_dim=4))  # too narrow to lose neurons

    assert exp.candidates(exp.ARMS["del_w10"])(tiny, _config()) == []


def test_keep_leaves_the_network_as_it_is():
    traced = _top05_like()
    before = {name: value.clone() for name, value in traced.gm.state_dict().items()}

    exp.Keep().execute(traced)

    after = traced.gm.state_dict()
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)


def test_every_stopping_arm_has_a_forced_or_weight_partner_in_the_comparisons():
    pairs = exp.comparisons(list(exp.ARMS))

    assert ("lowrank_w10", "lowrank_forced") in pairs and ("del_w50", "del_forced") in pairs
    assert ("lowrank_w10", "del_w10") in pairs and ("both_w50", "lowrank_w50") in pairs
    assert all((arm, "none") in pairs for arm in exp.ARMS if arm != "none")
    assert exp.comparisons(["none", "del_w10"]) == [("del_w10", "none")]


# ----------------------------------------------------------------------------- recorded search


class _Node:
    """A search tree node as the recorder reads it (hashable, like the real TreeNode)."""

    def __init__(self, action, traced, score):
        self.action, self.traced, self.visit_counter, self.value, self._own_scores = action, traced, 1, score, [score]


def _fake_search(chosen_index: int, scores: list[float], finalists: list[list[float]]):
    """A search that scored every candidate once, ran the finalist step and chose one candidate."""

    def get_action(traced, config):
        children = []
        for action, score in zip(exp.mcts.generate_all_actions(traced, config), scores):
            model = TracedModel(fx.symbolic_trace(traced.gm), traced.input_shape)
            action.execute(model)
            children.append(_Node(action, model, score))
        root = type("Root", (), {"child_nodes": children})()
        exp.mcts._finalist_scores(root, config)  # the step the recorder listens to
        return children[chosen_index].action, 1, len(children)

    def finalist_scores(root, _config):
        return dict(zip(root.child_nodes, finalists))

    return get_action, finalist_scores


def test_keep_winning_means_no_action_and_is_recorded(monkeypatch):
    arm = exp.ARMS["del_w10"]
    get_action, finalist_scores = _fake_search(chosen_index=1, scores=[0.70, 0.74], finalists=[[0.71], [0.75]])
    monkeypatch.setattr(exp.mcts, "get_action", get_action)
    monkeypatch.setattr(exp.mcts, "_finalist_scores", finalist_scores)
    search = exp.RecordedSearch()

    with exp.exp018.candidate_lists(exp.candidates(arm)):
        action, _, _ = search.get_action(_top05_like(), _config(arm.size_weight))

    assert action is None
    decision = search.decisions[0]
    assert (decision["action"], decision["executed"], decision["layer"], decision["candidates"]) == ("Keep", False, None, 2)
    cut, keep = decision["candidate_rows"]
    assert cut["action_type"] == "DelNeurons" and cut["params"] < keep["params"] == decision["params_before"]
    assert keep["score"] == pytest.approx(0.74) and keep["finalist_score"] == pytest.approx(0.75)
    assert exp.mcts._finalist_scores is finalist_scores  # the recorder's hook is removed again


def test_a_winning_cut_is_returned_and_its_layer_recorded(monkeypatch):
    arm = exp.ARMS["del_w10"]
    get_action, finalist_scores = _fake_search(chosen_index=0, scores=[0.76, 0.74], finalists=[[0.76], [0.74]])
    monkeypatch.setattr(exp.mcts, "get_action", get_action)
    monkeypatch.setattr(exp.mcts, "_finalist_scores", finalist_scores)
    search = exp.RecordedSearch()

    with exp.exp018.candidate_lists(exp.candidates(arm)):
        action, _, _ = search.get_action(_top05_like(), _config(arm.size_weight))

    assert type(action).__name__ == "DelNeurons"
    assert (search.decisions[0]["executed"], search.decisions[0]["layer"]) == (True, "linear")


def test_recorded_accuracy_is_the_score_without_its_size_term():
    """score = (accuracy + w * size) / (1 + w), so the accuracy part comes back exactly."""
    accuracy, size_score, weight = 0.75, 0.8, 0.5
    score = (accuracy + weight * size_score) / (1.0 + weight)

    assert exp._accuracy(score, size_score, weight) == pytest.approx(75.0)
    assert exp._accuracy(accuracy, size_score, 0.0) == pytest.approx(75.0)


# ----------------------------------------------------------------------------- live results


def _fake_pretrain(unit, _data, _args):
    return {"kind": "pretrain", "part": unit["part"], "name": unit["name"], "seed": unit["seed"],
            "epochs": [{"epoch": 1, "train_acc": 70.0, "val_acc": 69.0, "clean_train_acc": 80.5}],
            "reached_at_epoch": 1, "val": 69.0, "test": 68.5, "params": 1000, "seconds": 1.0}


def _fake_arm(unit, _data, _args):
    arm, seed = unit["arm"], unit["seed"]
    removed = {"none": 0, "lowrank_forced": 800, "del_forced": 600}.get(arm, 300)
    bonus = 0.0 if arm.endswith("forced") else 2.0
    val = [70.0 + seed, 71.0 + bonus + seed]
    params = [1000, 1000 - removed]
    cut = {"params_before": 1000, "candidates": 2, "candidate_rows": [], "search_seconds": 4.0,
           "action": "( cut )", "action_type": "LowRankFactorize", "layer": "linear", "executed": True,
           "generation": 0, "val_before": 70.0, "val_after": 68.0, "val_end_of_next_generation": val[1],
           "params_after": params[1]}
    keep = {**cut, "action": "Keep", "action_type": "Keep", "layer": None, "executed": False,
            "generation": 1, "val_before": None, "val_after": None, "params_after": params[1]}
    decisions = [] if arm == "none" else [cut] if arm.endswith("forced") else [cut, keep]
    return {"kind": "arm", "arm": arm, "name": unit["name"], "seed": seed,
            "start": {"val": 69.0, "test": 68.5, "params": 1000}, "val_by_epoch": val,
            "train_acc_by_epoch": [72.0, 73.0], "params_by_epoch": params,
            "rounds": [{"generation": 0, "val": val[0], "test": val[0], "params": 1000},
                       {"generation": 1, "val": val[1], "test": val[1], "params": params[1]}],
            "decisions": decisions, "final_val": val[1], "final_test": val[1] - 1, "final_params": params[1],
            "search_seconds": 4.0 * len(decisions), "seconds": 1.0}


RUNNERS = {"pretrain": _fake_pretrain, "arm": _fake_arm}


def test_plan_pretrains_each_seed_before_its_arms():
    args = exp.parse_args(["--seeds", "1", "2", "--arms", "none", "del_w10"])

    assert [u["name"] for u in exp.build_plan(args)] == [
        "seed1__pretrain", "seed1__none", "seed1__del_w10", "seed2__pretrain", "seed2__none", "seed2__del_w10"]


def test_results_are_published_after_every_unit(tmp_path):
    args = exp.parse_args(["--seeds", "1", "2", "--out", str(tmp_path)])
    per_seed = 1 + len(exp.ARMS)

    exp.run(args, data=object(), runners=RUNNERS, stop_after=per_seed + 1)

    progress = json.loads((tmp_path / "progress.json").read_text())
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert (progress["status"], progress["done"], progress["total"]) == ("running", per_seed + 1, 2 * per_seed)
    assert progress["current"] == "seed2__none"
    assert (summary["status"], len(summary["pretrain"]), len(summary["runs"])) == ("running", 2, len(exp.ARMS))
    stopping = next(a for a in summary["arms"] if a["arm"] == "lowrank_w10")
    assert (stopping["keep"], stopping["size_weight"], stopping["seeds"]) == (True, 0.1, [1])
    assert stopping["cuts"]["mean"] == 1 and stopping["keeps"]["mean"] == 1
    assert stopping["param_change"]["mean"] == pytest.approx(-0.3)
    assert stopping["change_at_action"]["mean"] == pytest.approx(-2.0)
    assert stopping["cuts_by_layer"] == {"LowRankFactorize linear": 1}
    against_forced = next(p for p in summary["paired"] if p["compare"] == "lowrank_w10 - lowrank_forced")
    assert against_forced["seeds"] == [1]
    assert against_forced["final_val"]["mean"] == pytest.approx(2.0)
    assert against_forced["final_params"]["mean"] == pytest.approx(500)

    # A restart skips finished units and completes the rest.
    calls = []

    def counted(kind):
        return lambda u, d, a: calls.append(u["name"]) or RUNNERS[kind](u, d, a)

    exp.run(args, data=object(), runners={"pretrain": counted("pretrain"), "arm": counted("arm")})
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert len(calls) == per_seed - 1 and summary["status"] == "complete" and summary["done"] == 2 * per_seed


def test_a_failed_unit_marks_the_run_failed(tmp_path):
    args = exp.parse_args(["--seeds", "1", "--out", str(tmp_path)])

    def broken(unit, data, args):
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError):
        exp.run(args, data=object(), runners={"pretrain": broken, "arm": broken})
    assert json.loads((tmp_path / "progress.json").read_text())["status"] == "failed"


def test_partial_report_shows_every_finished_arm(tmp_path):
    run_dir = tmp_path / "run"
    args = exp.parse_args(["--seeds", "1", "2", "--out", str(run_dir), "--epochs", "1", "--generations", "2"])
    exp.run(args, data=object(), runners=RUNNERS, stop_after=1 + len(exp.ARMS) + 2)

    report = _generator()
    page = tmp_path / "page.md"
    report.main(["--run", str(run_dir), "--page", str(page), "--snapshot", str(tmp_path / "snap.json"),
                 "--assets", str(tmp_path / "assets")])
    text = page.read_text(encoding="utf-8")

    assert f"Partial: {1 + len(exp.ARMS) + 2} of {2 * (1 + len(exp.ARMS))} units, status `running`" in text
    assert "| LowRankFactorize, keep, w = 0.1 | 1 |" in text
    assert "| LowRankFactorize, keep, w = 0.1 | 1 | LR linear; keep | 700 |" in text  # the decision log
    assert "| LowRankFactorize, keep, w = 0.1 − LowRankFactorize, forced | 1 |" in text
    assert "Written once the run is complete" in text
    for name in report.CHARTS.values():
        assert (tmp_path / "assets" / name).exists()


def test_measured_cost_prefers_the_finalist_measurement():
    report = _generator()
    rows = [{"action": "Keep", "accuracy": 76.0, "finalist_accuracy": 77.0},
            {"action": "( cut )", "accuracy": 75.0, "finalist_accuracy": 75.5}]
    cut = {"action": "( cut )", "executed": True, "candidate_rows": rows}

    assert report._measured_cost(cut) == pytest.approx(1.5)
    rows[1]["finalist_accuracy"] = None  # the cut was not a finalist
    assert report._measured_cost(cut) == pytest.approx(1.0)
    assert report._measured_cost({**cut, "executed": False}) is None
