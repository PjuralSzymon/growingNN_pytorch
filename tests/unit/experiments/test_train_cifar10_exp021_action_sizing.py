"""Unit tests for Experiment 021 (one action type at a time): candidates per arm, live results, report.

No CIFAR training: the units are replaced by fakes, and the candidate lists use tiny CPU networks.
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

from experiments import train_cifar10_exp021_action_sizing as exp  # noqa: E402
from growingnn.core.config import RunningConfig  # noqa: E402
from growingnn.core.traced_model import TracedModel  # noqa: E402

_GENERATOR = _REPO_ROOT / "documentation/website/scripts/generate_experiment_021_report.py"


def _generator():
    spec = importlib.util.spec_from_file_location("generate_experiment_021_report", _GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _traced(model) -> TracedModel:
    return TracedModel.create(fx.symbolic_trace(model), (1, 3, 32, 32))


def _small_cifar_net() -> TracedModel:
    torch.manual_seed(0)
    return _traced(exp.cifar.MinimalCifarNet(channels=8, hidden_dim=64))  # keep 10% = 6 neurons, above the minimum


def _types(actions) -> set[str]:
    return {type(a).__name__ for a in actions}


# ----------------------------------------------------------------------------- candidates per arm


def test_old_arms_list_mains_fixed_ratios():
    traced, config = _small_cifar_net(), RunningConfig(generations=1, epochs=1)

    add = exp.GENERATORS["add_old"](traced, config)
    delete = exp.GENERATORS["del_old"](traced, config)
    widen = exp.GENERATORS["widen_old"](traced, config)

    assert _types(add) == {"AddNeurons"} and {a.params[1] for a in add} == {1.1, 1.5, 2.0}
    assert _types(delete) == {"DelNeurons"} and {a.params[1] for a in delete} == {0.1, 0.5, 0.9}
    assert _types(widen) == {"WidenConv"} and {a.params[1] for a in widen if a.params[0] == "conv1"} == {16, 32}


@pytest.mark.parametrize("arm, action", [("add_new", "AddNeurons"), ("del_new", "DelNeurons"),
                                         ("widen_new", "WidenConv"), ("lowrank", "LowRankFactorize")])
def test_new_arms_list_only_their_action_with_one_size_per_layer(arm, action):
    actions = exp.GENERATORS[arm](_small_cifar_net(), RunningConfig(generations=1, epochs=1))

    assert actions and _types(actions) == {action}
    layers = [a.params[0] for a in actions]
    assert len(layers) == len(set(layers))


def test_candidate_lists_are_restored_after_a_failed_run():
    original = exp.mcts.generate_all_actions
    with pytest.raises(RuntimeError):
        with exp.candidate_lists(exp.GENERATORS["lowrank"]):
            assert exp.mcts.generate_all_actions is exp.GENERATORS["lowrank"]
            raise RuntimeError("run failed")
    assert exp.mcts.generate_all_actions is original


def test_top05_architecture_runs_and_has_shrink_candidates():
    """The Experiment 011 layout (smaller widths here): both shrink actions find something to shrink."""
    torch.manual_seed(0)
    model = exp.Exp011Net(conv1=12, conv2=4, hidden=40)
    assert model(torch.zeros(2, 3, 32, 32)).shape == (2, 10)
    traced, config = _traced(model), RunningConfig(generations=1, epochs=1)

    assert _types(exp.GENERATORS["lowrank"](traced, config)) == {"LowRankFactorize"}
    assert {a.params[0] for a in exp.GENERATORS["del_new"](traced, config)} == {"linear"}


def test_plan_pretrains_each_seed_before_its_arms():
    args = exp.parse_args(["--seeds", "1", "2", "--grow-arms", "none", "add_new"])
    plan = [(u["part"], u["name"]) for u in exp.build_plan(args)]

    assert plan[:5] == [("shrink", "seed1__pretrain"), ("shrink", "seed1__none"), ("shrink", "seed1__lowrank"),
                        ("shrink", "seed1__del_new"), ("shrink", "seed1__del_old")]
    assert plan[-3:] == [("grow", "seed2__pretrain"), ("grow", "seed2__none"), ("grow", "seed2__add_new")]
    assert len(plan) == 2 * (1 + 4) + 2 * (1 + 2)


# ----------------------------------------------------------------------------- live results and report


def _fake_pretrain(unit, _data, _args):
    return {"kind": "pretrain", "part": unit["part"], "name": unit["name"], "seed": unit["seed"],
            "epochs": [{"epoch": 1, "train_acc": 70.0, "val_acc": 69.0, "clean_train_acc": 80.5}],
            "reached_at_epoch": 1, "val": 69.0, "test": 68.5, "params": 1000, "seconds": 1.0}


def _fake_arm(unit, _data, _args):
    arm, seed = unit["arm"], unit["seed"]
    shrink = {"none": 0, "lowrank": 300, "del_new": 200, "del_old": 400}.get(arm, -500)
    bonus = {"lowrank": 1.0, "del_new": 0.5}.get(arm, 0.0)
    val = [70.0 + bonus + seed, 71.0 + bonus + seed]
    params = [1000, 1000 - shrink]
    decisions = [] if arm == "none" else [{
        "params_before": 1000, "candidates": 3, "candidate_list": ["x"], "list_seconds": 0.01,
        "search_seconds": 4.0, "action": f"( {arm} )", "action_type": "LowRankFactorize",
        "generation": 0, "val_before": 70.0, "val_after": 68.0, "val_end_of_next_generation": val[1],
        "params_after": params[1]}]
    return {"kind": "arm", "part": unit["part"], "arm": arm, "name": unit["name"], "seed": seed,
            "start": {"val": 69.0, "test": 68.5, "params": 1000}, "val_by_epoch": val,
            "train_acc_by_epoch": [72.0, 73.0], "params_by_epoch": params,
            "rounds": [{"generation": 0, "val": val[0], "test": val[0], "params": 1000},
                       {"generation": 1, "val": val[1], "test": val[1], "params": params[1]}],
            "decisions": decisions, "final_val": val[1], "final_test": val[1] - 1, "final_params": params[1],
            "search_seconds": 4.0 * len(decisions), "seconds": 1.0}


RUNNERS = {"pretrain": _fake_pretrain, "arm": _fake_arm}


def test_results_are_published_after_every_unit_and_the_report_shows_them(tmp_path):
    run_dir = tmp_path / "run"
    args = exp.parse_args(["--parts", "shrink", "--seeds", "1", "2", "--out", str(run_dir),
                           "--shrink-epochs", "1"])

    exp.run(args, data=object(), runners=RUNNERS, stop_after=5)

    progress = json.loads((run_dir / "progress.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    assert (progress["status"], progress["done"], progress["total"]) == ("running", 5, 10)
    shrink = summary["parts"]["shrink"]
    assert shrink["done"] == 5 and len(shrink["pretrain"]) == 1 and len(shrink["runs"]) == 4
    lowrank_vs_del = next(p for p in shrink["paired"] if p["compare"] == "lowrank - del_new")
    assert lowrank_vs_del["seeds"] == [1] and lowrank_vs_del["final_val"]["mean"] == pytest.approx(0.5)
    lowrank = next(a for a in shrink["arms"] if a["arm"] == "lowrank")
    assert lowrank["param_change"]["mean"] == pytest.approx(-0.3)
    assert lowrank["change_at_action"]["mean"] == pytest.approx(-2.0)

    report = _generator()
    page = tmp_path / "page.md"
    report.main(["--run", str(run_dir), "--page", str(page), "--snapshot", str(tmp_path / "snap.json"),
                 "--assets", str(tmp_path / "assets")])
    text = page.read_text(encoding="utf-8")
    assert "Partial: 5 of 10 units, status `running`" in text
    assert "| lowrank - del_new | 1 |" in text
    assert "| 1 | 0 | ( lowrank ) | 1,000 → 700 |" in text  # the LowRankFactorize step log
    assert "The grow part is not part of this run." in text
    assert "Written once the run is complete" in text
    for key in ("shrink_history", "shrink_frontier"):
        assert (tmp_path / "assets" / report.CHARTS[key]).exists()

    # A restart skips finished units and completes the rest.
    calls = []

    def counted(kind):
        return lambda u, d, a: calls.append(u["name"]) or RUNNERS[kind](u, d, a)

    exp.run(args, data=object(), runners={"pretrain": counted("pretrain"), "arm": counted("arm")})
    summary = json.loads((run_dir / "summary.json").read_text())
    assert len(calls) == 5 and summary["status"] == "complete" and summary["done"] == 10


def test_grow_part_report_compares_old_and_new_per_action(tmp_path):
    run_dir = tmp_path / "run"
    args = exp.parse_args(["--parts", "grow", "--seeds", "1", "2", "--out", str(run_dir), "--grow-epochs", "1"])
    exp.run(args, data=object(), runners=RUNNERS)

    report = _generator()
    page = tmp_path / "page.md"
    report.main(["--run", str(run_dir), "--page", str(page), "--snapshot", str(tmp_path / "snap.json"),
                 "--assets", str(tmp_path / "assets")])
    text = page.read_text(encoding="utf-8")
    assert "| add_new - add_old | 2 |" in text and "| widen_new - widen_old | 2 |" in text
    assert "## Question 1: can LowRankFactorize shrink a trained network?\n\nNot part of this run." in text
    for key in ("grow_history", "before_after"):
        assert (tmp_path / "assets" / report.CHARTS[key]).exists()


def test_a_failed_unit_marks_the_run_failed(tmp_path):
    args = exp.parse_args(["--parts", "grow", "--seeds", "1", "--out", str(tmp_path)])

    def broken(unit, data, args):
        raise RuntimeError("out of memory")

    with pytest.raises(RuntimeError):
        exp.run(args, data=object(), runners={"pretrain": broken, "arm": broken})
    assert json.loads((tmp_path / "progress.json").read_text())["status"] == "failed"
