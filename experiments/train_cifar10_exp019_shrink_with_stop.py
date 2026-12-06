"""Experiment 019: shrinking a trained network when the search may stop.

In Experiment 018 every round had to apply a shrink action and the score ignored size, so no arm
could stop: LowRankFactorize ended at 61% validation with 34,342 parameters. Here the search gets a
"keep" candidate (the network as it is, measured like every other candidate) and a score that also
counts parameters, so a cut is taken only when its measured accuracy cost is paid for by its size.

Questions:

1. With keep allowed and size in the score, where does shrinking stop, and how much accuracy does the
   network keep at that size? Does LowRankFactorize or DelNeurons give the better accuracy for the
   parameters it leaves?
2. Does the search then leave out the cuts that were harmful in Experiment 018 (LowRankFactorize on
   the small convolutions and the classifier, and at very low ranks), or does the action need a
   limit of its own?
3. Which shrink action does the search choose when it has both?

Every seed pretrains the Experiment 018 start network once (the Experiment 011 ``top05``
architecture, 656,730 parameters, trained until it classifies 80% of the clean training images
correctly); all arms of the seed continue from it, so the arms are paired. An arm is 9 generations
of 5 epochs with one search (montecarlo_alg_2) after each generation but the last.

Arms:

- ``none``                      only trains.
- ``lowrank_forced``, ``del_forced``
                                Experiment 018's design on the current library: no keep candidate,
                                accuracy-only score, so every search applies a cut.
- ``lowrank_w10``, ``del_w10``, ``both_w10``
- ``lowrank_w50``, ``del_w50``, ``both_w50``
                                the action's candidates (``both``: LowRankFactorize and DelNeurons)
                                plus keep; score = (accuracy + w * size) / (1 + w) with w = 0.1 or
                                0.5 (0.5 is the library default) and size = 1 / (1 + parameters /
                                1,000,000). A cut wins when it loses less than w * (gain in size) of
                                accuracy: the first large cut (656,730 to about 230,000 parameters)
                                may cost about 2 pp at w = 0.1 and 10 pp at w = 0.5; a cut of 8,000
                                parameters may cost 0.05 or 0.25 pp.

Size in the score without keep cannot stop (every candidate is a cut), and keep with an
accuracy-only score has no reason to cut, so the two are tested together.

Unlike Experiment 018, the search runs on the current library: the Moderate simulation set and the
finalist step (the best candidates measured again on the whole validation set). The forced arms
repeat Experiment 018's design under these conditions.

Decisions use the 5,000 held-out validation images; the official test set is only reported.

Each finished unit is written to ``units/``; ``progress.json`` and ``summary.json`` are rewritten
after every unit, so a partial report can be generated while the run goes on. A restart skips
finished units.

Run:  python -u experiments/train_cifar10_exp019_shrink_with_stop.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.fx as fx
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import growingnn.actions.registry as registry  # noqa: E402
import growingnn.simulation.simulation_algorithms.montecarlo_alg_2 as mcts  # noqa: E402
from experiments import train_cifar10 as cifar  # noqa: E402
from experiments import train_cifar10_exp018_action_sizing as exp018  # noqa: E402
from growingnn.actions.action import Action  # noqa: E402
from growingnn.core.config import RunningConfig  # noqa: E402
from growingnn.core.traced_model import TracedModel  # noqa: E402
from growingnn.simulation.score_functions.score_efficiency import score_count_weights  # noqa: E402
from growingnn.simulation.score_functions.simulation_score import SimulationScore  # noqa: E402
from growingnn.simulation.simulation_schedulers import (  # noqa: E402
    AlwaysSimulationScheduler,
    NeverSimulationScheduler,
)
from growingnn.simulation.simulation_set import sample_loaders  # noqa: E402
from growingnn.training.trainer import train_generations  # noqa: E402
from growingnn.utils.seed import seed_all  # noqa: E402

DEFAULT_OUT = ROOT / "experiments/output/train_cifar10/runs/exp019_shrink_with_stop"
PART = "shrink"  # Experiment 018's name for this start network; its pretraining code is reused
LOW_RANK = ("ACTIONS_ENABLE_LOW_RANK_FACTORIZE",)
DEL = exp018.DEL_FLAGS


@dataclass(frozen=True)
class Arm:
    actions: tuple[str, ...]  # the action flags whose candidates the search may use
    keep: bool  # the search may also keep the network as it is
    size_weight: float  # weight of the size term next to accuracy (weight 1)


ARMS: dict[str, Arm | None] = {
    "none": None,
    "lowrank_forced": Arm(LOW_RANK, keep=False, size_weight=0.0),
    "del_forced": Arm(DEL, keep=False, size_weight=0.0),
    "lowrank_w10": Arm(LOW_RANK, keep=True, size_weight=0.1),
    "del_w10": Arm(DEL, keep=True, size_weight=0.1),
    "both_w10": Arm(LOW_RANK + DEL, keep=True, size_weight=0.1),
    "lowrank_w50": Arm(LOW_RANK, keep=True, size_weight=0.5),
    "del_w50": Arm(DEL, keep=True, size_weight=0.5),
    "both_w50": Arm(LOW_RANK + DEL, keep=True, size_weight=0.5),
}


# ----------------------------------------------------------------------------- candidates and search


class Keep(Action):
    """A candidate that leaves the network as it is. The search trains and scores it like every
    other candidate; when it wins, the round applies no action."""

    def __init__(self) -> None:
        super().__init__([])

    def __str__(self) -> str:
        return "Keep"


def candidates(arm: Arm) -> Callable:
    """The arm's candidate list: the current cuts of its actions, plus keep when the arm allows it.
    Empty when nothing can be cut any more, so the search is skipped."""

    def generate(traced: TracedModel, config: RunningConfig) -> list[Action]:
        cuts = registry.generate_all_actions(traced, exp018._only(config, arm.actions))
        return cuts + [Keep()] if cuts and arm.keep else cuts

    return generate


def _accuracy(score: float, size_score: float, size_weight: float) -> float:
    """The accuracy (%) inside a composite score (accuracy + w * size) / (1 + w)."""
    return 100.0 * (score * (1.0 + size_weight) - size_weight * size_score)


def candidate_row(child, finalist_scores: list[float] | None, config: RunningConfig) -> dict:
    """What the search measured for one candidate at the root."""
    size_weight = config.simulation_score.weights["weight_countW"]
    size_score = score_count_weights(child.traced.gm, config)
    own = child._own_scores
    return {
        "action": str(child.action).strip(), "action_type": type(child.action).__name__,
        "params": child.traced.param_count(), "visits": child.visit_counter,
        # Mean search value: the candidate's own measurements and what followed them in the tree.
        "value": child.value / child.visit_counter if child.visit_counter else None,
        "score": statistics.fmean(own) if own else None,
        "accuracy": _accuracy(statistics.fmean(own), size_score, size_weight) if own else None,
        "finalist_score": statistics.fmean(finalist_scores) if finalist_scores else None,
        "finalist_accuracy": (_accuracy(statistics.fmean(finalist_scores), size_score, size_weight)
                              if finalist_scores else None),
    }


class RecordedSearch:
    """montecarlo_alg_2, recording every decision with what it measured for each candidate. When
    keep wins, the search returns no action, so the trainer goes on as after a search without one."""

    def __init__(self) -> None:
        self.decisions: list[dict] = []

    def get_action(self, traced: TracedModel, config: RunningConfig):
        started = time.time()
        params_before = traced.param_count()
        rows: list[dict] = []
        finalist_scores = mcts._finalist_scores

        def record(root, running_config):  # the last step of the search, while its tree still exists
            scores = finalist_scores(root, running_config)
            rows.extend(candidate_row(child, scores.get(child), running_config) for child in root.child_nodes)
            return scores

        mcts._finalist_scores = record
        try:
            action, depth, rollouts = mcts.get_action(traced, config)
        finally:
            mcts._finalist_scores = finalist_scores
        cut = None if isinstance(action, Keep) else action
        self.decisions.append({
            "params_before": params_before, "candidates": len(rows), "candidate_rows": rows,
            "search_seconds": round(time.time() - started, 1),
            "action": None if action is None else str(action).strip(),
            "action_type": None if action is None else type(action).__name__,
            "layer": None if cut is None else str(cut.params[0]),
            "executed": cut is not None,
        })
        return cut, depth, rollouts


# ----------------------------------------------------------------------------- units


def arm_config(arm: Arm | None, args, search: RecordedSearch) -> RunningConfig:
    hp = {"lr_alpha": args.lr, "epochs": args.epochs, "generations": args.generations, "lr_mode": "cosine"}
    scheduler = (NeverSimulationScheduler if arm is None else AlwaysSimulationScheduler)(
        args.simulation_time, args.simulation_epochs)
    return RunningConfig(
        generations=args.generations, epochs=args.epochs,
        lr_scheduler=cifar.learning_rate_scheduler_factory(hp),
        simulation_alg=search, simulation_scheduler=scheduler,
        simulation_score=SimulationScore(weight_acc=1.0, weight_countW=arm.size_weight if arm else 0.0,
                                         accuracy_metric="val_acc"),
        simulation_set_size=args.simulation_set_size,
        criterion=nn.CrossEntropyLoss(), quiet=True, device="cuda",
        momentum=args.momentum, weight_decay=args.weight_decay,
    )


def run_arm(unit: dict, data: exp018.Data, args) -> dict:
    """Continue the seed's pretrained network with the arm's candidates and score."""
    started = time.time()
    name, seed = unit["arm"], unit["seed"]
    arm = ARMS[name]
    seed_all(seed)  # every arm of a seed starts from the same random state
    model = exp018.start_network(PART, args)
    model.load_state_dict(torch.load(args.out / PART / "pretrained" / f"seed_{seed}.pt", map_location="cpu",
                                     weights_only=True))
    gm = fx.symbolic_trace(model).cuda()
    start = {"val": exp018.evaluate(gm, data.val), "test": exp018.evaluate(gm, data.test),
             "params": sum(p.numel() for p in gm.parameters())}
    search = RecordedSearch()
    config = arm_config(arm, args, search)
    sim_train, sim_val = sample_loaders(data.clean, data.val, args.simulation_set_size, seed=seed)
    generator = candidates(arm) if arm else (lambda traced, config: [])
    with exp018.candidate_lists(generator):
        gm, history = train_generations(gm, data.train, data.val, config, sim_train_loader=sim_train,
                                        sim_val_loader=sim_val, test_loader=data.test)
    epochs = config.epochs
    generations = len(history["generation"])
    val = [100.0 * v for v in history["val_acc"]]
    params = list(history["param_count"])
    test = [100.0 * v for v in history["test_acc"]]
    executed = iter(range(len(history["action_generation"])))  # the trainer logs executed actions only
    for generation, decision in enumerate(search.decisions):  # one search after every generation but the last
        before = after = None
        if decision["executed"]:
            j = next(executed)
            before, after = history["action_val_acc_before"][j], history["action_val_acc_after"][j]
        decision.update(
            generation=generation,
            val_before=None if before is None else 100.0 * before,
            val_after=None if after is None else 100.0 * after,
            # Accuracy at the end of the next generation: what training won back after the action.
            val_end_of_next_generation=val[(generation + 2) * epochs - 1] if generation + 1 < generations else None,
            params_after=params[(generation + 1) * epochs] if (generation + 1) * epochs < len(params) else None,
        )
    rounds = [{"generation": g, "val": val[(g + 1) * epochs - 1], "test": test[g],
               "params": params[(g + 1) * epochs - 1]} for g in range(generations)]
    return {
        "kind": "arm", "arm": name, "name": unit["name"], "seed": seed, "start": start,
        "val_by_epoch": val, "train_acc_by_epoch": [100.0 * v for v in history["train_acc"]],
        "params_by_epoch": params, "rounds": rounds, "decisions": search.decisions,
        "final_val": val[-1], "final_test": test[-1], "final_params": params[-1],
        "search_seconds": round(sum(d["search_seconds"] for d in search.decisions), 1),
        "seconds": round(time.time() - started, 1),
    }


def build_plan(args) -> list[dict]:
    """Per seed: the pretrain unit, then the arms (whole seeds first, so every pair is complete early)."""
    plan = []
    for seed in args.seeds:
        plan.append({"kind": "pretrain", "part": PART, "seed": seed, "name": f"seed{seed}__pretrain"})
        plan.extend({"kind": "arm", "arm": arm, "seed": seed, "name": f"seed{seed}__{arm}"} for arm in args.arms)
    return plan


# ----------------------------------------------------------------------------- summary


def _cuts(run: dict) -> list[dict]:
    return [d for d in run["decisions"] if d["executed"]]


METRICS = {
    "final_val": lambda r: r["final_val"],
    "final_test": lambda r: r["final_test"],
    "final_params": lambda r: r["final_params"],
    "param_change": lambda r: r["final_params"] / r["start"]["params"] - 1.0,
    "cuts": lambda r: len(_cuts(r)),
    "keeps": lambda r: sum(d["action_type"] == "Keep" for d in r["decisions"]),
    "search_seconds": lambda r: r["search_seconds"],
    "change_at_action": lambda r: exp018._mean([d["val_after"] - d["val_before"] for d in _cuts(r)]),
}


def comparisons(arms: list[str]) -> list[tuple[str, str]]:
    """Pairs (a, b) reported as a - b on the same seeds: every arm against none, each stopping arm
    against its forced one, LowRankFactorize against DelNeurons, and both against each alone."""
    pairs = [(arm, "none") for arm in arms if arm != "none"]
    for weight in ("w10", "w50"):
        pairs += [(f"{action}_{weight}", f"{action}_forced") for action in ("lowrank", "del")]
        pairs += [(f"lowrank_{weight}", f"del_{weight}"), (f"both_{weight}", f"lowrank_{weight}"),
                  (f"both_{weight}", f"del_{weight}")]
    pairs.append(("lowrank_forced", "del_forced"))
    return [(a, b) for a, b in pairs if a in arms and b in arms]


def build_summary(units: list[dict], args, status: str, done: int, total: int) -> dict:
    pretrain = sorted((u for u in units if u["kind"] == "pretrain"), key=lambda u: u["seed"])
    by_arm, rows = {}, []
    for arm in args.arms:
        runs = sorted((u for u in units if u["kind"] == "arm" and u["arm"] == arm), key=lambda u: u["seed"])
        by_arm[arm] = runs
        spec = ARMS[arm]
        row = {"arm": arm, "seeds": [r["seed"] for r in runs],
               "keep": bool(spec and spec.keep), "size_weight": spec.size_weight if spec else None,
               **{key: exp018.stats([metric(r) for r in runs]) for key, metric in METRICS.items()},
               # Cuts per action and layer, over all runs of the arm.
               "cuts_by_layer": dict(Counter(f"{d['action_type']} {d['layer']}" for r in runs for d in _cuts(r))),
               "mean_val_by_epoch": exp018._mean_curve(runs, "val_by_epoch"),
               "mean_params_by_epoch": exp018._mean_curve(runs, "params_by_epoch")}
        rows.append(row)
    paired = []
    for a, b in comparisons(list(args.arms)):
        first, second = ({r["seed"]: r for r in by_arm[x]} for x in (a, b))
        seeds = sorted(set(first) & set(second))
        entry = {"compare": f"{a} - {b}", "a": a, "b": b, "seeds": seeds}
        for key in ("final_val", "final_test", "final_params", "param_change"):
            entry[key] = exp018.stats([METRICS[key](first[s]) - METRICS[key](second[s]) for s in seeds])
        paired.append(entry)
    return {
        "experiment": "019-shrink-with-stop", "status": status, "done": done, "total": total,
        "updated_at": exp018.now(),
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "pretrain": pretrain, "runs": [r for runs in by_arm.values() for r in runs], "arms": rows,
        "paired": paired,
    }


# ----------------------------------------------------------------------------- main


def run(args, data: exp018.Data | None = None, runners: dict | None = None, stop_after: int | None = None) -> None:
    """Run every unit not finished yet. *runners* and *stop_after* let tests replace the work."""
    runners = runners or {"pretrain": exp018.run_pretrain, "arm": run_arm}
    data = data if data is not None else exp018.Data(args.batch_size, args.train_limit, args.clean_check)
    out = args.out
    plan = build_plan(args)
    started_at, started = exp018.now(), time.time()

    def path(unit: dict) -> Path:
        return out / "units" / f"{unit['name']}.json"

    def publish(status: str, current: str | None) -> None:
        done = [json.loads(path(u).read_text(encoding="utf-8")) for u in plan if path(u).exists()]
        exp018.write_json(out / "summary.json", build_summary(done, args, status, len(done), len(plan)))
        exp018.write_json(out / "progress.json", {
            "status": status, "done": len(done), "total": len(plan), "current": current,
            "started_at": started_at, "updated_at": exp018.now(),
            "elapsed_seconds": round(time.time() - started, 1)})

    ran = 0
    try:
        for unit in plan:
            if path(unit).exists():
                continue
            if stop_after is not None and ran >= stop_after:
                publish("running", unit["name"])
                return
            publish("running", unit["name"])
            print(f"START {unit['name']}", flush=True)
            result = runners[unit["kind"]](unit, data, args)
            exp018.write_json(path(unit), result)
            ran += 1
            if unit["kind"] == "pretrain":
                print(f"DONE {unit['name']}: {len(result['epochs'])} epochs (target reached at epoch "
                      f"{result['reached_at_epoch']}), val {result['val']:.2f}%, test {result['test']:.2f}%, "
                      f"params {result['params']}, {result['seconds']} s", flush=True)
            else:
                print(f"DONE {unit['name']}: val {result['start']['val']:.2f} -> {result['final_val']:.2f}%, "
                      f"params {result['start']['params']} -> {result['final_params']}, decisions "
                      f"{[d['action'] for d in result['decisions']]}, {result['seconds']} s", flush=True)
        publish("complete", None)
    except BaseException:
        publish("failed", None)
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=list(ARMS))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01, help="Experiment 011's learning rate")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--train-limit", type=int, default=None, help="use only the first N images (smoke run)")
    # Pretraining (Experiment 018's shrink start)
    parser.add_argument("--top05", type=Path, default=exp018.DEFAULT_TOP05,
                        help="Experiment 011 top05 weights (shapes only)")
    parser.add_argument("--pretrain-train-acc", type=float, default=80.0,
                        help="train until this %% of the clean training images is classified correctly")
    parser.add_argument("--pretrain-max-epochs", type=int, default=100)
    parser.add_argument("--clean-check", type=int, default=10_000, help="clean training images the target is measured on")
    # The arms
    parser.add_argument("--generations", type=int, default=9, help="8 searches: one after each but the last")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--simulation-time", type=float, default=60.0)
    parser.add_argument("--simulation-epochs", type=int, default=8)
    parser.add_argument("--simulation-set-size", type=int, default=2000)
    return parser.parse_args(argv)


if __name__ == "__main__":
    cifar.require_cuda(torch.device("cuda"))
    run(parse_args())
