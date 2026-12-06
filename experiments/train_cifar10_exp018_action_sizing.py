"""Experiment 018: one action type at a time, fixed ratios against factor-finder sizes.

Questions:

1. Does LowRankFactorize work: can it shrink an already trained network without losing much accuracy,
   and does it do better than DelNeurons at the same parameter count?
2. What did the factor finder change for each action it sizes? AddNeurons, WidenConv and DelNeurons
   now offer one size per layer, chosen by the factor finder ("new"), instead of the earlier fixed
   ratios ("old": AddNeurons x1.1/x1.5/x2.0, WidenConv x2/x4, DelNeurons keep 10/50/90%). Their
   weight initialization is unchanged, so old against new measures the sizing.

Every run has two phases:

- Pretrain (one unit per part and seed, shared by all arms of that seed, so the arms are paired).
  shrink: the Experiment 011 ``top05`` architecture (grown by the Experiment 009 search; 656,730
          parameters; 83.0% test after 200 epochs), fresh weights, trained with a constant learning
          rate until it classifies 80% of the clean training images correctly.
  grow:   ``MinimalCifarNet`` (16 channels, 32 hidden neurons), trained for one generation.
- The arm. Generations of training; after each generation but the last, the search
  (montecarlo_alg_2, accuracy only) may use only the arm's candidates, so it picks the least harmful
  shrink, or the most useful growth, of that kind. ``none`` only trains.

  shrink arms: none, lowrank (LowRankFactorize), del_new, del_old
  grow arms:   none, add_old, add_new, widen_old, widen_new

Decisions use the 5,000 held-out validation images; the official test set is only reported.

Each finished unit is written to ``<part>/units/``; ``progress.json`` and ``summary.json`` are
rewritten after every unit, so a partial report can be generated while the run goes on. A restart
skips finished units.

Run:  python -u experiments/train_cifar10_exp018_action_sizing.py [--parts shrink grow]
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import shutil
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import growingnn.actions.registry as registry  # noqa: E402
import growingnn.simulation.simulation_algorithms.montecarlo_alg_2 as mcts  # noqa: E402
from experiments import train_cifar10 as cifar  # noqa: E402
from growingnn.actions.add_neurons import AddNeurons  # noqa: E402
from growingnn.actions.delete_neurons import DelNeurons  # noqa: E402
from growingnn.actions.widen_conv import WidenConv  # noqa: E402
from growingnn.core.config import RunningConfig  # noqa: E402
from growingnn.core.traced_model import TracedModel  # noqa: E402
from growingnn.simulation.score_functions.simulation_score import SimulationScore  # noqa: E402
from growingnn.simulation.simulation_schedulers import (  # noqa: E402
    AlwaysSimulationScheduler,
    NeverSimulationScheduler,
)
from growingnn.simulation.simulation_set import sample_loaders  # noqa: E402
from growingnn.training.gradient_descent import _evaluate, gradient_descent  # noqa: E402
from growingnn.training.lr_scheduler_action import ActionLearningRateScheduler, ScheduleMode  # noqa: E402
from growingnn.training.trainer import train_generations  # noqa: E402
from growingnn.utils.seed import seed_all  # noqa: E402

DEFAULT_OUT = ROOT / "experiments/output/train_cifar10/runs/exp018_action_sizing"
DEFAULT_TOP05 = ROOT / "experiments/output/train_cifar10/runs/exp011_grown_arch_standard_train/top05/architecture.pt"
PARTS = {
    "shrink": ("none", "lowrank", "del_new", "del_old"),
    "grow": ("none", "add_old", "add_new", "widen_old", "widen_new"),
}
ADD_FLAGS = ("ACTIONS_ENABLE_ADD_NEURONS_11", "ACTIONS_ENABLE_ADD_NEURONS_15", "ACTIONS_ENABLE_ADD_NEURONS_20")
DEL_FLAGS = ("ACTIONS_ENABLE_DEL_NEURONS_01", "ACTIONS_ENABLE_DEL_NEURONS_05", "ACTIONS_ENABLE_DEL_NEURONS_09")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------------------- data


def _limited(loader, count: int | None):
    """The first *count* images of a CUDA batch loader; the loader itself without a limit."""
    if not count:
        return loader
    data = loader.dataset
    subset = cifar._CudaCIFAR(data.images[:count], data.labels[:count], data.augment)
    return cifar._BatchLoader(subset, loader.batch_size, loader._shuffle)


class Data:
    """Augmented train, held-out validation, clean train and official test loaders (CUDA)."""

    def __init__(self, batch_size: int, limit: int | None, clean_check: int):
        source = cifar.Cifar10Data(cifar.DATA_DIR)
        train, val, clean = source.loaders(batch_size)
        self.train = _limited(train, limit)
        self.val = _limited(val, limit)
        self.clean = _limited(clean, limit)
        self.clean_check = _limited(clean, min(clean_check, limit) if limit else clean_check)
        self.test = _limited(source.test_loader(batch_size), limit)
        if any(not isinstance(loader, cifar._BatchLoader) for loader in (self.train, self.val, self.test)):
            raise RuntimeError("Experiment 018 keeps CIFAR-10 on the GPU and needs CUDA")


def evaluate(model: nn.Module, loader) -> float:
    """Accuracy in % on *loader*, evaluation mode."""
    return 100.0 * _evaluate(model, loader, nn.CrossEntropyLoss(), torch.device("cuda"))[1]


# ----------------------------------------------------------------------------- networks


class Exp011Net(nn.Module):
    """The grown Experiment 011 architecture: conv1 -> bn1 -> relu -> pool -> conv2 -> relu -> linear -> linear2."""

    def __init__(self, conv1: int, conv2: int, hidden: int):
        super().__init__()
        self.conv1 = nn.Conv2d(3, conv1, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(conv1)
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(conv1, conv2, 3, padding=1, bias=False)
        self.linear = nn.Linear(conv2 * 256, hidden)
        self.linear2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = F.relu(self.conv2(x))
        return self.linear2(F.relu(self.linear(torch.flatten(x, 1))))


def top05_widths(args) -> tuple[int, int, int]:
    """(conv1 channels, conv2 channels, hidden neurons) of top05, from its saved weights (copied once)."""
    local = args.out / "shrink" / "top05_architecture.pt"
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.top05, local)
    state = torch.load(local, map_location="cpu", weights_only=True)
    return state["conv1.weight"].shape[0], state["conv2.weight"].shape[0], state["linear.weight"].shape[0]


def start_network(part: str, args) -> nn.Module:
    """The part's starting architecture with fresh weights from the current random state."""
    if part == "shrink":
        return Exp011Net(*top05_widths(args))
    return cifar.MinimalCifarNet(channels=args.grow_channels, hidden_dim=args.grow_hidden)


# ----------------------------------------------------------------------------- candidates per arm


def _only(config: RunningConfig, flags) -> RunningConfig:
    """A copy of *config* with only the given action flags on."""
    reduced = copy.copy(config)
    for name in vars(config):
        if name.startswith("ACTIONS_ENABLE_"):
            setattr(reduced, name, name in flags)
    return reduced


def _registry(flags) -> Callable:
    """The current candidate list (factor finder sizes) of the actions behind *flags*."""
    return lambda traced, config: registry.generate_all_actions(traced, _only(config, flags))


GENERATORS: dict[str, Callable] = {
    "lowrank": _registry(("ACTIONS_ENABLE_LOW_RANK_FACTORIZE",)),
    "del_new": _registry(DEL_FLAGS),
    "add_new": _registry(ADD_FLAGS),
    "widen_new": _registry(("ACTIONS_ENABLE_WIDEN_CONV",)),
    # The earlier candidate lists: one candidate per layer and fixed ratio.
    "del_old": lambda traced, _config: [a for ratio in (0.1, 0.5, 0.9)
                                        for a in DelNeurons.generate_all_actions(traced, ratio=ratio)],
    "add_old": lambda traced, _config: [a for ratio in (1.1, 1.5, 2.0)
                                        for a in AddNeurons.generate_all_actions(traced, ratio=ratio)],
    "widen_old": lambda traced, _config: WidenConv.generate_all_actions(traced, ratios=(2, 4)),
}


@contextlib.contextmanager
def candidate_lists(generator: Callable) -> Any:
    """Make the search build its candidate lists (root and rollouts) with *generator* for a run."""
    original = mcts.generate_all_actions
    mcts.generate_all_actions = generator
    try:
        yield
    finally:
        mcts.generate_all_actions = original


class RecordedSearch:
    """montecarlo_alg_2, recording each decision: candidates at the root, time, and the choice."""

    def __init__(self) -> None:
        self.decisions: list[dict] = []

    def get_action(self, traced: TracedModel, config: RunningConfig):
        started = time.time()
        candidates = mcts.generate_all_actions(traced, config)
        list_seconds = time.time() - started
        result = mcts.get_action(traced, config)
        action = result[0]
        self.decisions.append({
            "params_before": traced.param_count(),
            "candidates": len(candidates),
            "candidate_list": [str(a).strip() for a in candidates],
            "list_seconds": round(list_seconds, 4),
            "search_seconds": round(time.time() - started, 1),
            "action": None if action is None else str(action).strip(),
            "action_type": None if action is None else type(action).__name__,
        })
        return result


# ----------------------------------------------------------------------------- units


def _optimizer(model: nn.Module, args) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)


def run_pretrain(unit: dict, data: Data, args) -> dict:
    """Train the part's start network for one seed and save it. shrink: until the clean training
    accuracy reaches --pretrain-train-acc (at most --pretrain-max-epochs); grow: --grow-pretrain-epochs."""
    started = time.time()
    part, seed = unit["part"], unit["seed"]
    seed_all(seed)
    model = start_network(part, args).cuda()
    optimizer = _optimizer(model, args)
    constant = ActionLearningRateScheduler(ScheduleMode.CONSTANT, alpha=args.lr)
    limit = args.pretrain_max_epochs if part == "shrink" else args.grow_pretrain_epochs
    epochs, reached = [], None
    for epoch in range(1, limit + 1):
        model, history = gradient_descent(model, 1, data.train, data.val, nn.CrossEntropyLoss(), constant,
                                          optimizer=optimizer, device="cuda", quiet=True)
        row = {"epoch": epoch, "train_acc": 100.0 * history["train_acc"][-1],
               "val_acc": 100.0 * history["val_acc"][-1]}
        if part == "shrink":
            row["clean_train_acc"] = evaluate(model, data.clean_check)
        epochs.append(row)
        if part == "shrink" and row["clean_train_acc"] >= args.pretrain_train_acc:
            reached = epoch
            break
    path = args.out / part / "pretrained" / f"seed_{seed}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
    return {
        "kind": "pretrain", "part": part, "name": unit["name"], "seed": seed, "epochs": epochs,
        "reached_at_epoch": reached, "val": evaluate(model, data.val), "test": evaluate(model, data.test),
        "params": sum(p.numel() for p in model.parameters()), "seconds": round(time.time() - started, 1),
    }


def arm_config(part: str, arm: str, args, search: RecordedSearch) -> RunningConfig:
    generations, epochs = (args.shrink_generations, args.shrink_epochs) if part == "shrink" else (
        args.grow_generations, args.grow_epochs)
    hp = {"lr_alpha": args.lr, "epochs": epochs, "generations": generations, "lr_mode": "cosine"}
    scheduler = (NeverSimulationScheduler if arm == "none" else AlwaysSimulationScheduler)(
        args.simulation_time, args.simulation_epochs)
    return RunningConfig(
        generations=generations, epochs=epochs,
        lr_scheduler=cifar.learning_rate_scheduler_factory(hp),
        simulation_alg=search, simulation_scheduler=scheduler,
        simulation_score=SimulationScore(weight_acc=1.0, weight_countW=0.0, accuracy_metric="val_acc"),
        simulation_set_size=args.simulation_set_size,
        criterion=nn.CrossEntropyLoss(), quiet=True, device="cuda",
        momentum=args.momentum, weight_decay=args.weight_decay,
    )


def run_arm(unit: dict, data: Data, args) -> dict:
    """Continue the seed's pretrained network with the arm's actions only."""
    started = time.time()
    part, arm, seed = unit["part"], unit["arm"], unit["seed"]
    seed_all(seed)  # every arm of a seed starts from the same random state
    model = start_network(part, args)
    model.load_state_dict(torch.load(args.out / part / "pretrained" / f"seed_{seed}.pt", map_location="cpu",
                                     weights_only=True))
    gm = fx.symbolic_trace(model).cuda()
    start = {"val": evaluate(gm, data.val), "test": evaluate(gm, data.test),
             "params": sum(p.numel() for p in gm.parameters())}
    search = RecordedSearch()
    config = arm_config(part, arm, args, search)
    sim_train, sim_val = sample_loaders(data.clean, data.val, args.simulation_set_size, seed=seed,
                                        method="stratified_random")
    generator = GENERATORS.get(arm, lambda traced, config: [])
    with candidate_lists(generator):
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
        if decision["action"] is not None:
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
        "kind": "arm", "part": part, "arm": arm, "name": unit["name"], "seed": seed, "start": start,
        "val_by_epoch": val, "train_acc_by_epoch": [100.0 * v for v in history["train_acc"]],
        "params_by_epoch": params, "rounds": rounds, "decisions": search.decisions,
        "final_val": val[-1], "final_test": test[-1], "final_params": params[-1],
        "search_seconds": round(sum(d["search_seconds"] for d in search.decisions), 1),
        "seconds": round(time.time() - started, 1),
    }


def build_plan(args) -> list[dict]:
    """Per part, per seed: the pretrain unit, then the arms (seeds interleaved: whole pairs first)."""
    plan = []
    for part in args.parts:
        for seed in args.seeds:
            plan.append({"kind": "pretrain", "part": part, "seed": seed, "name": f"seed{seed}__pretrain"})
            plan.extend({"kind": "arm", "part": part, "arm": arm, "seed": seed, "name": f"seed{seed}__{arm}"}
                        for arm in args.arms[part])
    return plan


# ----------------------------------------------------------------------------- summary

_T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
         10: 2.228, 15: 2.131, 20: 2.086, 30: 2.042, 60: 2.000}


def _t975(df: int) -> float:
    return next((_T975[k] for k in sorted(_T975) if df <= k), 1.96)


def stats(values: list[float | None]) -> dict | None:
    """Mean, sd, n and the 95% confidence interval of the mean (Student t); None without values."""
    values = [v for v in values if v is not None]
    if not values:
        return None
    mean = statistics.fmean(values)
    result = {"mean": mean, "n": len(values), "sd": None, "ci": None, "positive": sum(v > 0 for v in values)}
    if len(values) > 1:
        sd = statistics.stdev(values)
        half = _t975(len(values) - 1) * sd / math.sqrt(len(values))
        result.update(sd=sd, ci=[mean - half, mean + half])
    return result


def _mean_curve(runs: list[dict], key: str) -> list[float]:
    if not runs:
        return []
    length = min(len(r[key]) for r in runs)
    return [statistics.fmean(r[key][i] for r in runs) for i in range(length)]


# Before/after pairs (new, old) per part, and each arm against none.
COMPARISONS = {
    "shrink": (("lowrank", "del_new"), ("lowrank", "del_old"), ("del_new", "del_old"),
               ("lowrank", "none"), ("del_new", "none"), ("del_old", "none")),
    "grow": (("add_new", "add_old"), ("widen_new", "widen_old"), ("add_new", "none"), ("add_old", "none"),
             ("widen_new", "none"), ("widen_old", "none")),
}
METRICS = {
    "final_val": lambda r: r["final_val"],
    "final_test": lambda r: r["final_test"],
    "final_params": lambda r: r["final_params"],
    "param_change": lambda r: r["final_params"] / r["start"]["params"] - 1.0,
    "search_seconds": lambda r: r["search_seconds"],
    "candidates_per_search": lambda r: _mean([d["candidates"] for d in r["decisions"]]),
    "change_at_action": lambda r: _mean([d["val_after"] - d["val_before"] for d in r["decisions"]
                                          if d.get("val_after") is not None and d.get("val_before") is not None]),
}


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def part_summary(part: str, units: list[dict], args) -> dict:
    pretrain = sorted((u for u in units if u["kind"] == "pretrain"), key=lambda u: u["seed"])
    arms = []
    by_arm = {}
    for arm in args.arms.get(part, ()):
        runs = sorted((u for u in units if u["kind"] == "arm" and u["arm"] == arm), key=lambda u: u["seed"])
        by_arm[arm] = runs
        decisions = [d for r in runs for d in r["decisions"]]
        row = {"arm": arm, "seeds": [r["seed"] for r in runs],
               **{key: stats([metric(r) for r in runs]) for key, metric in METRICS.items()},
               "actions_chosen": dict(Counter(d["action_type"] for d in decisions if d["action_type"])),
               "no_action": sum(d["action"] is None for d in decisions),
               "mean_val_by_epoch": _mean_curve(runs, "val_by_epoch"),
               "mean_params_by_epoch": _mean_curve(runs, "params_by_epoch")}
        if runs:
            rounds = min(len(r["rounds"]) for r in runs)
            row["mean_rounds"] = [{"val": statistics.fmean(r["rounds"][g]["val"] for r in runs),
                                   "params": statistics.fmean(r["rounds"][g]["params"] for r in runs)}
                                  for g in range(rounds)]
            row["start"] = {"val": statistics.fmean(r["start"]["val"] for r in runs),
                            "params": statistics.fmean(r["start"]["params"] for r in runs)}
        arms.append(row)
    paired = []
    for new, old in COMPARISONS[part]:
        if new not in by_arm or old not in by_arm:
            continue
        a, b = ({r["seed"]: r for r in by_arm[x]} for x in (new, old))
        seeds = sorted(set(a) & set(b))
        entry = {"compare": f"{new} - {old}", "new": new, "old": old, "seeds": seeds}
        for key, metric in METRICS.items():
            entry[key] = stats([None if metric(a[s]) is None or metric(b[s]) is None else metric(a[s]) - metric(b[s])
                                for s in seeds])
        paired.append(entry)
    return {"pretrain": pretrain, "runs": [r for runs in by_arm.values() for r in runs], "arms": arms,
            "paired": paired}


def build_summary(units: list[dict], args, status: str, done: int, total: int, totals: dict) -> dict:
    return {
        "experiment": "018-action-sizing", "status": status, "done": done, "total": total, "updated_at": now(),
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "parts": {part: {"done": sum(u["part"] == part for u in units), "total": totals.get(part, 0),
                         **part_summary(part, [u for u in units if u["part"] == part], args)}
                  for part in PARTS},
    }


# ----------------------------------------------------------------------------- main


def run(args, data: Data | None = None, runners: dict | None = None, stop_after: int | None = None) -> None:
    """Run every unit not finished yet. *runners* and *stop_after* let tests replace the work."""
    runners = runners or {"pretrain": run_pretrain, "arm": run_arm}
    data = data if data is not None else Data(args.batch_size, args.train_limit, args.clean_check)
    out = args.out
    plan = build_plan(args)
    totals = dict(Counter(u["part"] for u in plan))
    started_at, started = now(), time.time()

    def path(unit: dict) -> Path:
        return out / unit["part"] / "units" / f"{unit['name']}.json"

    def publish(status: str, current: str | None) -> None:
        done = [json.loads(path(u).read_text(encoding="utf-8")) for u in plan if path(u).exists()]
        write_json(out / "summary.json", build_summary(done, args, status, len(done), len(plan), totals))
        write_json(out / "progress.json", {
            "status": status, "done": len(done), "total": len(plan),
            **{f"done_{part}": sum(u["part"] == part for u in done) for part in totals},
            **{f"total_{part}": count for part, count in totals.items()},
            "current": current, "started_at": started_at, "updated_at": now(),
            "elapsed_seconds": round(time.time() - started, 1)})

    ran = 0
    try:
        for unit in plan:
            if path(unit).exists():
                continue
            if stop_after is not None and ran >= stop_after:
                publish("running", unit["name"])
                return
            label = f"{unit['part']} {unit['name']}"
            publish("running", label)
            print(f"START {label}", flush=True)
            result = runners[unit["kind"]](unit, data, args)
            write_json(path(unit), result)
            ran += 1
            if unit["kind"] == "pretrain":
                print(f"DONE {label}: {len(result['epochs'])} epochs (target reached at epoch "
                      f"{result['reached_at_epoch']}), val {result['val']:.2f}%, test {result['test']:.2f}%, "
                      f"params {result['params']}, {result['seconds']} s", flush=True)
            else:
                print(f"DONE {label}: val {result['start']['val']:.2f} -> {result['final_val']:.2f}%, params "
                      f"{result['start']['params']} -> {result['final_params']}, actions "
                      f"{[d['action'] for d in result['decisions']]}, {result['seconds']} s", flush=True)
        publish("complete", None)
    except BaseException:
        publish("failed", None)
        raise


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--parts", nargs="+", choices=tuple(PARTS), default=list(PARTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--shrink-arms", nargs="+", choices=PARTS["shrink"], default=list(PARTS["shrink"]))
    parser.add_argument("--grow-arms", nargs="+", choices=PARTS["grow"], default=list(PARTS["grow"]))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.01, help="Experiment 011's learning rate")
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--train-limit", type=int, default=None, help="use only the first N images (smoke run)")
    # Pretraining
    parser.add_argument("--top05", type=Path, default=DEFAULT_TOP05, help="Experiment 011 top05 weights (shapes only)")
    parser.add_argument("--pretrain-train-acc", type=float, default=80.0,
                        help="shrink: train until this %% of the clean training images is classified correctly")
    parser.add_argument("--pretrain-max-epochs", type=int, default=100)
    parser.add_argument("--clean-check", type=int, default=10_000, help="clean training images the target is measured on")
    parser.add_argument("--grow-pretrain-epochs", type=int, default=10)
    parser.add_argument("--grow-channels", type=int, default=16)
    parser.add_argument("--grow-hidden", type=int, default=32)
    # The arms
    parser.add_argument("--shrink-generations", type=int, default=9, help="8 actions: one after each but the last")
    parser.add_argument("--shrink-epochs", type=int, default=5)
    parser.add_argument("--grow-generations", type=int, default=7, help="6 actions")
    parser.add_argument("--grow-epochs", type=int, default=10)
    parser.add_argument("--simulation-time", type=float, default=60.0)
    parser.add_argument("--simulation-epochs", type=int, default=8)
    parser.add_argument("--simulation-set-size", type=int, default=2000)
    args = parser.parse_args(argv)
    args.arms = {"shrink": args.shrink_arms, "grow": args.grow_arms}
    return args


if __name__ == "__main__":
    cifar.require_cuda(torch.device("cuda"))
    run(parse_args())
