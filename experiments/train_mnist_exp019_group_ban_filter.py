"""
Experiment 019: a quick MNIST check of the group-ban action filter.

Question: does banning the worst-scoring action groups of the last search (GroupBanFilter) make
Monte Carlo 2 searches faster without making the grown model worse?

Arms (same starter, data order and seeds; only the filter differs):
- mc2: Monte Carlo 2, every root action searched.
- mc2_group_ban_50: Monte Carlo 2 with GroupBanFilter(ban_fraction=0.5, aggregate="mean"), grouped by
  action type, each ban lasting one search.

One unit is one (arm, seed) training run. After every unit the script writes
runs/<arm>/seed_<seed>/result.json, rewrites progress.json and summary.json, and a rerun skips
units whose result.json exists.

Runs on the CPU only (DEVICE), even when a GPU is available.

Run:  python -u experiments/train_mnist_exp019_group_ban_filter.py
Output: experiments/output/train_mnist/runs/exp019_group_ban_filter/v1/
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch
import torch.fx as fx
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments import train_mnist
from experiments.train_mnist_exp002_initial_architectures import Medium1Conv2LinearMnistNet
from growingnn.board import ExperimentBoard
from growingnn.core.config import RunningConfig
from growingnn.simulation.score_functions.simulation_score import SimulationScore
from growingnn.simulation.sim_action_filters import GroupBanFilter, action_type
import growingnn.simulation.simulation_algorithms.montecarlo_alg_2 as montecarlo_alg_2
from growingnn.simulation.simulation_schedulers import AlwaysSimulationScheduler
from growingnn.simulation.simulation_set import sample_loaders
from growingnn.training.lr_scheduler_action import ActionLearningRateScheduler, ScheduleMode
from growingnn.training.trainer import train_generations
from growingnn.utils.fx import GraphStructureQuery
from growingnn.utils.seed import seed_all

OUTPUT = train_mnist.RUNS_DIR / "exp019_group_ban_filter" / "v1"
EXPERIMENT = "019_group_ban_filter"

# Small on purpose, 6 runs in total. CPU only, so both arms time their searches on the same device.
DEVICE = "cpu"
SEEDS = (0, 1, 2)
GENERATIONS = 5
EPOCHS_PER_GENERATION = 2
BATCH_SIZE = 64
LR = 0.01
MOMENTUM = 0.9
SIMULATION_TIME_SEC = 30.0
SIMULATION_EPOCHS = 3
SIMULATION_SET_SIZE = 1000
SCORE_WEIGHT_ACC = 1.0
SCORE_WEIGHT_COUNTW = 0.1

# Each arm builds a fresh filter for every run, so no state leaks between runs.
ARMS: dict[str, Callable[[], Any]] = {
    "mc2": lambda: None,
    "mc2_group_ban_50": lambda: GroupBanFilter(ban_fraction=0.5, aggregate="mean", ban_searches=1,
                                               max_banned_fraction=None, group_by=action_type, rank_within=None),
}

SETTINGS = {
    "dataset": "mnist", "device": DEVICE, "starter": "Medium1Conv2LinearMnistNet(channels=4, hidden_linear_size=16)",
    "seeds": list(SEEDS), "generations": GENERATIONS, "epochs_per_generation": EPOCHS_PER_GENERATION,
    "batch_size": BATCH_SIZE, "lr": LR, "momentum": MOMENTUM, "simulation_alg": "montecarlo_alg_2",
    "simulation_time_sec": SIMULATION_TIME_SEC, "simulation_epochs": SIMULATION_EPOCHS,
    "simulation_set_size": SIMULATION_SET_SIZE, "score_weight_acc": SCORE_WEIGHT_ACC,
    "score_weight_countw": SCORE_WEIGHT_COUNTW, "arms": {
        "mc2": "no filter",
        "mc2_group_ban_50": "GroupBanFilter(ban_fraction=0.5, aggregate='mean')",
    },
}


def write_json(path: Path, data: Any) -> None:
    """Write atomically, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _searches(board_dir: Path) -> list[dict[str, Any]]:
    """One row per search, read from the board's simulation files."""
    rows = []
    for path in sorted((board_dir / "simulations").glob("simulation_gen_*.json"),
                       key=lambda p: int(p.stem.rsplit("_", 1)[1])):
        sim = json.loads(path.read_text(encoding="utf-8"))
        action_filter = sim.get("actionFilter") or {}
        rows.append({
            "generation": sim.get("generation"),
            "duration_sec": sim.get("durationSec"),
            "rollouts": sim.get("rollouts"),
            "actions_generated": action_filter.get("actionsBefore", sim.get("actionsAnalyzed")),
            "actions_searched": action_filter.get("actionsAfter", sim.get("actionsAnalyzed")),
            "banned_groups": action_filter.get("bannedThisSearch", []),
            "action_chosen": sim.get("actionChosen"),
        })
    return rows


def train_one(arm: str, seed: int, run_dir: Path, data: train_mnist.MNISTData, device: torch.device,
              arms=ARMS, generations: int = GENERATIONS, experiment: str = EXPERIMENT) -> dict[str, Any]:
    """Train one (arm, seed) run and return its result row."""
    shutil.rmtree(run_dir / "board", ignore_errors=True)  # left over by an interrupted attempt
    seed_all(seed)
    gm = fx.symbolic_trace(Medium1Conv2LinearMnistNet(channels=4, hidden_linear_size=16))
    params_before = GraphStructureQuery.get_amount_of_parameters(gm)
    board = ExperimentBoard(run_dir / "board", experiment_name=f"MNIST exp{experiment[:3]} {arm} seed {seed}",
                            dataset="MNIST", device=str(device))
    config = RunningConfig(
        generations=generations, epochs=EPOCHS_PER_GENERATION, device=device,
        lr_scheduler=ActionLearningRateScheduler(ScheduleMode.CONSTANT, alpha=LR),
        momentum=MOMENTUM, simulation_alg=montecarlo_alg_2,
        simulation_scheduler=AlwaysSimulationScheduler(simulation_time=SIMULATION_TIME_SEC,
                                                       simulation_epochs=SIMULATION_EPOCHS),
        simulation_score=SimulationScore(weight_acc=SCORE_WEIGHT_ACC, weight_countW=SCORE_WEIGHT_COUNTW),
        simulation_set_size=SIMULATION_SET_SIZE, criterion=nn.CrossEntropyLoss(), quiet=True,
        enable_experiment_board=True, experiment_board=board, sim_action_filter=arms[arm](),
    )
    train_loader, val_loader, clean_train_loader = data.loaders(BATCH_SIZE)
    sim_train, sim_val = sample_loaders(clean_train_loader, val_loader, SIMULATION_SET_SIZE, seed=seed)
    start = time.time()
    model, summary = train_generations(gm, train_loader, val_loader, config,
                                       sim_train_loader=sim_train, sim_val_loader=sim_val,
                                       test_loader=data.test_loader(BATCH_SIZE))
    searches = _searches(run_dir / "board")
    return {
        "arm": arm, "seed": seed, "seconds": round(time.time() - start, 1),
        "best_val_acc": max(summary["val_acc"]), "final_val_acc": summary["val_acc"][-1],
        "final_test_acc": summary["test_acc"][-1] if summary.get("test_acc") else None,
        "params_before": params_before,
        "params_after": GraphStructureQuery.get_amount_of_parameters(model),
        "actions_taken": list(summary.get("action_name", [])),
        "search_seconds": round(sum(s["duration_sec"] or 0 for s in searches), 1),
        "actions_generated": sum(s["actions_generated"] or 0 for s in searches),
        "actions_searched": sum(s["actions_searched"] or 0 for s in searches),
        "searches": searches,
    }


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def build_summary(results: list[dict[str, Any]], status: str, total: int, arm_names=tuple(ARMS),
                  settings=SETTINGS, experiment: str = EXPERIMENT) -> dict[str, Any]:
    """Per-arm means over the finished runs, each with the number of runs it used."""
    arms = {}
    for arm in arm_names:
        rows = [r for r in results if r["arm"] == arm]
        generated = sum(r["actions_generated"] for r in rows)
        arms[arm] = {
            "runs": len(rows),
            "mean_best_val_acc": _mean([r["best_val_acc"] for r in rows]),
            "mean_final_test_acc": _mean([r["final_test_acc"] for r in rows]),
            "mean_params_after": _mean([r["params_after"] for r in rows]),
            "mean_search_seconds": _mean([r["search_seconds"] for r in rows]),
            "mean_run_seconds": _mean([r["seconds"] for r in rows]),
            "actions_generated": generated,
            "actions_searched": sum(r["actions_searched"] for r in rows),
            "share_cut": None if not generated else 1 - sum(r["actions_searched"] for r in rows) / generated,
        }
    return {"experiment": experiment, "status": status, "done": len(results),
            "total": total, "updated_at": _now(), "settings": settings, "arms": arms, "runs": results}


def run_experiment(output: Path, seeds=SEEDS, arms=tuple(ARMS), run_one=None) -> dict[str, Any]:
    """Run every missing (arm, seed); publish progress and summary after each one."""
    units = [(arm, seed) for seed in seeds for arm in arms]  # arms alternate, so partial results compare
    manifest = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != SETTINGS:
        raise ValueError(f"Settings differ from {manifest}; use a new output directory")
    write_json(manifest, SETTINGS)
    started, t0 = _now(), time.time()

    def publish(status: str, current: str | None) -> dict[str, Any]:
        results = [json.loads(p.read_text(encoding="utf-8"))
                   for arm, seed in units if (p := output / arm / f"seed_{seed}" / "result.json").exists()]
        write_json(output / "progress.json", {
            "status": status, "done": len(results), "total": len(units), "current": current,
            "started_at": started, "updated_at": _now(), "elapsed_sec": round(time.time() - t0, 1)})
        summary = build_summary(results, status, len(units))
        write_json(output / "summary.json", summary)
        return summary

    publish("running", None)
    for arm, seed in units:
        result_path = output / arm / f"seed_{seed}" / "result.json"
        if result_path.exists():
            continue
        name = f"{arm} seed={seed}"
        print(f"START {name}", flush=True)
        publish("running", name)
        try:
            result = run_one(arm, seed, result_path.parent)
        except Exception:
            publish("failed", name)
            raise
        write_json(result_path, result)
        print(f"DONE {name}: best_val={result['best_val_acc']:.4f} test={result['final_test_acc']} "
              f"search={result['search_seconds']}s searched {result['actions_searched']}/"
              f"{result['actions_generated']} actions", flush=True)
        publish("running", None)
    return publish("complete", None)


def main() -> None:
    device = torch.device(DEVICE)
    data = train_mnist.MNISTData(train_mnist.DATA_DIR)
    data.prepare()
    print(f"Exp 019 output: {OUTPUT}", flush=True)
    summary = run_experiment(OUTPUT, run_one=lambda arm, seed, run_dir: train_one(arm, seed, run_dir, data, device))
    for arm, row in summary["arms"].items():
        print(f"{arm}: {json.dumps(row)}", flush=True)


if __name__ == "__main__":
    main()
