"""
Experiment 020: the group-ban action filter on long CIFAR-10 growth runs, on the GPU.

Question: on CIFAR-10, where searches are expensive, does banning the worst-scoring action groups of the
last search (GroupBanFilter) shorten Monte Carlo 2 searches without making the grown model worse?

Setup: the Experiment 018 Phase 17 recipe (residual-stem starter, CCS 10% simulation set, growth actions
only, 2-epoch score average, its MCTS settings), shortened to 10 generations of 20 epochs and 5 scoring epochs.
Each search gets SECONDS_PER_CANDIDATE for every action it will search (after the filter), within
MINIMUM_SECONDS..MAXIMUM_SECONDS, so a search that measures fewer actions gets less time.

Arms (same starter, data and seeds; only the filter differs):
- mc2: Monte Carlo 2, every root action searched.
- mc2_group_ban_50: Monte Carlo 2 with GroupBanFilter(ban_fraction=0.5, aggregate="mean"), grouped by
  action type, each ban lasting one search.

GPU only. Before every run and every search the script checks free GPU memory (free plus PyTorch's own
unused cache); below MIN_FREE_GPU_MB, or on a CUDA out-of-memory error, it publishes status
"stopped_gpu_memory" and exits with code 2. Finished runs are kept, and a rerun continues from there.

One unit is one (arm, seed) run. After every unit the script writes <arm>/seed_<seed>/result.json,
rewrites progress.json and summary.json, and a rerun skips units whose result.json exists.

Run:  python -u experiments/train_cifar10_exp020_group_ban_filter.py
Output: experiments/output/train_cifar10/runs/exp020_group_ban_filter/v1/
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

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from experiments import train_cifar10_exp010_mcts_meta as exp010
from experiments import train_cifar10_exp014_action_replay as exp014
from experiments.train_cifar10_exp009_best_reference import get_datasets
from growingnn.actions.registry import generate_all_actions
from growingnn.simulation.sim_action_filters import GroupBanFilter, SimActionFilter, action_type
from growingnn.simulation.simulation_algorithms import montecarlo_alg_2
from growingnn.simulation.simulation_sets import CcsSimulationSet

OUTPUT = _REPO_ROOT / "experiments/output/train_cifar10/runs/exp020_group_ban_filter/v1"
EXPERIMENT = "020_group_ban_filter"

SEEDS = (1, 2)
GENERATIONS = 10
EPOCHS_PER_GENERATION = 20
SCORING_EPOCHS = 5
SCORE_LAST_EPOCHS = 2
SECONDS_PER_CANDIDATE = 30.0
MINIMUM_SECONDS = 300.0
MAXIMUM_SECONDS = 20 * 60.0
MIN_FREE_GPU_MB = 1536

# Each arm builds a fresh filter for every run, so no state leaks between runs.
ARMS: dict[str, Callable[[], SimActionFilter | None]] = {
    "mc2": lambda: None,
    "mc2_group_ban_50": lambda: GroupBanFilter(ban_fraction=0.5, aggregate="mean", ban_searches=1,
                                               max_banned_fraction=None, group_by=action_type, rank_within=None),
}

SETTINGS = {
    "dataset": "cifar10", "device": "cuda", "reference": "Experiment 018 Phase 17 (full_growth_long)",
    "starter": "ResidualStemStarter", "simulation_set": "ccs 10%", "seeds": list(SEEDS),
    "generations": GENERATIONS, "epochs_per_generation": EPOCHS_PER_GENERATION,
    "scoring_epochs": SCORING_EPOCHS, "score_last_epochs": SCORE_LAST_EPOCHS,
    "seconds_per_candidate": SECONDS_PER_CANDIDATE, "minimum_seconds": MINIMUM_SECONDS,
    "maximum_seconds": MAXIMUM_SECONDS, "min_free_gpu_mb": MIN_FREE_GPU_MB,
    "actions": "growth only: no dropout, delete layer, delete neurons or block shrink",
    "mcts_values": exp014.full_growth_settings(exp014.long_run_spec()),
    "arms": {"mc2": "no filter", "mc2_group_ban_50": "GroupBanFilter(ban_fraction=0.5, aggregate='mean')"},
}


class GpuMemoryError(RuntimeError):
    """Too little free GPU memory to go on safely."""


def free_gpu_mb() -> float:
    """Free device memory plus memory PyTorch has cached but not handed out, in MiB."""
    free, _ = torch.cuda.mem_get_info()
    cached_unused = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    return (free + cached_unused) / 2**20


def require_gpu_memory(where: str, minimum_mb: float = MIN_FREE_GPU_MB) -> None:
    available = free_gpu_mb()
    if available < minimum_mb:
        raise GpuMemoryError(f"{where}: {available:.0f} MiB of GPU memory free, need {minimum_mb} MiB")


class FilteredGrowthSearch:
    """Monte Carlo 2 on the Phase 17 growth actions, with an optional action filter and a GPU memory check.

    The time budget counts only the actions the search will measure, so the filter can shorten a search.
    """

    def __init__(self, action_filter: SimActionFilter | None) -> None:
        self.action_filter = action_filter

    def get_action(self, traced, config):
        require_gpu_memory("before a search")
        config.update_shrink_actions(False)
        config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01 = False
        config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_02 = False
        config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05 = False
        config.ACTIONS_ENABLE_WIDEN_CONV = True
        config.ACTIONS_ENABLE_ADD_NORMALIZATION = True
        config.simulation_score.average_last_epochs = SCORE_LAST_EPOCHS
        actions = generate_all_actions(traced, config)
        if self.action_filter is None:
            searched = len(actions)
        else:  # filter() only reads the bans; Monte Carlo 2 calls it again with the same result
            searched = len(self.action_filter.filter(actions, config))
        config.simulation_scheduler.simulation_time = min(
            MAXIMUM_SECONDS, max(MINIMUM_SECONDS, SECONDS_PER_CANDIDATE * searched))
        if self.action_filter is None:
            return montecarlo_alg_2.get_action(traced, config)
        return montecarlo_alg_2.get_action(traced, config, action_filter=self.action_filter)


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
        generated = action_filter.get("actionsBefore", len(sim.get("candidates") or []))
        rows.append({
            "generation": sim.get("generation"),
            "duration_sec": sim.get("durationSec"),
            "rollouts": sim.get("rollouts"),
            "actions_generated": generated,
            "actions_searched": action_filter.get("actionsAfter", generated),
            "banned_groups": action_filter.get("bannedThisSearch", []),
            "action_chosen": sim.get("actionChosen"),
        })
    return rows


def train_one(arm: str, seed: int, run_dir: Path, data, arms=ARMS, experiment: str = EXPERIMENT) -> dict[str, Any]:
    """Train one (arm, seed) run with the Experiment 010 runner and return its result row."""
    number = experiment.split("_")[0]
    shutil.rmtree(run_dir, ignore_errors=True)  # left over by an interrupted attempt
    require_gpu_memory("before a run")
    exp010.EPOCHS = EPOCHS_PER_GENERATION
    exp010.montecarlo_alg = FilteredGrowthSearch(arms[arm]())
    exp010.sample_loaders = CcsSimulationSet().sample_loaders
    exp010.initial_graph = lambda dataset="cifar10": exp014.ResidualStemStarter()
    start = time.time()
    run = exp010.run_candidate(
        "cifar10", seed, "method", arm, SETTINGS["mcts_values"], data, run_dir, generations=GENERATIONS,
        phase_name=f"exp{number}", experiment_label=experiment,
        experiment_name=f"Experiment {number} CIFAR-10 {arm} seed {seed}", experiment_id_prefix=f"exp{number}_{arm}",
        scoring_epochs=SCORING_EPOCHS)
    history = torch.load(run_dir / "history.pt", weights_only=False)
    searches = _searches(run_dir / "board")
    return {
        "arm": arm, "seed": seed, "seconds": round(time.time() - start, 1),
        "best_val_acc": run["best_validation_accuracy"], "final_val_acc": run["final_validation_accuracy"],
        "final_test_acc": run["final_test_accuracy"], "best_test_acc": run["best_test_accuracy"],
        "params_after": history["param_count"][-1] if history.get("param_count") else None,
        "actions_taken": list(history.get("action_name", [])),
        "search_seconds": round(sum(s["duration_sec"] or 0 for s in searches), 1),
        "actions_generated": sum(s["actions_generated"] or 0 for s in searches),
        "actions_searched": sum(s["actions_searched"] or 0 for s in searches),
        "searches": searches,
    }


def _mean(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def build_summary(results: list[dict[str, Any]], status: str, total: int, stop_reason: str | None = None,
                  arm_names=tuple(ARMS), settings=SETTINGS, experiment: str = EXPERIMENT) -> dict[str, Any]:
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
    return {"experiment": experiment, "status": status, "stop_reason": stop_reason,
            "done": len(results), "total": total, "updated_at": _now(), "settings": settings,
            "arms": arms, "runs": results}


def run_experiment(output: Path, seeds=SEEDS, arms=tuple(ARMS), run_one=None, settings=SETTINGS,
                   experiment: str = EXPERIMENT) -> dict[str, Any]:
    """Run every missing (arm, seed); publish progress and summary after each one.

    Raises GpuMemoryError (also for a CUDA out-of-memory error) after publishing "stopped_gpu_memory".
    """
    units = [(arm, seed) for seed in seeds for arm in arms]  # arms alternate, so partial results compare
    manifest = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != settings:
        raise ValueError(f"Settings differ from {manifest}; use a new output directory")
    write_json(manifest, settings)
    started, t0 = _now(), time.time()

    def publish(status: str, current: str | None, stop_reason: str | None = None) -> dict[str, Any]:
        results = [json.loads(p.read_text(encoding="utf-8"))
                   for arm, seed in units if (p := output / arm / f"seed_{seed}" / "result.json").exists()]
        write_json(output / "progress.json", {
            "status": status, "stop_reason": stop_reason, "done": len(results), "total": len(units),
            "current": current, "started_at": started, "updated_at": _now(),
            "elapsed_sec": round(time.time() - t0, 1)})
        summary = build_summary(results, status, len(units), stop_reason, arms, settings, experiment)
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
        except (GpuMemoryError, torch.cuda.OutOfMemoryError) as error:
            publish("stopped_gpu_memory", name, str(error))
            raise GpuMemoryError(str(error)) from error
        except Exception as error:
            publish("failed", name, repr(error))
            raise
        write_json(result_path, result)
        print(f"DONE {name}: best_val={result['best_val_acc']:.4f} test={result['final_test_acc']:.4f} "
              f"search={result['search_seconds']}s searched {result['actions_searched']}/"
              f"{result['actions_generated']} actions", flush=True)
        publish("running", None)
    return publish("complete", None)


def main() -> None:
    if not torch.cuda.is_available():
        print("STOPPED: no CUDA GPU available; this experiment runs on the GPU only", flush=True)
        sys.exit(2)
    print(f"Exp 020 output: {OUTPUT}", flush=True)
    print(f"GPU {torch.cuda.get_device_name(0)}: {free_gpu_mb():.0f} MiB free, "
          f"stops below {MIN_FREE_GPU_MB} MiB", flush=True)
    data = get_datasets("cifar10")
    try:
        summary = run_experiment(OUTPUT, run_one=lambda arm, seed, run_dir: train_one(arm, seed, run_dir, data))
    except GpuMemoryError as error:
        print(f"STOPPED (GPU memory): {error}. Finished runs are kept; rerun to continue.", flush=True)
        sys.exit(2)
    for arm, row in summary["arms"].items():
        print(f"{arm}: {json.dumps(row)}", flush=True)


if __name__ == "__main__":
    main()
