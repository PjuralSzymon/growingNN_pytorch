"""
Experiment 022: does the root-action filter cost accuracy? A tighter paired test, and branches grown to the end.

Experiment 021 showed that GroupBanFilter() cuts the search time of Monte Carlo 2 by about a third. It did not
show that accuracy stays the same: after one generation the 95% interval of the validation change reached
-0.79 points (the target was -0.5), and the effect on whole runs was not measured on CIFAR-10. This experiment
tests both, on the CPU, from the 27 saved states of the Experiment 021 reference runs (seeds 1-3, states 0-8).

Arms (the same search seed and the same training seed in both, so only the filter differs):
- no_filter: Monte Carlo 2 with every root action.
- within_type: GroupBanFilter() defaults. Before its first search it replays the reference run's earlier
  searches, seeing only the scores of what it kept; after that it filters its own searches.
Both use the current Monte Carlo 2, including the finalist step (the best MCTS_FINALISTS root actions are
measured again before the choice), which did not exist when Experiment 021 ran.

One unit is one branch: (seed, state, repeat, arm). A branch loads the saved model of the state, then for each of
its generations: search, apply the chosen action, train one generation (20 epochs) from the run's learning-rate
position, and record train, validation (mean of the last 2 epochs) and test accuracy.

Part A, one generation, more draws (question 1: is the drop smaller than 0.5 points?)
  Every state, 3 repeats (search seeds), one generation per branch. A state's change is the mean over its 3
  repeats of (filter - no filter); repeats average out the random choice of the search, which was most of the
  noise in Experiment 021. Pass if the bootstrap 95% interval over the 27 states stays above -0.5 points.
Part B, to the end of the run (question 2: does a loss build up over generations?)
  From state 4 of each seed, 3 repeats, branches grow to the last generation of the run (5 searches and 5
  generations). Their first generation also counts in Part A. The change at the end of the run is compared with a
  margin of -1.0 points (9 pairs from 3 seeds: this can show a loss that builds up, not prove a small one).

Seeds: search seed 10_000 * seed + 100 * repeat + generation, training seed 20_000 * seed + 100 * repeat +
generation (repeat 0 searches with the seed Experiment 021 used).

Live results: each branch writes its own result.json when it ends; summary.json and progress.json are rebuilt
from all finished branches after every unit, by every worker. A rerun skips finished branches.
Workers: --worker k --workers n runs every n-th group of units (both arms of one seed, state and repeat stay in
one worker, so a one-generation branch whose action the other arm already trained reuses that result).

Run (3 workers, each 7 CPU threads; the GPU is hidden):
  python -u experiments/train_cifar10_exp022_filter_proof.py --worker 0 --workers 3
  python -u experiments/train_cifar10_exp022_filter_proof.py --worker 1 --workers 3
  python -u experiments/train_cifar10_exp022_filter_proof.py --worker 2 --workers 3
Smoke test (needs the Experiment 021 smoke states): python -u experiments/train_cifar10_exp022_filter_proof.py --smoke
Output: experiments/output/train_cifar10/runs/exp022_filter_proof/v1_cpu/
"""

from __future__ import annotations

import json
import os
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

if __name__ == "__main__":  # hide the GPU before torch starts CUDA, so every tensor stays on the CPU
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import growingnn.core.config as project_config
from experiments import train_cifar10_exp021_filter_paired as exp021
from experiments.train_cifar10_exp009_best_reference import get_datasets
from growingnn.board.experiment_board import ExperimentBoard
from growingnn.training.gradient_descent import _evaluate, gradient_descent
from growingnn.utils.seed import seed_all

project_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

RUNS = _REPO_ROOT / "experiments/output/train_cifar10/runs"
STATES = RUNS / "exp021_filter_paired/v1_cpu"
OUTPUT = RUNS / "exp022_filter_proof/v1_cpu"
SMOKE_STATES = RUNS / "exp021_filter_paired/smoke"
SMOKE_OUTPUT = RUNS / "exp022_filter_proof/smoke"
EXPERIMENT = "022_filter_proof"
SEEDS = (1, 2, 3)
REPEATS = 3
TORCH_THREADS = 7
ARMS = ("no_filter", "within_type")
BASELINE = "no_filter"
PART_B_STATE = 4
SAFE_DROP_ONE_GENERATION = 0.5   # Part A passes if the interval of the val change stays above -0.5 points
SAFE_DROP_END_OF_RUN = 1.0       # Part B margin at the end of the run
METRICS = ("train_acc", "val_acc", "val_acc_last2", "test_acc")

SETTINGS = {
    "dataset": "cifar10", "device": "cpu", "torch_threads": TORCH_THREADS,
    "states": "Experiment 021 reference runs (exp021_filter_paired/v1_cpu), seeds 1-3, states 0-8",
    "recipe": "as Experiment 021: residual stem starter, 10 generations x 20 epochs, CCS 10%, growth actions, "
              "5 scoring epochs (mean of last 2), 30 s per searched action, 300 s to 20 min",
    "mcts_values": exp021.SETTINGS["mcts_values"],
    "finalists": {"MCTS_FINALISTS": project_config.MCTS_FINALISTS,
                  "MCTS_FINALIST_MEASUREMENTS": project_config.MCTS_FINALIST_MEASUREMENTS},
    "arms": {"no_filter": "Monte Carlo 2 with every root action",
             "within_type": "GroupBanFilter() defaults, history replayed from the reference run"},
    "seeds": list(SEEDS), "repeats": REPEATS,
    "part_a": "every state, one generation per branch, change = mean over repeats per state",
    "part_b": f"state {PART_B_STATE} of each seed, branches grown to the last generation",
    "search_seed": "10000*seed + 100*repeat + generation",
    "train_seed": "20000*seed + 100*repeat + generation",
    "safe_drop_one_generation": SAFE_DROP_ONE_GENERATION, "safe_drop_end_of_run": SAFE_DROP_END_OF_RUN,
}


# ---------------------------------------------------------------- helpers

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    """Write atomically; the temporary name carries the process id, because several workers write here."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a reader has the file open for a moment
            time.sleep(0.2 * (attempt + 1))
    os.replace(tmp, path)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def last_generation(recipe: dict[str, Any]) -> int:
    return recipe["generations"] - 1


def units(states_dir: Path, seeds, recipe: dict[str, Any], repeats: int = REPEATS,
          part_b_state: int = PART_B_STATE) -> list[list[dict[str, Any]]]:
    """Groups of units, Part B first (the long branches). A group holds both arms of one seed, state, repeat."""
    groups = []
    for part in ("B", "A"):
        for repeat in range(repeats):
            for seed in seeds:
                for state in exp021.states_of(states_dir, seed):
                    g = state["generation"]
                    if (part == "B") != (g == part_b_state):
                        continue
                    n = last_generation(recipe) - g if part == "B" else 1
                    groups.append([{"seed": seed, "state": g, "repeat": repeat, "arm": arm, "generations": n}
                                   for arm in ARMS])
    return groups


def unit_path(output: Path, u: dict[str, Any]) -> Path:
    return output / "branches" / f"seed_{u['seed']}" / f"state_{u['state']}" / f"repeat_{u['repeat']}" / u["arm"] \
        / "result.json"


# ---------------------------------------------------------------- one branch

def run_branch(u: dict[str, Any], states_dir: Path, unit_dir: Path, data, recipe: dict[str, Any],
               reuse: dict[str, Any] | None = None) -> dict[str, Any]:
    """Grow one saved state for u['generations'] generations: search, apply, train, record."""
    seed, g0, repeat, arm = u["seed"], u["state"], u["repeat"], u["arm"]
    states = exp021.states_of(states_dir, seed)
    state = next(s for s in states if s["generation"] == g0)
    ctx = exp021.context(seed, data, recipe)
    traced = exp021.load_state(states_dir, seed, g0)
    board = ExperimentBoard(unit_dir / "board", experiment_id=f"exp022_{arm}_s{seed}_g{g0}_r{repeat}",
                            experiment_name=f"Experiment 022 {arm} seed {seed} state {g0} repeat {repeat}",
                            dataset="cifar10", device="cpu")
    action_filter = exp021.FILTERS[arm]() if arm in exp021.FILTERS else None
    if action_filter is not None:
        exp021.replay_history(action_filter, states, g0)
    generations, start = [], time.time()
    for step in range(u["generations"]):
        g = g0 + step
        global_epoch = state["global_epoch"] + step * recipe["epochs"]
        config = exp021.make_config(ctx, recipe, global_epoch, board)
        board.bind_config(config)
        board._current_generation = g
        actions = exp021.growth_actions(traced, config)
        kept = action_filter.filter(actions, config) if action_filter is not None else list(actions)
        seed_all(10_000 * seed + 100 * repeat + g)
        action, _, rollouts = exp021.FilteredGrowthSearch(action_filter).get_action(traced, config)
        sim = exp021.read_json(unit_dir / "board" / "simulations" / f"simulation_gen_{g}.json")
        chosen = exp021.key(action) if action is not None else None
        row = {"generation": g, "actions_generated": len(actions), "actions_searched": len(kept),
               "search_seconds": sim.get("durationSec"), "rollouts": rollouts, "chosen": chosen}
        if step == 0 and reuse is not None and reuse.get("chosen") == chosen:
            row.update({m: reuse[m] for m in (*METRICS, "params", "train_seconds")}, reused_training=True)
            generations.append(row)
            continue
        if action is not None:
            action.execute(traced)
        seed_all(20_000 * seed + 100 * repeat + g)
        t = time.time()
        traced.gm, history = gradient_descent(
            traced.gm, recipe["epochs"], ctx["train"], ctx["val"], config.criterion, config.lr_scheduler,
            stopper=config.stopper, quiet=True, device=config.device, momentum=config.momentum,
            weight_decay=config.weight_decay, max_grad_norm=config.max_grad_norm)
        _, test_acc = _evaluate(traced.gm, ctx["test"], config.criterion, torch.device("cpu"))
        row.update({"train_acc": history["train_acc"][-1], "val_acc": history["val_acc"][-1],
                    "val_acc_last2": statistics.fmean(history["val_acc"][-2:]), "test_acc": test_acc,
                    "params": traced.param_count(), "train_seconds": round(time.time() - t, 1)})
        generations.append(row)
    return {**u, "reference_chosen": state["chosen_key"], "seconds": round(time.time() - start, 1),
            "generations_done": generations, "first": generations[0], "last": generations[-1]}


# ---------------------------------------------------------------- summary

def interval(values: list[float], reps: int = 20000) -> dict[str, Any]:
    """Mean with a bootstrap 95% interval (fixed seed, so the numbers repeat)."""
    if not values:
        return {"n": 0, "mean": None, "low": None, "high": None}
    rng = random.Random(0)
    boot = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(reps))
    return {"n": len(values), "mean": statistics.fmean(values), "low": boot[int(0.025 * reps)],
            "high": boot[int(0.975 * reps) - 1]}


def _pairs(results: list[dict[str, Any]], which: str, only_part_b: bool) -> dict[tuple, dict[str, dict]]:
    """(seed, state, repeat) -> arm -> the 'first' or 'last' generation row, for groups with both arms done."""
    by = {}
    for r in results:
        if only_part_b and r["generations"] == 1:
            continue
        by.setdefault((r["seed"], r["state"], r["repeat"]), {})[r["arm"]] = r[which]
    return {k: v for k, v in by.items() if all(a in v for a in ARMS)}


def part_a(results: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = _pairs(results, "first", only_part_b=False)
    per_state: dict[tuple, dict[str, list[float]]] = {}
    for (seed, state, _), arms in pairs.items():
        d = per_state.setdefault((seed, state), {m: [] for m in METRICS})
        for m in METRICS:
            d[m].append(100 * (arms["within_type"][m] - arms[BASELINE][m]))
    changes = {m: interval([statistics.fmean(v[m]) for v in per_state.values()]) for m in METRICS}
    draws = {m: interval([x for v in per_state.values() for x in v[m]]) for m in METRICS}
    val = changes["val_acc_last2"]
    return {"pairs": len(pairs), "states": len(per_state),
            "repeats_per_state": statistics.fmean(len(v["val_acc"]) for v in per_state.values()) if per_state else 0,
            "change_points_by_state": changes, "change_points_all_draws": draws,
            "same_choice": sum(a["within_type"]["chosen"] == a[BASELINE]["chosen"] for a in pairs.values()),
            "passes": None if val["n"] < 2 else val["low"] > -SAFE_DROP_ONE_GENERATION}


def part_b(results: list[dict[str, Any]]) -> dict[str, Any]:
    pairs = _pairs(results, "last", only_part_b=True)
    changes = {m: interval([100 * (a["within_type"][m] - a[BASELINE][m]) for a in pairs.values()]) for m in METRICS}
    full = [r for r in results if r["generations"] > 1]
    by_step: dict[int, list[float]] = {}
    groups = {}
    for r in full:
        groups.setdefault((r["seed"], r["repeat"]), {})[r["arm"]] = r
    for arms in groups.values():
        if all(a in arms for a in ARMS):
            for x, y in zip(arms[BASELINE]["generations_done"], arms["within_type"]["generations_done"]):
                by_step.setdefault(x["generation"], []).append(100 * (y["val_acc_last2"] - x["val_acc_last2"]))
    val = changes["val_acc_last2"]
    return {"pairs": len(pairs), "change_points_end_of_run": changes,
            "val_change_by_generation": {str(g): interval(v) for g, v in sorted(by_step.items())},
            "passes": None if val["n"] < 2 else val["low"] > -SAFE_DROP_END_OF_RUN}


def search_cost(results: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for arm in ARMS:
        rows = [g for r in results if r["arm"] == arm for g in r["generations_done"]]
        generated = sum(g["actions_generated"] for g in rows)
        out[arm] = {"searches": len(rows), "actions_generated": generated,
                    "actions_searched": sum(g["actions_searched"] for g in rows),
                    "search_minutes": sum(g["search_seconds"] or 0 for g in rows) / 60}
    return out


def build_summary(output: Path, status: str, done: int, total: int, stop_reason: str | None = None):
    results = [read_json(p) for p in sorted(output.glob("branches/seed_*/state_*/repeat_*/*/result.json"))]
    return {"experiment": EXPERIMENT, "status": status, "stop_reason": stop_reason, "done": done, "total": total,
            "updated_at": now(), "settings": SETTINGS, "part_a": part_a(results), "part_b": part_b(results),
            "search": search_cost(results)}


# ---------------------------------------------------------------- driver

def run_experiment(output: Path, states_dir: Path, data, seeds=SEEDS, recipe: dict[str, Any] | None = None,
                   worker: int = 0, workers: int = 1, repeats: int = REPEATS, part_b_state: int = PART_B_STATE,
                   branch: Callable[..., dict[str, Any]] = run_branch) -> dict[str, Any]:
    recipe = recipe or {"generations": exp021.GENERATIONS, "epochs": exp021.EPOCHS_PER_GENERATION,
                        "scoring_epochs": exp021.SCORING_EPOCHS}
    groups = units(states_dir, seeds, recipe, repeats, part_b_state)
    total = sum(len(g) for g in groups)
    manifest = output / "manifest.json"
    settings = json.loads(json.dumps({**SETTINGS, "recipe_values": recipe, "seeds": list(seeds),
                                      "repeats": repeats, "part_b_state": part_b_state}, default=str))
    if manifest.exists() and read_json(manifest) != settings:
        raise ValueError(f"Settings differ from {manifest}; use a new output directory")
    write_json(manifest, settings)
    started, t0 = now(), time.time()

    def publish(status: str, current: str | None, stop_reason: str | None = None) -> dict[str, Any]:
        done = sum(unit_path(output, u).exists() for g in groups for u in g)
        if done == total:
            status = "complete"
        write_json(output / f"progress_worker_{worker}.json", {
            "status": status, "stop_reason": stop_reason, "current": current, "started_at": started,
            "updated_at": now(), "elapsed_sec": round(time.time() - t0, 1)})
        write_json(output / "progress.json", {
            "status": "complete" if done == total else ("failed" if status == "failed" else "running"),
            "done": done, "total": total, "updated_at": now(), "last_worker": worker, "current": current})
        summary = build_summary(output, "complete" if done == total else "running", done, total, stop_reason)
        write_json(output / "summary.json", summary)
        return summary

    publish("running", None)
    for index, group in enumerate(groups):
        if index % workers != worker:
            continue
        reuse = None
        for u in group:
            path = unit_path(output, u)
            if path.exists():
                reuse = read_json(path)["first"] if u["generations"] == 1 else None
                continue
            name = f"seed={u['seed']} state={u['state']} repeat={u['repeat']} {u['arm']} ({u['generations']} gen)"
            print(f"START {name}", flush=True)
            publish("running", name)
            try:
                result = branch(u, states_dir, path.parent, data, recipe, reuse if u["generations"] == 1 else None)
            except Exception as error:
                publish("failed", name, repr(error))
                raise
            write_json(path, result)
            last = result["last"]
            print(f"DONE {name}: chosen={result['first']['chosen']} val={last['val_acc_last2']:.4f} "
                  f"test={last['test_acc']:.4f} {result['seconds']:.0f}s", flush=True)
            reuse = result["first"] if u["generations"] == 1 else None
            publish("running", None)
    return publish("done", None)


def main(argv: list[str]) -> None:
    if torch.cuda.is_available():
        print("STOPPED: the GPU is still visible; this experiment runs on the CPU only", flush=True)
        sys.exit(2)
    torch.set_num_threads(TORCH_THREADS)
    worker = int(argv[argv.index("--worker") + 1]) if "--worker" in argv else 0
    workers = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 1
    kwargs: dict[str, Any] = {}
    output, states_dir = OUTPUT, STATES
    if "--smoke" in argv:  # tiny settings on the Experiment 021 smoke states (3 generations of 1 epoch, seed 1)
        exp021.SECONDS_PER_CANDIDATE, exp021.MINIMUM_SECONDS, exp021.MAXIMUM_SECONDS = 0.5, 2.0, 10.0
        output, states_dir = SMOKE_OUTPUT, SMOKE_STATES
        kwargs = {"seeds": (1,), "recipe": {"generations": 3, "epochs": 1, "scoring_epochs": 1}, "repeats": 2,
                  "part_b_state": 0}
    print(f"Exp 022 worker {worker}/{workers} output: {output}", flush=True)
    print(f"CPU only, {torch.get_num_threads()} threads, cuda available={torch.cuda.is_available()}", flush=True)
    summary = run_experiment(output, states_dir, get_datasets("cifar10"), worker=worker, workers=workers, **kwargs)
    print(json.dumps({k: summary[k] for k in ("status", "done", "total", "part_a", "part_b")}, default=str)[:3000],
          flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
