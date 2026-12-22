"""
Experiment 021: does the root-action filter (GroupBanFilter) make Monte Carlo 2 faster without worse models?

Paired design on CIFAR-10, on the CPU: a reference run without a filter saves the model before each search;
then, from every saved state, the same search is run with and without the filter, with the same random seed,
and every chosen action is trained for one generation. So both sides start from the same model, and the only
difference is the filter.

Questions:
1. Does the filter hide the best action? Is the action the reference run chose still passed to the search, and
   does the filtered search choose it as often as a repeated no-filter search does?
2. Does it cost accuracy? Each chosen action is applied to the saved model and trained for one generation with
   the same training seed; train, validation and test accuracy are compared with the no-filter repeat's choice
   (and with the reference run's choice).
3. How does it change the search? Actions searched, search time, rollouts and visits per searched action.

Search arms at every saved state:
- no_filter_repeat: Monte Carlo 2 with every root action (a second draw of the random search).
- within_type: GroupBanFilter() defaults: the worst 50% of each action type's places are left out of the next
  3 searches, at most 60% of a type's places at once.
- place_ban: GroupBanFilter(ban_fraction=0.4, rank_within=None): one ranking of all places, the worst 40% left out.
Before its search, a filter replays the reference run's earlier searches: filter(list of search k), then
observe(the values of the actions it kept), for k < g; so it filters as it would have on this path.

Phases, all on the CPU (the GPU is hidden from this process), one job at a time:
A. Reference runs: Monte Carlo 2 without a filter, seeds 1-3. Residual-stem starter, CCS 10% simulation set,
   growth actions only, 10 generations of 20 epochs, 5 scoring epochs (2-epoch score average). Before each of
   the 9 searches the model is saved (states/gen_<g>.pt), and after it the root action list, every root action's
   search value and the chosen action (states/gen_<g>.json).
B. Paired searches: one search per arm at every saved state, all with the same random seed. The time budget is
   30 s per searched action, 300 s to 20 min, so a filtered search gets less time, not more visits per action.
C. One-generation check: every distinct action chosen at a state is applied to the saved model and trained for
   20 epochs from the run's learning-rate position, with the same training seed.

Order: seed by seed (A, then B and C for its states). One unit is one reference run, one search, or one state's
check; each writes its own json at once, progress.json and summary.json are rewritten after every unit, and a
rerun skips finished units.

The v1_cpu run had a fourth arm, recent_40 (a filter that ranked every action by its last search score and cut
the worst 40%). It lowered training accuracy and its code was removed; its unit files stay in the output folder.

Run:  python -u experiments/train_cifar10_exp021_filter_paired.py
Smoke test (tiny settings, its own folder):  python -u experiments/train_cifar10_exp021_filter_paired.py --smoke
Output: experiments/output/train_cifar10/runs/exp021_filter_paired/v1_cpu/
Report: documentation/website/content/experiments/experiment-021-action-filter.md
"""

from __future__ import annotations

import json
import math
import os
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __name__ == "__main__":  # hide the GPU before torch starts CUDA, so every tensor stays on the CPU
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch
import torch.nn as nn

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import growingnn.core.config as growingnn_config
import growingnn.simulation.simulation_algorithms.montecarlo_alg_2 as montecarlo_alg_2
from experiments import train_cifar10_exp010_mcts_meta as exp010
from experiments import train_cifar10_exp013_action_replay as exp013
from experiments.train_cifar10_exp008_generation_only import CosineDecayScheduler, with_cutout
from experiments.train_cifar10_exp009_best_reference import get_datasets
from growingnn.actions.registry import generate_all_actions
from growingnn.board.experiment_board import ExperimentBoard
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx.dry_run import output_shapes
from growingnn.simulation.score_functions.simulation_score import SimulationScore
from growingnn.simulation.simulation_action_filters import (
    GroupBanFilter, SimulationActionFilter, action_type, action_type_and_place)
from growingnn.simulation.simulation_schedulers import AlwaysSimulationScheduler
from growingnn.simulation.simulation_sets import CcsSimulationSet
from growingnn.training.gradient_descent import _evaluate, gradient_descent
from growingnn.training.stoppers import AccuracyStopper
from growingnn.utils.seed import seed_all

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

OUTPUT = _REPO_ROOT / "experiments/output/train_cifar10/runs/exp021_filter_paired/v1_cpu"
SMOKE_OUTPUT = _REPO_ROOT / "experiments/output/train_cifar10/runs/exp021_filter_paired/smoke"
EXPERIMENT = "021_filter_paired"
SEEDS = (1, 2, 3)
TORCH_THREADS = 8
GENERATIONS = 10
EPOCHS_PER_GENERATION = 20
SCORING_EPOCHS = 5
SCORE_LAST_EPOCHS = 2
SECONDS_PER_CANDIDATE = 30.0
MINIMUM_SECONDS = 300.0
MAXIMUM_SECONDS = 20 * 60.0
SAFE_DROP_POINTS = 0.5  # a filter is safe if the 95% interval of its val-acc change stays above -0.5 points


class Recorded:
    """A root action of a recorded search: its text, group and type, enough for a filter's history."""

    def __init__(self, text: str, group: str, kind: str) -> None:
        self.text, self.group, self.kind = text, group, kind

    def __str__(self) -> str:
        return self.text


def group_of(action: object) -> str:
    return action.group if isinstance(action, Recorded) else action_type_and_place(action)


def type_of(action: object) -> str:
    return action.kind if isinstance(action, Recorded) else action_type(action)


FILTERS = {
    "within_type": lambda: GroupBanFilter(group_by=group_of, rank_within=type_of),
    "place_ban": lambda: GroupBanFilter(ban_fraction=0.4, rank_within=None, group_by=group_of),
}
SEARCH_ARMS = ("no_filter_repeat", *FILTERS)
BASELINE = "no_filter_repeat"

SETTINGS = {
    "dataset": "cifar10", "device": "cpu", "torch_threads": TORCH_THREADS,
    "reference": "Monte Carlo 2 without a filter, model saved before each search",
    "starter": "ResidualStemStarter", "simulation_set": "ccs 10%",
    "generations": GENERATIONS, "epochs_per_generation": EPOCHS_PER_GENERATION,
    "scoring_epochs": SCORING_EPOCHS, "score_last_epochs": SCORE_LAST_EPOCHS,
    "seconds_per_candidate": SECONDS_PER_CANDIDATE, "minimum_seconds": MINIMUM_SECONDS,
    "maximum_seconds": MAXIMUM_SECONDS,
    "actions": "growth only: no dropout, delete layer, delete neurons or block shrink",
    "mcts_values": exp013.full_growth_settings(exp013.long_run_spec()),
    "seeds": list(SEEDS),
    "search_arms": {
        "no_filter_repeat": "no filter, a second search from the same state",
        "within_type": "GroupBanFilter() defaults",
        "place_ban": "GroupBanFilter(ban_fraction=0.4, rank_within=None)",
    },
    "removed_arms": {
        "recent_40": "RecentScoreFilter(cut_fraction=0.4, max_actions=None, max_age=3, per_type=False, "
                     "type_fallback=False); ran in v1_cpu, code removed afterwards",
    },
    "filter_history": "each filter replays the reference run's earlier searches, observing only what it kept",
    "check": "every distinct chosen action trained one generation (20 epochs) from the saved state, same seed",
    "safe_drop_points": SAFE_DROP_POINTS,
}


# ---------------------------------------------------------------- helpers

def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    """Write atomically, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_state(states_dir: Path, seed: int, generation: int) -> TracedModel:
    """The saved model of a reference run before search *generation*. States saved before the
    network's output shapes were recorded get them here, as TracedModel.create would."""
    traced = torch.load(states_dir / "reference" / f"seed_{seed}" / "states" / f"gen_{generation}.pt",
                        weights_only=False)
    if getattr(traced, "network_output_shapes", None) is None:
        traced.network_output_shapes = output_shapes(traced.gm, traced.probe())
    return traced


def growth_actions(traced: TracedModel, config: RunningConfig) -> list:
    """The root actions Monte Carlo 2 gets: growth actions only, conv widening and normalization on."""
    config.update_shrink_actions(False)
    config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01 = False
    config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_02 = False
    config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05 = False
    config.ACTIONS_ENABLE_WIDEN_CONV = True
    config.ACTIONS_ENABLE_ADD_NORMALIZATION = True
    return generate_all_actions(traced, config)


class FilteredGrowthSearch:
    """Monte Carlo 2 on the growth actions, with an optional filter. The time budget counts only the actions
    the search will measure, so the filter shortens a search."""

    def __init__(self, action_filter: SimulationActionFilter | None) -> None:
        self.action_filter = action_filter

    def get_action(self, traced, config):
        config.simulation_score.average_last_epochs = SCORE_LAST_EPOCHS
        actions = growth_actions(traced, config)
        if self.action_filter is None:
            searched = len(actions)
        else:  # filter() only reads the bans; Monte Carlo 2 calls it again with the same result
            searched = len(self.action_filter.filter(actions, config))
        config.simulation_scheduler.simulation_time = min(
            MAXIMUM_SECONDS, max(MINIMUM_SECONDS, SECONDS_PER_CANDIDATE * searched))
        config.simulation_action_filter = self.action_filter
        return montecarlo_alg_2.get_action(traced, config)


def board_searches(board_dir: Path) -> list[dict[str, Any]]:
    """One row per search, read from the board's simulation files."""
    rows = []
    for path in sorted((board_dir / "simulations").glob("simulation_gen_*.json"),
                       key=lambda p: int(p.stem.rsplit("_", 1)[1])):
        sim = read_json(path)
        rows.append({"generation": sim.get("generation"), "duration_sec": sim.get("durationSec"),
                     "rollouts": sim.get("rollouts"), "actions_generated": len(sim.get("candidates") or []),
                     "action_chosen": sim.get("actionChosen")})
    return rows


def text(action: object) -> str:
    return str(action).strip()


def key(action: object) -> str:
    """An action's identity across searches. WidenConv carries a fresh random seed for its new channels in
    its text, so the same widening of the same layer gets another text every time; its key leaves the seed out."""
    params = list(getattr(action, "params", []) or [])
    if type(action).__name__ == "WidenConv" and len(params) == 3:
        return f"WidenConv {params[0]} {params[1]}"
    return text(action)


class Recorder(SimulationActionFilter):
    """Keeps every action; remembers the root list and each root action's search value."""

    def __init__(self) -> None:
        self.actions: list[list[str]] = []
        self.scores: dict[str, float] = {}

    def filter(self, actions: list, config: Any) -> list:
        self.actions = [[text(a), action_type_and_place(a), action_type(a), key(a)] for a in actions]
        return list(actions)

    def observe(self, root_scores, config: Any) -> None:
        self.scores = {text(a): float(s) for a, s in root_scores if s is not None and math.isfinite(s)}


class RecordingSearch(FilteredGrowthSearch):
    """The no-filter search of a reference run, saving the model before and the root results after each search."""

    def __init__(self, states_dir: Path) -> None:
        super().__init__(Recorder())
        self.states_dir = states_dir

    def get_action(self, traced, config):
        generation = config.experiment_board._current_generation
        self.states_dir.mkdir(parents=True, exist_ok=True)
        torch.save(traced, self.states_dir / f"gen_{generation}.pt")
        global_epoch = config.lr_scheduler.global_epoch
        action, depth, rollouts = super().get_action(traced, config)
        recorder = self.action_filter
        write_json(self.states_dir / f"gen_{generation}.json", {
            "generation": generation, "global_epoch": global_epoch, "actions": recorder.actions,
            "scores": recorder.scores, "chosen": text(action) if action is not None else None,
            "chosen_key": key(action) if action is not None else None})
        return action, depth, rollouts


# ---------------------------------------------------------------- context shared by phases B and C

_CONTEXT: dict[int, dict[str, Any]] = {}


def context(seed: int, data, recipe: dict[str, Any]) -> dict[str, Any]:
    """Loaders of one seed, built exactly as the reference run built them (cached)."""
    if seed not in _CONTEXT:
        exp010.apply_values(SETTINGS["mcts_values"])
        seed_all(seed)
        train_loader, val_loader, clean_loader = data.loaders(128)
        train_loader = with_cutout(train_loader)
        percent = float(SETTINGS["mcts_values"]["simulation_set_percent"])
        size = max(1, min(len(clean_loader.dataset), round(len(clean_loader.dataset) * percent / 100)))
        sim_train, sim_val = CcsSimulationSet().sample_loaders(clean_loader, val_loader, size, seed=seed)
        _CONTEXT[seed] = dict(train=train_loader, val=val_loader, test=data.test_loader(128), sim_train=sim_train,
                              sim_val=sim_val)
    return _CONTEXT[seed]


def make_config(ctx: dict[str, Any], recipe: dict[str, Any], global_epoch: int, board) -> RunningConfig:
    scheduler = CosineDecayScheduler(total_epochs=recipe["generations"] * recipe["epochs"])
    scheduler.global_epoch = global_epoch
    config = RunningConfig(
        generations=recipe["generations"], epochs=recipe["epochs"], lr_scheduler=scheduler,
        stopper=AccuracyStopper(target_accuracy=0.999), simulation_alg=montecarlo_alg_2,
        simulation_scheduler=AlwaysSimulationScheduler(float(SETTINGS["mcts_values"]["simulation_time"]),
                                                       recipe["scoring_epochs"]),
        simulation_score=SimulationScore(weight_acc=1.0, weight_countW=0.0),
        simulation_set_size=len(ctx["sim_train"].dataset), criterion=nn.CrossEntropyLoss(label_smoothing=0.1),
        device=torch.device("cpu"), momentum=0.9, weight_decay=0.0001, max_grad_norm=1.0,
        seq_conv_insert_before_global_pool=True, enable_experiment_board=board is not None, experiment_board=board)
    config.set_simulation_loaders(ctx["sim_train"], ctx["sim_val"])
    return config


def states_of(output: Path, seed: int) -> list[dict[str, Any]]:
    folder = output / "reference" / f"seed_{seed}" / "states"
    return sorted((read_json(p) for p in folder.glob("gen_*.json")), key=lambda s: s["generation"])


def replay_history(action_filter: SimulationActionFilter, states: list[dict[str, Any]], generation: int) -> None:
    """Give a fresh filter the reference run's searches before *generation*, seeing only what it kept."""
    for state in states:
        if state["generation"] >= generation:
            break
        recorded = [Recorded(*row[:3]) for row in state["actions"]]
        kept = action_filter.filter(recorded, None)
        action_filter.observe([(r, state["scores"][r.text]) for r in kept if r.text in state["scores"]], None)


# ---------------------------------------------------------------- the three kinds of unit

def run_reference(seed: int, run_dir: Path, data, recipe: dict[str, Any]) -> dict[str, Any]:
    """Phase A: one reference run (no filter) that saves every search's state."""
    exp010.EPOCHS = recipe["epochs"]
    exp010.montecarlo_alg = RecordingSearch(run_dir / "states")
    exp010.sample_loaders = CcsSimulationSet().sample_loaders
    exp010.initial_graph = lambda dataset="cifar10": exp013.ResidualStemStarter()
    start = time.time()
    run = exp010.run_candidate(
        "cifar10", seed, "method", "reference", SETTINGS["mcts_values"], data, run_dir,
        generations=recipe["generations"], phase_name="exp021", experiment_label=EXPERIMENT,
        experiment_name=f"Experiment 021 CIFAR-10 reference seed {seed}", experiment_id_prefix="exp021_reference",
        scoring_epochs=recipe["scoring_epochs"])
    history = torch.load(run_dir / "history.pt", weights_only=False)
    searches = board_searches(run_dir / "board")
    return {
        "seed": seed, "seconds": round(time.time() - start, 1),
        "final_train_acc": run["final_train_accuracy"], "final_val_acc": run["final_validation_accuracy"],
        "best_val_acc": run["best_validation_accuracy"], "final_test_acc": run["final_test_accuracy"],
        "params_after": history["param_count"][-1] if history.get("param_count") else None,
        "actions_taken": list(history.get("action_name", [])),
        "search_seconds": round(sum(s["duration_sec"] or 0 for s in searches), 1),
        "searches": searches,
    }


def run_search(seed: int, state: dict[str, Any], states: list[dict[str, Any]], arm: str, unit_dir: Path,
               output: Path, data, recipe: dict[str, Any]) -> dict[str, Any]:
    """Phase B: one search of one arm from one saved state."""
    generation = state["generation"]
    ctx = context(seed, data, recipe)
    traced = load_state(output, seed, generation)
    board = ExperimentBoard(unit_dir / "board", experiment_id=f"exp021_{arm}_seed{seed}_gen{generation}",
                            experiment_name=f"Experiment 021 {arm} seed {seed} state {generation}",
                            dataset="cifar10", device="cpu")
    config = make_config(ctx, recipe, state["global_epoch"], board)
    board.bind_config(config)
    board._current_generation = generation
    action_filter = FILTERS[arm]() if arm in FILTERS else None
    if action_filter is not None:
        replay_history(action_filter, states, generation)
    actions = growth_actions(traced, config)
    kept = action_filter.filter(actions, config) if action_filter is not None else list(actions)
    all_keys, kept_keys = [key(a) for a in actions], [key(a) for a in kept]
    seed_all(10_000 * seed + generation)  # every arm at this state draws the same search seeds
    action, _, rollouts = FilteredGrowthSearch(action_filter).get_action(traced, config)
    sim = read_json(unit_dir / "board" / "simulations" / f"simulation_gen_{generation}.json")
    candidates = sim.get("candidates") or []
    visits = [c.get("visits") or 0 for c in candidates]  # the root children: exactly the searched actions
    chosen = key(action) if action is not None else None
    reference_scores = {row[3]: state["scores"][row[0]] for row in state["actions"] if row[0] in state["scores"]}
    ranking = sorted(reference_scores, key=lambda k: -reference_scores[k])
    reference_chosen = state["chosen_key"]
    return {
        "seed": seed, "generation": generation, "arm": arm,
        "actions_generated": len(actions), "actions_searched": len(kept),
        "reference_actions": len(state["actions"]),
        "same_list_as_reference": sorted(all_keys) == sorted(r[3] for r in state["actions"]),
        "reference_chosen": reference_chosen,
        "reference_chosen_generated": reference_chosen in all_keys,
        "reference_chosen_kept": reference_chosen in kept_keys,
        "chosen": chosen, "same_as_reference": chosen == reference_chosen,
        "chosen_reference_rank": ranking.index(chosen) + 1 if chosen in ranking else None,
        "chosen_reference_score": reference_scores.get(chosen),
        "reference_best_score": reference_scores.get(reference_chosen),
        "search_seconds": sim.get("durationSec"), "rollouts": rollouts,
        "visits_per_searched_action": visits,
        "mean_visits": statistics.fmean(visits) if visits else None,
        "filter": action_filter.describe() if action_filter is not None else None,
    }


def run_check(seed: int, state: dict[str, Any], searches: list[dict[str, Any]], output: Path, data,
              recipe: dict[str, Any]) -> dict[str, Any]:
    """Phase C: train every distinct chosen action of one state for one generation, same seed for each."""
    generation = state["generation"]
    ctx = context(seed, data, recipe)
    chosen = [state["chosen_key"]] + [s["chosen"] for s in searches]
    outcomes = {}
    for action_key in dict.fromkeys(c for c in chosen if c):
        traced = load_state(output, seed, generation)
        config = make_config(ctx, recipe, state["global_epoch"], None)
        match = [a for a in growth_actions(traced, config) if key(a) == action_key]
        if not match:
            outcomes[action_key] = {"missing": True}
            continue
        match[0].execute(traced)
        seed_all(20_000 * seed + generation)
        start = time.time()
        traced.gm, history = gradient_descent(
            traced.gm, recipe["epochs"], ctx["train"], ctx["val"], config.criterion, config.lr_scheduler,
            stopper=config.stopper, quiet=True, device=config.device, momentum=config.momentum,
            weight_decay=config.weight_decay, max_grad_norm=config.max_grad_norm)
        _, test_acc = _evaluate(traced.gm, ctx["test"], config.criterion, torch.device("cpu"))
        outcomes[action_key] = {
            "train_acc": history["train_acc"][-1], "val_acc": history["val_acc"][-1],
            "val_acc_last2": statistics.fmean(history["val_acc"][-2:]), "test_acc": test_acc,
            "params": traced.param_count(), "seconds": round(time.time() - start, 1)}
    by_arm = {"reference": state["chosen_key"], **{s["arm"]: s["chosen"] for s in searches}}
    return {"seed": seed, "generation": generation, "chosen_by_arm": by_arm, "outcomes": outcomes}


# ---------------------------------------------------------------- summary

def _interval(values: list[float], reps: int = 20000) -> dict[str, Any]:
    """Mean with a bootstrap 95% interval (fixed seed, so the numbers repeat)."""
    if not values:
        return {"n": 0, "mean": None, "low": None, "high": None}
    rng = random.Random(0)
    boot = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(reps))
    return {"n": len(values), "mean": statistics.fmean(values), "low": boot[int(0.025 * reps)],
            "high": boot[int(0.975 * reps) - 1]}


METRICS = ("train_acc", "val_acc", "val_acc_last2", "test_acc")


def _changes(checks: list[dict[str, Any]], arm: str, against: str) -> dict[str, dict[str, Any]]:
    """Per metric: the mean change in points of *arm*'s chosen action against *against*'s, paired by state."""
    deltas = {m: [] for m in METRICS}
    for check in checks:
        mine, other = check["chosen_by_arm"].get(arm), check["chosen_by_arm"].get(against)
        a, b = check["outcomes"].get(mine) or {}, check["outcomes"].get(other) or {}
        if mine is None or other is None or "val_acc" not in a or "val_acc" not in b:
            continue
        for m in METRICS:
            deltas[m].append(100 * (a[m] - b[m]))
    return {m: _interval(v) for m, v in deltas.items()}


def build_summary(output: Path, seeds, status: str, done: int, total: int, stop_reason: str | None = None):
    references = [read_json(p) for s in seeds if (p := output / "reference" / f"seed_{s}" / "result.json").exists()]
    searches = [read_json(p) for s in seeds for p in sorted((output / "searches" / f"seed_{s}").glob("gen_*/*.json"))]
    checks = [read_json(p) for s in seeds for p in sorted((output / "checks" / f"seed_{s}").glob("gen_*.json"))]
    arms = {}
    for arm in SEARCH_ARMS:
        rows = [r for r in searches if r["arm"] == arm]
        generated = sum(r["actions_generated"] for r in rows)
        against_repeat = _changes(checks, arm, BASELINE) if arm != BASELINE else None
        val = (against_repeat or {}).get("val_acc_last2")
        arms[arm] = {
            "states": len(rows),
            "share_cut": None if not generated else 1 - sum(r["actions_searched"] for r in rows) / generated,
            "reference_choice_cut": sum(not r["reference_chosen_kept"] for r in rows if r["reference_chosen_generated"]),
            "reference_choice_generated": sum(r["reference_chosen_generated"] for r in rows),
            "same_choice_as_reference": sum(r["same_as_reference"] for r in rows),
            "mean_chosen_reference_rank": statistics.fmean(v) if (v := [r["chosen_reference_rank"] for r in rows
                                                                       if r["chosen_reference_rank"]]) else None,
            "search_seconds": sum(r["search_seconds"] or 0 for r in rows),
            "rollouts": sum(r["rollouts"] for r in rows),
            "mean_visits_per_searched_action": statistics.fmean(v) if (v := [r["mean_visits"] for r in rows
                                                                            if r["mean_visits"]]) else None,
            "accuracy_change_points": _changes(checks, arm, "reference"),
            "accuracy_change_vs_no_filter_repeat_points": against_repeat,
            "safe": None if not val or val["n"] < 2 else val["low"] > -SAFE_DROP_POINTS,
        }
    return {"experiment": EXPERIMENT, "status": status, "stop_reason": stop_reason, "done": done, "total": total,
            "updated_at": now(), "settings": SETTINGS, "references": references, "arms": arms}


# ---------------------------------------------------------------- driver

def run_experiment(output: Path, data, seeds=SEEDS, recipe: dict[str, Any] | None = None,
                   reference=run_reference, search=run_search, check=run_check) -> dict[str, Any]:
    recipe = recipe or {"generations": GENERATIONS, "epochs": EPOCHS_PER_GENERATION, "scoring_epochs": SCORING_EPOCHS}
    searches_per_seed = recipe["generations"] - 1
    total = len(seeds) * (1 + searches_per_seed * (len(SEARCH_ARMS) + 1))
    manifest = output / "manifest.json"
    settings = json.loads(json.dumps({**SETTINGS, "recipe": recipe}, default=str))
    if manifest.exists() and read_json(manifest) != settings:
        raise ValueError(f"Settings differ from {manifest}; use a new output directory")
    write_json(manifest, settings)
    started, t0 = now(), time.time()

    def count() -> int:
        return (sum((output / "reference" / f"seed_{s}" / "result.json").exists() for s in seeds)
                + sum((output / "searches" / f"seed_{s}" / f"gen_{g}" / f"{arm}.json").exists()
                      for s in seeds for g in range(searches_per_seed) for arm in SEARCH_ARMS)
                + sum(1 for s in seeds for _ in (output / "checks" / f"seed_{s}").glob("gen_*.json")))

    def publish(status: str, current: str | None, stop_reason: str | None = None) -> dict[str, Any]:
        done = count()
        write_json(output / "progress.json", {
            "status": status, "stop_reason": stop_reason, "done": done, "total": total, "current": current,
            "started_at": started, "updated_at": now(), "elapsed_sec": round(time.time() - t0, 1)})
        summary = build_summary(output, seeds, status, done, total, stop_reason)
        write_json(output / "summary.json", summary)
        return summary

    def unit(name: str, path: Path, work) -> dict[str, Any]:
        if path.exists():
            return read_json(path)
        print(f"START {name}", flush=True)
        publish("running", name)
        try:
            result = work()
        except Exception as error:
            publish("failed", name, repr(error))
            raise
        write_json(path, result)
        publish("running", None)
        return result

    publish("running", None)
    for seed in seeds:
        ref_dir = output / "reference" / f"seed_{seed}"
        ref = unit(f"reference seed={seed}", ref_dir / "result.json",
                   lambda: reference(seed, ref_dir, data, recipe))
        print(f"DONE reference seed={seed}: val={ref['final_val_acc']:.4f} test={ref['final_test_acc']:.4f} "
              f"search={ref['search_seconds']}s", flush=True)
        states = states_of(output, seed)
        for state in states:
            g = state["generation"]
            rows = []
            for arm in SEARCH_ARMS:
                unit_dir = output / "searches" / f"seed_{seed}" / f"gen_{g}"
                row = unit(f"search seed={seed} state={g} {arm}", unit_dir / f"{arm}.json",
                           lambda: search(seed, state, states, arm, unit_dir / arm, output, data, recipe))
                print(f"DONE search seed={seed} state={g} {arm}: searched {row['actions_searched']}/"
                      f"{row['actions_generated']}, reference choice kept={row['reference_chosen_kept']}, "
                      f"same choice={row['same_as_reference']}, {row['search_seconds']:.0f}s, "
                      f"{row['rollouts']} rollouts", flush=True)
                rows.append(row)
            result = unit(f"check seed={seed} state={g}", output / "checks" / f"seed_{seed}" / f"gen_{g}.json",
                          lambda: check(seed, state, rows, output, data, recipe))
            print(f"DONE check seed={seed} state={g}: " + ", ".join(
                f"{arm}={result['outcomes'].get(a, {}).get('val_acc', float('nan')):.4f}"
                for arm, a in result["chosen_by_arm"].items()), flush=True)
    return publish("complete", None)


def main(argv: list[str]) -> None:
    global SECONDS_PER_CANDIDATE, MINIMUM_SECONDS, MAXIMUM_SECONDS
    if torch.cuda.is_available():
        print("STOPPED: the GPU is still visible; this experiment runs on the CPU only", flush=True)
        sys.exit(2)
    torch.set_num_threads(TORCH_THREADS)
    smoke = "--smoke" in argv
    output, seeds, recipe = OUTPUT, SEEDS, None
    if smoke:  # tiny settings: 3 generations of 1 epoch, 1 scoring epoch, short searches, one seed
        SECONDS_PER_CANDIDATE, MINIMUM_SECONDS, MAXIMUM_SECONDS = 0.5, 2.0, 10.0
        output, seeds = SMOKE_OUTPUT, (1,)
        recipe = {"generations": 3, "epochs": 1, "scoring_epochs": 1}
    print(f"Exp 021 output: {output}", flush=True)
    print(f"CPU only, {torch.get_num_threads()} threads, cuda available={torch.cuda.is_available()}", flush=True)
    data = get_datasets("cifar10")
    summary = run_experiment(output, data, seeds=seeds, recipe=recipe)
    for arm, row in summary["arms"].items():
        print(f"{arm}: {json.dumps(row, default=str)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
