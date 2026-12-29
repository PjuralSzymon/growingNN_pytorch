"""Build the Experiment 020 report: growing a TinyStories language model without and with the two new actions.

Script exp020 ran the same growing training without and with the attention action and the feed-forward
step, from three start networks on three seeds (18 runs). Script exp020_1 ran the CIFAR-10 growth
regression on the same branch (3 runs); its reference runs come from the snapshot of report 024. This
script reads what the runs wrote, draws the charts and writes the report and its data snapshot. The run output is not in git: when it is not
on this machine, the same report is built from the snapshot.

    pipenv run python documentation/website/scripts/generate_experiment_020_report.py
"""

from __future__ import annotations

import copy
import json
import re
import statistics
import sys
import tempfile
from operator import itemgetter
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
from experiments import exp020_tinystories_attention_and_feed_forward_actions as experiment_020  # noqa: E402

ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-020-attention-and-feed-forward-actions.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-020-attention-and-feed-forward-actions.json"
RUNS = ROOT / "experiments/output/exp044_tinystories_attention_and_feed_forward_actions"
SCRIPT = "experiments/exp020_tinystories_attention_and_feed_forward_actions.py"
REGRESSION_RUNS = ROOT / "experiments/output/exp044_1_cifar10_regression"
REGRESSION_SCRIPT = "experiments/exp020_1_cifar10_regression.py"
EARLIER_REGRESSION_RUNS = ROOT / "documentation/website/data/experiments/experiment-024-search-variants.json"
FINAL_CHART = "020-final-loss.png"
TRAINING_CHART = "020-training.png"
ACTION_TYPES_CHART = "020-loss-change-by-action-type.png"
SIZE_CHART = "020-results-against-size.png"
CANDIDATES_BY_GENERATION_CHART = "020-candidates-by-generation.png"
SIZE_BY_KIND_CHART = "020-results-against-size-two-colors.png"
STEPS_CHART = "020-two-new-actions.png"
GROWINGNN_EXAMPLE_CHART = "020-growingnn-drawings.png"
REGRESSION_CHART = "020-cifar10-regression.png"

SEEDS = (1, 2, 3)
ONE_TOKEN, CONVOLUTION_4, CONVOLUTION_32 = "one_token_width4", "convolution_width4", "convolution_width32"
# start key -> its name in the report
STARTS = {ONE_TOKEN: "One-token start", CONVOLUTION_4: "Convolution start, 4 wide", CONVOLUTION_32: "Convolution start, 32 wide"}
WITHOUT, WITH = "old_actions", "new_actions"
KINDS = {WITHOUT: "without the new actions", WITH: "with the new actions"}

# What the search chose after a generation, as the report groups it.
ATTENTION, FEED_FORWARD, TOKEN_VECTOR, BLOCK_COPY, OTHER = "attention", "feed_forward", "token_vector", "block_copy", "other"
NEW_STEPS = {ATTENTION: "attention action", FEED_FORWARD: "feed-forward action"}
ACTION_NAMES = {ATTENTION: "Attention action", FEED_FORWARD: "Feed-forward action", TOKEN_VECTOR: "Token vector made wider",
                BLOCK_COPY: "Copy of a block", OTHER: "Another old action"}
ACTION_LETTERS = {ATTENTION: "A", FEED_FORWARD: "F", TOKEN_VECTOR: "W", BLOCK_COPY: "C", OTHER: "·"}
NEW_ACTION_CLASSES = {"AddResAttentionLayer": ATTENTION, "AddResFeedForwardLayer": FEED_FORWARD}
NEW_STEP_CANDIDATES = {ATTENTION: "Add Res Attention Layer Action", FEED_FORWARD: "Add Res Feed Forward Layer Action"}
# AddNeurons widened the token vector when the whole network grew by nearly its factor: the embedding and
# the output layer hold most parameters and both grow with the token vector. An inner layer adds far less.
# check_claims compares this with the widths that the searches recorded.
TOKEN_VECTOR_SHARE = .8
FINALISTS = 4  # the search measures its best four candidates again and takes the best of them
REGRESSION_LAST_EPOCHS = 10  # a CIFAR-10 run counts by its mean validation accuracy of this many last epochs
BRANCH, MAIN = "this_branch", "before_the_branch"
REGRESSION_NAMES = {BRANCH: "this branch", MAIN: "before the branch (Experiment 045)"}
HEAD_WIDTH, FEED_FORWARD_RATIO = 16, 4  # ATTENTION_HEAD_WIDTH and FEED_FORWARD_WIDTH_RATIO of growingnn

# Same palette as the other reports (checked with the dataviz validator); the numbers are also in tables.
BLUE, ORANGE, GREEN, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#7b5cc4"
INK, MUTED, GRID, LINE = "#0b0b0b", "#6b6a66", "#e4e3df", "#cccccc"
REGRESSION_COLOR = {BRANCH: PURPLE, MAIN: "#8a8983"}
KIND_COLOR = {WITHOUT: BLUE, WITH: ORANGE}
SEED_LINE = {1: "-", 2: "--", 3: ":"}
STEP_MARKER = {ATTENTION: "^", FEED_FORWARD: "s"}
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "font.size": 9, "legend.frameon": False,
})


# ---------------------------------------------------------------- reading the run output

def tint_of(color: str, strength: float) -> str:
    """*color* mixed with white as a hex string: 1 is the color itself, 0 is white."""
    return "#" + "".join(f"{round(255 * (1 - strength * (1 - part))):02x}" for part in to_rgb(color))


LAYER_FILL = {ATTENTION: tint_of(ORANGE, .35), FEED_FORWARD: tint_of(GREEN, .35)}  # layers that a new action added
# kinds of action: the new ones warm, the old ones in the blue of the runs without the new actions
ACTION_COLOR = {ATTENTION: ORANGE, FEED_FORWARD: GREEN, TOKEN_VECTOR: BLUE, BLOCK_COPY: tint_of(BLUE, .45), OTHER: "#dedcd6"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_name(start: str, kind: str, seed: int) -> str:
    return f"{start}_{kind}_seed{seed}"


def loss_of_score(score: float) -> float:
    """The validation loss behind a score of the search, which is 1 / (loss + 1)."""
    return 1 / score - 1


def action_kind(action: str | None, parameters_before: int, parameters_after: int) -> str | None:
    """The group of ACTION_NAMES that an action of ``history.json`` belongs to; None for no action."""
    if action is None:
        return None
    name = action.split()[0]
    if name in NEW_ACTION_CLASSES:
        return NEW_ACTION_CLASSES[name]
    if name == "AddNeurons":
        grew_by = parameters_after / parameters_before - 1
        return TOKEN_VECTOR if grew_by >= TOKEN_VECTOR_SHARE * (float(action.split()[-1]) - 1) else OTHER
    return BLOCK_COPY if name == "ResidualBlockAction" else OTHER


def new_step_in_search(candidates: list[dict], name: str) -> dict | None:
    """The best candidate of one new action in a search, *candidates* sorted from the best score: its
    place (1 is the best), and how much higher its loss was than the first candidate's."""
    places = [place for place, candidate in enumerate(candidates, start=1) if candidate["name"] == name]
    if not places:
        return None
    best = candidates[places[0] - 1]
    return {"place": places[0], "behind_first": loss_of_score(best["score"]) - loss_of_score(candidates[0]["score"])}


def token_vector_width(candidates: list[dict]) -> int | None:
    """The width of the token vector at a search: what the output layer of an attention candidate writes.
    None where the attention action is not offered."""
    widths = {int(re.search(r"out_features=(\d+)", candidate["action"]).group(1))
              for candidate in candidates if candidate["name"] == NEW_STEP_CANDIDATES[ATTENTION]}
    if len(widths) > 1:
        raise ValueError(f"the attention candidates of one search write {sorted(widths)} values")
    return widths.pop() if widths else None


def search_record(simulation: dict) -> dict:
    """What the report needs of one search of the experiment board."""
    candidates = sorted(simulation["candidates"], key=itemgetter("score"), reverse=True)
    losses = [loss_of_score(candidate["score"]) for candidate in candidates]
    record = {
        "seconds": round(simulation["durationSec"]), "candidates": len(candidates), "trainings": simulation["rollouts"],
        "chosen_place": next(place for place, candidate in enumerate(candidates, start=1) if candidate["chosen"]),
        "tenth_behind_first": losses[9] - losses[0] if len(losses) > 9 else None,
        "token_vector": token_vector_width(candidates),
    }
    for step, name in NEW_STEP_CANDIDATES.items():
        record[step] = new_step_in_search(candidates, name)
    return record


def collected_run(folder: Path) -> dict:
    """One run: its result, the network and the chosen action after every generation, the validation loss
    after every epoch and every search."""
    run, history = read_json(folder / "run.json"), read_json(folder / "history.json")
    rows = run["generations"]
    generations = []
    for row, following in zip(rows, rows[1:] + [None]):
        generations.append({"parameters": row["parameters"], "validation_loss": row["validation_loss"], "action": row["action"],
                            "kind": action_kind(row["action"], row["parameters"], following["parameters"]) if following else None})
    searches = [search_record(read_json(folder / "board/simulations" / f"simulation_gen_{generation}.json"))
                for generation in range(len(rows) - 1)]
    timeline = read_json(folder / "board/main.json")["generationTimeline"]
    action_texts = [(row.get("actionExecuted") or {}).get("action") for row in timeline]
    return {"start": run["start"], "actions": run["actions"], "seed": run["seed"], "parameters": run["parameters"],
            "final_validation_loss": run["final_validation_loss"], "final_test_loss": run["final_test_loss"],
            "seconds": run["seconds"], "generations": generations, "action_texts": action_texts,
            "validation_loss": [round(loss, 5) for loss in history["validation_loss"]],
            "train_loss": [round(loss, 5) for loss in history["train_loss"]],
            "final_validation_accuracy": history["validation_token_accuracy"][-1], "searches": searches}


def collected_from_run_output() -> dict:
    """Everything the report shows, read from RUNS. Each job of the experiment has its own folder there."""
    summary = read_json(RUNS / "summary.json")
    runs = {}
    for start in STARTS:
        for kind in KINDS:
            for seed in SEEDS:
                name = run_name(start, kind, seed)
                runs[name] = collected_run(next(RUNS.glob(f"*/{name}/run.json")).parent)
    progress = read_json(next(RUNS.glob("*/progress.json")))
    return {
        "script": SCRIPT, "results": RUNS.relative_to(ROOT).as_posix(),
        "status": summary["status"], "done": summary["done"], "total": summary["total"],
        "code_version": read_json(next(RUNS.glob("*/code_version.json")))["commit"],
        "generations": progress["generations"], "epochs_per_generation": progress["generation_epochs"],
        "smallest_difference_that_counts": summary["smallest_difference_that_counts"],
        "helps_by_the_rule": {start: summary["starts"][start][WITH]["is_better"] for start in STARTS},
        "helps_from_every_start": summary["new_actions_help_from_every_start"],
        "runs": runs,
    }


def first_search_candidates(actions: list[str]) -> list[str]:
    """The candidates of a search without the random seeds in their texts, cut to the length report 024 kept."""
    return sorted(re.sub(r"\d{6,}", "seed", action.strip(" ()"))[:60] for action in actions)


def collected_regression_run(seed: int, earlier: dict) -> dict:
    """The CIFAR-10 run of *seed* on this branch next to *earlier*, the run of the same seed before the branch."""
    folder = next(REGRESSION_RUNS.glob(f"*/seed_{seed}/run.json")).parent
    run, epochs = read_json(folder / "run.json"), read_json(folder / "board/metrics/training.json")["epochs"]
    searches = [read_json(folder / "board/simulations" / f"simulation_gen_{generation}.json")["candidates"]
                for generation in range(len(run["actions"]))]
    names = {candidate["name"] for candidates in searches for candidate in candidates}
    first = first_search_candidates([candidate["action"] for candidate in searches[0]])
    return {
        BRANCH: {"validation_accuracy": [epoch["valAcc"] for epoch in epochs], "parameters": [epoch["paramCount"] for epoch in epochs],
                 "test_accuracy": run["final_test_accuracy"], "actions": run["actions"]},
        MAIN: {"validation_accuracy": earlier["val_acc"], "parameters": earlier["parameters"],
               "test_accuracy": earlier["final_test_accuracy"], "actions": earlier["actions"]},
        "new_actions_offered": bool(names & set(NEW_STEP_CANDIDATES.values())),
        "first_search_candidates": len(first),
        "same_first_search": first == first_search_candidates([one["action"] for one in earlier["searches"][0]["actions"]]),
    }


def collected_regression() -> dict:
    """The CIFAR-10 regression on this branch, its reference and the limit fixed before the runs."""
    summary = read_json(REGRESSION_RUNS / "summary.json")
    training = read_json(next(REGRESSION_RUNS.glob("*/seed_*/board/main.json")))["trainingParameters"]
    boltzmann = [run for run in read_json(EARLIER_REGRESSION_RUNS)
                 if run["dataset"] == "cifar10" and run["search"] in ("default", "growing")]
    earlier = {run["seed"]: run for run in boltzmann if run["search"] == "growing"}
    return {
        "script": REGRESSION_SCRIPT, "results": REGRESSION_RUNS.relative_to(ROOT).as_posix(), "status": summary["status"],
        "generations": training["totalGenerations"], "epochs_per_generation": training["epochsPerGeneration"],
        "lowest_passing_mean": summary["lowest_passing_mean"], "branch_passes": summary["branch_passes"],
        "earlier_boltzmann_runs": [last_epochs_mean(run["val_acc"]) for run in boltzmann],
        "seeds": {str(seed): collected_regression_run(seed, earlier[seed]) for seed in SEEDS},
    }


def collected() -> dict:
    """From the run output when it is on this machine, from the snapshot otherwise, for each of the two
    experiments. Both go through JSON, so the charts and tables get the same data either way."""
    data = collected_from_run_output() if RUNS.is_dir() else read_json(SNAPSHOT)
    data["regression"] = collected_regression() if REGRESSION_RUNS.is_dir() else read_json(SNAPSHOT)["regression"]
    return json.loads(json.dumps(data))


# ---------------------------------------------------------------- what the CIFAR-10 regression says

def last_epochs_mean(accuracy: list[float]) -> float:
    return statistics.fmean(accuracy[-REGRESSION_LAST_EPOCHS:])


def regression_accuracy(regression: dict, code: str) -> list[float]:
    """The result of every seed with the code of *code*: validation accuracy, mean of the last epochs."""
    return [last_epochs_mean(regression["seeds"][str(seed)][code]["validation_accuracy"]) for seed in SEEDS]


def check_regression_claims(regression: dict) -> None:
    assert regression["status"] == "complete" and regression["branch_passes"]
    accuracy = regression_accuracy(regression, BRANCH)
    assert mean(accuracy) >= regression["lowest_passing_mean"]
    assert accuracy[0] < min(regression["earlier_boltzmann_runs"]) and len(regression["earlier_boltzmann_runs"]) == 15
    for pair in regression["seeds"].values():
        assert pair["same_first_search"] and not pair["new_actions_offered"]
    # in both groups the order of the seeds by size is their order by accuracy
    for code in REGRESSION_NAMES:
        sizes = [regression["seeds"][str(seed)][code]["parameters"][-1] for seed in SEEDS]
        results = regression_accuracy(regression, code)
        assert sorted(range(len(SEEDS)), key=sizes.__getitem__) == sorted(range(len(SEEDS)), key=results.__getitem__)


# ---------------------------------------------------------------- what the runs say

def run_of(data: dict, start: str, kind: str, seed: int) -> dict:
    return data["runs"][run_name(start, kind, seed)]


def runs_of(data: dict, start: str, kind: str) -> list[dict]:
    """The runs of one start and one kind, in seed order."""
    return [run_of(data, start, kind, seed) for seed in SEEDS]


def final_difference(data: dict, start: str, seed: int) -> float:
    """Final validation loss with the new actions minus without them, same start and seed."""
    return run_of(data, start, WITH, seed)["final_validation_loss"] - run_of(data, start, WITHOUT, seed)["final_validation_loss"]


def final_differences(data: dict, starts) -> list[float]:
    return [final_difference(data, start, seed) for start in starts for seed in SEEDS]


def chosen_kinds(run: dict) -> list[str]:
    """What the search chose after every generation but the last."""
    return [row["kind"] for row in run["generations"][:-1]]


def new_steps_chosen(run: dict) -> int:
    return sum(kind in NEW_STEPS for kind in chosen_kinds(run))


def first_generation_with(run: dict, kind: str) -> int | None:
    """The generation after which the search first chose *kind*; None when it never did."""
    return next((generation for generation, chosen in enumerate(chosen_kinds(run)) if chosen == kind), None)


def spread_between_seeds(data: dict, start: str, kind: str) -> float:
    """The largest difference of the final validation loss between two seeds of one start and kind."""
    losses = [run["final_validation_loss"] for run in runs_of(data, start, kind)]
    return max(losses) - min(losses)


def attention_place(search: dict) -> int:
    return search[ATTENTION]["place"]


def mean_difference_after_each_generation(data: dict, start: str) -> list[float]:
    """After every generation: the validation loss with the new actions minus without them, mean of the seeds."""
    return [mean(losses_after_a_generation(data, start, WITH, generation)) - mean(losses_after_a_generation(data, start, WITHOUT, generation))
            for generation in range(data["generations"])]


def mean(values) -> float:
    return statistics.mean(values)


def thousands(number: float) -> str:
    return f"{round(number):,}"


def span(values, digits: int = 2, sign: bool = False) -> str:
    """"lowest to highest", or the one number when both print the same."""
    ends = [format(value, f"{'+' if sign else ''}.{digits}f") for value in (min(values), max(values))]
    return ends[0] if ends[0] == ends[1] else " to ".join(ends)


def whole_span(values) -> str:
    """"lowest to highest" in whole numbers, or the one number when both print the same."""
    ends = [thousands(min(values)), thousands(max(values))]
    return ends[0] if ends[0] == ends[1] else " to ".join(ends)


def losses_after_a_generation(data: dict, start: str, kind: str, generation: int) -> list[float]:
    return [run["generations"][generation]["validation_loss"] for run in runs_of(data, start, kind)]


def change_in_the_first_generation_after(data: dict, start: str, kind: str) -> float:
    """Mean change of the validation loss from the end of generation 0 to the end of generation 1."""
    before, after = (losses_after_a_generation(data, start, kind, generation) for generation in (0, 1))
    return mean(after) - mean(before)


def generations_after_the_actions(data: dict) -> dict[str, list[dict]]:
    """For every action the search chose in the runs with the new actions: the parameters it added, the
    change of the validation loss over the next generation, and the change in the run without the new
    actions over the same generation (same start and seed)."""
    found: dict[str, list[dict]] = {kind: [] for kind in ACTION_NAMES}
    for start in STARTS:
        for seed in SEEDS:
            rows, reference = (run_of(data, start, kind, seed)["generations"] for kind in (WITH, WITHOUT))
            for generation in range(len(rows) - 1):
                found[rows[generation]["kind"]].append({
                    "added": rows[generation + 1]["parameters"] - rows[generation]["parameters"],
                    "change": rows[generation + 1]["validation_loss"] - rows[generation]["validation_loss"],
                    "reference": reference[generation + 1]["validation_loss"] - reference[generation]["validation_loss"]})
    return found


def difference_after_each_generation(data: dict, start: str, seed: int) -> list[float]:
    """After every generation of one pair: the validation loss with the new actions minus without them."""
    with_new, without = (run_of(data, start, kind, seed)["generations"] for kind in (WITH, WITHOUT))
    return [new["validation_loss"] - old["validation_loss"] for new, old in zip(with_new, without)]


def new_step_effects(data: dict) -> list[dict]:
    """Every new action that the search added: its start, seed, kind and generation, whether it was the first
    step of its kind in its run, and how much the difference between the two runs of its pair changed in
    the generation after it (below zero: the run with the new actions gained more than its pair)."""
    effects = []
    for start in STARTS:
        for seed in SEEDS:
            difference = difference_after_each_generation(data, start, seed)
            chosen = chosen_kinds(run_of(data, start, WITH, seed))
            for generation, kind in enumerate(chosen):
                if kind in NEW_STEPS:
                    effects.append({"start": start, "seed": seed, "kind": kind, "generation": generation,
                                    "first": kind not in chosen[:generation],
                                    "change": difference[generation + 1] - difference[generation]})
    return effects


def effects_of(effects: list[dict], kind: str, first: bool) -> list[float]:
    """The changes of *effects* for one kind of step: of the first step of each run, or of the later ones."""
    return [one["change"] for one in effects if one["kind"] == kind and one["first"] == first]


def difference_made_after(data: dict, start: str) -> dict[str, float]:
    """The final difference between the two kinds of runs of *start* (mean of the seeds), split by the kind
    of action that the run with the new actions had just taken: for every generation, how much the
    difference of the pair changed in it. The parts add up to the final difference."""
    made = {kind: 0.0 for kind in ACTION_NAMES}
    for seed in SEEDS:
        difference = difference_after_each_generation(data, start, seed)
        for generation, kind in enumerate(chosen_kinds(run_of(data, start, WITH, seed))):
            made[kind] += (difference[generation + 1] - difference[generation]) / len(SEEDS)
    return made


def epoch_changes(data: dict) -> tuple[float, float]:
    """Over all runs, the mean change of the validation loss in the last epoch of a generation, and in the
    first epoch after an action (against the last epoch before it)."""
    length = data["epochs_per_generation"]
    last, first = [], []
    for run in data["runs"].values():
        losses = run["validation_loss"]
        for end in range(length, len(losses) + 1, length):
            last.append(losses[end - 1] - losses[end - 2])
            if end < len(losses):
                first.append(losses[end] - losses[end - 1])
    return mean(last), mean(first)


def check_claims(data: dict) -> None:
    """The words "every", "never", "always" and "same" of the report, checked against the runs."""
    assert data["status"] == "complete" and data["done"] == data["total"] == len(data["runs"]) == 18
    for start in STARTS:
        for seed in SEEDS:
            without, with_new = run_of(data, start, WITHOUT, seed), run_of(data, start, WITH, seed)
            assert new_steps_chosen(without) == 0
            # until the first search the two runs of a pair are the same training
            assert without["generations"][0]["validation_loss"] == with_new["generations"][0]["validation_loss"]
            # a run ended lower exactly when its search chose a new action
            assert (final_difference(data, start, seed) < 0) == (new_steps_chosen(with_new) > 0)
            first_new = next((kind for kind in chosen_kinds(with_new) if kind in NEW_STEPS), None)
            assert first_new in (ATTENTION, None), "the feed-forward action never came before the attention action"
            for run in (without, with_new):
                assert all(search["chosen_place"] <= FINALISTS for search in run["searches"])
            # the rule for "token vector made wider" agrees with the widths the searches recorded
            widths = [search["token_vector"] for search in with_new["searches"]]
            for generation, (before, after) in enumerate(zip(widths, widths[1:])):
                assert (after > before) == (with_new["generations"][generation]["kind"] == TOKEN_VECTOR)
    missed = [(start, seed) for start in STARTS for seed in SEEDS if new_steps_chosen(run_of(data, start, WITH, seed)) == 0]
    assert missed == [(CONVOLUTION_4, 2)]
    assert abs(final_difference(data, CONVOLUTION_4, 2)) < data["smallest_difference_that_counts"]
    for start in (ONE_TOKEN, CONVOLUTION_32):  # the attention action at the first search, first of all candidates
        for run in runs_of(data, start, WITH):
            assert chosen_kinds(run)[0] == ATTENTION and run["searches"][0][ATTENTION]["place"] == 1
        assert all(chosen_kinds(run)[0] == OTHER for run in runs_of(data, start, WITHOUT))
    assert all(TOKEN_VECTOR not in chosen_kinds(run) for kind in KINDS for run in runs_of(data, CONVOLUTION_32, kind))
    assert all(TOKEN_VECTOR not in chosen_kinds(run) and BLOCK_COPY not in chosen_kinds(run) for run in runs_of(data, ONE_TOKEN, WITHOUT))
    assert data["helps_by_the_rule"] == {ONE_TOKEN: True, CONVOLUTION_4: False, CONVOLUTION_32: True}
    assert data["helps_from_every_start"] is False
    for start in STARTS:  # the test loss agrees with the validation loss in every pair
        for seed in SEEDS:
            test = run_of(data, start, WITH, seed)["final_test_loss"] - run_of(data, start, WITHOUT, seed)["final_test_loss"]
            assert (test < 0) == (final_difference(data, start, seed) < 0)
    effects = new_step_effects(data)
    for step in NEW_STEPS:  # one first step of each kind in each of the 8 runs that took the new actions
        assert len(effects_of(effects, step, first=True)) == 8
    assert all(change < 0 for change in effects_of(effects, FEED_FORWARD, first=True))
    behind = [one for one in effects if one["kind"] == ATTENTION and one["first"] and one["change"] >= 0]
    assert [(one["start"], one["seed"]) for one in behind] == [(CONVOLUTION_4, 3)]
    # that attention action took the place of a widening of the token vector, which came one search later
    generation = behind[0]["generation"]
    assert chosen_kinds(run_of(data, CONVOLUTION_4, WITHOUT, 3))[generation] == TOKEN_VECTOR
    assert chosen_kinds(run_of(data, CONVOLUTION_4, WITH, 3))[generation + 1] == TOKEN_VECTOR
    for start in STARTS:  # the parts of the final difference add up to it
        assert abs(sum(difference_made_after(data, start).values()) - mean(final_differences(data, [start]))) < 1e-9
    for start in STARTS:  # the verdicts the experiment wrote follow from the rule
        differences = final_differences(data, [start])
        by_the_rule = mean(differences) <= -data["smallest_difference_that_counts"] and all(one < 0 for one in differences)
        assert by_the_rule == data["helps_by_the_rule"][start]


# ---------------------------------------------------------------- charts

def save(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def tint(color: str, strength: float) -> tuple:
    """*color* mixed with white: 1 is the color itself, 0 is white."""
    return tuple(1 - strength * (1 - part) for part in to_rgb(color))


def mark_generations(axes, data: dict) -> None:
    """Ticks and gray lines at every generation boundary of *axes*, the generation numbers above each."""
    length, generations = data["epochs_per_generation"], data["generations"]
    total = length * generations
    for axis in axes:
        axis.set_xlim(0, total)
        axis.xaxis.set_major_locator(MultipleLocator(2 * length))
        axis.xaxis.set_minor_locator(MultipleLocator(length))
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.5)
        for boundary in range(length, total, length):
            axis.axvline(boundary + .5, color=LINE, lw=.8, zorder=0)
        top = axis.secondary_xaxis("top")
        top.set_xticks([length * (generation + .5) for generation in range(generations)], [str(generation) for generation in range(generations)])
        top.tick_params(length=0, labelsize=7, colors=MUTED)
        top.set_xlabel("Generation", fontsize=8, color=MUTED)


def chart_regression(regression: dict) -> None:
    """The CIFAR-10 runs on this branch and before it: validation accuracy (left) and parameters (right) per epoch."""
    fig, (accuracy_axis, size_axis) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"wspace": .2})
    for code, color in REGRESSION_COLOR.items():
        for seed in SEEDS:
            run = regression["seeds"][str(seed)][code]
            accuracy = run["validation_accuracy"]
            smooth = [100 * statistics.fmean(accuracy[max(0, end - REGRESSION_LAST_EPOCHS):end]) for end in range(1, len(accuracy) + 1)]
            epochs = range(1, len(accuracy) + 1)
            accuracy_axis.plot(epochs, smooth, color=color, lw=1.6, ls=SEED_LINE[seed])
            size_axis.plot(epochs, run["parameters"], color=color, lw=1.6, ls=SEED_LINE[seed])
    mark_generations((accuracy_axis, size_axis), regression)
    size_axis.set_yscale("log")
    accuracy_axis.set_ylabel(f"Validation accuracy, mean of {REGRESSION_LAST_EPOCHS} epochs (%)")
    size_axis.set_ylabel("Parameters (log scale)")
    for axis in (accuracy_axis, size_axis):
        axis.set_xlabel(f"Epoch ({regression['epochs_per_generation']} per generation)")
    handles = [plt.Line2D([], [], color=color, lw=1.8) for color in REGRESSION_COLOR.values()]
    handles += [plt.Line2D([], [], color=INK, lw=1.4, ls=SEED_LINE[seed]) for seed in SEEDS]
    labels = [REGRESSION_NAMES[code] for code in REGRESSION_COLOR] + [f"seed {seed}" for seed in SEEDS]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, -.03), ncol=5, fontsize=8.2)
    save(fig, REGRESSION_CHART)


def label_bar(axis, x: float, height: float, text: str) -> None:
    axis.text(x, height, text, ha="center", va="bottom", fontsize=8.5, color=INK)


def spread_apart(values: list[float], gap: float) -> list[float]:
    """*values* moved apart, in their order, so that neighbours are at least *gap* apart and the middle stays."""
    order = sorted(range(len(values)), key=values.__getitem__)
    placed = [values[index] for index in order]
    for position in range(1, len(placed)):
        placed[position] = max(placed[position], placed[position - 1] + gap)
    shift = (sum(values) - sum(placed)) / len(placed)
    result = [0.0] * len(values)
    for index, value in zip(order, placed):
        result[index] = value + shift
    return result


def chart_final_loss(data: dict) -> None:
    """Mean final validation loss of each start and kind of run, one dot per seed. A short line from every
    dot of a run with the new actions ends in the number of new actions that the run took."""
    fig, axis = plt.subplots(figsize=(10, 5))
    seed_offsets = dict(zip(SEEDS, (-.11, 0, .11)))
    spacing = 1.5
    for group, start in enumerate(STARTS):
        center = spacing * group
        for side, kind in ((-.25, WITHOUT), (.25, WITH)):
            runs = runs_of(data, start, kind)
            losses = [run["final_validation_loss"] for run in runs]
            x = center + side
            axis.bar(x, mean(losses), width=.46, color=tint(KIND_COLOR[kind], .85), edgecolor=KIND_COLOR[kind], lw=1.2)
            axis.scatter([x + seed_offsets[seed] for seed in SEEDS], losses, s=16, color=INK, zorder=3)
            axis.text(x, .08, f"mean {mean(losses):.2f}\n{mean(run['parameters'] for run in runs) / 1000:.0f}k param.",
                      ha="center", va="bottom", fontsize=7.5, color=INK)
            if kind == WITHOUT:
                continue
            for seed, run, loss, label_at in zip(SEEDS, runs, losses, spread_apart(losses, .13)):
                axis.annotate(str(new_steps_chosen(run)), (x + seed_offsets[seed], loss), xytext=(center + .62, label_at),
                              ha="left", va="center", fontsize=9, color=INK, weight="bold",
                              arrowprops={"arrowstyle": "-", "color": INK, "lw": .8, "shrinkA": 1, "shrinkB": 2})
    axis.set_xticks([spacing * group for group in range(len(STARTS))], list(STARTS.values()), fontsize=9, color=INK)
    axis.tick_params(axis="x", length=0)
    axis.set_xlim(-.6, spacing * (len(STARTS) - 1) + .85)
    axis.grid(True, axis="y", alpha=.5)
    axis.set_axisbelow(True)
    axis.set_ylim(0, 4.4)
    axis.set_ylabel("Validation loss after the last epoch (lower is better)")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=tint(KIND_COLOR[kind], .85), edgecolor=KIND_COLOR[kind]) for kind in KINDS]
    handles.append(plt.Line2D([], [], marker="o", ls="", color=INK, markersize=4))
    handles.append(plt.Line2D([], [], color=INK, lw=.8))
    labels = [f"{KINDS[WITHOUT]} (mean)", f"{KINDS[WITH]} (mean)", "one seed",
              "number at the end of the line: how many new actions\n(attention + feed-forward actions) the run took"]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .02), ncol=2, fontsize=8.5)
    save(fig, FINAL_CHART)


def mean_point(data: dict, start: str, kind: str, measure: str) -> tuple[float, float]:
    """(mean final parameters in thousands, mean final *measure*) of one start and kind of run."""
    runs = runs_of(data, start, kind)
    return mean(run["parameters"] / 1000 for run in runs), mean(run[measure] for run in runs)


def line_through_the_runs_with_the_new_actions(data: dict, measure: str) -> tuple[float, float]:
    """Slope and intercept of the least-squares line through the means of the three starts with the new actions."""
    points = [mean_point(data, start, WITH, measure) for start in STARTS]
    slope, intercept = np.polyfit([x for x, _ in points], [y for _, y in points], 1)
    return float(slope), float(intercept)


# One color per start network and kind of run in SIZE_CHART.
GROUP_COLOR = {
    (ONE_TOKEN, WITHOUT): "#1f77b4", (ONE_TOKEN, WITH): "#d62728",
    (CONVOLUTION_4, WITHOUT): "#9467bd", (CONVOLUTION_4, WITH): "#8c564b",
    (CONVOLUTION_32, WITHOUT): "#ff7f0e", (CONVOLUTION_32, WITH): "#2ca02c",
}


def chart_results_against_size(data: dict, groups: dict[str, tuple[str, list[tuple[str, str]]]], name: str) -> None:
    """Final validation loss (left) and next-token accuracy (right) against the final number of parameters.
    *groups* maps a name to its color and the (start, kind of run) pairs it holds: a dot for every run of
    the group and a diamond for the mean of all of them."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"wspace": .25})
    measures = (("final_validation_loss", "Validation loss after the last epoch\n(lower is better)"),
                ("final_validation_accuracy", "Next-token accuracy on the validation set\n(higher is better)"))
    for axis, (measure, label) in zip(axes, measures):
        for color, members in groups.values():
            runs = [run for start, kind in members for run in runs_of(data, start, kind)]
            sizes = [run["parameters"] / 1000 for run in runs]
            values = [run[measure] for run in runs]
            axis.scatter(sizes, values, s=30, color=color, alpha=.55, linewidth=0, zorder=2)
            axis.scatter(mean(sizes), mean(values), s=90, marker="D", color=color, edgecolor=INK, lw=1, zorder=3)
        axis.set_xlabel("Parameters after the last generation (thousands)")
        axis.set_ylabel(label)
        axis.set_xlim(0, 115)
        axis.grid(True, alpha=.5)
        axis.set_axisbelow(True)
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=8, color=color) for color, _ in groups.values()]
    labels = list(groups)
    handles += [plt.Line2D([], [], marker="o", ls="", markersize=5, color=MUTED, alpha=.55),
                plt.Line2D([], [], marker="D", ls="", markersize=7, color="white", markeredgecolor=INK)]
    labels += ["one run", "mean of all runs of the group"]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .02), ncol=3, fontsize=8.3)
    save(fig, name)


def chart_candidates_by_generation(data: dict) -> None:
    """One panel per start network: how many candidate actions each search generated from the network it
    started from (the root of the search tree), search by search, for every run."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True, gridspec_kw={"wspace": .08})
    for axis, (start, name) in zip(axes, STARTS.items()):
        for kind in KINDS:
            for seed in SEEDS:
                candidates = [search["candidates"] for search in run_of(data, start, kind, seed)["searches"]]
                axis.plot(range(len(candidates)), candidates, color=KIND_COLOR[kind], lw=1.4, ls=SEED_LINE[seed], marker="o", markersize=3)
        axis.set_title(name, fontsize=9.5, color=INK)
        axis.set_xlabel("Search after generation")
        axis.set_xticks(range(data["generations"] - 1))
        axis.grid(True, alpha=.5)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Candidate actions generated\nfrom the root of the search")
    handles = [plt.Line2D([], [], color=KIND_COLOR[kind], lw=1.8) for kind in KINDS]
    handles += [plt.Line2D([], [], color=MUTED, lw=1.4, ls=SEED_LINE[seed]) for seed in SEEDS]
    labels = [KINDS[kind] for kind in KINDS] + [f"seed {seed}" for seed in SEEDS]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, -.04), ncol=5, fontsize=8.5)
    save(fig, CANDIDATES_BY_GENERATION_CHART)


def chart_training(data: dict) -> None:
    """One panel per start: the validation loss per epoch of its six runs, a mark where a new action came."""
    length = data["epochs_per_generation"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), gridspec_kw={"wspace": .22})
    for axis, (start, name) in zip(axes, STARTS.items()):
        for seed in SEEDS:
            for kind in KINDS:
                losses = run_of(data, start, kind, seed)["validation_loss"]
                axis.plot(range(1, len(losses) + 1), losses, color=KIND_COLOR[kind], lw=1.3, ls=SEED_LINE[seed])
            losses = run_of(data, start, WITH, seed)["validation_loss"]
            for generation, kind in enumerate(chosen_kinds(run_of(data, start, WITH, seed))):
                if kind in NEW_STEPS:
                    end = length * (generation + 1)
                    axis.scatter(end + .5, losses[end], marker=STEP_MARKER[kind], s=34, zorder=4, linewidth=1,
                                 facecolor=INK if kind == ATTENTION else "white", edgecolor=INK)
        axis.set_title(name, fontsize=9.5, color=INK, pad=24)
        axis.set_xlabel(f"Epoch ({length} per generation)")
    mark_generations(axes, data)
    axes[0].set_ylabel("Validation loss (lower is better)")
    handles = [plt.Line2D([], [], color=BLUE, lw=1.8), plt.Line2D([], [], color=ORANGE, lw=1.8)]
    handles += [plt.Line2D([], [], marker=STEP_MARKER[kind], ls="", markersize=6, markeredgecolor=INK,
                           color=INK if kind == ATTENTION else "white") for kind in NEW_STEPS]
    handles += [plt.Line2D([], [], color=MUTED, lw=1.4, ls=SEED_LINE[seed]) for seed in SEEDS]
    labels = [KINDS[WITHOUT], KINDS[WITH]] + [f"{name} added" for name in NEW_STEPS.values()] + [f"seed {seed}" for seed in SEEDS]
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, -.03), ncol=7, fontsize=8.2)
    save(fig, TRAINING_CHART)


# The action types of ACTION_TYPES_CHART, top to bottom: the class of the action in history.json, and for
# Add neurons whether it widened the token vector. The new actions come first.
ACTION_TYPES = {
    ("AddResAttentionLayer", None): "Attention action",
    ("AddResFeedForwardLayer", None): "Feed-forward action",
    ("AddNeurons", True): "Add neurons: token vector",
    ("AddNeurons", False): "Add neurons: inner layer",
    ("AddResLinearLayer", None): "Residual linear layer",
    ("AddSeqLinearLayer", None): "Linear layer in the path",
    ("ResidualBlockAction", None): "Copy of a block",
    ("WidenConv", None): "Wider convolution",
}
NEW_ACTION_TYPES = 2  # the first two of ACTION_TYPES


def action_type(row: dict) -> tuple[str, bool | None]:
    name = row["action"].split()[0]
    return name, (row["kind"] == TOKEN_VECTOR) if name == "AddNeurons" else None


def loss_changes_by_action_type(data: dict) -> dict[tuple, list[dict]]:
    """Every action of all 18 runs, by ACTION_TYPES: the kind of run and the fall of the training loss and of
    the validation loss from the end of the generation before the action to the end of the generation after it."""
    length = data["epochs_per_generation"]
    found = {key: [] for key in ACTION_TYPES}
    for run in data["runs"].values():
        rows = run["generations"]
        for generation in range(len(rows) - 1):
            end, next_end = length * (generation + 1) - 1, length * (generation + 2) - 1
            found[action_type(rows[generation])].append({
                "kind": run["actions"],
                "training": run["train_loss"][end] - run["train_loss"][next_end],
                "validation": rows[generation]["validation_loss"] - rows[generation + 1]["validation_loss"]})
    return found


def chart_loss_change_by_action_type(data: dict) -> None:
    """One row per action type: the mean fall of the training and of the validation loss over the next
    generation (bars) and every single action (dots)."""
    found = loss_changes_by_action_type(data)
    bar_color = {"training": "#d9d7d0", "validation": tint_of(PURPLE, .35)}
    dot_color = {"training": MUTED, "validation": PURPLE}
    names = {"training": "Training loss", "validation": "Validation loss"}
    fig, axis = plt.subplots(figsize=(9.6, 6.2))
    random = np.random.default_rng(0)
    for row, applied in enumerate(found.values()):
        for offset, measure in zip((-.19, .19), names):
            falls = [one[measure] for one in applied]
            axis.barh(row + offset, mean(falls), height=.36, color=bar_color[measure])
            axis.scatter(falls, row + offset + random.uniform(-.11, .11, len(falls)), s=12, zorder=3, linewidth=0, color=dot_color[measure])
    axis.axhline(NEW_ACTION_TYPES - .5, color=INK, lw=.8, ls=(0, (4, 3)))
    axis.text(.51, NEW_ACTION_TYPES - .58, "new actions \u2191", ha="right", va="bottom", fontsize=8, color=INK)
    axis.text(.2, NEW_ACTION_TYPES - .42, "actions growingnn already had \u2193", ha="right", va="top", fontsize=8, color=INK)
    axis.axvline(0, color=INK, lw=1)
    axis.set_yticks(range(len(found)), [f"{name}  ({len(applied)})" for name, applied in zip(ACTION_TYPES.values(), found.values())], fontsize=9, color=INK)
    for label in axis.get_yticklabels()[:NEW_ACTION_TYPES]:
        label.set_fontweight("bold")
    axis.invert_yaxis()
    axis.set_xlim(-.03, .52)
    axis.set_xlabel("Fall of the loss over the next generation (higher is better)")
    axis.set_title("Training- and validation-loss change by action type", fontsize=10.5, color=INK)
    axis.grid(True, axis="x", alpha=.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(True)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=bar_color[measure]) for measure in names]
    handles += [plt.Line2D([], [], marker="o", ls="", markersize=4.5, color=dot_color[measure]) for measure in names]
    labels = [f"{name}, mean" for name in names.values()] + [f"{name}, one action" for name in names.values()]
    axis.legend(handles, labels, loc="lower right", fontsize=8, frameon=True, framealpha=.95, ncol=2)
    save(fig, ACTION_TYPES_CHART)


# ---------------------------------------------------------------- networks made and drawn by growingnn

def module_names(captured) -> set[str]:
    return {node.name for node in captured.gm.graph.nodes if node.op == "call_module"}


def network_after(captured, action_class: str):
    """A copy of *captured* after the last candidate of *action_class* (a class name) that growingnn offers,
    the one nearest the output, and the layers that action added."""
    after = copy.deepcopy(captured)
    candidates = [action for action in gnn.list_candidate_actions(after, experiment_020.ACTIONS[WITH])
                  if type(action).__name__ == action_class]
    candidates[-1].execute(after)
    return after, module_names(after) - module_names(captured)


def chart_growingnn_example() -> None:
    """The one-token start network, after an attention action and then after a feed-forward action, each
    drawn by gnn.draw_architecture, side by side at the same scale."""
    start = gnn.capture_model(experiment_020.STARTS[ONE_TOKEN].build(), (1, experiment_020.SEQUENCE_LENGTH), torch.long)
    with_attention, attention_layers = network_after(start, "AddResAttentionLayer")
    with_both, feed_forward_layers = network_after(with_attention, "AddResFeedForwardLayer")
    colors = {**{name: LAYER_FILL[ATTENTION] for name in attention_layers}, **{name: LAYER_FILL[FEED_FORWARD] for name in feed_forward_layers}}
    panels = {"start network": start, "after an attention action": with_attention, "then after a feed-forward action": with_both}
    with tempfile.TemporaryDirectory() as folder:
        images = {title: plt.imread(gnn.draw_architecture(network, Path(folder) / f"network_{index}.png", colors=colors))
                  for index, (title, network) in enumerate(panels.items())}
    tallest = max(image.shape[0] for image in images.values())
    widths = [image.shape[1] + 40 for image in images.values()]
    inches_per_pixel = 1 / 150
    fig, axes = plt.subplots(1, 3, figsize=(sum(widths) * inches_per_pixel, tallest * inches_per_pixel + .5),
                             gridspec_kw={"wspace": 0, "width_ratios": widths})
    for axis, (title, image), width in zip(axes, images.items(), widths):
        axis.imshow(image, extent=(0, image.shape[1], image.shape[0], 0))
        axis.set_xlim(-20, width - 20)
        axis.set_ylim(tallest, 0)
        axis.set_title(title, fontsize=13, color=INK)
        axis.axis("off")
    save(fig, GROWINGNN_EXAMPLE_CHART)


def draw_box(axis, center: tuple[float, float], size: tuple[float, float], text: str, new_layer: bool) -> None:
    """A box of STEPS_CHART: a new layer with weights (orange) or an operation without weights (gray)."""
    color = ORANGE if new_layer else MUTED
    corner = (center[0] - size[0] / 2, center[1] - size[1] / 2)
    axis.add_patch(plt.Rectangle(corner, *size, facecolor=tint(ORANGE, .16) if new_layer else "#f4f3ef", edgecolor=color, lw=1.4, zorder=2))
    axis.text(*center, text, ha="center", va="center", fontsize=8.5, color=INK, zorder=3, linespacing=1.35)


def draw_path(axis, points: list[tuple[float, float]]) -> None:
    """A line through *points* that ends in an arrow."""
    xs, ys = zip(*points[:-1])
    axis.plot(xs, ys, color=MUTED, lw=1.3, zorder=1, solid_capstyle="round")
    axis.annotate("", xy=points[-1], xytext=points[-2], arrowprops={"arrowstyle": "-|>", "color": MUTED, "lw": 1.3, "shrinkA": 0, "shrinkB": 0}, zorder=1)


def draw_sum(axis, center: tuple[float, float]) -> None:
    """The sum that ends a step, with what leaves it."""
    axis.add_patch(plt.Circle(center, .32, facecolor="white", edgecolor=MUTED, lw=1.4, zorder=2))
    axis.text(*center, "+", ha="center", va="center", fontsize=13, color=INK, zorder=3)
    draw_path(axis, [(center[0] + .32, center[1]), (center[0] + 1.3, center[1])])
    axis.text(center[0] + .85, center[1] - .3, "x + branch", ha="center", va="top", fontsize=8.5, color=INK)


def draw_step_frame(axis, title: str, sum_at: float, lowest: float) -> None:
    """What both panels of STEPS_CHART share: the title, the token vectors on the left and the path that
    carries them past the step to the sum."""
    axis.set_title(title, fontsize=10, color=INK, loc="left", weight="bold")
    draw_box(axis, (1.5, 2.0), (2.7, 1.1), "token vectors x\none for each token", new_layer=False)
    draw_path(axis, [(1.5, 2.55), (1.5, 4.2), (sum_at, 4.2), (sum_at, 2.32)])
    axis.text((1.5 + sum_at) / 2, 4.3, "x goes on unchanged", ha="center", va="bottom", fontsize=8, color=MUTED)
    axis.set_xlim(0, 19.2)
    axis.set_ylim(lowest, 4.8)
    axis.set_aspect("equal")
    axis.axis("off")


def chart_two_new_steps() -> None:
    """How the attention action and the feed-forward action are built."""
    lowest = (-.75, 1.2)  # the attention action has a path below its boxes
    fig, (attention, feed_forward) = plt.subplots(2, 1, figsize=(9.4, 5.9), height_ratios=[4.8 - bottom for bottom in lowest],
                                                  gridspec_kw={"hspace": .14, "left": .01, "right": .99, "top": .95, "bottom": .1})
    draw_step_frame(attention, "Attention action", sum_at=17.4, lowest=lowest[0])
    draw_box(attention, (5.05, 2.95), (3.1, 1.1), f"query layer, {HEAD_WIDTH} wide\nstarts at zero", new_layer=True)
    draw_box(attention, (5.05, 1.05), (3.1, 1.1), f"key layer\n{HEAD_WIDTH} wide", new_layer=True)
    draw_box(attention, (9.15, 2.0), (3.8, 1.6), "weights:\nhow much a token reads\nitself and earlier tokens", new_layer=False)
    draw_box(attention, (12.8, 2.0), (2.6, 1.1), "weighted average\nof token vectors", new_layer=False)
    draw_box(attention, (15.6, 2.0), (2.3, 1.1), "output layer\nstarts at zero", new_layer=True)
    for row in (2.95, 1.05):
        draw_path(attention, [(2.85, 2.0), (3.15, 2.0), (3.15, row), (3.5, row)])
        draw_path(attention, [(6.6, row), (6.9, row), (6.9, 2.0 + (row - 2.0) * .45), (7.25, 2.0 + (row - 2.0) * .45)])
    draw_path(attention, [(11.05, 2.0), (11.5, 2.0)])
    draw_path(attention, [(1.5, 1.45), (1.5, -.15), (12.8, -.15), (12.8, 1.45)])
    attention.text(7.2, -.26, "the token vectors that are averaged", ha="center", va="top", fontsize=8, color=MUTED)
    draw_path(attention, [(14.1, 2.0), (14.45, 2.0)])
    draw_path(attention, [(16.75, 2.0), (17.08, 2.0)])
    draw_sum(attention, (17.4, 2.0))

    draw_step_frame(feed_forward, "Feed-forward action", sum_at=13.5, lowest=lowest[1])
    draw_box(feed_forward, (5.2, 2.0), (3.4, 1.1), f"inner layer\n{FEED_FORWARD_RATIO} times as wide as x", new_layer=True)
    draw_box(feed_forward, (8.75, 2.0), (1.9, 1.1), "SiLU\nactivation", new_layer=False)
    draw_box(feed_forward, (11.55, 2.0), (2.3, 1.1), "output layer\nstarts at zero", new_layer=True)
    draw_path(feed_forward, [(2.85, 2.0), (3.5, 2.0)])
    draw_path(feed_forward, [(6.9, 2.0), (7.8, 2.0)])
    draw_path(feed_forward, [(9.7, 2.0), (10.4, 2.0)])
    draw_path(feed_forward, [(12.7, 2.0), (13.18, 2.0)])
    draw_sum(feed_forward, (13.5, 2.0))
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=tint(ORANGE, .16), edgecolor=ORANGE, lw=1.4),
               plt.Rectangle((0, 0), 1, 1, facecolor="#f4f3ef", edgecolor=MUTED, lw=1.4)]
    fig.legend(handles, ["new layer with weights", "operation without weights"], loc="upper center", bbox_to_anchor=(.5, .09), ncol=2, fontsize=8.5)
    save(fig, STEPS_CHART)


# ---------------------------------------------------------------- tables

def runs_table(data: dict) -> str:
    rows = ["| Start network | What it is | Parameters |", "| --- | --- | ---: |"]
    descriptions = {
        ONE_TOKEN: "token vector 4 wide, a norm and the output layer; it reads only the current token",
        CONVOLUTION_4: "token vector 4 wide, one convolution over 3 tokens and one feed-forward action (the start of Experiment 018)",
        CONVOLUTION_32: "the same network with a token vector 32 wide",
    }
    for start, name in STARTS.items():
        rows.append(f"| **{name}** | {descriptions[start]} | {thousands(run_of(data, start, WITHOUT, 1)['generations'][0]['parameters'])} |")
    return "\n".join(rows)


def results_table(data: dict) -> str:
    rows = ["| Start network | Loss without | Loss with | Seed 1 | Seed 2 | Seed 3 | Parameters without | Parameters with | Helps by the rule |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for start, name in STARTS.items():
        without, with_new = runs_of(data, start, WITHOUT), runs_of(data, start, WITH)
        differences = " | ".join(f"{-final_difference(data, start, seed):+.3f}" for seed in SEEDS)
        rows.append(f"| **{name}** | {mean(run['final_validation_loss'] for run in without):.3f} "
                    f"| {mean(run['final_validation_loss'] for run in with_new):.3f} | {differences} "
                    f"| {thousands(mean(run['parameters'] for run in without))} | {thousands(mean(run['parameters'] for run in with_new))} "
                    f"| {'**yes**' if data['helps_by_the_rule'][start] else '**no**'} |")
    return "\n".join(rows)


def regression_table(regression: dict) -> str:
    """One row per seed of the CIFAR-10 regression, this branch next to the code before it."""
    rows = ["| Seed | Validation before | Validation on this branch | Difference | Test before | Test on this branch | Parameters before | Parameters on this branch |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    before, after = (regression_accuracy(regression, code) for code in (MAIN, BRANCH))
    test = {code: [regression["seeds"][str(seed)][code]["test_accuracy"] for seed in SEEDS] for code in REGRESSION_NAMES}
    size = {code: [regression["seeds"][str(seed)][code]["parameters"][-1] for seed in SEEDS] for code in REGRESSION_NAMES}
    columns = [before, after, test[MAIN], test[BRANCH], size[MAIN], size[BRANCH]]
    for name, row in [*zip(map(str, SEEDS), zip(*columns)), ("**Mean**", [mean(column) for column in columns])]:
        rows.append(f"| {name} | {row[0]:.1%} | {row[1]:.1%} | {100 * (row[1] - row[0]):+.1f} | {row[2]:.1%} | {row[3]:.1%} "
                    f"| {thousands(row[4])} | {thousands(row[5])} |")
    return "\n".join(rows)


def merge_table(data: dict) -> str:
    """One row per change that merging the branch brings, with what the experiment measured for it."""
    effects = new_step_effects(data)
    differences = final_differences(data, STARTS)
    lower = [difference for difference in differences if difference < 0]
    first = {step: effects_of(effects, step, first=True) for step in NEW_STEPS}
    attention_gains = [change for change in first[ATTENTION] if change < 0]
    net = {step: -mean(one["change"] for one in effects if one["kind"] == step) for step in NEW_STEPS}
    rows = ["| Change on the branch | What it did to the results | Merge to main? |", "| --- | --- | --- |"]
    rows.append(f"| **Attention action** as an action, off by default (`gnn.Actions(attention=True)` turns it on) "
                f"| taken in 8 of 9 runs, always as the first new action; the next generation gained {net[ATTENTION]:.3f} more than its pair on average; "
                f"the first one of a run {gain_span(attention_gains)} in {len(attention_gains)} of {len(first[ATTENTION])} runs | **yes**, as an option |")
    rows.append(f"| **Feed-forward action** as an action, off by default (`gnn.Actions(feed_forward=True)`) "
                f"| taken in 8 of 9 runs, always after an attention action; {net[FEED_FORWARD]:.3f} more than its pair on average; "
                f"the first one of a run {gain_span(first[FEED_FORWARD])} in all {len(first[FEED_FORWARD])} runs; never tested without attention | **yes**, as an option |")
    rows.append(f"| **Both actions on by default** | final loss {gain_span(lower)} lower in {len(lower)} of 9 pairs, "
                f"{max(differences):+.3f} in the ninth; the rule asked for every pair | **no**, not yet |")
    rows.append("| Changes to code that every network uses: the actions that change layers skip the query and key of an attention action "
                "| none: a network without an attention action gets the same candidates as before; "
                f"the CIFAR-10 regression passed ({mean(regression_accuracy(data['regression'], BRANCH)):.1%}, at least {data['regression']['lowest_passing_mean']:.1%} was needed) | **yes** |")
    return "\n".join(rows)


def gain_span(changes: list[float]) -> str:
    """"smallest to largest" of the gains in *changes* (a change below zero is a gain)."""
    return span([-change for change in changes])


# ---------------------------------------------------------------- the report

def report(data: dict) -> str:
    smallest = data["smallest_difference_that_counts"]
    convolution_starts = (CONVOLUTION_4, CONVOLUTION_32)
    lower = [difference for difference in final_differences(data, STARTS) if difference < 0]
    convolution_gains = [-difference for difference in final_differences(data, convolution_starts) if difference < 0]
    one_token_gains = [-difference for difference in final_differences(data, [ONE_TOKEN])]
    missed_difference = final_difference(data, CONVOLUTION_4, 2)
    bigger = {start: mean(run["parameters"] for run in runs_of(data, start, WITH)) / mean(run["parameters"] for run in runs_of(data, start, WITHOUT)) - 1
              for start in convolution_starts}
    seed_spread = max(spread_between_seeds(data, start, kind) for start in convolution_starts for kind in KINDS
                      if (start, kind) != (CONVOLUTION_4, WITH))  # there one seed took no new action
    one_token_without, one_token_with = runs_of(data, ONE_TOKEN, WITHOUT), runs_of(data, ONE_TOKEN, WITH)
    found = generations_after_the_actions(data)


    effects = new_step_effects(data)
    net = {step: mean(one["change"] for one in effects if one["kind"] == step) for step in NEW_STEPS}
    after_attention, after_feed_forward = (mean(one["change"] for one in found[step]) for step in NEW_STEPS)
    pace_attention, pace_feed_forward = (mean(one["reference"] for one in found[step]) for step in NEW_STEPS)
    other_old = found[BLOCK_COPY] + found[OTHER]
    first_action = {(start, kind): change_in_the_first_generation_after(data, start, kind) for start in (ONE_TOKEN, CONVOLUTION_32) for kind in KINDS}
    lead_32 = mean_difference_after_each_generation(data, CONVOLUTION_32)
    last_generation_32 = {kind: mean(run["generations"][-2]["validation_loss"] - run["generations"][-1]["validation_loss"]
                                     for run in runs_of(data, CONVOLUTION_32, kind)) for kind in KINDS}
    made_one_token = difference_made_after(data, ONE_TOKEN)
    widenings_before_attention = [chosen_kinds(run)[:first_generation_with(run, ATTENTION)].count(TOKEN_VECTOR)
                                  for run in runs_of(data, CONVOLUTION_4, WITH) if first_generation_with(run, ATTENTION) is not None]
    one_token_level = [run["generations"][generation]["validation_loss"] for run in one_token_without for generation in range(5, data["generations"])]
    attention_at_32 = HEAD_WIDTH * 32 * 2 + 2 * HEAD_WIDTH + 32 * 32 + 32
    feed_forward_at_32 = 2 * FEED_FORWARD_RATIO * 32 * 32 + FEED_FORWARD_RATIO * 32 + 32
    assert {one["added"] for one in found[ATTENTION] + found[FEED_FORWARD]} >= {attention_at_32, feed_forward_at_32}

    missed = run_of(data, CONVOLUTION_4, WITH, 2)
    copies = {kind: sum(chosen_kinds(run).count(BLOCK_COPY) for start in convolution_starts for run in runs_of(data, start, kind)) for kind in KINDS}
    last_candidates = {kind: [run["searches"][-1]["candidates"] for start in convolution_starts for run in runs_of(data, start, kind)] for kind in KINDS}
    size_point = {(start, kind): mean_point(data, start, kind, "final_validation_loss") for start in STARTS for kind in KINDS}
    size_accuracy = {(start, kind): mean_point(data, start, kind, "final_validation_accuracy") for start in STARTS for kind in KINDS}
    slope, intercept = line_through_the_runs_with_the_new_actions(data, "final_validation_loss")
    above_line = [size_point[(start, WITHOUT)][1] - (slope * size_point[(start, WITHOUT)][0] + intercept) for start in convolution_starts]
    assert all(distance > 0 for distance in above_line)
    assert all(abs(size_point[(start, WITH)][1] - (slope * size_point[(start, WITH)][0] + intercept)) < .02 for start in STARTS)
    assert min((point[1], key) for key, point in size_point.items())[1] == (CONVOLUTION_32, WITH)
    assert max((point[1], key) for key, point in size_accuracy.items())[1] == (CONVOLUTION_32, WITH)
    growth = {start: size_point[(start, WITH)][0] * 1000 / run_of(data, start, WITH, 1)["generations"][0]["parameters"] for start in STARTS}
    missed_closest = min(missed["searches"], key=attention_place)
    by_type = loss_changes_by_action_type(data)
    type_fall = {key: mean(one["validation"] for one in applied) for key, applied in by_type.items()}
    type_training_fall = {key: mean(one["training"] for one in applied) for key, applied in by_type.items()}
    new_types, old_types = list(ACTION_TYPES)[:NEW_ACTION_TYPES], list(ACTION_TYPES)[NEW_ACTION_TYPES:]
    widening_type = ("AddNeurons", True)
    other_old_types = [key for key in old_types if key != widening_type]
    assert all(one[measure] > 0 for key in new_types for one in by_type[key] for measure in ("training", "validation"))
    last_widening = max(generation for run in data["runs"].values() for generation, kind in enumerate(chosen_kinds(run)) if kind == TOKEN_VECTOR)

    regression = data["regression"]
    before, after = (regression_accuracy(regression, code) for code in (MAIN, BRANCH))
    limit, allowed = regression["lowest_passing_mean"], mean(before) - regression["lowest_passing_mean"]
    first_seed = regression["seeds"]["1"][BRANCH]["parameters"]
    small_until = 7  # the generation up to which seed 1 on this branch stayed below 6,000 parameters
    small_size = first_seed[small_until * regression["epochs_per_generation"]]
    other_sizes = [regression["seeds"][str(seed)][code]["parameters"][small_until * regression["epochs_per_generation"]]
                   for code in REGRESSION_NAMES for seed in SEEDS if (code, seed) != (BRANCH, 1)]
    assert small_size < 6000 < first_seed[(small_until + 1) * regression["epochs_per_generation"]]

    return f"""# Experiment 020: an attention action and a feed-forward action for language models

## Context

growingnn grows a language model on TinyStories: it trains the network for a while, a search tries many possible changes (actions) for a short time and applies the best one, and this repeats. Until now no action let a token read the tokens before it, and the networks grown this way stayed small and weak ([Experiment 018](/experiments/experiment-018-tinystories-growth-settings)). This branch adds two actions, the **attention action** and the **feed-forward action**. This experiment runs the same growing training without and with them and compares the results.

> [!NOTE] **Result.** With the two new actions growingnn grew better language models in {len(lower)} of 9 pairs of runs. The final validation loss was {span(convolution_gains)} lower from the two convolution starts, at about the same size, and {span(one_token_gains)} lower from the smallest start. In the ninth pair the search never chose a new action and the two runs ended the same.

> [!NOTE] **What to merge.** Both actions are worth merging as options, off by default; merging changes no existing run. They should not be on by default yet: the rule fixed before the runs asked for a gain with every seed from every start, and one pair missed it. The CIFAR-10 regression, which checks that growing image networks did not get worse, passed (section 6).

## 1. The two new actions

Both new actions add a **branch beside the main path** of the network: the branch reads the token vectors at one point, and its result is added back to them. Both start by changing nothing, so right after the action the network computes exactly what it did before and keeps what it has learned. Both are off by default; `gnn.Actions(attention=True, feed_forward=True)` turns them on.

- The **attention action** (`AddResAttentionLayer`) lets every token read all the tokens before it. Until now no action could do that: a token saw only itself, or the few neighbours a convolution covers.
- The **feed-forward action** (`AddResFeedForwardLayer`) adds a wide layer with an activation, which works on every token alone.

![How the attention action and the feed-forward action are built](/assets/experiments/{STEPS_CHART})

> [!CAPTION] Figure 1. What each new action adds. x is the token vectors at one point of the main path of the network, one vector for each token. Orange boxes are new layers with weights, gray boxes are operations without weights. Both branches end in a sum: the token vectors go on unchanged, and the result of the branch is added to them.

**Attention action.** The query layer and the key layer turn every token vector into {HEAD_WIDTH} numbers each. The query of a reading token times the key of a read token gives the weight. A token reads only itself and the tokens before it, because a language model must not see the tokens it has to predict. Query and key are first turned by an angle that grows with the position of their token (rotary positions), so a weight can depend on how far back a token is. Every token gets the weighted average of the token vectors, and the output layer writes it back. The output layer starts at zero, and so does the query layer: at first every token reads the plain average of the tokens so far.

**Feed-forward action.** The inner layer makes the token vector {FEED_FORWARD_RATIO} times as wide, the activation (SiLU) bends it, and the output layer, which starts at zero, brings it back. Every token is handled alone.

**A head stays {HEAD_WIDTH} wide.** No other action widens, removes or attaches a layer to the query and the key. A network gets more attention from more attention actions, not from wider ones.

![The one-token start network before and after the two new actions, drawn by growingnn](/assets/experiments/{GROWINGNN_EXAMPLE_CHART})

> [!CAPTION] Figure 2. The same three networks as growingnn makes and draws them: the one-token start network, the same network after an attention action, and then after a feed-forward action. The actions are taken from `gnn.list_candidate_actions` and applied with `action.execute`; the pictures are drawn with `gnn.draw_architecture`. Orange: layers added by the attention action; green: added by the feed-forward action. "module" is a layer, with the shape of its weight (outputs, inputs); "function" is an operation without weights; `nary_add` is the sum where a branch is added to the token vectors.

## Setup

Each run grows a network for {data['generations']} generations of {data['epochs_per_generation']} epochs; after every generation but the last the search applies one action. A run is done **without the new actions** (the actions growingnn already had: make a layer wider, add a linear layer or a norm, copy a block, widen a convolution) or **with the new actions** (the same plus the two new ones). Both kinds start from three start networks on seeds 1, 2 and 3: 18 runs. The two runs of one start and seed form a **pair**: they are the same training until the first search.

{runs_table(data)}

> [!CAPTION] Table 1. The three start networks, all small for this task. The network describes every token by a few numbers, its **token vector**; its width is how many numbers that is.

| Setting | Value |
| --- | --- |
| Data | all of TinyStories, a 1,024-token tokenizer, windows of 256 tokens |
| Training | {data['generations']} generations of {data['epochs_per_generation']} epochs, 100,000 windows an epoch, batch 128, AdamW, one cosine learning rate from 0.01 to 0.0001 over the run |
| Search | Monte Carlo for 5 minutes (longer until every candidate was tried once); the best {FINALISTS} are measured again and the best of them is applied |
| Score of a candidate | its validation loss after a short training of 78 steps; the size of the network does not count |

> [!CAPTION] Table 2. Settings, the same for every run.

**The rule, fixed before any run:** from one start the new actions help when the runs with them end at least {smallest} lower on average, and lower with every seed. They go on by default only if they help from every start.

## 2. What does each kind of action bring?

![Fall of the training and validation loss after each kind of action](/assets/experiments/{ACTION_TYPES_CHART})

> [!CAPTION] Figure 3. Every action that the search chose in all 18 runs, one row per kind of action, the new actions above the dashed line; in brackets how many times it was chosen. Bars: the mean fall of the loss from the end of the generation before the action to the end of the generation after it; dots: each single action. Training loss is the mean over the last epoch of a generation, validation loss is measured after it.

**Answer: apart from making the token vector wider, the two new actions bring the largest fall of all: {type_fall[new_types[0]]:.3f} of validation loss in the next generation after an attention action and {type_fall[new_types[1]]:.3f} after a feed-forward action. The other old actions bring {span([type_fall[key] for key in other_old_types], digits=3)}.**

- **Making the token vector wider falls most ({type_fall[widening_type]:.3f})**, but it came only in the first {last_widening + 1} searches of a run, while the loss still falls fast anyway, and it adds the most parameters. Compared with its paired run in the same generation, which takes the pace of the moment out, an attention action gained {-net[ATTENTION]:.3f} more than its pair and a feed-forward action {-net[FEED_FORWARD]:.3f}, while the other old actions gained the same as their pair ({-mean(one['change'] for one in other_old):.3f} against {-mean(one['reference'] for one in other_old):.3f}).
- **Training and validation loss fall by the same amount** for every kind of action (for the attention action {type_training_fall[new_types[0]]:.3f} and {type_fall[new_types[0]]:.3f}), so what an action brings is not overfitting.
- **Every single new action lowered the loss**, the training and the validation loss: no dot of the two top rows is left of zero.
- **The cleanest case is the first search**, where both networks of a pair are still the same. From the 32-wide start the loss fell by {-first_action[(CONVOLUTION_32, WITH)]:.2f} in the next generation after the attention action, and by {-first_action[(CONVOLUTION_32, WITHOUT)]:.2f} after the old action that the other run chose; from the one-token start {-first_action[(ONE_TOKEN, WITH)]:.2f} against {-first_action[(ONE_TOKEN, WITHOUT)]:.2f}.
- **The new actions are cheap:** at a token vector 32 wide an attention action adds {thousands(attention_at_32)} parameters and a feed-forward action {thousands(feed_forward_at_32)}; making the token vector wider adds {whole_span([one['added'] for one in found[TOKEN_VECTOR]])}.
- **Neither action was tested alone:** the search always took the attention action first, so every feed-forward action came after one.

## 3. Do the networks end better with the new actions?

![Final validation loss without and with the new actions](/assets/experiments/{FINAL_CHART})

> [!CAPTION] Figure 4. Validation loss after the last epoch: the mean of three seeds (bars) and each seed (dots), with the mean and the mean size of the networks at the bottom of each bar. From each dot of a run with the new actions a line leads to the number of new actions (attention and feed-forward actions) that the search took in that run.

**Answer: yes, in {len(lower)} of 9 pairs.**

- **Convolution starts:** {span(convolution_gains)} lower, at about the same size ({bigger[CONVOLUTION_4]:.0%} and {bigger[CONVOLUTION_32]:.0%} more parameters). Seeds of the same kind differ by at most {seed_spread:.2f}, so the gain is several times the noise.
- **One-token start:** {span(one_token_gains)} lower. Without the new actions these networks stayed at {whole_span([run['parameters'] for run in one_token_without])} parameters: the old actions had nothing useful to add to a network that reads one token. With them they grew to {whole_span([run['parameters'] for run in one_token_with])}.
- **The miss:** in the 4-wide convolution start, seed 2, the search never chose a new action; the pair ended {missed_difference:+.3f} apart. So by the rule the new actions help from two of three starts.

{results_table(data)}

> [!CAPTION] Table 3. Final validation loss (means of three seeds), the gain of each pair (loss without minus loss with; above zero is better) and the mean size. The test loss gives the same answer in every pair.

## 4. When does the gain come?

![Validation loss during training](/assets/experiments/{TRAINING_CHART})

> [!CAPTION] Figure 5. Validation loss after every epoch, all 18 runs; blue without the new actions, orange with them, line style for the seed. A triangle marks an attention action, a square a feed-forward action, placed where the search took it. Gray lines are generation boundaries. Each panel has its own scale.

**Answer: in a jump right after a new action. Between the jumps both kinds of runs improve at the same pace.**

- **One-token start:** the runs without the new actions level off after generation 4, at {span(one_token_level)}. The runs with them keep falling, mostly after the search made the token vector wider through the output layer of a new branch ({-made_one_token[TOKEN_VECTOR]:.2f} of the {-mean(final_differences(data, [ONE_TOKEN])):.2f} gain).
- **32-wide convolution start:** the attention action at the first search gives a lead at once. The lead is largest after generation {lead_32.index(min(lead_32))} ({-min(lead_32):.2f}) and shrinks to {-lead_32[-1]:.2f}: in the last generation the runs without the new actions still fell by {last_generation_32[WITHOUT]:.3f}, the runs with them by {last_generation_32[WITH]:.3f}. With longer training part of the lead may close.
- **4-wide convolution start:** the search first made the token vector wider ({whole_span(widenings_before_attention).replace(' to ', ' or ')} times), then took the attention action. In seed 3 the attention action took the place of a widening and the run was behind for one generation, then ahead once the widening came.

![How many candidate actions each search generated](/assets/experiments/{CANDIDATES_BY_GENERATION_CHART})

> [!CAPTION] Figure 6. For every run, how many candidate actions the search generated from the network it started from (the root of its search tree), search by search. One panel per start network; blue without the new actions, orange with them, line style for the seed.

The number of candidates grows with the network: every new layer is one more place where an action can go, and a copy of a block brings a second set of layers at once. From the convolution starts the last search had {whole_span(last_candidates[WITH])} candidates with the new actions and {whole_span(last_candidates[WITHOUT])} without them: the runs without them copied a block more often ({copies[WITHOUT]} against {copies[WITH]} times), so taking the new actions did not make the searches bigger. When there were more candidates than the 5 minutes of a search could try, the search went on until each was tried once.

## 5. Which start gives the best result for its size?

![Final loss and accuracy against the size of the network](/assets/experiments/{SIZE_CHART})

> [!CAPTION] Figure 7. Each start network and each kind of run, after the last generation: validation loss (left) and next-token accuracy, how often the most likely next token is the right one (right), against the number of parameters. One color for each start network and kind of run. A dot is one run (one seed), a diamond with a black edge the mean of its three seeds.

![The same results in two colors: without and with the new actions](/assets/experiments/{SIZE_BY_KIND_CHART})

> [!CAPTION] Figure 8. The same runs in two groups: blue without the new actions, orange with them, all three start networks together. A dot is one run, the diamond the mean of the 9 runs of its group.

**Answer: the 32-wide convolution start with the new actions gave the best loss ({size_point[(CONVOLUTION_32, WITH)][1]:.2f}) and accuracy ({size_accuracy[(CONVOLUTION_32, WITH)][1]:.3f}), at {size_point[(CONVOLUTION_32, WITH)][0]:.0f} thousand parameters. Starting from the smallest network did not give more for the same size: with the new actions the means of the three starts lie almost on one straight line, about {-slope:.3f} lower loss for every thousand more parameters.**

- **The two small starts end alike.** With the new actions the one-token start ended at {size_point[(ONE_TOKEN, WITH)][1]:.2f} with {size_point[(ONE_TOKEN, WITH)][0]:.0f} thousand parameters, the 4-wide convolution start at {size_point[(CONVOLUTION_4, WITH)][1]:.2f} with {size_point[(CONVOLUTION_4, WITH)][0]:.0f} thousand. The one-token start grew {growth[ONE_TOKEN]:.0f} times its size and reached the same place.
- **Without the new actions both convolution starts end above that line**, {span(above_line, digits=2)} worse in loss than a run with the new actions of the same size. The one-token runs without them stayed far smaller ({size_point[(ONE_TOKEN, WITHOUT)][0]:.0f} thousand parameters) and far worse ({size_point[(ONE_TOKEN, WITHOUT)][1]:.2f}).
- **What decides the size is mostly the start and the 9 actions**, since the score of the search does not count parameters. The runs did not end at the same size, so this experiment cannot say which start is best at one fixed size. Within the sizes reached, the result follows the size, not the start.

## 6. Does growingnn still grow image networks as well as before?

The branch also touches code that every network uses, so before merging we ran the usual CIFAR-10 growth regression on it: a network with {thousands(first_seed[0])} parameters grows for {regression['generations']} generations of {regression['epochs_per_generation']} epochs, with the actions that make it bigger and without the two new ones. The reference is the same regression with the same search and seeds before the branch ([Experiment 045](/experiments/experiment-024-search-variants)). A run counts by its validation accuracy, as the mean of the last {REGRESSION_LAST_EPOCHS} epochs.

**The rule, fixed before the runs:** the branch passes when its three seeds reach at least {limit:.1%} on average. That is the mean of the reference minus {100 * allowed:.1f} points, twice the standard error that chance alone gives between two means of three runs.

![CIFAR-10 regression on this branch and before it](/assets/experiments/{REGRESSION_CHART})

> [!CAPTION] Figure 9. The three CIFAR-10 runs on this branch (purple) and the three before it (gray), line style for the seed. Left: validation accuracy, each point the mean of the last {REGRESSION_LAST_EPOCHS} epochs. Right: number of parameters. Gray vertical lines are generation boundaries ({regression['epochs_per_generation']} epochs each); one action is applied at each.

{regression_table(regression)}

> [!CAPTION] Table 4. The CIFAR-10 regression, seed by seed. Validation accuracy is the mean of the last {REGRESSION_LAST_EPOCHS} epochs, the difference is in points; test accuracy is measured once at the end.

**Answer: the branch passes, with {mean(after):.1%} against the {limit:.1%} it needed. But its mean is {100 * (mean(before) - mean(after)):.1f} points below the reference, all of it from one weak seed, and three seeds can show only a loss of about {100 * allowed:.0f} points or more.**

- **Seeds 2 and 3 ended like the reference or better** ({100 * (after[1] - before[1]):+.1f} and {100 * (after[2] - before[2]):+.1f} points).
- **Seed 1 ended at {after[0]:.1%}**, below all {len(regression['earlier_boltzmann_runs'])} earlier runs of this regression with the Boltzmann search, 3 with the same scoring and 12 with 10 scoring epochs all the time ({min(regression['earlier_boltzmann_runs']):.1%} to {max(regression['earlier_boltzmann_runs']):.1%}). Its search kept choosing small actions: in generation {small_until} the network still had {thousands(small_size)} parameters, the other five runs {whole_span(other_sizes)}. In both groups the smaller network ended lower, so its size is the likely reason.
- **We found no sign that the branch caused it.** The first search had the same {regression['seeds']['1']['first_search_candidates']} candidates as in the reference with every seed, and no search of the three runs was offered a new action. The same seed does not repeat a run exactly, so a pair of runs can differ a lot by chance. Whether seed 1 was only bad luck was not tested; that needs more runs.

## Summary: what this branch brings

{merge_table(data)}

> [!CAPTION] Table 5. What each change on the branch did to the results, and whether to merge it. "More than its pair": how much more the run with the new actions gained in the generation after the action than the run without them (section 2).

- **The new actions make grown language models better when the search takes them:** {gain_span(lower)} lower final loss in {len(lower)} of 9 pairs, at the same size from the convolution starts. The search took them by itself, the attention action always first.
- **The one run that took no new action** missed it narrowly: in its best search the attention action was at place {missed_closest[ATTENTION]['place']} of {missed_closest['candidates']}, only {missed_closest[ATTENTION]['behind_first']:.3f} behind the best candidate, just outside the best {FINALISTS} that the search measures again.
- **Merge both as options, off by default.** Merging changes no run that does not turn them on. Before turning them on by default: help the search choose between candidates whose scores are this close, and test on a second task (on images the two actions are not offered at all).
- **Growing image networks passed its check:** {mean(after):.1%} on CIFAR-10 against {mean(before):.1%} before the branch, above the limit of {limit:.1%}. One of the three seeds ended far lower than usual, and a loss smaller than about {100 * allowed:.0f} points could not be seen.
"""


def main() -> None:
    data = collected()
    check_claims(data)
    check_regression_claims(data["regression"])
    chart_regression(data["regression"])
    chart_loss_change_by_action_type(data)
    chart_final_loss(data)
    chart_training(data)
    chart_candidates_by_generation(data)
    chart_results_against_size(data, {f"{STARTS[start]}, {KINDS[kind]}": (color, [(start, kind)]) for (start, kind), color in GROUP_COLOR.items()},
                               SIZE_CHART)
    chart_results_against_size(data, {KINDS[kind]: (KIND_COLOR[kind], [(start, kind) for start in STARTS]) for kind in KINDS},
                               SIZE_BY_KIND_CHART)
    chart_two_new_steps()
    chart_growingnn_example()
    REPORT.write_text(report(data), encoding="utf-8")
    SNAPSHOT.write_text(json.dumps(data, indent=1), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
