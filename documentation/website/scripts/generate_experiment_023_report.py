"""Build the Experiment 023 report: only the best score below an action counts (Boltzmann tree search, CIFAR-10).

Script exp025_best_child_score trained the CIFAR-10 growth regression with ``child_score_rule="best"``. The report
puts its runs next to the runs of Experiment 022 (script exp024_boltzmann_tree_search_settings), which used the
old rule, and recalculates every recorded simulation with the old rule to see what the rule changed.

The rule and the script were removed from the repository after the experiment; commit 29030c4 has both.

The generator only reads files: each new run's ``run.json``, ``history.pt`` and search trees
(``board/simulations/simulation_gen_<n>.json``), and the data snapshot of report 022 for the old runs.

    python documentation/website/scripts/generate_experiment_023_report.py

One chart alone (training or size):

    python documentation/website/scripts/generate_experiment_023_report.py size
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Iterator

import torch
from generate_experiment_022_report import (
    ASSETS,
    FINAL_COLOR,
    INK,
    OTHER_RUNS,
    ROOT,
    SERIES,
    accuracy,
    correlation,
    final_folder,
    is_best_own_score,
    mark_generations,
    nodes_below,
    own_score_of,
    parents_with_children,
    plt,
    read_json,
    save,
    searches_of,
    short_action,
)
from generate_experiment_022_report import SNAPSHOT as OLD_SNAPSHOT
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

REPORT = ROOT / "documentation/website/content/experiments/experiment-023-best-child-score.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-023-best-child-score.json"
SCRIPT = "experiments/exp025_best_child_score.py (removed after the experiment, in commit 29030c4)"
RUNS = ROOT / "experiments/output/train_cifar10/runs/exp025_best_child_score"
TRAINING_CHART = "023-training.png"
SIZE_CHART = "023-size-and-accuracy.png"

# The text is written for these runs. Runs on more seeds need a new reading, not only new numbers.
SEEDS = ("10", "20")
OLD_SEEDS = ("1", "2")
SEED_COLOR = {"10": SERIES[1], "20": SERIES[2]}

# Of the two old runs with the same settings, from the text of report 022 (their per-epoch files are not in this
# repository): the training accuracy (mean of the last 3 epochs) and the parameters after 3 actions.
OLD_TRAINING_ACCURACY = {"1": .874, "2": .918}
OLD_PARAMETERS_AFTER_EARLY_ACTIONS = {"1": 38_240, "2": 19_808}
EARLY_ACTIONS = 3

# A candidate is scored on 1,120 validation images (112 per class) and its accuracy is the mean of 2 epochs, so
# every own score is a multiple of 1 / 2,240 (``check_claims`` tests it).
SCORING_IMAGES, SCORING_EPOCHS_AVERAGED = 1_120, 2
WIDE_CHANNELS = "32 channels"
SAME_SCORE = 2e-6  # the board rounds the scores to 6 digits


# ---------------------------------------------------------------- the two rules, recalculated

def scoring_orders(sibling_groups: list[list[dict]]) -> Iterator[list[dict]]:
    """Every order in which the candidates of *sibling_groups* and those below them can have been scored.

    The board keeps the order of siblings, and a parent is scored before its children; how the branches were
    mixed is not recorded.
    """
    if not sibling_groups:
        yield []
        return
    for position, (first, *later_siblings) in enumerate(sibling_groups):
        remaining = sibling_groups[:position] + sibling_groups[position + 1:]
        remaining += [group for group in (later_siblings, first["children"]) if group]
        for rest in scoring_orders(remaining):
            yield [first, *rest]


def score_with_old_rule(root_action: dict, order: list[dict], child_score_weight: float) -> float:
    """Every score below moves the score of the action towards it, up or down (Experiment 022)."""
    score = root_action["ownScore"]
    for candidate in order:
        weight = child_score_weight ** (candidate["depth"] - root_action["depth"])
        score = (1 - weight) * score + weight * candidate["ownScore"]
    return score


def score_with_new_rule(root_action: dict, child_score_weight: float) -> float:
    """The action keeps its own score, raised towards the best score below it."""
    own = root_action["ownScore"]
    return max([own] + [own + child_score_weight ** (candidate["depth"] - root_action["depth"]) * (candidate["ownScore"] - own)
                        for candidate in nodes_below(root_action)])


def old_rule_scores(root_action: dict, child_score_weight: float) -> list[float]:
    """The score the old rule gives the action, for every possible scoring order of the candidates below it."""
    groups = [root_action["children"]] if root_action["children"] else []
    return [score_with_old_rule(root_action, order, child_score_weight) for order in scoring_orders(groups)]


def recalculated_simulation(seed: str, record: dict, child_score_weight: float) -> dict:
    """One recorded simulation: what it chose with the new rule, and what the old rule chooses from the same scores."""
    actions = record["searchTree"]["children"]
    parameters = {candidate["action"]: candidate["paramCount"] for candidate in record["candidates"]}
    for action in actions:
        difference = abs(score_with_new_rule(action, child_score_weight) - action["finalScore"])
        assert difference < SAME_SCORE, f"the new rule does not give back the recorded score of {action['action']}"
    chosen = next(action for action in actions if action["chosen"])
    assert chosen["finalScore"] == max(action["finalScore"] for action in actions)
    scores = {action["id"]: old_rule_scores(action, child_score_weight) for action in actions}
    surely_reached = max(min(of_action) for of_action in scores.values())
    possible = [action for action in actions if max(scores[action["id"]]) >= surely_reached - 1e-12]
    assert len(possible) == 1, f"seed {seed}, generation {record['generation']}: the old choice depends on the scoring order"
    return {
        "seed": seed, "generation": record["generation"], "parameters_before": record["paramCountBefore"],
        "chosen": described(chosen, parameters), "old_choice": described(possible[0], parameters),
        "same_choice": possible[0] is chosen, "chosen_has_best_own_score": chosen["ownScore"] == max(map(own_score_of, actions)),
        "root_actions": [{**described(action, parameters), "score_at_the_end": action["finalScore"],
                          "old_rule_score": statistics.mean(scores[action["id"]])} for action in actions],
    }


def described(action: dict, parameters: dict[str, int]) -> dict:
    return {"action": short_action(action["action"]), "own_score": action["ownScore"], "visits": action["visits"],
            "parameters": parameters[action["action"]]}


# ---------------------------------------------------------------- numbers of the report

def search_records(seed: str) -> list[dict]:
    folder = RUNS / f"seed_{seed}" / "board" / "simulations"
    return [read_json(folder / f"simulation_gen_{generation}.json") for generation in range(len(list(folder.glob("simulation_gen_*.json"))))]


def facts_of(old: dict) -> dict:
    """Every number the text uses, computed once from the recorded runs."""
    finished = sorted((path.parent.name.removeprefix("seed_") for path in RUNS.glob("seed_*/run.json")), key=int)
    assert tuple(finished) == SEEDS, f"the report is written for the seeds {SEEDS}, but {finished} are finished"
    new_runs = {seed: read_json(RUNS / f"seed_{seed}" / "run.json") for seed in SEEDS}
    records = {seed: search_records(seed) for seed in SEEDS}
    weight = old["final_settings"]["child_score_weight"]
    final = final_folder(old)
    same_settings = {seed: old["runs"][f"{final} seed {seed}"] for seed in OLD_SEEDS}
    same_temperature = [run for run in old["runs"].values()
                        if run["settings"]["temperature"] == old["final_settings"]["temperature"]]
    others = [run for run in same_temperature if run not in same_settings.values()]
    pairs = [statistics.mean((accuracy(first), accuracy(second))) for first in same_temperature if first["seed"] == 1
             for second in same_temperature if second["seed"] == 2]
    new_mean = statistics.mean(map(accuracy, new_runs.values()))
    trees = [record["searchTree"] for seed in SEEDS for record in records[seed]]
    return {
        "new_runs": new_runs, "new_mean": new_mean, "records": records,
        "histories": {seed: torch.load(RUNS / f"seed_{seed}" / "history.pt", weights_only=False) for seed in SEEDS},
        "old_runs": list(old["runs"].values()), "same_settings": same_settings,
        "old_mean": statistics.mean(map(accuracy, same_settings.values())), "others": others,
        "others_mean": statistics.mean(map(accuracy, others)),
        "pairs": len(pairs), "pairs_as_low": sum(pair <= new_mean for pair in pairs),
        "simulations": [recalculated_simulation(seed, record, weight) for seed in SEEDS for record in records[seed]],
        "old_best_own_choices": sum(map(is_best_own_score, searches_of(same_settings))),
        "old_simulations": len(searches_of(same_settings)),
        "candidates": [node for tree in trees for node in nodes_below(tree)],
        "parents": [(parent, child) for tree in trees for parent, child in parents_with_children(tree) if parent["depth"] >= 1],
        "size_correlation": correlation([math.log(run["parameters"]) for run in old["runs"].values()],
                                        [accuracy(run) for run in old["runs"].values()]),
        "epochs": old["training"]["epochs"], "generations": old["training"]["generations"],
    }


def training_accuracy(facts: dict, seed: str) -> float:
    return statistics.mean(facts["histories"][seed]["train_acc"][-3:])


def parameters_after_early_actions(facts: dict, seed: str) -> int:
    return facts["histories"][seed]["param_count"][EARLY_ACTIONS * facts["epochs"]]


def simulation(facts: dict, seed: str, generation: int) -> dict:
    return next(row for row in facts["simulations"] if row["seed"] == seed and row["generation"] == generation)


def old_runs_that_started_with(facts: dict, action: str) -> list[float]:
    """The accuracy of every old run whose first simulation chose *action*."""
    return [accuracy(run) for run in facts["old_runs"] if short_action(run["searches"][0]["chosen_action"]) == action]


def images(score_difference: float) -> float:
    """A difference between two scores, in images of the validation part of the simulation set."""
    return score_difference * SCORING_IMAGES


def first_choices(facts: dict, seed: str) -> list[dict]:
    """Of the first simulation of *seed*: the chosen action, and the actions that widen a layer to 32 channels."""
    first = simulation(facts, seed, 0)
    wide = [action for action in first["root_actions"] if action["action"].endswith(WIDE_CHANNELS)]
    chosen = [action for action in first["root_actions"] if action["action"] == first["chosen"]["action"]]
    return chosen + sorted(wide, key=score_at_the_end, reverse=True)


def score_at_the_end(action: dict) -> float:
    return action["score_at_the_end"]


def changed_choices(facts: dict) -> list[dict]:
    return [row for row in facts["simulations"] if not row["same_choice"]]


def check_claims(old: dict, facts: dict) -> None:
    """The words of the report that are not numbers: stop when the recorded runs no longer support them."""
    final = old["final_settings"]
    for run in facts["new_runs"].values():
        settings = run["settings"]
        assert settings["child_score_rule"] == "best"
        in_both = [name for name in final if name in settings]
        assert {"temperature", "child_score_weight", "explore_weight", "level_influence", "rollouts_per_action"} <= set(in_both)
        assert all(settings[name] == final[name] for name in in_both), "the new runs differ in another setting"
        assert settings["prescore"] == {"action_type": final["prescore_action_type"], "layer": final["prescore_layer"],
                                        "random": final["prescore_random"], "parameters": 0.0}
    assert all(sum(run["settings"][name] != final[name] for name in final) == 1 for run in facts["others"]), \
        "the text says every other old run differs in one setting"
    assert all(abs(node["ownScore"] * SCORING_IMAGES * SCORING_EPOCHS_AVERAGED
                   - round(node["ownScore"] * SCORING_IMAGES * SCORING_EPOCHS_AVERAGED)) < 1e-6 for node in facts["candidates"])
    doubling = [node for node in facts["candidates"] if short_action(node["action"]).endswith("×2.0")]
    assert len(doubling) == 1 and not any(node["chosen"] for node in doubling), "the text says one doubling, never chosen"
    assert not any(short_action(search["chosen_action"]).startswith("Widen seq_linear")
                   for search in searches_of(facts["same_settings"])), "an old run with the same settings changed neurons"

    best_single = max(accuracy(run) for run in facts["new_runs"].values())
    assert best_single < min(accuracy(run) for run in facts["same_settings"].values())
    means = {}
    for name, run in old["runs"].items():
        means.setdefault(name.rsplit(" seed ", 1)[0], []).append(accuracy(run))
    complete = {folder: statistics.mean(runs) for folder, runs in means.items() if len(runs) == 2}
    assert max(complete, key=complete.get) == final_folder(old) and len(complete) == 15, "the old pair is not the best of 15"

    assert all(simulation(facts, seed, 0)["same_choice"] for seed in SEEDS), "the first choice differs between the rules"
    assert all(simulation(facts, "20", generation)["same_choice"] for generation in range(4))
    assert not simulation(facts, "20", 4)["same_choice"]
    assert [simulation(facts, "10", generation)["same_choice"] for generation in range(3)] == [True, False, False]
    for generation in (1, 2):
        row = simulation(facts, "10", generation)
        assert row["chosen"]["parameters"] == row["old_choice"]["parameters"], "the early changed choices differ in size"
    assert all(max(parameters_after_early_actions(facts, seed) for seed in SEEDS) < size / 3
               for size in OLD_PARAMETERS_AFTER_EARLY_ACTIONS.values())
    for seed in SEEDS:
        chosen, *wide = first_choices(facts, seed)
        assert len(wide) == 2 and all(action["score_at_the_end"] < chosen["score_at_the_end"] for action in wide)
        assert abs(training_accuracy(facts, seed) - accuracy(facts["new_runs"][seed])) < .05
    assert not any(run["seed"] != 1 for run in facts["old_runs"]
                   if short_action(run["searches"][0]["chosen_action"]) == "Widen conv1 to 32 channels")


# ---------------------------------------------------------------- charts

def new_run_handles() -> list[Line2D]:
    return [Line2D([], [], color=SEED_COLOR[seed], lw=2.2, label=f"new rule, seed {seed}") for seed in SEEDS]


def chart_training(facts: dict) -> None:
    """Accuracy and parameters per epoch of the new runs; the old runs with the same settings as the level they ended at."""
    fig, (top, size) = plt.subplots(2, 1, figsize=(8.8, 6.6), sharex=True, height_ratios=(3, 1.5))
    for seed, history in facts["histories"].items():
        epochs = range(1, len(history["val_acc"]) + 1)
        top.plot(epochs, history["train_acc"], color=SEED_COLOR[seed], lw=2.2, zorder=4)
        top.plot(epochs, history["val_acc"], color=SEED_COLOR[seed], lw=1, ls=":", alpha=.7, zorder=3)
        size.plot(epochs, history["param_count"], color=SEED_COLOR[seed], lw=2.2, drawstyle="steps-mid")
        print(f"new rule, seed {seed}: training {training_accuracy(facts, seed):.3f}, validation {accuracy(facts['new_runs'][seed]):.3f}, "
              f"parameters per generation {history['param_count'][::facts['epochs']]}")
    for seed, run in facts["same_settings"].items():
        above = run is max(facts["same_settings"].values(), key=accuracy)
        top.axhline(accuracy(run), color=FINAL_COLOR, lw=1.1, ls=(0, (6, 3)), zorder=2)
        top.text(4, accuracy(run) + (.008 if above else -.008), f"old rule, seed {seed}: ended at {accuracy(run):.3f}",
                 fontsize=8, color=FINAL_COLOR, va="bottom" if above else "top")
        size.axhline(run["parameters"], color=FINAL_COLOR, lw=1.1, ls=(0, (6, 3)), zorder=2)
        size.text(4, run["parameters"] * (1.15 if above else .87), f"old rule, seed {seed}: {run['parameters']:,}",
                  fontsize=8, color=FINAL_COLOR, va="bottom" if above else "top")
        print(f"old rule, seed {seed}: validation {accuracy(run):.3f}, parameters {run['parameters']:,}")
    top.set_ylabel("Accuracy")
    top.set_ylim(.25, .9)
    size.set_ylabel("Parameters")
    size.set_yscale("log")
    size.set_ylim(600, 4_000_000)
    size.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    size.set_xlabel(f"Epoch ({facts['epochs']} per generation)")
    mark_generations([top, size], facts["epochs"], facts["generations"])
    handles = new_run_handles() + [
        Line2D([], [], color=INK, lw=2.2, label="training accuracy"),
        Line2D([], [], color=INK, lw=1, ls=":", label="validation accuracy"),
        Line2D([], [], color=FINAL_COLOR, lw=1.1, ls=(0, (6, 3)), label="old rule, same settings: level at the end")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .04), ncol=3, fontsize=8)
    save(fig, TRAINING_CHART)


def chart_size(facts: dict) -> None:
    """Parameters at the end against validation accuracy, every run of both rules."""
    fig, axis = plt.subplots(figsize=(8.2, 4.8))
    same_settings = list(facts["same_settings"].values())
    other_runs = [run for run in facts["old_runs"] if run not in same_settings]
    axis.scatter([run["parameters"] for run in other_runs], list(map(accuracy, other_runs)), s=38, color=OTHER_RUNS,
                 label=f"old rule, the other {len(other_runs)} runs of Experiment 022")
    axis.scatter([run["parameters"] for run in same_settings], list(map(accuracy, same_settings)), s=62, color=FINAL_COLOR,
                 label="old rule, same settings as the new runs (seeds 1 and 2)", zorder=3)
    for seed, run in facts["new_runs"].items():
        axis.scatter([run["parameters"]], [accuracy(run)], s=95, marker="D", color=SEED_COLOR[seed],
                     label=f"new rule, seed {seed}", zorder=4)
        smaller_than = sum(old["parameters"] < run["parameters"] for old in facts["old_runs"])
        print(f"new rule, seed {seed}: {run['parameters']:,} parameters (larger than {smaller_than} of {len(facts['old_runs'])} old runs), {accuracy(run):.3f}")
    print(f"correlation of log(parameters) and accuracy, {len(facts['old_runs'])} old runs: {facts['size_correlation']:.2f}")
    axis.set_xscale("log")
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.set_xlabel("Parameters at the end of the run")
    axis.set_ylabel("Validation accuracy")
    axis.grid(True, alpha=.6)
    axis.set_axisbelow(True)
    axis.legend(loc="lower right", fontsize=8, labelspacing=.9)
    fig.tight_layout()
    save(fig, SIZE_CHART)


CHARTS = {"training": (chart_training, TRAINING_CHART), "size": (chart_size, SIZE_CHART)}


# ---------------------------------------------------------------- tables

def results_table(facts: dict) -> str:
    lines = ["| Rule | Seed | Parameters after 3 actions | Parameters at the end | Training accuracy | Validation accuracy |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for seed, run in facts["new_runs"].items():
        lines.append(f"| New: best score below | {seed} | {parameters_after_early_actions(facts, seed):,} | {run['parameters']:,} "
                     f"| {training_accuracy(facts, seed):.3f} | **{accuracy(run):.3f}** |")
    for seed, run in facts["same_settings"].items():
        lines.append(f"| Old: every score below | {seed} | {OLD_PARAMETERS_AFTER_EARLY_ACTIONS[seed]:,} | {run['parameters']:,} "
                     f"| {OLD_TRAINING_ACCURACY[seed]:.3f} | **{accuracy(run):.3f}** |")
    return "\n".join(lines)


def visits_table(facts: dict) -> str:
    by_visits: dict[int, list[dict]] = {}
    for row in facts["simulations"]:
        for action in row["root_actions"]:
            by_visits.setdefault(min(action["visits"], 5), []).append(action)
    lines = ["| Visits of a root action | Root actions | Change with the new rule | Change with the old rule (recalculated) |",
             "| ---: | ---: | ---: | ---: |"]
    for visits, actions in sorted(by_visits.items()):
        new = statistics.mean(action["score_at_the_end"] - action["own_score"] for action in actions)
        old = statistics.mean(action["old_rule_score"] - action["own_score"] for action in actions)
        lines.append(f"| {visits}{' or more' if visits == 5 else ''} | {len(actions)} | {signed(new)} | {signed(old)} |")
    return "\n".join(lines)


def signed(value: float) -> str:
    return "0.000" if abs(value) < 5e-4 else f"{value:+.3f}"


def growth(row: dict, choice: str) -> str:
    return f"×{row[choice]['parameters'] / row['parameters_before']:.2f}"


def changed_choices_table(facts: dict) -> str:
    lines = ["| Seed | Simulation after generation | The new rule chose | Network grows | The old rule would choose | Network grows |",
             "| ---: | ---: | --- | ---: | --- | ---: |"]
    for row in changed_choices(facts):
        lines.append(f"| {row['seed']} | {row['generation']} | {row['chosen']['action']} | {growth(row, 'chosen')} "
                     f"| {row['old_choice']['action']} | {growth(row, 'old_choice')} |")
    return "\n".join(lines)


def first_action_table(facts: dict) -> str:
    lines = ["| Seed | Action in the first simulation | Score at the end | Behind the chosen one by | Parameters after it "
             "| Old runs that started with it | Their mean accuracy |", "| ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for seed in SEEDS:
        chosen, *wide = first_choices(facts, seed)
        for action in (chosen, *wide):
            behind = "chosen" if action is chosen else \
                f"{images(chosen['score_at_the_end'] - action['score_at_the_end']):.0f} images"
            started = old_runs_that_started_with(facts, action["action"])
            mean = f"{statistics.mean(started):.3f}" if started else "–"
            lines.append(f"| {seed} | {action['action']} | {action['score_at_the_end']:.3f} | {behind} | {action['parameters']:,} "
                         f"| {len(started)} | {mean} |")
    return "\n".join(lines)


# ---------------------------------------------------------------- report

def report(facts: dict) -> str:
    simulations, changed = facts["simulations"], changed_choices(facts)
    best_own = sum(row["chosen_has_best_own_score"] for row in simulations)
    larger = sum(row["old_choice"]["parameters"] > row["chosen"]["parameters"] for row in changed)
    smaller = sum(row["old_choice"]["parameters"] < row["chosen"]["parameters"] for row in changed)
    equal = len(changed) - larger - smaller
    lower_below = sum(child["ownScore"] < parent["ownScore"] for parent, child in facts["parents"]) / len(facts["parents"])
    other_accuracies = list(map(accuracy, facts["others"]))
    duplicated = old_runs_that_started_with(facts, simulation(facts, "10", 0)["chosen"]["action"])
    new_conv = old_runs_that_started_with(facts, simulation(facts, "20", 0)["chosen"]["action"])
    wide_start = old_runs_that_started_with(facts, "Widen conv1 to 32 channels")
    runs_of_seed_1 = sum(run["seed"] == 1 for run in facts["old_runs"])
    sizes = {seed: facts["new_runs"][seed]["parameters"] for seed in SEEDS}
    results = {seed: accuracy(facts["new_runs"][seed]) for seed in SEEDS}
    late_10 = [simulation(facts, "10", generation) for generation in (5, 7)]
    small_old = [accuracy(run) for run in facts["old_runs"] if run["parameters"] < 60_000]
    return f"""# Experiment 023: does it help when only the best score below an action counts?

## Context

After every generation growingnn runs a simulation that scores possible actions and chooses one. It also scores further actions on top of an action it already scored. Until now every such score below an action moved the score of that action, up or down. Experiment 022 showed the problem: most scores below are lower, so the actions the simulation looked at most lost the most. This experiment tries another rule: **an action keeps its own score, and only a better score below it raises it.**

> [!NOTE] **This is a first look and does not decide which rule is better.** The new rule ran on seeds 10 and 20, the old rule on seeds 1 and 2. No seed has both, and runs that differ only in the seed end 0.08 apart on average.

## Setup

An example: an action scores 0.60, then three actions on top of it score 0.56, 0.62 and 0.58.

| Rule | Start | After 0.56 | After 0.62 | After 0.58 |
| --- | ---: | ---: | ---: | ---: |
| Old: every score below moves it halfway | 0.60 | 0.58 | 0.60 | 0.59 |
| New: only a better score below moves it halfway | 0.60 | 0.60 | 0.61 | 0.61 |

> [!CAPTION] Table 1. The score of one action under both rules. A score two levels below moves it a quarter of the way, three levels below an eighth.

Everything else is the same as in the final settings of Experiment 022: the same start network with 904 parameters, CIFAR-10, {facts['generations']} generations of {facts['epochs']} epochs, and 9 simulations per run. The new runs are compared with two groups of old runs:

- **the 2 old runs with the same settings** (seeds 1 and 2);
- **the {len(facts['others'])} other old runs at the same temperature**, each with one other setting changed. They show what the old rule gives on a normal day.

The old runs used another machine and slightly older code. The only other code change that could matter is how doubling a layer sets its new weights; in the new runs 1 of {len(facts['candidates'])} scored candidates doubled a layer, and it was not chosen.

## How did the runs end?

![Accuracy and parameters per epoch of the two new runs, with the level the old runs ended at](/assets/experiments/{TRAINING_CHART})

> [!CAPTION] Figure 1. The two runs with the new rule. Top: training accuracy (bold) and validation accuracy (thin dotted) after every epoch. Bottom: parameters on a log scale. Dashed dark blue lines: where the two old runs with the same settings ended (validation accuracy on top, parameters below); their values per epoch were not available. Vertical gray lines are generation boundaries ({facts['epochs']} epochs per generation); one action is applied at each.

{results_table(facts)}

> [!CAPTION] Table 2. The new runs and the old runs with the same settings. Accuracies are the mean of the last 3 epochs.

**Answer: clearly lower, {facts['new_mean']:.3f} on average instead of {facts['old_mean']:.3f}.** The networks are also much smaller: {sizes['10']:,} and {sizes['20']:,} parameters, where the old runs had {facts['same_settings']['1']['parameters']:,} and {facts['same_settings']['2']['parameters']:,}. The new runs are not better on the training images either ({training_accuracy(facts, '10'):.3f} and {training_accuracy(facts, '20'):.3f}). So they did not overfit. The likely reason is the size: the networks were too small to learn more.

### Is {facts['old_mean']:.2f} a fair number to compare with?

**Answer: no, part of it is luck.** Those two runs were picked because they were the best of 15 combinations of settings. The {len(facts['others'])} other old runs at this temperature ended at {facts['others_mean']:.3f} on average, from {min(other_accuracies):.3f} to {max(other_accuracies):.3f}. Against this normal level the new runs are {facts['others_mean'] - facts['new_mean']:.3f} lower, about half of the difference in Table 2. And the old rule gives such results too: of all {facts['pairs']} ways to take one old run of seed 1 and one of seed 2 at this temperature, {facts['pairs_as_low']} have a mean as low as the new pair.

## Does the new rule do what it was made for?

{visits_table(facts)}

> [!CAPTION] Table 3. The root actions (single actions on the current network) of the {len(simulations)} new simulations, by visits: 1 for the action itself plus 1 for every candidate scored below it. Change: the score at the end of the simulation minus the own score, on average. The last column recalculates the old rule from the same recorded scores.

**Answer: yes.** A closer look no longer pushes an action down. The simulation chose the action with the best score of its own in {best_own} of {len(simulations)} cases; with the old rule and the same settings it was {facts['old_best_own_choices']} of {facts['old_simulations']}. The scores below are still mostly lower ({lower_below:.0%} of them), and now they are ignored. A small push in the other direction is left: an action with more visits has more chances to find a better score below it.

## Did the new rule choose worse actions?

For every one of the {len(simulations)} recorded simulations we calculated which action the old rule would have chosen from the same scores. As a check, the new rule calculated the same way gives back every recorded score.

{changed_choices_table(facts)}

> [!CAPTION] Table 4. The {len(changed)} of {len(simulations)} simulations where the two rules choose different actions. Network grows: parameters after the action divided by the parameters before it. Every row is calculated alone, from the network and the scores of the new run. A real run with the old rule would go its own way after its first different choice, and could score other candidates.

**Answer: not at the start, which decides most of a run. Later perhaps.**

- **The first action is the same with both rules, on both seeds.** On seed 20 the first 4 actions are the same. On seed 10 the second and third differ, but both choices add equally many parameters. So the small start does not come from the new rule. After 3 actions the networks had {parameters_after_early_actions(facts, '10'):,} and {parameters_after_early_actions(facts, '20'):,} parameters, where the old runs had {OLD_PARAMETERS_AFTER_EARLY_ACTIONS['1']:,} and {OLD_PARAMETERS_AFTER_EARLY_ACTIONS['2']:,}.
- **Later the new rule may have cost something.** Over all {len(changed)} differences the old rule's action makes the larger network {larger} times, the smaller one {smaller} times and an equal one {equal} times. On seed 10 the new rule twice chose a linear layer that adds almost nothing ({growth(late_10[0], 'chosen')} and {growth(late_10[1], 'chosen')}) where the old rule would have grown the network {growth(late_10[0], 'old_choice')} and {growth(late_10[1], 'old_choice')}. Whether those actions would have ended better was not tested.

## Why did the networks stay small?

{first_action_table(facts)}

> [!CAPTION] Table 5. The first simulation of both new runs: the chosen action and the two actions that widen a layer to 32 channels. Behind the chosen one by: the difference of the two scores, counted in validation images; a candidate is scored on {SCORING_IMAGES:,} of them. Last two columns: all {len(facts['old_runs'])} runs of Experiment 022 whose first simulation chose this action, and their mean validation accuracy at the end of the run.

**Answer: the first simulation saw the wide actions and they lost by a few images.** The score is the accuracy after 10 short epochs, and at that point a small and a wide network look almost the same. After 300 epochs they do not: the {len(wide_start)} old runs that started with "Widen conv1 to 32 channels" ended at {statistics.mean(wide_start):.3f} on average. All {len(wide_start)} were runs of seed 1 ({runs_of_seed_1} runs), so much of the old result came from the seed, whose first simulation happened to prefer the wide action.

![Parameters at the end of the run against validation accuracy, all runs of both rules](/assets/experiments/{SIZE_CHART})

> [!CAPTION] Figure 2. Every run as one point: parameters at the end (log scale) and validation accuracy (mean of the last 3 epochs). Gray and dark blue: the {len(facts['old_runs'])} runs of Experiment 022 with the old rule. Orange and green: the two runs with the new rule.

**For their size and their start, the new runs are normal.** In the old runs the accuracy follows the size closely (correlation {facts['size_correlation']:.2f} with the logarithm of the parameters), and the new runs lie on the same band. Seed 10 ({results['10']:.3f}) is even above all {len(small_old)} old runs below 60,000 parameters, which reached {max(small_old):.3f} at most. The old runs that started like seed 10 ended between {min(duplicated):.3f} and {max(duplicated):.3f}; the one that started like seed 20 ended at {new_conv[0]:.3f}, and seed 20 at {results['20']:.3f}.

## Summary

- **Before:** the old rule lowered the score of the actions the simulation looked at most. With the best settings it reached {accuracy(facts['same_settings']['1']):.3f} and {accuracy(facts['same_settings']['2']):.3f}, but its normal level is about {facts['others_mean']:.2f}.
- **Now:** the new rule fixes that and takes the action with the best score of its own in {best_own} of {len(simulations)} simulations. The two runs ended at {results['10']:.3f} and {results['20']:.3f}.
- **What happened:** both runs started with a small action, the networks stayed small, and small networks end low. From the same scores the old rule chooses the same first action on both seeds, so the new rule did not cause the weak start. About half of the gap is there because we compare with the best old pair and not with a normal one.
- **What this shows about the simulation:** the score after 10 epochs hardly separates a small action from a wide one, and that choice decides much of the run. Choosing the best score more exactly does not help while the score itself misses this.
- **The new rule was dropped.** Nothing here shows that it grows better networks, so it was removed from the library, and the old rule is the only one. It was not shown to be worse either: that would need both rules on the same seeds.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("chart", nargs="?", choices=sorted(CHARTS), help="draw only this chart")
    chosen = parser.parse_args().chart
    old = read_json(OLD_SNAPSHOT)
    facts = facts_of(old)
    check_claims(old, facts)
    for name, (draw, file_name) in CHARTS.items():
        if chosen in (None, name):
            draw(facts)
            print(f"wrote {(ASSETS / file_name).relative_to(ROOT)}")
    if chosen is None:
        REPORT.write_text(report(facts), encoding="utf-8")
        SNAPSHOT.write_text(json.dumps({
            "script": SCRIPT, "results": RUNS.relative_to(ROOT).as_posix(), "status": read_json(RUNS / "summary.json")["status"],
            "code_version": max(RUNS.glob("code_version_*.txt")).read_text(encoding="utf-8").split()[1],
            "old_runs": OLD_SNAPSHOT.relative_to(ROOT).as_posix(),
            "old_training_accuracy": OLD_TRAINING_ACCURACY, "old_parameters_after_3_actions": OLD_PARAMETERS_AFTER_EARLY_ACTIONS,
            "runs": facts["new_runs"], "histories": facts["histories"], "simulations_with_both_rules": facts["simulations"],
        }, indent=1), encoding="utf-8")
        print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
