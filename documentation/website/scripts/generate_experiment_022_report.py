"""Build the Experiment 022 report: settings of the Boltzmann tree search (BTS) on CIFAR-10.

Script exp024_boltzmann_tree_search_settings checked eight settings of the search one after another on the
CIFAR-10 growth regression, two seeds per combination. The report is built from the runs recorded in RUNS:
``summary.json`` (the checks, every run with its searches), each run's ``history.pt`` (per epoch) and the
search trees the board wrote (``board/simulations/simulation_gen_<n>.json``).

The generator only reads files. A value of a setting is shown when at least one of its runs is recorded.

    pipenv run python documentation/website/scripts/generate_experiment_022_report.py

One chart alone (settings, training, tree, trees, probabilities or levels):

    pipenv run python documentation/website/scripts/generate_experiment_022_report.py tree
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-022-boltzmann-tree-search-settings.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-022-boltzmann-tree-search-settings.json"
SCRIPT = "experiments/exp024_boltzmann_tree_search_settings.py"
RUNS = ROOT / "experiments/output/bts_2064829/exp024_boltzmann_tree_search_settings"
SETTINGS_CHART = "022-settings.png"
TRAINING_CHART = "022-training.png"
TREE_CHART = "022-search-tree.png"
TREES_CHART = "022-search-trees.png"
PROBABILITIES_CHART = "022-draw-probabilities.png"
LEVELS_CHART = "022-rollout-levels.png"

SEEDS = ("1", "2")
DETAILED_SEARCH = ("1", 3)  # the search drawn in full: seed and the generation it ran after, final settings
# Fixed in every run (SearchSettings.search in the experiment script).
VISIT_PATIENCE, VISIT_DECAY = 3, .5

# setting -> (its name in the report, what it does)
SETTINGS = {
    "temperature": ("Temperature", "how strongly a candidate with a higher score (or prescore) is preferred in a draw; "
                                   "low: almost always the best one, high: close to an even draw"),
    "child_score_weight": ("Child score weight", "how far the score of an action moves towards a new score measured below it; "
                                                 "0: not at all, 1: it is replaced"),
    "explore_weight": ("Explore weight", "how many scored candidates all not yet scored candidates of one place count as together "
                                         "in a draw; high: more new candidates, fewer returns to scored ones"),
    "level_influence": ("Level influence", "how much fewer new candidates are tried when the scores are already high; "
                                           "0: the scores do not matter for this"),
    "rollouts_per_action": ("Rollouts per root action", "the budget of one simulation: this many rollouts for every root action "
                                                        "(every action the current network allows), but at most 30 rollouts"),
    "prescore_action_type": ("Prescore: action type", "how much a not yet scored candidate gains when its action type "
                                                      "scored well in the previous simulation"),
    "prescore_layer": ("Prescore: layer", "the same for the layers the action names"),
    "prescore_random": ("Prescore: random", "a random share in the prescore, so that simulations do not repeat each other"),
}

# Monte Carlo 2 in the four earlier runs of the regression: (candidates, scorings, minutes) of each of the nine
# searches. Copied from documentation/notes/Reports/cifar10-regression-action-analysis.md ("How many candidates
# each search had"), because the folders of those runs are not in this repository. The four runs are in the
# order of ``reference_validation_accuracy`` in summary.json.
MONTE_CARLO_2_SEARCHES = (
    ((14, 20, 14), (19, 24, 19), (17, 20, 17), (19, 20, 19), (16, 16, 25), (16, 16, 110), (15, 15, 62), (21, 21, 87), (28, 28, 112)),
    ((14, 24, 18), (20, 35, 24), (27, 44, 29), (35, 43, 29), (31, 36, 30), (31, 32, 30), (39, 39, 38), (39, 39, 48), (47, 47, 54)),
    ((14, 129, 26), (20, 126, 26), (26, 125, 26), (34, 195, 25), (45, 228, 26), (38, 214, 26), (45, 205, 26), (51, 177, 26), (59, 180, 26)),
    ((14, 179, 25), (14, 136, 26), (19, 88, 27), (17, 88, 27), (23, 84, 27), (26, 85, 27), (34, 78, 28), (43, 73, 28), (37, 67, 29)),
)

ACTION_TEXT = re.compile(r"(?P<name>[A-Za-z ]+?) Action: \[(?P<arguments>.*)\]", re.S)
QUOTED = re.compile(r"'([^']*)'")
CHANNELS = re.compile(r"'channels', (\d+)")
KERNEL = re.compile(r"'kernel', \((\d+), (\d+)\)")
WITH_NORMALIZATION = re.compile(r"', (?:True|False), True")
RATIO = re.compile(r", ([\d.]+)\s*$")

# Same palette as the other reports; the numbers are also in tables.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6a4ce2")
SEED_COLOR = {"1": SERIES[0], "2": SERIES[1]}
LEVEL_COLOR = {1: SERIES[0], 2: SERIES[2], 3: SERIES[3], 4: SERIES[4]}
LEVEL_NAME = {1: "level 1: one action on the network", 2: "level 2: a second action", 3: "level 3: a third action",
              4: "level 4: a fourth action"}
# The final settings, and the action a simulation chose: a calm dark blue, not an alarm red.
FINAL_COLOR, FINAL_BAND = "#1d3557", "#dfe8f3"
INK, MUTED, GRID, LINE, BAND, OTHER_RUNS = "#0b0b0b", "#6b6a66", "#e4e3df", "#cccccc", "#f1f0ec", "#bdbbb5"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "font.size": 9, "legend.frameon": False,
})


# ---------------------------------------------------------------- reading run files

def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_of(summary: dict, folder: str, seed: str) -> dict | None:
    return summary["runs"].get(f"{folder} seed {seed}")


def history_of(folder: str, seed: str) -> dict:
    return torch.load(RUNS / folder / f"seed_{seed}" / "history.pt", weights_only=False)


def search_record(folder: str, seed: str, generation: int) -> dict:
    """What the board wrote about the search after *generation*: its tree with every scored candidate."""
    return read_json(RUNS / folder / f"seed_{seed}" / "board" / "simulations" / f"simulation_gen_{generation}.json")


def accuracy(run: dict) -> float:
    """The validation accuracy the experiment decides with: the mean of the run's last 3 epochs."""
    return run["validation_accuracy"]


def final_folder(summary: dict) -> str:
    """The combination that was kept in the last decided check: the final settings."""
    decided = [check for check in summary["checks"] if check["kept_value"] is not None]
    last = decided[-1]
    return next(value["folder"] for value in last["values"] if value["value"] == last["kept_value"])


def value_rows(summary: dict) -> list[dict]:
    """One row per checked value that has a recorded run: its setting, value, folder and runs by seed."""
    rows = []
    for check in summary["checks"]:
        for value in check["values"]:
            runs = {seed: run_of(summary, value["folder"], seed) for seed in SEEDS}
            runs = {seed: run for seed, run in runs.items() if run is not None}
            if runs:
                rows.append({"setting": check["setting"], "value": value["value"], "folder": value["folder"], "runs": runs,
                             "kept": value["value"] == check["kept_value"],
                             "start": math.isclose(value["value"], summary["start_settings"][check["setting"]])})
    return rows


def value_runs(summary: dict, setting: str, value: float) -> dict[str, dict]:
    """The runs of one checked value, by seed."""
    return next(row["runs"] for row in value_rows(summary) if row["setting"] == setting and math.isclose(row["value"], value))


def combinations(summary: dict) -> dict[str, dict[str, dict]]:
    """Every recorded combination once: folder -> runs by seed."""
    return {row["folder"]: row["runs"] for row in value_rows(summary)}


def mean_accuracy(runs: dict[str, dict]) -> float:
    return statistics.mean(accuracy(run) for run in runs.values())


def correlation(first: list[float], second: list[float]) -> float:
    mean_first, mean_second = statistics.mean(first), statistics.mean(second)
    above = sum((one - mean_first) * (two - mean_second) for one, two in zip(first, second))
    below = math.sqrt(sum((one - mean_first) ** 2 for one in first) * sum((two - mean_second) ** 2 for two in second))
    return above / below


def searches_of(runs: dict[str, dict]) -> list[dict]:
    return [search for run in runs.values() for search in run["searches"]]


def is_best_own_score(search: dict) -> bool:
    return abs(search["chosen_own_score"] - search["best_own_score"]) < 1e-12


def level_shares(searches: list[dict]) -> tuple[float, float, float]:
    """Share of the rollouts that scored a candidate on level 1, on level 2, and deeper."""
    at_level = Counter()
    for search in searches:
        for level, count in search["rollouts_at_depth"].items():
            at_level[min(int(level), 3)] += count
    total = sum(at_level.values())
    return at_level[1] / total, at_level[2] / total, at_level[3] / total


# ---------------------------------------------------------------- search trees

def nodes_below(node: dict) -> list[dict]:
    """Every scored candidate below *node*: parents before their children, siblings in the order they were scored."""
    found = []
    for child in node["children"]:
        found.append(child)
        found.extend(nodes_below(child))
    return found


def parents_with_children(node: dict) -> list[tuple[dict, dict]]:
    pairs = []
    for child in node["children"]:
        pairs.append((node, child))
        pairs.extend(parents_with_children(child))
    return pairs


def place_tree(node: dict, first_free_column: float, column_of: dict[str, float]) -> float:
    """Give *node* and everything below it a column (a parent above the middle of its children).
    Returns the next free column."""
    if not node["children"]:
        column_of[node["id"]] = first_free_column
        return first_free_column + 1
    column = first_free_column
    for child in node["children"]:
        column = place_tree(child, column, column_of)
    column_of[node["id"]] = statistics.mean(column_of[child["id"]] for child in node["children"])
    return column


def short_action(text: str) -> str:
    """An action as the board wrote it, in a few plain words."""
    match = ACTION_TEXT.search(text)
    name, arguments = match["name"].strip(), match["arguments"]
    layers = QUOTED.findall(arguments)
    if name == "Widen Conv" and layers[1] == "channels":
        return f"Widen {layers[0]} to {CHANNELS.search(arguments)[1]} channels"
    if name == "Widen Conv" and layers[1] == "kernel":
        return f"Widen {layers[0]} to a {'×'.join(KERNEL.search(arguments).groups())} kernel"
    if name == "Add Seq Conv Layer":
        extra = " + BatchNorm, ReLU" if WITH_NORMALIZATION.search(arguments) else ""
        return f"New conv layer between {layers[0]} and {layers[1]}{extra}"
    if name == "Add Res Conv Layer":
        return f"New residual conv layer from {layers[0]} to {layers[1]}"
    if name == "Add Seq Linear Layer":
        return f"New linear layer between {layers[0]} and {layers[1]}"
    if name == "Add Res Linear Layer":
        return f"New residual linear layer from {layers[0]} to {layers[1]}"
    if name == "Residual Block":
        return "Duplicate the residual block"
    if name == "Add Normalization":
        return f"{layers[1]} after {layers[0]}"
    if name == "Add Neurons":
        return f"Widen {layers[0]} ×{RATIO.search(arguments)[1]}"
    return name


def draw_probabilities(scores: list[float], visits: list[int], temperature: float, explore_weight: float,
                       level_influence: float) -> tuple[float, list[float]]:
    """The chance that the next rollout draws a new candidate at one place of the tree, and the chance of
    every scored candidate there.

    This repeats the choice rule of the search (growingnn's BoltzmannTreeSearch: `_select_candidate`), because
    the public API does not offer it. A scored candidate counts exp((score - mean score) / temperature), times
    VISIT_DECAY for every visit past VISIT_PATIENCE; all new candidates together count
    explore_weight * (2 * (1 - mean score)) ** level_influence.
    """
    mean_score = statistics.fmean(scores)
    weight_of_new = explore_weight * (2 * max(0.0, 1 - mean_score)) ** level_influence
    strengths = [math.exp((score - mean_score) / temperature) * VISIT_DECAY ** max(0, visit - VISIT_PATIENCE)
                 for score, visit in zip(scores, visits)]
    total = weight_of_new + sum(strengths)
    return weight_of_new / total, [strength / total for strength in strengths]


def inside_the_searches(folder: str, generations: list[int]) -> dict:
    """Numbers about the trees of one combination: every search of both seeds."""
    records = {(seed, generation): search_record(folder, seed, generation) for seed in SEEDS for generation in generations}
    per_generation = []
    for generation in generations:
        of_generation = [records[seed, generation] for seed in SEEDS]
        levels = [Counter(min(node["depth"], 3) for node in nodes_below(record["searchTree"])) for record in of_generation]
        per_generation.append({
            "generation": generation,
            "rollouts": statistics.mean(record["rollouts"] for record in of_generation),
            "level": {level: statistics.mean(count[level] for count in levels) for level in (1, 2, 3)},
            "deepest": max(record["searchTree"]["maxDepthBelow"] for record in of_generation),
            "most_visits": max(child["visits"] for record in of_generation for child in record["searchTree"]["children"]),
        })
    root_actions = [child for record in records.values() for child in record["searchTree"]["children"]]
    children = [(parent, child) for record in records.values() for parent, child in parents_with_children(record["searchTree"])
                if parent["depth"] >= 1]
    change_by_visits: dict[int, list[float]] = {}
    for action in root_actions:
        change_by_visits.setdefault(min(action["visits"], 6), []).append(action["finalScore"] - action["ownScore"])
    changed = []  # searches where the chosen action is not the one with the best own score
    for record in records.values():
        of_search = record["searchTree"]["children"]
        chosen = next(child for child in of_search if child["chosen"])
        best_own = max(of_search, key=own_score_of)
        if chosen["ownScore"] < best_own["ownScore"] - 1e-12:
            changed.append({"chosen_visits": chosen["visits"], "best_own_visits": best_own["visits"],
                            "best_own_lost": best_own["ownScore"] - best_own["finalScore"]})
    below_limit = [record for record in records.values() if record["rollouts"] < 30]
    own_scores = [sorted((child["ownScore"] for child in record["searchTree"]["children"]), reverse=True) for record in records.values()]
    return {
        "records": records, "searches": len(records), "per_generation": per_generation,
        "rollouts": statistics.mean(record["rollouts"] for record in records.values()),
        "root_actions_scored": len(root_actions) / len(records),
        "visits": Counter(action["visits"] for action in root_actions),
        "deepest": Counter(record["searchTree"]["maxDepthBelow"] for record in records.values()),
        "children": len(children),
        "children_lower": sum(child["ownScore"] < parent["ownScore"] for parent, child in children) / len(children),
        "children_difference": statistics.mean(child["ownScore"] - parent["ownScore"] for parent, child in children),
        "change_by_visits": dict(sorted(change_by_visits.items())),
        "changed": changed,
        "share_of_root_actions_scored": statistics.mean(len(record["searchTree"]["children"]) / record["rollouts"] for record in below_limit),
        "searches_below_limit": len(below_limit),
        "best_minus_second": statistics.mean(scores[0] - scores[1] for scores in own_scores),
    }


def own_score_of(candidate: dict) -> float:
    return candidate["ownScore"]


def parameters_after_early_actions(facts: dict, name: str) -> int:
    """Parameters of a run's network after the first few actions (at the start of generation `early_generation`)."""
    return facts["histories"][name]["param_count"][facts["early_generation"] * facts["epochs"]]


def first_action_groups(summary: dict, facts: dict) -> list[dict]:
    """All runs grouped by the action their first simulation chose, best mean validation accuracy first."""
    groups: dict[str, list[str]] = {}
    for name, run in summary["runs"].items():
        groups.setdefault(short_action(run["searches"][0]["chosen_action"]), []).append(name)
    rows = []
    for action, names in groups.items():
        runs = [summary["runs"][name] for name in names]
        rows.append({"action": action, "runs": len(runs),
                     "accuracies": [accuracy(run) for run in runs],
                     "own_score": statistics.mean(run["searches"][0]["chosen_own_score"] for run in runs),
                     "parameters": statistics.mean(parameters_after_early_actions(facts, name) for name in names)})
    return sorted(rows, key=lambda row: -statistics.mean(row["accuracies"]))


def rollout_budget_runs(summary: dict, facts: dict) -> dict[float, dict[str, dict]]:
    """For every checked number of rollouts per root action and every seed: what its first simulation chose and
    how the run ended."""
    budgets = {}
    for value in (1, 1.5, 2):
        by_seed = {}
        for seed, run in value_runs(summary, "rollouts_per_action", value).items():
            first = run["searches"][0]
            name = next(name for name, recorded in summary["runs"].items() if recorded is run)
            by_seed[seed] = {"first_action": short_action(first["chosen_action"]), "own_score": first["chosen_own_score"],
                             "had_best_own_score": is_best_own_score(first), "rollouts": first["rollouts"],
                             "actions": [short_action(search["chosen_action"]) for search in run["searches"]],
                             "parameters": parameters_after_early_actions(facts, name), "accuracy": accuracy(run)}
        budgets[value] = by_seed
    return budgets


def same_first_actions(budgets: dict[float, dict[str, dict]], seed: str) -> int:
    """How many first actions all numbers of rollouts chose alike on *seed*."""
    action_lists = [budgets[value][seed]["actions"] for value in budgets]
    same = 0
    while all(same < len(actions) for actions in action_lists) and len({actions[same] for actions in action_lists}) == 1:
        same += 1
    return same


def best_own_against_chosen(facts: dict, seed: str) -> list[dict]:
    """Every simulation of the final settings on one seed: the root action with the best own score next to the
    one the simulation chose."""
    rows = []
    for generation in facts["generations"]:
        record = facts["inside"]["records"][seed, generation]
        actions = record["searchTree"]["children"]
        rows.append({"generation": generation, "rollouts": record["rollouts"],
                     "best_own": max(actions, key=own_score_of), "chosen": next(action for action in actions if action["chosen"])})
    return rows


# ---------------------------------------------------------------- numbers of the report

def facts_of(summary: dict) -> dict:
    """Every number the text uses, computed once from the recorded runs."""
    all_runs = list(summary["runs"].values())
    by_folder = combinations(summary)
    final = final_folder(summary)
    both_seeds = {folder: runs for folder, runs in by_folder.items() if len(runs) == len(SEEDS)}
    seed_differences = [abs(accuracy(runs["1"]) - accuracy(runs["2"])) for runs in both_seeds.values()]
    rank_of_final = {seed: 1 + sum(accuracy(runs[seed]) > accuracy(by_folder[final][seed])
                                   for runs in by_folder.values() if seed in runs) for seed in SEEDS}
    temperature_of = {folder: next(iter(runs.values()))["settings"]["temperature"] for folder, runs in by_folder.items()}
    final_temperature = temperature_of[final]
    same_temperature = [accuracy(run) for folder, runs in by_folder.items() for run in runs.values()
                        if temperature_of[folder] == final_temperature and folder != final]
    other_temperature = [accuracy(run) for folder, runs in by_folder.items() for run in runs.values()
                         if temperature_of[folder] != final_temperature]
    searches = [search for run in all_runs for search in run["searches"]]
    generations = sorted({search["generation"] for search in searches})
    per_generation = [[search for search in searches if search["generation"] == generation] for generation in generations]
    lower_on_both = sum(all(accuracy(run) < accuracy(by_folder[final][seed]) for seed, run in runs.items())
                        for folder, runs in by_folder.items() if folder != final)
    histories = {name: history_of(*name.rsplit(" seed ", 1)) for name in summary["runs"]}
    epochs = summary["training"]["epochs"]
    early_generation = 3
    return {
        "runs": len(all_runs), "combinations": len(by_folder), "final": final, "final_runs": by_folder[final],
        "final_settings": next(iter(by_folder[final].values()))["settings"],
        "start_parameters": histories[f"{final} seed 1"]["param_count"][0],
        "seed_difference_mean": statistics.mean(seed_differences), "seed_difference_max": max(seed_differences),
        "rank_of_final": rank_of_final, "runs_of_seed": {seed: sum(seed in runs for runs in by_folder.values()) for seed in SEEDS},
        "lower_on_both": lower_on_both,
        "same_temperature": same_temperature, "other_temperature": other_temperature, "final_temperature": final_temperature,
        "histories": histories, "epochs": epochs,
        "train_accuracy": {name: statistics.mean(history["train_acc"][-3:]) for name, history in histories.items()},
        "early_generation": early_generation,
        "early_size_correlation": correlation(
            [accuracy(run) for run in all_runs],
            [math.log(histories[name]["param_count"][early_generation * epochs]) for name in summary["runs"]]),
        "searches": searches, "generations": generations, "per_generation": per_generation,
        "search_share": sum(search["seconds"] for search in searches) / sum(run["seconds"] for run in all_runs),
        "run_minutes": statistics.mean(run["seconds"] for run in all_runs) / 60,
        "search_minutes": statistics.mean(search["seconds"] for search in searches) / 60,
        "final_search_minutes": statistics.mean(search["seconds"] for search in searches_of(by_folder[final])) / 60,
        "shortest_search": min(search["seconds"] for search in searches), "longest_search": max(search["seconds"] for search in searches),
        "seconds_per_rollout": sum(search["seconds"] for search in searches) / sum(search["rollouts"] for search in searches),
        "reference": list(summary["reference_validation_accuracy"].values()),
        "final_accuracies": [run["final_validation_accuracy"] for run in all_runs],
        "inside": inside_the_searches(final, generations),
    }


def check_claims(summary: dict, facts: dict) -> None:
    """The words of the report that are not numbers: stop when the recorded runs no longer support them."""
    decided = [check for check in summary["checks"] if check["kept_value"] is not None]
    changed = [check["setting"] for check in decided if check["kept_value"] != summary["start_settings"][check["setting"]]]
    assert changed == ["temperature"], f"the text says only the temperature changed, but {changed} did"
    final_mean = mean_accuracy(facts["final_runs"])
    assert all(mean_accuracy(runs) <= final_mean for runs in combinations(summary).values()), "final is not the best mean"
    assert facts["lower_on_both"] == facts["combinations"] - 2, f"{facts['lower_on_both']} combinations are lower on both seeds"
    assert facts["rank_of_final"] == {"1": 1, "2": 2}, f"ranks of the final settings changed: {facts['rank_of_final']}"
    without_child_scores = searches_of(value_runs(summary, "child_score_weight", 0))
    assert all(is_best_own_score(search) for search in without_child_scores), "weight 0 did not always take the best own score"
    random_run = value_runs(summary, "prescore_random", .1)["1"]
    assert not any(accuracy(run) < accuracy(random_run) for name, run in summary["runs"].items() if name.endswith(" seed 1"))
    inside = facts["inside"]
    changes = [statistics.mean(values) for values in inside["change_by_visits"].values()]
    assert abs(changes[0]) < 1e-6 and all(change < 0 for change in changes[1:]), f"visits do not lower the score: {changes}"
    assert inside["children_lower"] > .5 and inside["children_difference"] < 0
    assert max(facts["reference"]) < max(facts["final_accuracies"]) and facts["search_share"] > .5
    assert len(facts["reference"]) == len(MONTE_CARLO_2_SEARCHES)
    detailed = inside["records"][DETAILED_SEARCH]
    assert detailed["rollouts"] < summary["training"]["max_rollouts"], "the detailed search hit the limit of rollouts"
    chosen = next(child for child in detailed["searchTree"]["children"] if child["chosen"])
    assert chosen["ownScore"] < max(child["ownScore"] for child in detailed["searchTree"]["children"])
    budgets = rollout_budget_runs(summary, facts)
    assert same_first_actions(budgets, "1") >= 1, "the text says seed 1 chose the same first action with every number of rollouts"
    for value in (1.5, 2):
        larger, smallest = budgets[value]["2"], budgets[1]["2"]
        assert larger["had_best_own_score"] and larger["first_action"] != smallest["first_action"], value
        assert larger["own_score"] > smallest["own_score"] and larger["parameters"] < smallest["parameters"], value


# ---------------------------------------------------------------- charts

def save(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def seed_handles() -> list[Line2D]:
    return [Line2D([], [], marker="o", ls="", color=SEED_COLOR[seed], label=f"seed {seed}") for seed in SEEDS]


def chart_settings(summary: dict, facts: dict) -> None:
    """One panel per setting: the validation accuracy of every value on each seed, and the mean of the two."""
    rows = value_rows(summary)
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.9), sharey=True)
    for axis, setting in zip(axes.flat, SETTINGS):
        of_setting = [row for row in rows if row["setting"] == setting]
        for position, row in enumerate(of_setting):
            if row["kept"]:
                axis.axvspan(position - .42, position + .42, color=BAND, zorder=0)
            for seed, run in row["runs"].items():
                axis.plot(position + (-.1 if seed == "1" else .1), accuracy(run), "o", color=SEED_COLOR[seed], ms=6)
            if len(row["runs"]) == len(SEEDS):
                axis.plot([position - .28, position + .28], [mean_accuracy(row["runs"])] * 2, color=INK, lw=2)
            print(f"{setting} = {row['value']:g}: " + ", ".join(f"seed {seed} {accuracy(run):.3f}" for seed, run in row["runs"].items()))
        axis.set_xticks(range(len(of_setting)), [f"{row['value']:g}" + ("\nstart" if row["start"] else "") for row in of_setting])
        for label, row in zip(axis.get_xticklabels(), of_setting):
            if row["start"]:
                label.set_color(INK)
                label.set_fontweight("bold")
        axis.set_xlim(-.6, len(of_setting) - .4)
        axis.set_title(SETTINGS[setting][0], fontsize=9, color=INK)
        axis.grid(True, axis="y", alpha=.6)
    for axis in axes[:, 0]:
        axis.set_ylabel("Validation accuracy")
    handles = seed_handles() + [Line2D([], [], color=INK, lw=2, label="mean of the two seeds"),
                                Line2D([], [], color=BAND, lw=8, label="best value (kept for the next checks)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .03), ncol=4, fontsize=8)
    fig.tight_layout()
    save(fig, SETTINGS_CHART)


def mark_generations(axes, epochs_per_generation: int, generations: int) -> None:
    total = epochs_per_generation * generations
    for axis in axes:
        axis.set_xlim(0, total)
        axis.xaxis.set_major_locator(MultipleLocator(epochs_per_generation))
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.5)
        for boundary in range(epochs_per_generation, total, epochs_per_generation):
            axis.axvline(boundary + .5, color=LINE, lw=.8, zorder=0)
    top = axes[0].secondary_xaxis("top")
    top.set_xticks([epochs_per_generation * (generation + .5) for generation in range(generations)],
                   [str(generation) for generation in range(generations)])
    top.tick_params(length=0, labelsize=7, colors=MUTED)
    top.set_xlabel("Generation", fontsize=8, color=MUTED)


def chart_training(summary: dict, facts: dict) -> None:
    """Training accuracy, validation accuracy and parameters per epoch of every run; the final settings in dark
    blue, and the best earlier Monte Carlo 2 run of the regression as a dotted line."""
    training = summary["training"]
    best_monte_carlo_2 = max(facts["reference"])
    fig, (train, validation, size) = plt.subplots(3, 1, figsize=(8.8, 9.4), sharex=True, height_ratios=(3, 3, 1.5))
    for name, history in facts["histories"].items():
        folder, seed = name.rsplit(" seed ", 1)
        is_final = folder == facts["final"]
        style = {"color": FINAL_COLOR, "lw": 1.7, "ls": "-" if seed == "1" else "--", "zorder": 5} if is_final else \
                {"color": OTHER_RUNS, "lw": .8, "alpha": .8, "zorder": 2}
        epochs = range(1, len(history["val_acc"]) + 1)
        train.plot(epochs, history["train_acc"], **style)
        validation.plot(epochs, history["val_acc"], **style)
        size.plot(epochs, history["param_count"], drawstyle="steps-mid", **style)
    train.set_ylabel("Training accuracy")
    validation.set_ylabel("Validation accuracy")
    train.set_ylim(.25, .95)
    validation.set_ylim(.25, .9)
    validation.axhline(best_monte_carlo_2, color=INK, lw=1.2, ls=":", zorder=6)
    validation.text(4, best_monte_carlo_2 + .012, f"best Monte Carlo 2 run, last epoch: {best_monte_carlo_2:.3f}",
                    fontsize=8, color=INK, va="bottom", bbox={"fc": "white", "ec": "none", "pad": 1})
    print(f"best Monte Carlo 2 run of the regression: {best_monte_carlo_2:.3f}")
    size.set_ylabel("Parameters")
    size.set_yscale("log")
    size.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    size.set_xlabel(f"Epoch ({training['epochs']} per generation)")
    mark_generations([train, validation, size], training["epochs"], training["generations"])
    handles = [Line2D([], [], color=FINAL_COLOR, lw=1.7, label="final settings, seed 1"),
               Line2D([], [], color=FINAL_COLOR, lw=1.7, ls="--", label="final settings, seed 2"),
               Line2D([], [], color=OTHER_RUNS, lw=1.2, label=f"the other {facts['runs'] - 2} runs"),
               Line2D([], [], color=INK, lw=1.2, ls=":", label="best of the 4 earlier Monte Carlo 2 runs")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .05), ncol=2, fontsize=8)
    save(fig, TRAINING_CHART)


def chart_search_tree(summary: dict, facts: dict) -> None:
    """One simulation of the final settings in full: every scored candidate on its own row, below its parent."""
    record = facts["inside"]["records"][DETAILED_SEARCH]
    tree = record["searchTree"]
    rows = [tree] + nodes_below(tree)
    row_of = {node["id"]: index for index, node in enumerate(rows)}
    best_own = max(child["ownScore"] for child in tree["children"])
    font = 10.5
    row_height, indent, first, own_column, end_column, note_column, width = .44, .46, .4, 7.85, 9.15, 9.5, 12.0
    fig = plt.figure(figsize=(width, row_height * len(rows) + 1.3))
    axis = fig.add_axes([0, 0, 1, 1])
    axis.axis("off")
    axis.set_xlim(0, width)
    axis.set_ylim(-row_height * (len(rows) - .4), 1.05)
    axis.text(own_column, .58, "Own\nscore", ha="right", va="center", fontsize=font, fontweight="bold", color=INK)
    axis.text(end_column, .58, "Score at\nthe end", ha="right", va="center", fontsize=font, fontweight="bold", color=INK)
    axis.text(first - .15, .58, "Number in a circle: visits (1 + the candidates scored below it)", ha="left", va="center",
              fontsize=font, color=MUTED)
    for parent, child in parents_with_children(tree):
        x_parent, y_parent = first + indent * parent["depth"], -row_height * row_of[parent["id"]]
        x_child, y_child = first + indent * child["depth"], -row_height * row_of[child["id"]]
        axis.plot([x_parent, x_parent, x_child], [y_parent, y_child, y_child], color=LINE, lw=1.2, zorder=1)
    for node in rows:
        x, y, level = first + indent * node["depth"], -row_height * row_of[node["id"]], node["depth"]
        if node["chosen"]:
            axis.axhspan(y - row_height / 2, y + row_height / 2, color=FINAL_BAND, zorder=0)
        axis.scatter([x], [y], s=330, color=MUTED if level == 0 else LEVEL_COLOR[min(level, 4)], zorder=2)
        axis.text(x, y - .005, str(node["visits"]), ha="center", va="center", fontsize=font - 1.5, fontweight="bold",
                  color=INK if level == 3 else "white", zorder=3)
        if level == 0:
            axis.text(x + .26, y, f"The current network. All {record['rollouts']} rollouts started here.",
                      va="center", fontsize=font, color=INK)
            continue
        axis.text(x + .26, y, short_action(node["action"]), va="center", fontsize=font, color=INK,
                  fontweight="bold" if node["chosen"] else "normal")
        is_best_own = level == 1 and node["ownScore"] == best_own
        axis.text(own_column, y, f"{node['ownScore']:.3f}", ha="right", va="center", fontsize=font, color=INK,
                  fontweight="bold" if is_best_own else "normal")
        moved = abs(node["finalScore"] - node["ownScore"]) > 5e-4
        axis.text(end_column, y, f"{node['finalScore']:.3f}", ha="right", va="center", fontsize=font,
                  color=INK if moved else MUTED, fontweight="bold" if node["chosen"] else "normal")
        if node["chosen"]:
            axis.text(note_column, y, "chosen", va="center", fontsize=font, color=FINAL_COLOR, fontweight="bold")
        elif is_best_own:
            axis.text(note_column, y, "best own score", va="center", fontsize=font, color=INK)
        print(f"{'  ' * level}{short_action(node['action'])}: own {node['ownScore']:.3f}, end {node['finalScore']:.3f}, visits {node['visits']}")
    save(fig, TREE_CHART)


def chart_search_trees(summary: dict, facts: dict) -> None:
    """The shape of all searches of the final settings on one seed: one small tree per search."""
    seed = DETAILED_SEARCH[0]
    generations = facts["generations"]
    fig, axes = plt.subplots(3, 3, figsize=(10.6, 8.4))
    for axis, generation in zip(axes.flat, generations):
        record = facts["inside"]["records"][seed, generation]
        tree = record["searchTree"]
        column_of: dict[str, float] = {}
        leaves = place_tree(tree, 0, column_of)
        for parent, child in parents_with_children(tree):
            axis.plot([column_of[parent["id"]], column_of[child["id"]]], [-parent["depth"], -child["depth"]], color=LINE, lw=.9, zorder=1)
        axis.scatter([column_of[tree["id"]]], [0], s=70, marker="s", color=MUTED, zorder=2)
        for node in nodes_below(tree):
            axis.scatter([column_of[node["id"]]], [-node["depth"]], s=22 + 20 * node["visits"],
                         color=LEVEL_COLOR[min(node["depth"], 4)], zorder=2)
            if node["chosen"]:
                axis.scatter([column_of[node["id"]]], [-node["depth"]], s=95 + 20 * node["visits"], facecolors="none",
                             edgecolors=FINAL_COLOR, lw=1.8, zorder=3)
        axis.set_title(f"After generation {generation}: {record['rollouts']} rollouts", fontsize=8.6, color=INK)
        axis.set_xlim(-.9, leaves - .1)
        axis.set_ylim(-4.5, .5)
        axis.set_xticks([])
        axis.set_yticks([0, -1, -2, -3, -4], ["network", "level 1", "level 2", "level 3", "level 4"], fontsize=7.4)
        axis.tick_params(length=0)
        for side in ("left", "bottom"):
            axis.spines[side].set_visible(False)
        print(f"after generation {generation}: {record['rollouts']} rollouts, "
              f"levels {dict(sorted(Counter(node['depth'] for node in nodes_below(tree)).items()))}")
    handles = [Line2D([], [], marker="o", ls="", color=LEVEL_COLOR[level], label=LEVEL_NAME[level]) for level in LEVEL_COLOR]
    handles += [Line2D([], [], marker="o", ls="", mfc="none", mec=FINAL_COLOR, mew=1.8, ms=10, label="the action the simulation chose"),
                Line2D([], [], marker="o", ls="", color=MUTED, ms=11, label="larger circle: more visits")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .04), ncol=3, fontsize=8)
    fig.tight_layout()
    save(fig, TREES_CHART)


def chart_draw_probabilities(summary: dict, facts: dict) -> None:
    """Who the next rollout would draw at the root, at the end of the detailed search: with the final and
    with the start temperature."""
    record = facts["inside"]["records"][DETAILED_SEARCH]
    actions = record["searchTree"]["children"]
    settings, start = facts["final_settings"], summary["start_settings"]
    scores, visits = [action["finalScore"] for action in actions], [action["visits"] for action in actions]
    labels = [f"{short_action(action['action'])}\nscore {action['finalScore']:.3f}, {action['visits']} visits" for action in actions]
    labels.append(f"A new root action\n({record['rollouts'] - len(actions)} are not scored yet)")
    fig, axis = plt.subplots(figsize=(8.6, .62 * len(labels) + 1.3))
    for offset, temperature, color, name in ((-.19, settings["temperature"], FINAL_COLOR, "final temperature"),
                                             (.19, start["temperature"], MUTED, "start temperature")):
        new, scored = draw_probabilities(scores, visits, temperature, settings["explore_weight"], settings["level_influence"])
        chances = scored + [new]
        positions = [index + offset for index in range(len(chances))]
        axis.barh(positions, chances, height=.36, color=color, label=f"{name} {temperature:g}")
        for position, chance in zip(positions, chances):
            axis.text(chance + .008, position, f"{chance:.0%}", va="center", fontsize=7.8, color=INK)
        print(f"temperature {temperature:g}: " + ", ".join(f"{chance:.3f}" for chance in chances))
    axis.set_yticks(range(len(labels)), labels, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("Chance to be drawn by the next rollout")
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:.0%}"))
    axis.grid(True, axis="x", alpha=.6)
    axis.legend(loc="upper right", fontsize=8)
    save(fig, PROBABILITIES_CHART)


def level_rows(summary: dict, facts: dict) -> list[tuple[str, list[dict]]]:
    """The final settings and the values that change the draw: name and all their searches."""
    rows = [("final settings", searches_of(facts["final_runs"]))]
    for row in value_rows(summary):
        if row["setting"] in ("temperature", "explore_weight", "level_influence") and row["folder"] != facts["final"]:
            rows.append((f"{SETTINGS[row['setting']][0].lower()} {row['value']:g}", searches_of(row["runs"])))
    return rows


def chart_rollout_levels(summary: dict, facts: dict) -> None:
    """On which level of the tree the rollouts of a search score their candidate, for the settings that change it."""
    rows = level_rows(summary, facts)
    fig, axis = plt.subplots(figsize=(8.8, .46 * len(rows) + 1.3))
    for position, (name, searches) in enumerate(rows):
        left = 0.0
        for level, share in zip((1, 2, 3), level_shares(searches)):
            axis.barh(position, share, left=left, height=.62, color=LEVEL_COLOR[level])
            if share > .045:
                axis.text(left + share / 2, position, f"{share:.0%}", ha="center", va="center", fontsize=8,
                          color=INK if level == 3 else "white", fontweight="bold")
            left += share
        scored = statistics.mean(search["root_actions_scored"] for search in searches)
        axis.text(1.015, position, f"{scored:.1f} root actions scored", va="center", fontsize=8, color=INK)
        print(f"{name}: " + ", ".join(f"{share:.3f}" for share in level_shares(searches)) + f", root actions scored {scored:.1f}")
    axis.set_yticks(range(len(rows)), [name for name, _ in rows], fontsize=8.4)
    axis.get_yticklabels()[0].set_fontweight("bold")
    axis.invert_yaxis()
    axis.set_xlim(0, 1)
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:.0%}"))
    axis.set_xlabel("Share of the rollouts of a search")
    axis.grid(False)
    handles = [Line2D([], [], color=LEVEL_COLOR[1], lw=8, label="scored a root action (level 1)"),
               Line2D([], [], color=LEVEL_COLOR[2], lw=8, label="a second action (level 2)"),
               Line2D([], [], color=LEVEL_COLOR[3], lw=8, label="a third or later action (level 3 or deeper)")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .02), ncol=3, fontsize=8)
    save(fig, LEVELS_CHART)


CHARTS = {"settings": (chart_settings, SETTINGS_CHART),
          "training": (chart_training, TRAINING_CHART), "tree": (chart_search_tree, TREE_CHART),
          "trees": (chart_search_trees, TREES_CHART), "probabilities": (chart_draw_probabilities, PROBABILITIES_CHART),
          "levels": (chart_rollout_levels, LEVELS_CHART)}


# ---------------------------------------------------------------- tables

def setup_table(summary: dict) -> str:
    lines = ["| Setting | What it does | Values checked | Start value |", "| --- | --- | --- | ---: |"]
    for check in summary["checks"]:
        name, meaning = SETTINGS[check["setting"]]
        values = ", ".join(f"{value['value']:g}" for value in check["values"])
        lines.append(f"| {name} | {meaning} | {values} | {summary['start_settings'][check['setting']]:g} |")
    return "\n".join(lines)


def first_action_table(summary: dict, facts: dict) -> str:
    lines = [f"| Action chosen by the first simulation | Runs | Its own score | Parameters after {facts['early_generation']} actions "
             "| Validation accuracy: mean | Lowest | Highest |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in first_action_groups(summary, facts):
        lines.append(f"| {row['action']} | {row['runs']} | {row['own_score']:.3f} | {row['parameters']:,.0f} "
                     f"| {statistics.mean(row['accuracies']):.3f} | {min(row['accuracies']):.3f} | {max(row['accuracies']):.3f} |")
        print(f"first action {row['action']}: {row['runs']} runs, mean {statistics.mean(row['accuracies']):.3f}")
    return "\n".join(lines)


def best_own_table(facts: dict, seed: str) -> str:
    lines = ["| Simulation after generation | Rollouts | Best own score: action | Visits | Own score → at the end "
             "| Chosen: action | Visits | Own score → at the end |", "| ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |"]
    for row in best_own_against_chosen(facts, seed):
        best, chosen = row["best_own"], row["chosen"]
        best_cells = f"{short_action(best['action'])} | {best['visits']} | {best['ownScore']:.3f} → {best['finalScore']:.3f}"
        chosen_cells = "the same action | – | –" if best is chosen else \
            f"{short_action(chosen['action'])} | {chosen['visits']} | {chosen['ownScore']:.3f} → {chosen['finalScore']:.3f}"
        lines.append(f"| {row['generation']} | {row['rollouts']} | {best_cells} | {chosen_cells} |")
    return "\n".join(lines)


def inside_table(facts: dict) -> str:
    lines = ["| Simulation after generation | Rollouts | Scored on level 1 | Scored on level 2 | Scored on level 3 or deeper "
             "| Deepest level | Most visits of one root action |", "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in facts["inside"]["per_generation"]:
        lines.append(f"| {row['generation']} | {row['rollouts']:.1f} | {row['level'][1]:.1f} | {row['level'][2]:.1f} "
                     f"| {row['level'][3]:.1f} | {row['deepest']} | {row['most_visits']} |")
    return "\n".join(lines)


def choice_table(summary: dict) -> str:
    lines = ["| Child score weight | Simulations | The chosen action had the best own score | The scores below changed the choice "
             "| Own score given up |", "| ---: | ---: | ---: | ---: | ---: |"]
    for row in value_rows(summary):
        if row["setting"] == "child_score_weight":
            searches = searches_of(row["runs"])
            same = sum(map(is_best_own_score, searches))
            given_up = statistics.mean(search["best_own_score"] - search["chosen_own_score"] for search in searches)
            lines.append(f"| {row['value']:g} | {len(searches)} | {same} | {len(searches) - same} | {given_up:.3f} |")
    return "\n".join(lines)


def visits_table(facts: dict) -> str:
    lines = ["| Visits of a root action | Root actions | Its score at the end minus its own score |", "| ---: | ---: | ---: |"]
    for visits, changes in facts["inside"]["change_by_visits"].items():
        name = f"{visits} or more" if visits == max(facts["inside"]["change_by_visits"]) else str(visits)
        lines.append(f"| {name} | {len(changes)} | {statistics.mean(changes):+.3f} |")
    return "\n".join(lines)


def cost_table(facts: dict) -> str:
    lines = ["| Simulation after generation | Rollouts | Seconds per simulation | Seconds per rollout |", "| ---: | ---: | ---: | ---: |"]
    for generation, searches in zip(facts["generations"], facts["per_generation"]):
        lines.append(f"| {generation} | {statistics.mean(search['rollouts'] for search in searches):.1f} "
                     f"| {statistics.mean(search['seconds'] for search in searches):.0f} "
                     f"| {statistics.mean(search['seconds'] / search['rollouts'] for search in searches):.1f} |")
    return "\n".join(lines)


def monte_carlo_2_numbers() -> dict:
    """Scorings and minutes per search of the four Monte Carlo 2 runs: the mean of each run, then over the runs."""
    scorings = [statistics.mean(search[1] for search in run) for run in MONTE_CARLO_2_SEARCHES]
    minutes = [statistics.mean(search[2] for search in run) for run in MONTE_CARLO_2_SEARCHES]
    return {"scorings": scorings, "minutes": minutes}


def reference_table(facts: dict) -> str:
    earlier = monte_carlo_2_numbers()
    final = [run["final_validation_accuracy"] for run in facts["final_runs"].values()]
    final_rollouts = statistics.mean(search["rollouts"] for search in searches_of(facts["final_runs"]))
    all_rollouts = statistics.mean(search["rollouts"] for search in facts["searches"])
    rows = (("Monte Carlo 2, earlier runs", facts["reference"],
             f"{statistics.mean(earlier['scorings']):.0f} ({min(earlier['scorings']):.0f} to {max(earlier['scorings']):.0f})",
             f"{statistics.mean(earlier['minutes']):.0f} ({min(earlier['minutes']):.0f} to {max(earlier['minutes']):.0f})"),
            (f"Boltzmann tree search, all {facts['runs']} runs", facts["final_accuracies"], f"{all_rollouts:.0f}",
             f"{facts['search_minutes']:.1f}"),
            ("Boltzmann tree search, final settings", final, f"{final_rollouts:.0f}", f"{facts['final_search_minutes']:.1f}"))
    lines = ["| Search algorithm | Complete training runs | Candidates scored per simulation | Minutes per simulation | Lowest accuracy "
             "| Mean accuracy | Highest accuracy |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, values, scorings, minutes in rows:
        lines.append(f"| {name} | {len(values)} | {scorings} | {minutes} | {min(values):.3f} | {statistics.mean(values):.3f} "
                     f"| {max(values):.3f} |")
    return "\n".join(lines)


# ---------------------------------------------------------------- the report

def report(summary: dict, facts: dict) -> str:
    training, inside = summary["training"], facts["inside"]
    final_mean = mean_accuracy(facts["final_runs"])
    final_values = [accuracy(facts["final_runs"][seed]) for seed in SEEDS]
    start, final_settings = summary["start_settings"], facts["final_settings"]
    closest = max(mean_accuracy(runs) for folder, runs in combinations(summary).items() if folder != facts["final"] and len(runs) == 2)
    random_run = value_runs(summary, "prescore_random", .1)["1"]
    first_search_rollouts = {value: sorted({run["searches"][0]["rollouts"] for run in value_runs(summary, "rollouts_per_action", value).values()})
                             for value in (1, 1.5, 2)}
    choice_searches = {row["value"]: searches_of(row["runs"]) for row in value_rows(summary) if row["setting"] == "child_score_weight"}
    final_choices = choice_searches[final_settings["child_score_weight"]]
    changed = inside["changed"]
    detailed = inside["records"][DETAILED_SEARCH]
    detailed_actions = detailed["searchTree"]["children"]
    detailed_chosen = next(action for action in detailed_actions if action["chosen"])
    detailed_best_own = max(detailed_actions, key=own_score_of)
    scores, visits = [action["finalScore"] for action in detailed_actions], [action["visits"] for action in detailed_actions]
    new_final, scored_final = draw_probabilities(scores, visits, final_settings["temperature"], final_settings["explore_weight"],
                                                 final_settings["level_influence"])
    new_start, scored_start = draw_probabilities(scores, visits, start["temperature"], final_settings["explore_weight"],
                                                 final_settings["level_influence"])
    most_visited = [chance for chance, visit in zip(scored_final, visits) if visit == max(visits)]
    score_step = .02
    prescore_range = final_settings["prescore_action_type"] + final_settings["prescore_layer"]
    seconds = [statistics.mean(search["seconds"] / search["rollouts"] for search in searches) for searches in facts["per_generation"]]
    earlier = monte_carlo_2_numbers()
    all_rollouts = statistics.mean(search["rollouts"] for search in facts["searches"])
    level_one, level_two, deeper = level_shares(searches_of(facts["final_runs"]))
    most_exploring = searches_of(value_runs(summary, "explore_weight", 10))
    least_exploring = searches_of(value_runs(summary, "explore_weight", 1))
    final_train = [facts["train_accuracy"][f"{facts['final']} seed {seed}"] for seed in SEEDS]
    once = inside["visits"][1] / sum(inside["visits"].values())
    budgets = rollout_budget_runs(summary, facts)
    groups = first_action_groups(summary, facts)
    common = max(groups, key=run_count_of)
    weakest = min((group for group in groups if group["runs"] >= 3), key=mean_accuracy_of_group)
    best_reference = max(summary["reference_validation_accuracy"].items(), key=value_of_item)
    early = facts["early_generation"]
    seed_table = DETAILED_SEARCH[0]
    seed_rows = best_own_against_chosen(facts, seed_table)
    seed_changed = [row for row in seed_rows if row["best_own"] is not row["chosen"]]
    seed_fell = [row for row in seed_changed if row["best_own"]["finalScore"] < row["best_own"]["ownScore"] - 5e-4]
    return f"""# Experiment 022: settings of the Boltzmann tree search on CIFAR-10

## Context

After every generation growingnn runs a simulation that chooses one action to change the network. The Boltzmann tree search is a new way to run this simulation. It does not score every possible action. It scores a limited number of candidates, each of them once, and uses what the previous simulation learned to decide which ones to try first. Nobody knew good values for its settings. This experiment checks eight of them on CIFAR-10, one after another, and looks at what happens inside the simulation.

> [!NOTE] **Every combination of settings ran on two seeds.** Two runs with the same settings and different seeds differ by {facts['seed_difference_mean']:.2f} in validation accuracy on average, and by up to {facts['seed_difference_max']:.2f}. A difference between two values that is smaller than that says little.

## How the Boltzmann tree search works

One simulation builds a tree. Its root is the current network. The first level holds single actions on it, the **root actions**; the second level holds a second action on top of one of them, and so on. Each **rollout** walks down this tree from the root and ends by scoring exactly one new candidate.

```text
Algorithm: one simulation of the Boltzmann tree search
Input:  the current network
        rollouts              # the budget: rollouts per root action x number of root actions, at most {training['max_rollouts']}
        temperature           # high: almost an even draw, low: almost always the best candidate
        explore_weight        # all not yet scored candidates of one place count like this many scored ones
        child_score_weight    # 0: scores below an action are ignored, 1: they replace its score
Output: the root action with the highest score S

Main:
1:  repeat rollouts times
2:      node <- the current network;  path <- empty
3:      repeat                                   # go down while the drawn candidate is already scored
4:          c <- DrawCandidate(node)
5:          if c is not scored yet then
6:              S(c) <- ScoreCandidate(c)
7:              leave this loop
8:          add c to path;  node <- c
9:      for each action a in path                # every action above the new candidate c
10:         w <- child_score_weight ^ (number of levels between a and c)
11:         S(a) <- (1 - w) * S(a) + w * S(c)
12: remember how each action type and layer scored, for the prescores of the next simulation
13: return the root action with the highest S

function DrawCandidate(node):
    the candidates of node are the actions possible on it; each not scored one has a prescore
    mean_S <- mean S of the scored candidates of node
    every scored candidate c:          P(c) ∝ exp((S(c) - mean_S) / temperature)
    all not scored ones together:      P    ∝ explore_weight,
                                       shared among them by exp(prescore / temperature)
    return a candidate drawn with these chances
    # "∝": the chance is this number divided by the sum of these numbers over all candidates of node.

function ScoreCandidate(c):
    copy the current network and apply the actions of path and the action of c
    train the copy for {training['scoring_epochs']} epochs on the simulation set ({training['simulation_set_fraction']:.0%} of the training images)
    return its accuracy                          # the own score of c; every candidate is scored once
```

Details the pseudocode leaves out:

- **Visits.** A candidate has 1 visit when it is scored and gets 1 more for every candidate scored below it later. The current network has as many visits as the simulation has rollouts. After {VISIT_PATIENCE} visits, every further visit halves the chance of a candidate in DrawCandidate, so rollouts do not return to the same candidate again and again.
- **Level influence.** The not yet scored candidates of a place count explore_weight × (2 × (1 − mean_S))^level_influence: explore_weight when the mean score of the place is 0.5, less when the scores there are already high. Level influence 0 turns this off.
- **Prescore.** The prescore of an action is higher when its action type and its layers scored well in the previous simulation; the settings "Prescore: action type" and "Prescore: layer" weigh these two parts. The first simulation of a run has no previous one, so there all prescores are equal.
- **Nothing left to draw.** When nothing below a candidate can be scored any more, it is closed and the rollout starts again from the root, so every rollout still scores one new candidate.

## Setup

Every run grows the same small network ({facts['start_parameters']:,} parameters at the start) on CIFAR-10 for {training['generations']} generations of {training['epochs']} epochs. After each generation but the last, a simulation chooses one action, so a run has {len(facts['generations'])} simulations. Data, starting network, training and scoring are those of the CIFAR-10 growth regression; only the search algorithm is different.

The settings were checked in the order of Table 1. All values of one setting ran on seeds 1 and 2 while the other settings kept their current values. The value with the highest mean validation accuracy was kept for the next checks. The validation accuracy of a run is the mean of its last 3 epochs. The settings after the last check are called the **final settings**.

{setup_table(summary)}

> [!CAPTION] Table 1. The eight checked settings, in the order they were checked. Start value: the value every setting had before its check.

Not checked or not finished:

- **Limit of rollouts:** every run allowed at most {training['max_rollouts']} rollouts per simulation.
- **Prescore for parameters:** 0 in every run. It only helps when the score also counts parameters, which it does not here.
- **Prescore: random** is not decided. {facts['runs']} of the {summary['total']} planned runs finished before the time limit of the server, and only one of the four runs of this check is among them.

## Which value of each setting was best?

![Validation accuracy of every checked value](/assets/experiments/{SETTINGS_CHART})

> [!CAPTION] Figure 1. One panel per setting, in the order they were checked. Each dot is one run: its validation accuracy (mean of the last 3 epochs), blue for seed 1 and orange for seed 2. The black line is the mean of the two seeds. "start" under a value marks the start value. The gray band marks the best value, which was kept for the next checks. From the second panel on, the gray band is always the same two runs.

**Answer: only the temperature changed, from {start['temperature']:g} to {final_settings['temperature']:g}. In every other check the start value was the best.** The final settings reached {final_values[0]:.3f} and {final_values[1]:.3f}, a mean of {final_mean:.3f}. No other combination came closer than {final_mean - closest:.3f} to that mean. This is the best combination measured, not proof that each single value is the best one: from the second check on, every check was won by the same two runs, so if they were lucky every start value wins without being better. The {len(facts['same_temperature'])} other runs at temperature {facts['final_temperature']:g} have a mean of {statistics.mean(facts['same_temperature']):.3f}, close to the {statistics.mean(facts['other_temperature']):.3f} of the {len(facts['other_temperature'])} runs at lower temperatures.

- **Temperature.** The three lower temperatures gave one good and one weak seed each; {final_settings['temperature']:g} gave two good ones. It is the highest value that was checked, so the best temperature may be higher still.
- **Child score weight.** Ignoring the scores below an action (0) was {final_mean - mean_accuracy(value_runs(summary, 'child_score_weight', 0)):.3f} worse; 0.25 was in between.
- **Explore weight.** Both other values were clearly worse, by {final_mean - mean_accuracy(value_runs(summary, 'explore_weight', 1)):.2f} and {final_mean - mean_accuracy(value_runs(summary, 'explore_weight', 10)):.2f}.
- **Level influence** and **Prescore: layer** changed little: within {max(final_mean - mean_accuracy(value_runs(summary, 'level_influence', 0)), final_mean - mean_accuracy(value_runs(summary, 'prescore_layer', 0)), final_mean - mean_accuracy(value_runs(summary, 'prescore_layer', .2))):.3f} of the final mean on every value.
- **More rollouts made the runs worse, which should not happen.** With 1.5 and 2 rollouts per root action the runs ended {final_mean - mean_accuracy(value_runs(summary, 'rollouts_per_action', 1.5)):.2f} and {final_mean - mean_accuracy(value_runs(summary, 'rollouts_per_action', 2)):.2f} lower. The difference comes from seed 2. On seed 1 all three budgets chose the same first action, "{budgets[1]['1']['first_action']}", had networks of about the same size after {early} actions ({budgets[1]['1']['parameters']:,}, {budgets[1.5]['1']['parameters']:,} and {budgets[2]['1']['parameters']:,} parameters) and ended at {budgets[1]['1']['accuracy']:.3f}, {budgets[1.5]['1']['accuracy']:.3f} and {budgets[2]['1']['accuracy']:.3f}. On seed 2, with 1.5 and 2 the first simulation chose "{budgets[1.5]['2']['first_action']}" (own score {budgets[1.5]['2']['own_score']:.3f}, the best of that simulation) instead of "{budgets[1]['2']['first_action']}" ({budgets[1]['2']['own_score']:.3f}). After {early} actions these networks had {budgets[1.5]['2']['parameters']:,} and {budgets[2]['2']['parameters']:,} parameters instead of {budgets[1]['2']['parameters']:,}, and they ended at {budgets[1.5]['2']['accuracy']:.3f} and {budgets[2]['2']['accuracy']:.3f}. So the larger simulation found the action with the better own score, and that action led to a worse run. Because of the limit of {training['max_rollouts']}, the three values differ mostly in the first simulations ({first_search_rollouts[1][0]}, {first_search_rollouts[1.5][0]} and {first_search_rollouts[2][0]} rollouts in the first one).
- **Prescore: action type.** Without it (0) the runs ended {final_mean - mean_accuracy(value_runs(summary, 'prescore_action_type', 0)):.2f} lower.
- **Prescore: random.** The one finished run, with a random share of 0.1, ended at {accuracy(random_run):.3f} on seed 1, the lowest accuracy of all runs of that seed.

## How did the runs train?

![Training accuracy, validation accuracy and parameters per epoch of every run](/assets/experiments/{TRAINING_CHART})

> [!CAPTION] Figure 2. All {facts['runs']} runs. Top: training accuracy after every epoch. Middle: validation accuracy. Bottom: parameters of the network on a log scale. Dark blue: the two runs with the final settings (seed 1 solid, seed 2 dashed). Gray: all other runs. Dotted line: the best of the four earlier Monte Carlo 2 runs of the same regression ({best_reference[0]}), its validation accuracy after the last epoch; those runs used older code and another machine. Vertical gray lines are generation boundaries ({training['epochs']} epochs per generation); a simulation applies one action at each boundary.

**Answer: the runs with the final settings are among the best from the middle of the run on, in training and in validation accuracy, and end near the best Monte Carlo 2 run.** They end at a training accuracy of {final_train[0]:.3f} and {final_train[1]:.3f}; over all runs it goes from {min(facts['train_accuracy'].values()):.3f} to {max(facts['train_accuracy'].values()):.3f}. The training accuracy is much smoother than the validation accuracy and shows the same order of the runs.

The runs part early. The bottom panel shows that some simulations chose actions that add many parameters in the first generations, and those runs end higher: the size of the network after only {early} actions already follows the final accuracy closely (correlation {facts['early_size_correlation']:.2f} with the logarithm of the parameters).

{first_action_table(summary, facts)}

> [!CAPTION] Table 2. All {facts['runs']} runs, grouped by the action their first simulation chose. Its own score: the own score of that action in the first simulation (mean over the runs of the row). Parameters after {early} actions: mean over the runs of the row. Validation accuracy: mean of the last 3 epochs of each run.

**The first simulation decides much of the run.** The {common['runs']} runs whose first simulation chose "{common['action']}" ended at {statistics.mean(common['accuracies']):.3f} on average; the {weakest['runs']} runs that chose "{weakest['action']}" ended at {statistics.mean(weakest['accuracies']):.3f}. The own scores of these two first actions are almost equal ({common['own_score']:.3f} and {weakest['own_score']:.3f}), so the own score does not tell which first action leads to the better run. Part of what Figure 1 shows is which of these nearly equal first actions a combination of settings happened to choose.

## What happens inside a simulation?

This part looks at the {inside['searches']} simulations of the two runs with the final settings.

![One simulation of the final settings with every scored candidate](/assets/experiments/{TREE_CHART})

> [!CAPTION] Figure 3. The simulation after generation {DETAILED_SEARCH[1]} of the final settings, seed {DETAILED_SEARCH[0]}. Every row is one scored candidate, drawn below the candidate it was tried on top of; candidates of one parent are in the order they were scored. Blue: root actions (level 1). Green: a second action (level 2). Yellow: a third action (level 3). The number in a circle is the candidate's visits: 1 for itself plus 1 for every candidate scored below it; on the current network it is the number of rollouts. Own score: the accuracy measured for the candidate. Score at the end: after the scores below it were mixed in; gray when it did not change. Blue band: the action the simulation chose.

How to read it: the simulation had {detailed['rollouts']} rollouts. {len(detailed_actions)} of them scored a root action. The other {detailed['rollouts'] - len(detailed_actions)} went back into one of these {len(detailed_actions)} and scored something below it. The root action with the best own score was "{short_action(detailed_best_own['action'])}" ({detailed_best_own['ownScore']:.3f}). It was visited {detailed_best_own['visits']} times, the candidates below it scored lower, and its score fell to {detailed_best_own['finalScore']:.3f}. The simulation chose "{short_action(detailed_chosen['action'])}", which had {detailed_chosen['visits']} visits and ended at {detailed_chosen['finalScore']:.3f}.

![The shape of all nine simulations of one run](/assets/experiments/{TREES_CHART})

> [!CAPTION] Figure 4. All nine simulations of the final settings, seed {DETAILED_SEARCH[0]}, as trees without names. The square on top is the current network. Each circle is one scored candidate, colored by its level; a larger circle has more visits. The dark ring marks the action the simulation chose.

{inside_table(facts)}

> [!CAPTION] Table 3. The simulations of the final settings, mean of the two seeds. Scored on a level: how many candidates of that level a simulation scored; the three columns sum to the rollouts. Deepest level and most visits: the highest value of the two seeds.

**Answer: a simulation scores about {inside['root_actions_scored']:.0f} root actions and spends the rest of its rollouts below them.** With the final settings a simulation has {inside['rollouts']:.0f} rollouts on average: {level_one:.0%} score a root action, {level_two:.0%} a second action and {deeper:.0%} a third or fourth one. No simulation stayed on level 1: {inside['deepest'][3] + inside['deepest'].get(4, 0)} of the {inside['searches']} reached level 3 and {inside['deepest'].get(4, 0)} reached level 4.

- **Many root actions are never scored.** In the {inside['searches_below_limit']} simulations below the limit of {training['max_rollouts']} rollouts, a simulation scored {inside['share_of_root_actions_scored']:.0%} of the root actions the network allowed.
- **The simulation returns to what it scored.** {once:.0%} of the scored root actions were never visited again. The others were visited up to {max(inside['visits'])} times; most stop at 4 or 5, because after {VISIT_PATIENCE} visits every visit halves the chance of a candidate.

### Which candidate does the next rollout draw?

![Chance of every candidate at the root at the end of the simulation of Figure 3](/assets/experiments/{PROBABILITIES_CHART})

> [!CAPTION] Figure 5. The root of the simulation of Figure 3, at its end: the chance of each scored root action, and of any new one, to be drawn by one more rollout. Dark blue: with the final temperature. Gray: the same scores and visits with the start temperature. Computed from the recorded scores and visits with the choice rule of the search algorithm.

**Answer: with the final temperature the draw is almost even among the scored candidates, and the visits decide more than the scores.** In Figure 5 the scores of the {len(detailed_actions)} root actions differ by up to {max(scores) - min(scores):.3f}. The one with {min(visits)} visits has a chance of {scored_final[visits.index(min(visits))]:.0%}. The {len(most_visited)} with {max(visits)} visits have {min(most_visited):.0%} to {max(most_visited):.0%} each, because every visit after the third halved their chance. A new root action is drawn with {new_final:.0%}.

- **What the temperature does:** a candidate that scores {score_step:g} above the average is {math.exp(score_step / final_settings['temperature']):.2f} times as likely as an average one at temperature {final_settings['temperature']:g}, and {math.exp(score_step / start['temperature']):.2f} times at the start temperature {start['temperature']:g}. With the start temperature the same simulation would draw a new root action with {new_start:.0%} instead of {new_final:.0%}.
- **The temperature also sets how much the prescore counts.** With the prescore weights {final_settings['prescore_action_type']:g} and {final_settings['prescore_layer']:g}, the best possible prescore is {prescore_range:g} above the worst. At temperature {final_settings['temperature']:g} that makes a new candidate {math.exp(prescore_range / final_settings['temperature']):.1f} times as likely; at {start['temperature']:g} it was about {round(math.exp(prescore_range / start['temperature']), -1):.0f} times. So the change of the temperature also turned the memory of the previous simulation from a strong rule into a weak hint.

### Do the settings change the shape of the tree?

![On which level the rollouts score their candidate](/assets/experiments/{LEVELS_CHART})

> [!CAPTION] Figure 6. Each bar is one combination of settings: the final settings on top, below it the combinations that differ in the named setting. The bar splits all rollouts of its {len(final_choices)} simulations by the level of the candidate they scored. Right: how many root actions a simulation scored on average.

**Answer: yes, and in the expected direction.** Explore weight 10 scores {statistics.mean(search['root_actions_scored'] for search in most_exploring):.0f} root actions per simulation and almost never goes to level 3. Explore weight 1 scores only {statistics.mean(search['root_actions_scored'] for search in least_exploring):.0f} and goes deepest. Level influence 0 tries more new candidates when the scores are high, so its trees are wider and flatter. The temperature changes the shape little.

## Do the scores below an action change the final choice?

The simulation takes the root action with the highest score at the end. This score is the own score of the action, mixed with the scores of the candidates scored below it. So the simulation may take another action than the one with the best own score.

{best_own_table(facts, seed_table)}

> [!CAPTION] Table 4. The nine simulations of Figure 4 (final settings, seed {seed_table}). For each: the root action with the best own score and the action the simulation chose, with their visits and their score before and after the scores below them were mixed in. "the same action": the simulation chose the action with the best own score.

**Answer: yes, in {len(seed_changed)} of the 9 simulations of Table 4, and mostly because the action with the best own score lost score.** In {len(seed_fell)} of these {len(seed_changed)} simulations the candidates below the action with the best own score scored lower, its score fell by {statistics.mean(row['best_own']['ownScore'] - row['best_own']['finalScore'] for row in seed_fell):.3f} on average, and it ended below the chosen action. In the other {len(seed_changed) - len(seed_fell)} the chosen action gained from the candidates below it. The action that fell was not always the one with the most visits: on this seed the two had {statistics.mean(row['best_own']['visits'] for row in seed_changed):.1f} and {statistics.mean(row['chosen']['visits'] for row in seed_changed):.1f} visits on average.

{choice_table(summary)}

> [!CAPTION] Table 5. Each row: all simulations of the two runs with that child score weight (9 simulations per run). Third column: simulations that chose the root action with the best own score. Fourth column: simulations where another root action had the best own score, so the scores below changed the choice. Last column: how much lower the own score of the chosen action was than the best own score, on average.

With the final settings the scores below changed the choice in {len(final_choices) - sum(map(is_best_own_score, final_choices))} of {len(final_choices)} simulations. With child score weight 0 the scores below are ignored and the simulation always takes the best own score. With the final weight of {final_settings['child_score_weight']:g} it mostly takes another action, whose own score is {statistics.mean(search['best_own_score'] - search['chosen_own_score'] for search in final_choices):.3f} lower on average.

{visits_table(facts)}

> [!CAPTION] Table 6. The root actions of the {inside['searches']} simulations of the final settings, grouped by their visits. Last column: how much the scores below changed the score of the action, on average.

**Why: a candidate below an action mostly scores lower than the action itself.** It is the action plus one more action, scored after the same {training['scoring_epochs']} epochs. It scored lower than its parent in {inside['children_lower']:.0%} of the {inside['children']} cases, by {-inside['children_difference']:.3f} on average. So every visit lowers the score of a root action: one visited 4 or more times lost {-statistics.mean(inside['change_by_visits'][4]):.3f} or more of its score, while the best own score of a simulation is only {inside['best_minus_second']:.3f} above the second best. In the {len(changed)} simulations of both seeds where the choice changed, the action with the best own score had {statistics.mean(one['best_own_visits'] for one in changed):.1f} visits and lost {statistics.mean(one['best_own_lost'] for one in changed):.3f}; the chosen action had {statistics.mean(one['chosen_visits'] for one in changed):.1f} visits.

This is the opposite of what a tree search should do: looking more closely at a good action should make it more certain, not push it down. The runs with child score weight {final_settings['child_score_weight']:g} still ended higher than those with 0 (Figure 1), but that is one pair of runs per value, within the spread between seeds. So it is not shown whether mixing in the scores below helps or hurts; it is shown that the final choice depends on how often an action happened to be visited.

## How long does a simulation take?

{cost_table(facts)}

> [!CAPTION] Table 7. Mean over all {facts['runs']} runs. One rollout builds one candidate network and scores it ({training['scoring_epochs']} epochs of training on the simulation set).

**Answer: about {facts['search_minutes']:.0f} minutes, and the time is set by the number of rollouts, not by a time limit.** A simulation stops when its rollouts are used. One rollout takes {facts['seconds_per_rollout']:.1f} seconds on average, so a simulation with {all_rollouts:.0f} rollouts takes about {facts['search_minutes']:.0f} minutes. The shortest simulation took {facts['shortest_search'] / 60:.1f} minutes and the longest {facts['longest_search'] / 60:.1f}.

- **A rollout gets slower as the network grows,** from {seconds[0]:.1f} to {seconds[-1]:.1f} seconds, because scoring trains a larger network.
- **Simulating is {facts['search_share']:.0%} of the time of a run.** A run takes {facts['run_minutes']:.0f} minutes: {facts['search_minutes'] * len(facts['generations']):.0f} minutes in its {len(facts['generations'])} simulations and the rest in the {training['generations'] * training['epochs']} epochs of normal training.
- How the time of a rollout splits between building the candidate and training it was not recorded.

## How does it compare with Monte Carlo 2?

Monte Carlo 2 is the search algorithm growingnn used before. It scores every root action at least once and many of them several times.

{reference_table(facts)}

> [!CAPTION] Table 8. A complete training run is one training of {training['generations']} generations with its {len(facts['generations'])} simulations. Candidates scored per simulation: for the Boltzmann tree search the rollouts; for Monte Carlo 2 its measurements, as the mean over its runs and, in brackets, the lowest and highest run. Accuracy: validation accuracy after the last epoch. The four Monte Carlo 2 runs are earlier runs of the same regression, with older code and on another machine.

**Answer: the same accuracy level with about a third of the scorings.** A simulation of the Boltzmann tree search scores {all_rollouts:.0f} candidates; a simulation of Monte Carlo 2 scored {statistics.mean(earlier['scorings']):.0f} on average. All {facts['runs']} Boltzmann tree search runs together, good and weak settings, have a mean accuracy of {statistics.mean(facts['final_accuracies']):.3f}; the four Monte Carlo 2 runs have {statistics.mean(facts['reference']):.3f}. The final settings ended above the best Monte Carlo 2 run on one seed and below it on the other.

The number of scorings can be compared. The minutes cannot be compared directly, because the Monte Carlo 2 runs used another machine and older code. This is a comparison of levels, not yet a controlled one in the same code.

## Summary

- **Final settings:** temperature {final_settings['temperature']:g} instead of {start['temperature']:g}; every other setting stays at its start value (child score weight {final_settings['child_score_weight']:g}, explore weight {final_settings['explore_weight']:g}, level influence {final_settings['level_influence']:g}, one rollout per root action, prescore weights {final_settings['prescore_action_type']:g} and {final_settings['prescore_layer']:g}, no random share). They reached {final_values[0]:.3f} and {final_values[1]:.3f}.
- **How sure:** it is the best combination measured on both seeds. Single values are not shown to be best: the same two runs win every check, and seeds differ by {facts['seed_difference_mean']:.2f} on average.
- **More rollouts made the runs worse.** On seed 2 the larger simulations chose a first action with a slightly better own score, which led to a much smaller network and a worse run.
- **The first simulation decides much of the run,** while the own scores of the competing first actions are almost equal.
- **Inside a simulation:** about {inside['rollouts']:.0f} rollouts score {inside['root_actions_scored']:.0f} root actions ({inside['share_of_root_actions_scored']:.0%} of those the network allows), the rest goes two to four levels deep.
- **Temperature {final_settings['temperature']:g} makes the draw almost even.** Visits and the explore weight decide where a rollout goes, more than the scores and the prescore.
- **The scores below an action changed the final choice in {len(changed)} of {inside['searches']} simulations,** because a candidate below an action mostly scores lower: the actions explored most lose the most.
- **Cost:** about {facts['search_minutes']:.0f} minutes per simulation, set by the rollouts. About a third of the scorings of Monte Carlo 2 at the same accuracy level.
- **Open:** the limit of {training['max_rollouts']} rollouts, the prescore for parameters and the random share were not checked or not decided.
"""


def run_count_of(group: dict) -> int:
    return group["runs"]


def mean_accuracy_of_group(group: dict) -> float:
    return statistics.mean(group["accuracies"])


def value_of_item(item: tuple) -> float:
    return item[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("chart", nargs="?", choices=sorted(CHARTS), help="draw only this chart")
    chosen = parser.parse_args().chart
    summary = read_json(RUNS / "summary.json")
    facts = facts_of(summary)
    check_claims(summary, facts)
    for name, (draw, file_name) in CHARTS.items():
        if chosen in (None, name):
            draw(summary, facts)
            print(f"wrote {(ASSETS / file_name).relative_to(ROOT)}")
    if chosen is None:
        REPORT.write_text(report(summary, facts), encoding="utf-8")
        SNAPSHOT.write_text(json.dumps({"script": SCRIPT, "results": RUNS.relative_to(ROOT).as_posix(),
                                        "status": summary["status"], "done": summary["done"], "total": summary["total"],
                                        "code_version": next(RUNS.glob("code_version_*.txt")).read_text(encoding="utf-8").split()[1],
                                        "training": summary["training"], "start_settings": summary["start_settings"],
                                        "final_settings": facts["final_settings"], "checks": summary["checks"],
                                        "reference_validation_accuracy": summary["reference_validation_accuracy"],
                                        "monte_carlo_2_searches": MONTE_CARLO_2_SEARCHES,
                                        "runs": summary["runs"]}, indent=1), encoding="utf-8")
        print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
