"""Report 023 (Boltzmann search): its charts, and its part on Experiment 035.

The report text is written by hand, except the part between EXP035_START and EXP035_END: this script writes it from
the results of Experiment 035 (experiments/exp035_boltzmann_search_regression.py), finished or still running.

Everything is drawn from the snapshot SNAPSHOT. Every part of it whose run files are in the runs folder is first read
again from them: the replays of Experiments 029 and 032, the training of the tree search runs of Experiment 027 and of
every Boltzmann search run (Experiments 030, 031, 033 and 035), and every search of the run with 7 rollouts per action.
Two parts come only from the snapshot, because their run files are not in this repository: the Monte Carlo 2 runs of
report 017, and the tree search runs of Experiment 024 (copied from a report snapshot on the branch
work/filtering-prescore). The script only reads run files. The two block diagrams (023-tree-search-blocks.png and
023-boltzmann-search-blocks.png) hold no results.

    python documentation/website/scripts/generate_experiment_023_report.py
    python documentation/website/scripts/generate_experiment_023_report.py --runs <folder that holds the runs>
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-023-boltzmann-search.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-023-boltzmann-search.json"
RUNS = ROOT / "experiments/output/train_cifar10/runs"
REPLAYS_029 = "exp029_searches_on_measured_actions/results.json"
REPLAYS_032 = "exp032_rollouts_per_action/choices/results.json"
MEASURED_RUN = "exp033_boltzmann_search_settings/base/seed_1"
TREE_SEARCH_RUN = "exp027_tree_search_child_rule/children_count/seed_1"
EXP035 = "exp035_boltzmann_search_regression"
EXP035_START = "<!-- Experiment 035: written by documentation/website/scripts/generate_experiment_023_report.py -->"
EXP035_END = "<!-- end of Experiment 035 -->"

MONTE_CARLO_2 = "Monte Carlo 2 (report 017)"
TRAINING_RUNS = {  # key: (the search, seed, run folder in the runs folder; None: the run is only in the snapshot)
    "monte_carlo_2_seed_1": (MONTE_CARLO_2, 1, None),
    "monte_carlo_2_seed_2": (MONTE_CARLO_2, 2, None),
    "exp027_experiment_024_settings_seed_1": ("Tree search, settings of Exp 024 (Exp 027)", 1,
                                          "exp027_tree_search_child_rule/report_022_settings/seed_1"),
    "exp027_children_count_seed_1": ("Tree search, last version (Exp 027)", 1,
                                     TREE_SEARCH_RUN),
    "exp027_children_ignored_seed_1": ("Last version, children ignored (Exp 027)", 1,
                                       "exp027_tree_search_child_rule/children_ignored/seed_1"),
    "exp030_seed_1": ("1 rollout per action, T 0.005 (Exp 030)", 1, "exp030_boltzmann_search/seed_1"),
    "exp031_seed_1": ("4 rollouts per action, T 0.005 (Exp 031)", 1, "exp031_boltzmann_search_more_rollouts/seed_1"),
    "exp031_seed_2": ("4 rollouts per action, T 0.005 (Exp 031)", 2, "exp031_boltzmann_search_more_rollouts/seed_2"),
    "exp031_seed_3": ("4 rollouts per action, T 0.005 (Exp 031)", 3, "exp031_boltzmann_search_more_rollouts/seed_3"),
    "exp033_rollouts_4_seed_1": ("4 rollouts per action, T 0.0025 (Exp 033)", 1,
                                 "exp033_boltzmann_search_settings/rollouts_4/seed_1"),
    "exp033_rollouts_7_seed_1": ("7 rollouts per action, T 0.0025 (Exp 033)", 1, MEASURED_RUN),
    "exp033_rollouts_10_seed_1": ("10 rollouts per action, T 0.0025 (Exp 033)", 1,
                                  "exp033_boltzmann_search_settings/rollouts_10/seed_1"),
    "exp033_temperature_0.00125_seed_1": ("7 rollouts per action, T 0.00125 (Exp 033)", 1,
                                          "exp033_boltzmann_search_settings/temperature_0.00125/seed_1"),
    "exp033_temperature_0.005_seed_1": ("7 rollouts per action, T 0.005 (Exp 033)", 1,
                                        "exp033_boltzmann_search_settings/temperature_0.005/seed_1"),
    "exp033_scoring_5_seed_1": ("7 rollouts, T 0.0025, 5 scoring epochs (Exp 033)", 1,
                                "exp033_boltzmann_search_settings/scoring_5_epochs/seed_1"),
    "exp033_scoring_20_seed_1": ("7 rollouts, T 0.0025, 20 scoring epochs (Exp 033)", 1,
                                 "exp033_boltzmann_search_settings/scoring_20_epochs/seed_1"),
}
SETTINGS = {  # the setting of every finished Boltzmann search run: rollouts per action, scoring epochs, temperature
    "exp030_seed_1": (1, 10, 0.005), "exp033_scoring_5_seed_1": (7, 5, 0.0025),
    "exp031_seed_1": (4, 10, 0.005), "exp031_seed_2": (4, 10, 0.005), "exp031_seed_3": (4, 10, 0.005),
    "exp033_rollouts_4_seed_1": (4, 10, 0.0025), "exp033_rollouts_7_seed_1": (7, 10, 0.0025),
    "exp033_temperature_0.00125_seed_1": (7, 10, 0.00125), "exp033_temperature_0.005_seed_1": (7, 10, 0.005),
    "exp033_rollouts_10_seed_1": (10, 10, 0.0025),
}
SETTING_COLUMNS = {  # the columns of the settings chart, from the least to the most measuring, with their group
    (1, 10): "little", (7, 5): "little", (4, 10): "some", (7, 10): "enough", (10, 10): "enough"}
SETTING_GROUPS = {"enough": ("at least 7 rollouts with 10 scoring epochs", "#08519c"),
                  "some": ("4 rollouts", "#4a98c9"), "little": ("1 rollout, or 5 scoring epochs", "#8a8f98")}
BETTER_PANELS = ("exp033_rollouts_7_seed_1", "exp033_temperature_0.00125_seed_1", "exp033_rollouts_10_seed_1",
                 "exp033_temperature_0.005_seed_1")
TREE_SEARCH_PANELS = ("exp027_experiment_024_settings_seed_1", "exp027_children_count_seed_1",
                      "exp027_children_ignored_seed_1")
FIRST_SEARCHES = (  # the searches that measured most first; the run with 20 scoring epochs was stopped
    "exp033_rollouts_10_seed_1", "exp033_rollouts_7_seed_1", "exp033_temperature_0.00125_seed_1",
    "exp033_temperature_0.005_seed_1", "exp033_scoring_20_seed_1", "exp033_scoring_5_seed_1",
    "exp033_rollouts_4_seed_1", "exp031_seed_1", "exp031_seed_2", "exp031_seed_3", "exp030_seed_1")
SAME_NETWORK_AND_SCORING = FIRST_SEARCHES[:4] + ("exp033_rollouts_4_seed_1",)  # Exp 033 with 10 scoring epochs
REPLAYED_SEARCHES = {  # Experiment 029: the search, and its name in the chart
    "Tree search: Today": "tree search, best settings of Exp 024",
    "Tree search: and patience 8, decay 0.8 (proposed)": "tree search, settings proposed after Exp 026",
    "Boltzmann search": "Boltzmann search (T 0.005)",
}
TEMPERATURES_032 = (0.0025, 0.005, 0.01, 0.02)
EXP031_REPLAY = "4 rollouts per action, at most 4 for one (031)"

EPOCHS_PER_GENERATION, GENERATIONS = 30, 10
LAST_EPOCHS = 10
LAST_EPOCHS_OF_EXP024 = 3  # Experiment 024 kept only the mean of the last 3 epochs of a run
WIDENED_FIRST = 5_000  # parameters after the first action: widening to 32 channels gives 10,528, others at most 2,960
BOLTZMANN_COLOR, MONTE_CARLO_2_COLOR = "tab:blue", "tab:orange"
CHOSEN_COLOR, ONE_ROLLOUT_COLOR = "#1baf7a", "#cccccc"
ACTION_NAMES = {"( Widen Conv": "Widen Conv Layer", "( Add Seq Conv": "+Seq Conv Layer",
                "( Add Res Conv": "+Res Conv Layer"}
FURTHEST_BEHIND = -8  # the searches chart ends here, in accuracy points; actions further behind are only counted
DOT_HEIGHTS = (-.27, .27, -.12, .12, -.2, .03, .2, -.04)  # neighbours in a row do not cover each other
TREE_SEARCH_COLOR = "tab:brown"
TEMPERATURE_COLOR = dict(zip(TEMPERATURES_032, ("tab:blue", "tab:purple", "tab:brown", "tab:gray")))
REPLAY_COLOR = dict(zip(REPLAYED_SEARCHES.values(), ("tab:gray", "tab:brown", "tab:blue")))
BLOCK_COLORS = {"step": ("#f3f4f6", "#6b7280"), "training": ("#dbeafe", "tab:blue"), "result": ("#dcfce7", "tab:green")}
DIAGRAM_INK, NOT_MEASURED_COLOR = "#374151", "#9ca3af"


# Reading the runs -------------------------------------------------------------------------------

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def curves_of_run(folder: Path) -> dict:
    """Training and validation accuracy and parameters of every epoch, from the board of the run."""
    epochs = read_json(folder / "board/metrics/training.json")["epochs"]
    return {"train_acc": [epoch["trainAcc"] for epoch in epochs], "val_acc": [epoch["valAcc"] for epoch in epochs],
            "parameters": [epoch["paramCount"] for epoch in epochs], "finished": (folder / "run.json").is_file()}


def searches_of_run(folder: Path) -> list[dict]:
    """Every search of a run: each action with its parameters, prescore, scores in the order measured, and choice."""
    searches = []
    paths = sorted((folder / "board/simulations").glob("simulation_gen_*.json"), key=lambda path: int(path.stem[15:]))
    for path in paths:
        record = read_json(path)
        candidates = [{"action": candidate["action"].strip(), "parameters": candidate["paramCount"],
                       "prescore": candidate["prescore"], "scores": candidate["measuredScores"],
                       "chosen": bool(candidate["chosen"])} for candidate in record["candidates"]]
        searches.append({"generation": record["generation"], "rollouts": record["rollouts"],
                         "minutes": round(record["durationSec"] / 60, 1), "candidates": candidates})
    return searches


def tree_searches_of_run(folder: Path) -> list[dict]:
    """Every tree search of a run: each root action with the score S it was chosen by (with its children), its own
    score, its rollouts (one for itself and one for every candidate below it), and the choice."""
    searches = []
    paths = sorted((folder / "board/simulations").glob("simulation_gen_*.json"), key=lambda path: int(path.stem[15:]))
    for path in paths:
        record = read_json(path)
        candidates = [{"action": action["action"].strip(), "score": action["finalScore"],
                       "own_score": action["ownScore"], "rollouts": action["visits"], "chosen": bool(action["chosen"])}
                      for action in record["searchTree"]["children"]]
        searches.append({"generation": record["generation"], "rollouts": record["rollouts"],
                         "minutes": round(record["durationSec"] / 60, 1), "candidates": candidates})
    return searches


def replays_029(results: dict) -> dict:
    """The gain of the compared searches at each number of trainings per action, and what one short score says."""
    gains = {name: [] for name in REPLAYED_SEARCHES.values()}
    for search in results["searches"]:
        if search["search"] in REPLAYED_SEARCHES:
            gains[REPLAYED_SEARCHES[search["search"]]].append(
                {"trainings_per_action": search["trainings_per_action"], "mean": search["gain"]["mean"],
                 "interval_95": search["gain"]["interval_95"]})
    one_score = results["scorings"][0]
    return {"networks": len(results["networks"]),
            "actions": sum(len(network["actions"]) for network in results["networks"]), "gains": gains,
            "one_short_score": {"scoring": one_score["scoring"],
                                **{key: one_score[key]["mean"] for key in (
                                    "correlation_with_value", "correlation_between_seeds",
                                    "correlation_of_the_mean_over_seeds", "spread_between_actions",
                                    "spread_between_seeds")}},
            "children": {key: value["mean"] for key, value in results["children"].items()}}


def replays_032(results: dict) -> list[dict]:
    return [{"setting": search["setting"], "rollouts_per_action": search["rollouts_per_action"],
             "temperature": search["temperature"], "mean": search["gain"]["mean"],
             "interval_95": search["gain"]["interval_95"], "more_than_usual": search["more_than_usual"]["mean"],
             "more_than_usual_interval_95": search["more_than_usual"]["interval_95"]}
            for search in results["searches"]]


def updated_snapshot(runs: Path) -> dict:
    """The snapshot, with every part whose run files are in *runs* read again from them."""
    snapshot = read_json(SNAPSHOT) if SNAPSHOT.is_file() else {}
    training = snapshot.setdefault("training", {})
    for key, (search, seed, folder) in TRAINING_RUNS.items():
        if folder is not None and (runs / folder / "board/metrics/training.json").is_file():
            training[key] = {"search": search, "seed": seed, **curves_of_run(runs / folder)}
    for folder in sorted((runs / EXP035).glob("seed_*")):
        if (folder / "board/metrics/training.json").is_file():
            seed = int(folder.name.removeprefix("seed_"))
            training[f"exp035_seed_{seed}"] = {"search": "Boltzmann search, defaults (Exp 035)", "seed": seed,
                                               **curves_of_run(folder)}
    if (runs / EXP035 / "progress.json").is_file():
        snapshot["exp035_progress"] = read_json(runs / EXP035 / "progress.json")
    if (runs / REPLAYS_029).is_file():
        snapshot["replays_029"] = replays_029(read_json(runs / REPLAYS_029))
    if (runs / REPLAYS_032).is_file():
        snapshot["replays_032"] = replays_032(read_json(runs / REPLAYS_032))
    if (runs / MEASURED_RUN / "board/simulations").is_dir():
        snapshot["measurements"] = searches_of_run(runs / MEASURED_RUN)
    if (runs / TREE_SEARCH_RUN / "board/simulations").is_dir():
        snapshot["tree_measurements"] = tree_searches_of_run(runs / TREE_SEARCH_RUN)
    for key in FIRST_SEARCHES:
        folder = runs / TRAINING_RUNS[key][2]
        if (folder / "board/simulations/simulation_gen_0.json").is_file():
            snapshot.setdefault("first_searches", {})[key] = searches_of_run(folder)[0]
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    return snapshot


# Numbers of a run -------------------------------------------------------------------------------

def accuracy_of_the_last_epochs(run: dict) -> float:
    return statistics.fmean(run["val_acc"][-LAST_EPOCHS:])


def widened_first(run: dict) -> bool:
    """Whether the first action widened a convolution to 32 channels, the one large first action there is."""
    return len(run["parameters"]) > EPOCHS_PER_GENERATION and run["parameters"][EPOCHS_PER_GENERATION] > WIDENED_FIRST


def save(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"drawn: {ASSETS / name}")


# Block diagrams ---------------------------------------------------------------------------------

def diagram_axis(width: float, height: float):
    """An empty drawing area measured in inches."""
    fig, axis = plt.subplots(figsize=(width, height))
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)
    axis.set_aspect("equal")
    axis.axis("off")
    return fig, axis


def draw_arrow(axis, start: tuple[float, float], end: tuple[float, float], color: str = DIAGRAM_INK,
               style: str = "-") -> None:
    axis.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.5, "ls": style,
                                                        "shrinkA": 0, "shrinkB": 0, "mutation_scale": 13})


def draw_block_chain(axis, blocks: list[tuple[str, str]], bottom: float, width: float, height: float,
                     gap: float) -> list[float]:
    """Blocks (text, kind) from left to right with arrows between them; returns the middle of each block."""
    middles = []
    for position, (text, kind) in enumerate(blocks):
        left = .1 + position * (width + gap)
        face, edge = BLOCK_COLORS[kind]
        axis.add_patch(FancyBboxPatch((left, bottom), width, height, boxstyle="round,pad=0,rounding_size=.1",
                                      facecolor=face, edgecolor=edge, lw=1.5))
        axis.text(left + width / 2, bottom + height / 2, text, ha="center", va="center", fontsize=11, linespacing=1.4)
        if position:
            draw_arrow(axis, (left - gap, bottom + height / 2), (left, bottom + height / 2))
        middles.append(left + width / 2)
    return middles


def draw_way_back(axis, start_x: float, end_x: float, edge_y: float, turn_y: float, text: str) -> None:
    """An arrow that leaves the chain at start_x, runs along turn_y and comes back to the chain at end_x."""
    axis.plot([start_x, start_x, end_x], [edge_y, turn_y, turn_y], color=DIAGRAM_INK, lw=1.5)
    draw_arrow(axis, (end_x, turn_y), (end_x, edge_y))
    axis.text((start_x + end_x) / 2, turn_y + (.08 if turn_y > edge_y else -.08), text, ha="center",
              va="bottom" if turn_y > edge_y else "top", fontsize=11.5, color=DIAGRAM_INK)


def draw_tree_example(axis) -> None:
    """A made-up search tree in which one rollout goes down to a new child."""
    network = (3.6, 2.55)
    root_actions = [(1.6, 1.55), (2.6, 1.55), (3.6, 1.55), (4.6, 1.55), (5.6, 1.55)]
    children = [(1.9, .5), (2.6, .5), (3.3, .5)]  # of the second root action
    for x, y in root_actions:
        axis.plot([network[0], x], [network[1], y], color="#d1d5db", lw=1.3, zorder=1)
    for x, y in children:
        axis.plot([root_actions[1][0], x], [root_actions[1][1], y], color="#d1d5db", lw=1.3, zorder=1)
    axis.plot([network[0], root_actions[1][0], children[2][0]], [network[1], root_actions[1][1], children[2][1]],
              color=BOLTZMANN_COLOR, lw=3, zorder=2)
    axis.plot(*network, "s", color="black", ms=15, zorder=3)
    for position, (x, y) in enumerate(root_actions):
        scored = position < 3
        axis.plot(x, y, "o", ms=16, zorder=3, mfc="#6b7280" if scored else "white",
                  mec="#6b7280" if scored else NOT_MEASURED_COLOR)
    for x, y in children[:2]:
        axis.plot(x, y, "o", ms=16, color="#6b7280", zorder=3)
    axis.plot(*children[2], "o", ms=16, color=BOLTZMANN_COLOR, zorder=3)
    axis.annotate("", xy=(2.8, 1.48), xytext=(3.42, .66), zorder=4,
                  arrowprops={"arrowstyle": "-|>", "color": "tab:red", "lw": 1.6, "ls": "--", "mutation_scale": 13,
                              "connectionstyle": "arc3,rad=.45"})
    for y, name in ((network[1], "network now"), (1.55, "root actions"), (.5, "children")):
        axis.text(.1, y, name, va="center", fontsize=11.5, color=DIAGRAM_INK)


def draw_legend_column(axis, left: float, top: float, rows: list[tuple[dict, str]]) -> None:
    """A marker or a line, and its meaning, one below the other."""
    for position, (style, meaning) in enumerate(rows):
        y = top - .43 * position
        if style.get("marker"):
            axis.plot(left, y, **style)
        else:
            axis.plot([left - .15, left + .15], [y, y], **style)
        axis.text(left + .32, y, meaning, va="center", fontsize=11.5, color=DIAGRAM_INK)


def draw_tree_search_blocks() -> None:
    """How one Boltzmann tree search works: its steps as a chain, and one rollout in a small tree."""
    fig, axis = diagram_axis(11.2, 6)
    bottom, height = 4.15, 1.05
    middles = draw_block_chain(axis, [
        ("List the\nroot actions", "step"), ("Draw one:\nbetter score,\nhigher chance", "step"),
        ("Scored\nalready?", "step"), ("Apply, train\n10 epochs,\nscore", "training"),
        ("Mix it into\nthe scores\nabove it", "step"), ("Return the\nbest root\naction", "result"),
    ], bottom, 1.53, height, .36)
    draw_way_back(axis, middles[2], middles[1], bottom + height, bottom + height + .35,
                  "yes: go down, draw among its children")
    axis.text((middles[2] + middles[3]) / 2, bottom + height / 2 + .08, "no", ha="center", fontsize=11.5,
              color=DIAGRAM_INK)
    draw_way_back(axis, middles[4], middles[1], bottom, bottom - .35,
                  "next rollout, until the budget is used (1 to 2 rollouts per root action)")
    axis.text(.1, 3.05, "One rollout in the tree (example)", fontsize=12, fontweight="bold")
    draw_tree_example(axis)
    draw_legend_column(axis, 6.75, 2.55, [
        ({"marker": "o", "ms": 11, "color": "#6b7280"}, "scored: trained once"),
        ({"marker": "o", "ms": 11, "mfc": "white", "mec": NOT_MEASURED_COLOR}, "not scored yet: only a prescore"),
        ({"color": BOLTZMANN_COLOR, "lw": 3}, "the way of this rollout"),
        ({"marker": "o", "ms": 11, "color": BOLTZMANN_COLOR}, "new child: trained and scored now"),
        ({"color": "tab:red", "lw": 1.6, "ls": "--"}, "its score changes the score above it")])
    save(fig, "023-tree-search-blocks.png")


def draw_boltzmann_search_blocks() -> None:
    """How one Boltzmann search works: its steps as a chain, and what it knows of the actions at the end."""
    fig, axis = diagram_axis(11.2, 5.75)
    bottom, height = 4.3, 1.05
    middles = draw_block_chain(axis, [
        ("List the\nactions, once", "step"), ("Draw one:\nbetter mean,\nhigher chance", "step"),
        ("Apply, train\n10 epochs,\nscore", "training"), ("Add the score\nto this action's\nscores", "step"),
        ("Return the\naction with the\nbest mean", "result"),
    ], bottom, 1.75, height, .55)
    draw_way_back(axis, middles[3], middles[1], bottom, bottom - .35, "next rollout (7 per possible action)")
    axis.text(.1, 3.2, "What the search knows at the end (example)", fontsize=12, fontweight="bold")
    rows = [  # name, the places of its scores (made up), what the row shows
        ("action A", (4.2, 4.45, 4.6, 4.75, 4.9, 5.05), "chosen"), ("action B", (4.0, 4.2, 4.45, 4.6, 4.8), "measured"),
        ("action C", (5.2,), "measured"), ("action D", (2.6, 3.0), "measured"), ("action E", (), "not measured")]
    for position, (name, scores, state) in enumerate(rows):
        y = 2.7 - .46 * position
        color = "tab:green" if state == "chosen" else "#6b7280"
        axis.text(.1, y, name, va="center", fontsize=11.5, color=DIAGRAM_INK)
        axis.plot([1.2, 5.7], [y, y], color="#e5e7eb", lw=1, zorder=1)
        axis.plot(scores, [y] * len(scores), "o", color=color, ms=8, alpha=.55, mec="none", zorder=2)
        if scores:
            mean = statistics.fmean(scores)
            axis.plot([mean, mean], [y - .17, y + .17], color=color, lw=3, zorder=3)
        else:
            axis.text(3.45, y, "not measured yet, only a prescore", ha="center", va="center", fontsize=11.5,
                      color="#6b7280", backgroundcolor="white")
    draw_arrow(axis, (1.2, .45), (5.7, .45), color=NOT_MEASURED_COLOR)
    axis.text(3.45, .36, "score", ha="center", va="top", fontsize=11.5, color=DIAGRAM_INK)
    draw_legend_column(axis, 6.45, 2.7, [
        ({"marker": "o", "ms": 8, "color": "#6b7280", "alpha": .55}, "one score, each with a new training seed"),
        ({"marker": "|", "ms": 13, "mew": 3, "color": "#6b7280"}, "mean score"),
        ({"marker": "o", "ms": 8, "color": "tab:green"}, "chosen: best mean score")])
    axis.text(6.3, 1.2, "Action C was measured only once: its high\nscore can be luck, so it cannot win.",
              va="center", fontsize=11.5, color=DIAGRAM_INK, linespacing=1.4)
    save(fig, "023-boltzmann-search-blocks.png")


# Charts -----------------------------------------------------------------------------------------

def chart_tree_search_first_actions(snapshot: dict) -> None:
    """Every run of Experiment 024: which action its first search chose, and where the run ended."""
    runs_of_action: dict[str, list[dict]] = {}
    for run in snapshot["tree_search_runs"]:
        runs_of_action.setdefault(run["first_action"], []).append(run)
    best_first = sorted(runs_of_action.items(),
                        key=lambda item: -statistics.fmean(run["validation_accuracy"] for run in item[1]))
    fig, axis = plt.subplots(figsize=(5.6, 4.6))
    for position, (action, runs) in enumerate(best_first):
        for run in runs:
            axis.plot(100 * run["validation_accuracy"], position, "o", ms=8, mec="#4b5563", alpha=.8,
                      mfc="#4b5563" if run["seed"] == 1 else "white")
        mean = statistics.fmean(run["validation_accuracy"] for run in runs)
        first_score = statistics.fmean(run["score_in_first_search"] for run in runs)
        axis.plot([100 * mean] * 2, [position - .32, position + .32], color="black", lw=2, zorder=3)
        axis.text(1.03, position, f"{first_score:.3f}", transform=axis.get_yaxis_transform(), va="center", fontsize=9)
        print(f"Experiment 024, first action {action}: {len(runs)} runs (seeds {sorted(run['seed'] for run in runs)}), "
              f"mean {mean:.3f}, score in the first search {first_score:.3f}")
    axis.text(1.03, -1, "score in the\nfirst search", transform=axis.get_yaxis_transform(), va="center", fontsize=8.5,
              color="gray")
    axis.set_yticks(range(len(best_first)),
                    [f"{action} ({len(runs)} run{'s' if len(runs) > 1 else ''})" for action, runs in best_first],
                    fontsize=9)
    axis.set_ylim(len(best_first) - .4, -.6)
    axis.set_xlabel("Validation accuracy (%), mean of the last 3 epochs")
    axis.grid(True, axis="x", alpha=.3)
    axis.legend(handles=[
        Line2D([], [], marker="o", ls="", ms=8, color="#4b5563", label="run of seed 1"),
        Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec="#4b5563", label="run of seed 2"),
        Line2D([], [], color="black", lw=2, label="mean of the runs")], fontsize=8.5, ncol=3, columnspacing=1,
        loc="lower center", bbox_to_anchor=(.3, 1))
    save(fig, "023-tree-search-first-action.png")


def print_tree_search_next_to_monte_carlo_2(snapshot: dict) -> None:
    """The runs of Experiment 024 next to Monte Carlo 2 on the same seed, both with the measure of Experiment 024."""
    for seed in (1, 2):
        reference = statistics.fmean(
            snapshot["training"][f"monte_carlo_2_seed_{seed}"]["val_acc"][-LAST_EPOCHS_OF_EXP024:])
        accuracies = [run["validation_accuracy"] for run in snapshot["tree_search_runs"] if run["seed"] == seed]
        better = sum(accuracy > reference for accuracy in accuracies)
        print(f"Experiment 024, seed {seed}: mean {statistics.fmean(accuracies):.1%}, {min(accuracies):.1%} to "
              f"{max(accuracies):.1%}; Monte Carlo 2 {reference:.1%}, {better} of {len(accuracies)} runs above it")


def chart_replays(snapshot: dict) -> None:
    """Left: tree searches and the Boltzmann search replayed on measured actions (Experiment 029). Right: the
    Boltzmann search with more rollouts and other temperatures (Experiment 032)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 4.4))
    for name, points in snapshot["replays_029"]["gains"].items():
        points = sorted(points, key=lambda point: point["trainings_per_action"])
        budget = [point["trainings_per_action"] for point in points]
        left.plot(budget, [100 * point["mean"] for point in points], "o-", color=REPLAY_COLOR[name], label=name)
        left.fill_between(budget, [100 * point["interval_95"][0] for point in points],
                          [100 * point["interval_95"][1] for point in points], color=REPLAY_COLOR[name], alpha=.12)
        print(f"Experiment 029, {name}: " + ", ".join(f"{point['trainings_per_action']:g} per action "
                                                      f"{100 * point['mean']:.2f}" for point in points))
    left.set_xlabel("Trainings per possible action")
    left.set_ylabel("Gain over a random action (accuracy points)")
    left.set_title("a) Tree search and Boltzmann search (Exp 029)", fontsize=10)
    left.set_ylim(top=6.4)
    left.legend(fontsize=8.5, loc="upper left")
    for temperature in TEMPERATURES_032:
        points = sorted((search for search in snapshot["replays_032"]
                         if search["temperature"] == temperature and search["setting"] != EXP031_REPLAY),
                        key=lambda search: search["rollouts_per_action"])
        right.plot([point["rollouts_per_action"] for point in points], [100 * point["mean"] for point in points],
                   "o-", color=TEMPERATURE_COLOR[temperature], label=f"temperature {temperature:g}")
        print(f"Experiment 032, temperature {temperature:g}: "
              + ", ".join(f"{point['rollouts_per_action']} {100 * point['mean']:.2f}" for point in points))
    [exp031] = [search for search in snapshot["replays_032"] if search["setting"] == EXP031_REPLAY]
    right.plot([4], [100 * exp031["mean"]], "s", color="black", ms=7,
               label="4 rollouts, at most 4 per action (Exp 031)")
    print(f"Experiment 032, Exp 031 settings: {100 * exp031['mean']:.2f}")
    right.set_xlabel("Rollouts per possible action")
    right.set_ylabel("Gain over a random action (accuracy points)")
    right.set_title("b) Rollouts and temperature (Exp 032)", fontsize=10)
    right.set_ylim(bottom=.55)
    right.legend(fontsize=8.5, loc="lower right")
    for axis in (left, right):
        axis.grid(True, alpha=.3)
    fig.tight_layout()
    save(fig, "023-replays.png")


def mark_generations(axes) -> None:
    """A gray line at every generation boundary, a tick at every second one, generation numbers on top."""
    total = EPOCHS_PER_GENERATION * GENERATIONS
    for axis in axes:
        axis.set_xlim(0, total)
        axis.xaxis.set_major_locator(MultipleLocator(2 * EPOCHS_PER_GENERATION))
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.3)
        for boundary in range(EPOCHS_PER_GENERATION, total, EPOCHS_PER_GENERATION):
            axis.axvline(boundary + .5, color="#cccccc", lw=.8, zorder=0)
    top = axes[0].secondary_xaxis("top")
    top.set_xticks([EPOCHS_PER_GENERATION * (generation + .5) for generation in range(GENERATIONS)],
                   [str(generation) for generation in range(GENERATIONS)])
    top.tick_params(length=0, labelsize=8)
    top.set_xlabel("Generation", fontsize=8)


def mean_of_the_last_epochs(values: list[float]) -> list[float]:
    """At every epoch the mean of the last LAST_EPOCHS values, fewer at the start."""
    return [statistics.fmean(values[max(0, end - LAST_EPOCHS):end]) for end in range(1, len(values) + 1)]


def plot_run(axes, run: dict, color: str, name: str) -> tuple[int, float, str, str]:
    """Validation accuracy (every epoch dotted, its running mean solid), training accuracy and parameters (thousands),
    one axis each. Returns where the line ends, its last-epochs accuracy, its color and the label for its end."""
    validation, training, size = axes
    epochs = range(1, len(run["val_acc"]) + 1)
    validation.plot(epochs, run["val_acc"], color=color, lw=.8, ls=":", alpha=.55, zorder=3)
    validation.plot(epochs, mean_of_the_last_epochs(run["val_acc"]), color=color, lw=1.8, zorder=4)
    training.plot(epochs, run["train_acc"], color=color, lw=2.2, zorder=4)
    size.plot(epochs, [parameters / 1000 for parameters in run["parameters"]], color=color, lw=2.2,
              drawstyle="steps-mid")
    last = accuracy_of_the_last_epochs(run)
    label = f"{last:.1%}{'' if run['finished'] else ' so far'}"
    ends = [round(value, 3) for value in run["val_acc"][EPOCHS_PER_GENERATION - 1::EPOCHS_PER_GENERATION]]
    print(f"{name}: {len(run['val_acc'])} epochs, last {LAST_EPOCHS} epochs: validation {last:.4f}, training "
          f"{statistics.fmean(run['train_acc'][-LAST_EPOCHS:]):.4f}; {run['parameters'][-1]:,} parameters"
          f"{'' if run['finished'] else ' (not finished)'}; validation at the end of each generation {ends}; "
          f"parameters per generation {run['parameters'][::EPOCHS_PER_GENERATION]}")
    return len(run["val_acc"]), last, color, label


def print_epochs_ahead(name: str, run: dict, reference: dict) -> None:
    """In how many epochs of each generation the running mean of the validation accuracy is above the reference."""
    pairs = list(zip(mean_of_the_last_epochs(run["val_acc"]), mean_of_the_last_epochs(reference["val_acc"])))
    ahead = [sum(own > other for own, other in pairs[start:start + EPOCHS_PER_GENERATION])
             for start in range(0, len(pairs), EPOCHS_PER_GENERATION)]
    print(f"{name}: epochs ahead of Monte Carlo 2 in each generation {ahead}, from generation 2 on {sum(ahead[2:])}")


def label_line_ends(axis, endings: list[tuple[int, float, str, str]]) -> None:
    """The label of each line at its end; of two close labels the higher one moves up and the lower one down."""
    best_first = sorted(endings, key=lambda ending: -ending[1])
    close = len(best_first) == 2 and best_first[0][1] - best_first[1][1] < .03
    for position, (epoch, last, color, label) in enumerate(best_first):
        shift = (6 if position == 0 else -6) if close else 0
        axis.annotate(label, (epoch, last), xytext=(4, shift), textcoords="offset points", color=color, fontsize=8,
                      va="center", zorder=5, bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 1})


def chart_training(snapshot: dict, panels: tuple[str, ...], references: dict[str, str], name: str) -> None:
    """One column per run in *panels*, each next to the Monte Carlo 2 run *references* names for it (if any): validation
    accuracy, training accuracy and parameters below each other."""
    training = snapshot["training"]
    is_tree_search = panels[0] in TREE_SEARCH_PANELS
    color = TREE_SEARCH_COLOR if is_tree_search else BOLTZMANN_COLOR
    fig, grid = plt.subplots(3, len(panels), figsize=(min(10, 3.4 * len(panels)), 6.6), sharex=True, sharey="row",
                             squeeze=False, height_ratios=(3, 2, 1.4), gridspec_kw={"hspace": .1, "wspace": .32})
    for column, key in enumerate(panels):
        axes = grid[:, column]
        endings = [plot_run(axes, training[key], color, key)]
        reference = references.get(key)
        if reference in training:
            endings.append(plot_run(axes, training[reference], MONTE_CARLO_2_COLOR, f"{reference} (panel of {key})"))
            print_epochs_ahead(key, training[key], training[reference])
        label_line_ends(axes[0], endings)
        name_of_panel = training[key]["search"].replace(" (Exp", "\n(Exp")
        axes[0].set_title(f"{name_of_panel}, seed {training[key]['seed']}", fontsize=8.5, pad=26)
        axes[2].set_xlabel("Epoch")
        mark_generations(axes)
    for axis, label in zip(grid[:, 0], ("Validation accuracy", "Training accuracy", "Parameters\n(thousands)")):
        axis.set_ylabel(label)
    grid[0, 0].set_ylim(.3, .9)
    grid[1, 0].set_ylim(.3, 1)
    grid[2, 0].set_ylim(bottom=0)
    handles = [
        Line2D([], [], color=color, lw=2.2, label="Boltzmann tree search" if is_tree_search else "Boltzmann search"),
        Line2D([], [], color=MONTE_CARLO_2_COLOR, lw=2.2, label="Monte Carlo 2, same seed"),
        Line2D([], [], color="gray", lw=1.8, label=f"validation: mean of the last {LAST_EPOCHS} epochs"),
        Line2D([], [], color="gray", lw=.8, ls=":", label="validation: every epoch")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .045), ncol=min(4, 2 * len(panels)),
               fontsize=8.5)
    save(fig, name)


def chart_settings(snapshot: dict) -> None:
    """Every finished Boltzmann search run by its setting (left) and by the size it reached (right), next to Monte Carlo
    2. The color is the group of the setting, the marker says what the first action was."""
    training = snapshot["training"]
    fig, (by_setting, by_size) = plt.subplots(1, 2, figsize=(10, 4.9), sharey=True, width_ratios=(1.75, 1),
                                              gridspec_kw={"wspace": .05})
    columns = list(SETTING_COLUMNS)
    for column, setting in enumerate(columns):
        keys = sorted((key for key in SETTINGS if SETTINGS[key][:2] == setting),
                      key=lambda key: accuracy_of_the_last_epochs(training[key]))
        color = SETTING_GROUPS[SETTING_COLUMNS[setting]][1]
        labels = []  # of each point: accuracy, x, temperature, seeds; two points with almost the same accuracy share one
        for key in keys:
            run = training[key]
            accuracy = 100 * accuracy_of_the_last_epochs(run)
            marker = "o" if widened_first(run) else "^"
            if labels and accuracy - labels[-1]["accuracy"] < 1:
                x = labels[-1]["x"] = column + .06
                labels[-1]["seeds"].append(run["seed"])
            else:
                x = column - .12
                labels.append({"accuracy": accuracy, "x": x, "temperature": SETTINGS[key][2], "seeds": [run["seed"]]})
            by_setting.plot(x, accuracy, marker, color=color, ms=10, mec="white", zorder=3)
            by_size.plot(run["parameters"][-1] / 1000, accuracy, marker, color=color, ms=10, mec="white", zorder=3)
            reference = training.get(f"monte_carlo_2_seed_{run['seed']}")
            difference = "no Monte Carlo 2 run" if reference is None else (
                f"{accuracy - 100 * accuracy_of_the_last_epochs(reference):+.1f} points against Monte Carlo 2")
            print(f"{SETTINGS[key]} {key}: {accuracy:.1f}%, {difference}, {run['parameters'][-1]:,} parameters, "
                  f"{'widened' if widened_first(run) else 'small action'} first")
        for label in labels:
            seeds = f"seed{'s' if len(label['seeds']) > 1 else ''} {', '.join(map(str, label['seeds']))}"
            by_setting.annotate(f"T {label['temperature']}\n{seeds}", (label["x"], label["accuracy"]), xytext=(8, 0),
                                textcoords="offset points", va="center", fontsize=8, zorder=2,
                                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    references = [training[f"monte_carlo_2_seed_{seed}"] for seed in (1, 2)]
    for reference in references:
        accuracy = 100 * accuracy_of_the_last_epochs(reference)
        for axis in (by_setting, by_size):
            axis.axhline(accuracy, color=MONTE_CARLO_2_COLOR, lw=1.2, zorder=1)
        by_size.plot(reference["parameters"][-1] / 1000, accuracy, "^", color=MONTE_CARLO_2_COLOR, ms=10, mec="white",
                     zorder=3)
    levels = " and ".join(f"{accuracy_of_the_last_epochs(reference):.1%}" for reference in references)
    by_setting.text(-.42, 79.2, f"Monte Carlo 2: {levels} (seeds 1 and 2)", color="#b45309", fontsize=8.5)
    by_setting.set_xticks(range(len(columns)), [f"{rollouts} rollout{'s' if rollouts > 1 else ''}\n{epochs} epochs"
                                                for rollouts, epochs in columns])
    by_setting.set_xlim(-.5, len(columns) - .35)
    by_setting.set_ylim(67, 88)
    by_setting.yaxis.set_major_locator(MultipleLocator(5))
    by_setting.set_xlabel("Rollouts per action and scoring epochs of each (more measuring to the right)")
    by_setting.set_ylabel(f"Validation accuracy (%), mean of the last {LAST_EPOCHS} epochs")
    by_setting.set_title("a) By setting", fontsize=10)
    by_size.set_xlabel("Parameters at the end (thousands)")
    by_size.set_title("b) By size of the network", fontsize=10)
    for axis in (by_setting, by_size):
        axis.grid(True, axis="y", alpha=.3)
        axis.set_axisbelow(True)
    handles = [Line2D([], [], marker="s", ls="", color=color, ms=9, label=label)
               for label, color in SETTING_GROUPS.values()]
    handles += [Line2D([], [], marker="s", ls="", color=MONTE_CARLO_2_COLOR, ms=9, label="Monte Carlo 2"),
                Line2D([], [], marker="o", ls="", color="#555555", ms=9, label="first action: widen to 32 channels"),
                Line2D([], [], marker="^", ls="", color="#555555", ms=9, label="first action: a small one")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.03), ncol=3, fontsize=8.5)
    save(fig, "023-settings.png")


def best_mean_score(candidates: list[dict], large: bool) -> float | None:
    """The best mean score of the large actions (widening to 32 channels) or of the small ones, among the actions
    measured more than once; None when there is none."""
    means = [statistics.fmean(candidate["scores"]) for candidate in candidates
             if len(candidate["scores"]) > 1 and (candidate["parameters"] > WIDENED_FIRST) == large]
    return max(means, default=None)


def print_pooled_first_scores(first_searches: dict[str, dict]) -> None:
    """The first searches of Experiment 033 with 10 scoring epochs measured the same actions on the same start
    network, so their scores can be put together."""
    scores_of_action: dict[tuple[str, int], list[float]] = {}
    for key in SAME_NETWORK_AND_SCORING:
        for candidate in first_searches[key]["candidates"]:
            scores_of_action.setdefault((candidate["action"], candidate["parameters"]), []).extend(candidate["scores"])
    spreads = [statistics.stdev(scores) for scores in scores_of_action.values() if len(scores) > 20]
    print(f"first searches of {len(SAME_NETWORK_AND_SCORING)} runs together: one score of an action varies by "
          f"{statistics.fmean(spreads):.4f} (standard deviation)")
    for (action, parameters), scores in sorted(scores_of_action.items(), key=lambda item: -statistics.fmean(item[1])):
        print(f"  {statistics.fmean(scores):.4f} of {len(scores)} scores, {parameters:,} parameters: "
              f"{short_action_name(action)}")


def print_first_searches(snapshot: dict) -> None:
    """What the first search of every run chose, and how far the best widening to 32 channels was ahead of the best
    small action in it, in accuracy points."""
    for key in FIRST_SEARCHES:
        candidates, run = snapshot["first_searches"][key]["candidates"], snapshot["training"][key]
        chosen = next(candidate for candidate in candidates if candidate["chosen"])
        lead = 100 * (best_mean_score(candidates, large=True) - best_mean_score(candidates, large=False))
        print(f"first search of {key}: chose {short_action_name(chosen['action'])} ({chosen['parameters']:,}); widening "
              f"ahead by {lead:+.2f} points; the run is at {accuracy_of_the_last_epochs(run):.1%} after "
              f"{len(run['val_acc'])} epochs")
    print_pooled_first_scores(snapshot["first_searches"])


def chosen_and_runner_up(candidates: list[dict]) -> tuple[dict, dict]:
    """The chosen action, and the other action with the best mean among those measured more than once."""
    chosen = next(candidate for candidate in candidates if candidate["chosen"])
    measured_again = [candidate for candidate in candidates if len(candidate["scores"]) > 1 and candidate is not chosen]
    return chosen, max(measured_again, key=lambda candidate: statistics.fmean(candidate["scores"]))


def measurements_until_the_choice_leads(candidates: list[dict]) -> int:
    """After how many measurements of every action the chosen one has the best mean and keeps it to the end. An action
    with fewer measurements counts with all it has; actions measured once cannot be chosen and are left out."""
    chosen, _ = chosen_and_runner_up(candidates)
    measured_again = [candidate for candidate in candidates if len(candidate["scores"]) > 1]
    last_without_the_lead = 0
    for count in range(1, max(len(candidate["scores"]) for candidate in candidates) + 1):
        leader = max(measured_again, key=lambda candidate: statistics.fmean(candidate["scores"][:count]))
        if leader is not chosen:
            last_without_the_lead = count
    return last_without_the_lead + 1


def short_action_name(action: str) -> str:
    """'( Widen Conv Action: ['conv1', 'channels', 32, 7] )' becomes 'Widen Conv conv1 channels'."""
    name, _, arguments = action.strip(" ()").partition(":")
    words = [word.strip(" '[]") for word in arguments.split(",")][:2]
    return " ".join([name.replace(" Action", "").replace(" Layer", "").strip(), *words])


def share_of_noise_from_the_shared_seed(candidates: list[dict]) -> float:
    """How much of the spread of one action's scores around its mean comes from the training seed they share with the
    other actions: the n-th score of every action is trained with the same seed. Actions with at least 4 scores."""
    actions = [candidate["scores"] for candidate in candidates if len(candidate["scores"]) >= 4]
    residuals = [[score - statistics.fmean(scores) for score in scores] for scores in actions]
    offset_of_seed = {}
    for position in range(max(len(scores) for scores in actions)):
        at_position = [residual[position] for residual in residuals if len(residual) > position]
        if len(at_position) >= 3:
            offset_of_seed[position] = statistics.fmean(at_position)
    every_residual = [value for residual in residuals for value in residual]
    left_over = [value - offset_of_seed.get(position, 0.0) for residual in residuals
                 for position, value in enumerate(residual)]
    return 1 - statistics.pvariance(left_over) / statistics.pvariance(every_residual)


def points_behind_the_chosen(candidate: dict, chosen: dict) -> float:
    """The mean score of an action minus that of the chosen one, in accuracy points."""
    return 100 * (statistics.fmean(candidate["scores"]) - statistics.fmean(chosen["scores"]))


def layer_added_by(action: str) -> str:
    """The kind of an action, with the names of report 020."""
    return next(name for start, name in ACTION_NAMES.items() if action.startswith(start))


def rows_of_the_tree_search(searches: list[dict]) -> list[dict]:
    """Every search as one row of the chart: the score and the rollouts of each action, and what to write beside it."""
    rows = []
    for search in searches:
        chosen = next(candidate for candidate in search["candidates"] if candidate["chosen"])
        children = chosen["rollouts"] - 1
        rows.append({
            "generation": search["generation"],
            "dots": [(candidate["score"], candidate["rollouts"], candidate["chosen"])
                     for candidate in search["candidates"]],
            "text": f"{len(search['candidates'])} actions, {search['rollouts']} rollouts,\n"
                    f"chosen: {layer_added_by(chosen['action'])},\n"
                    f"1 score, {children or 'no'} {'child' if children == 1 else 'children'}: {chosen['score']:.1%}"})
    return rows


def rows_of_the_boltzmann_search(searches: list[dict]) -> list[dict]:
    """The same for the Boltzmann search, where the score of an action is the mean of its measurements."""
    rows = []
    for search in searches:
        chosen, _ = chosen_and_runner_up(search["candidates"])
        rows.append({
            "generation": search["generation"],
            "dots": [(statistics.fmean(candidate["scores"]), len(candidate["scores"]), candidate["chosen"])
                     for candidate in search["candidates"]],
            "text": f"{len(search['candidates'])} actions, {search['rollouts']} rollouts,\n"
                    f"chosen: {layer_added_by(chosen['action'])},\n"
                    f"{len(chosen['scores'])} scores, mean {statistics.fmean(chosen['scores']):.1%}"})
    return rows


def draw_searches(axis, rows: list[dict], color: str) -> None:
    """One row per search: a dot per action at its distance to the chosen one, larger with more rollouts."""
    for row, search in enumerate(rows):
        chosen_score, chosen_rollouts = next((score, rollouts) for score, rollouts, chosen in search["dots"] if chosen)
        others = sorted([(100 * (score - chosen_score), rollouts) for score, rollouts, chosen in search["dots"]
                         if not chosen], reverse=True)
        for position, (behind, rollouts) in enumerate(others):
            if behind >= FURTHEST_BEHIND:
                axis.scatter([behind], [row + DOT_HEIGHTS[position % len(DOT_HEIGHTS)]], s=dot_size(rollouts), lw=.6,
                             color=ONE_ROLLOUT_COLOR if rollouts == 1 else color, zorder=3,
                             edgecolor="#6b6a66" if rollouts == 1 else "white")
        further_left = sum(behind < FURTHEST_BEHIND for behind, _ in others)
        if further_left:
            axis.text(FURTHEST_BEHIND - .15, row, f"◂ {further_left} more", va="center", ha="right", fontsize=8,
                      color="#6b6a66")
        axis.scatter([0], [row], s=dot_size(chosen_rollouts) + 60, color=CHOSEN_COLOR, edgecolor="white", lw=1, zorder=4)
        axis.text(1.01, row, search["text"], transform=axis.get_yaxis_transform(), va="center", fontsize=8.5)
    axis.set_yticks(range(len(rows)), [f"after\ngeneration {search['generation']}" for search in rows], fontsize=9)
    axis.set_ylim(len(rows) - .5, -.5)
    axis.set_xlim(FURTHEST_BEHIND - .85, .4)  # room on the left for the number of actions further behind
    axis.set_xticks(range(FURTHEST_BEHIND, 1))
    axis.tick_params(axis="y", length=0)
    axis.grid(True, axis="x", alpha=.4)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.set_xlabel("Score of the action against the chosen one (accuracy points)          better →")


def add_dot_legend(axis, color: str, one_rollout: str, more_rollouts: str) -> None:
    axis.legend(handles=[
        Line2D([], [], color=ONE_ROLLOUT_COLOR, marker="o", ms=6, ls="", mec="#6b6a66", mew=.5, label=one_rollout),
        Line2D([], [], color=color, marker="o", ms=9, ls="", mec="white", label=more_rollouts),
        Line2D([], [], color=CHOSEN_COLOR, marker="o", ms=12, ls="", mec="white", label="chosen")],
        loc="upper center", bbox_to_anchor=(.5, -.09), ncol=3, fontsize=9, frameon=False)


def dot_size(rollouts: int) -> float:
    """The area of an action's dot."""
    return 22 + 6 * rollouts


def print_tree_search(search: dict) -> None:
    """The numbers of one tree search that the report names."""
    best_first = sorted(search["candidates"], key=lambda candidate: -candidate["score"])
    chosen = next(candidate for candidate in best_first if candidate["chosen"])
    best_third = best_first[:round(len(best_first) / 3)]
    print(f"tree search after generation {search['generation']}: {len(best_first)} actions, "
          f"{sum(candidate['rollouts'] == 1 for candidate in best_first)} without a child, {search['rollouts']} "
          f"rollouts ({sum(candidate['rollouts'] for candidate in best_third) / search['rollouts']:.0%} on the best "
          f"third of the actions), {search['minutes']} min; chosen {short_action_name(chosen['action'])} with "
          f"{chosen['rollouts'] - 1} children, has the best score {chosen is best_first[0]}, the best own score "
          f"{chosen is max(best_first, key=lambda candidate: candidate['own_score'])}; 2nd "
          f"{100 * (best_first[1]['score'] - chosen['score']):+.2f} points")


def print_search(search: dict) -> None:
    """The numbers of one search that the report names."""
    candidates = search["candidates"]
    chosen, runner_up = chosen_and_runner_up(candidates)
    best_first = sorted(candidates, key=lambda candidate: -statistics.fmean(candidate["scores"]))
    best_third = best_first[:round(len(candidates) / 3)]
    share = sum(len(candidate["scores"]) for candidate in best_third) / search["rollouts"]
    within_a_point = sum(points_behind_the_chosen(candidate, chosen) > -1 for candidate in candidates) - 1
    print(f"search after generation {search['generation']}: {len(candidates)} actions, "
          f"{sum(len(candidate['scores']) == 1 for candidate in candidates)} measured once, {search['rollouts']} "
          f"rollouts ({share:.0%} on the best third of the actions), {search['minutes']} min; chosen "
          f"{short_action_name(chosen['action'])} mean {statistics.fmean(chosen['scores']):.4f} of "
          f"{len(chosen['scores'])}; 2nd {short_action_name(runner_up['action'])} "
          f"{points_behind_the_chosen(runner_up, chosen):+.2f} points, {within_a_point} others within one point; the "
          f"shared seed explains {share_of_noise_from_the_shared_seed(candidates):.0%} of the spread of one score; the "
          f"chosen action leads for good after {measurements_until_the_choice_leads(candidates)} measurements of every "
          f"action")


def chart_both_searches(snapshot: dict) -> None:
    """Every search of one tree search run and of one Boltzmann search run, one dot per action."""
    tree_run = snapshot["training"]["exp027_children_count_seed_1"]
    run = snapshot["training"]["exp033_rollouts_7_seed_1"]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 13.4))
    draw_searches(top, rows_of_the_tree_search(snapshot["tree_measurements"]), TREE_SEARCH_COLOR)
    draw_searches(bottom, rows_of_the_boltzmann_search(snapshot["measurements"]), BOLTZMANN_COLOR)
    top.set_title("a) Boltzmann tree search: 2 rollouts per action "
                  f"(the run ended at {accuracy_of_the_last_epochs(tree_run):.1%})", fontsize=11, loc="left")
    bottom.set_title("b) Boltzmann search: 7 rollouts per action "
                     f"(the run ended at {accuracy_of_the_last_epochs(run):.1%})", fontsize=11, loc="left")
    add_dot_legend(top, TREE_SEARCH_COLOR, "scored once", "scored once, with children (larger: more of them)")
    add_dot_legend(bottom, BOLTZMANN_COLOR, "measured once", "measured again (larger: more often)")
    for search in snapshot["tree_measurements"]:
        print_tree_search(search)
    for search in snapshot["measurements"]:
        print_search(search)
    for name in ("tree_measurements", "measurements"):
        print(f"{name}: {sum(search['minutes'] for search in snapshot[name]) / 60:.1f} hours in the searches of the run")
    fig.tight_layout(h_pad=2)
    save(fig, "023-both-searches.png")


# Experiment 035 ---------------------------------------------------------------------------------

def experiment_035_runs(snapshot: dict) -> dict[int, dict]:
    return {run["seed"]: run for key, run in snapshot["training"].items() if key.startswith("exp035_")}


def experiment_035_section(snapshot: dict, chart: str | None) -> str:
    """The results of Experiment 035 so far, as markdown."""
    runs = experiment_035_runs(snapshot)
    progress = snapshot.get("exp035_progress")
    finished = {seed: run for seed, run in runs.items() if run["finished"]}
    if progress is None or not runs:
        return ("Pending: Experiment 035 has not trained a seed yet. Its results will be here, next to Monte Carlo 2 "
                "on seeds 1 and 2.")
    lines = []
    if progress["status"] != "complete":
        running = f", seed {progress['running_seed']} is running" if progress.get("running_seed") else ""
        lines.append(f"Partial: {len(finished)} of {progress['total']} seeds finished{running}, updated "
                     f"{progress['updated_at']}. The conclusion needs all seeds.\n")
    lines += ["| Seed | Boltzmann search | Parameters | Monte Carlo 2 | Parameters | Difference |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for seed, run in sorted(runs.items()):
        accuracy = accuracy_of_the_last_epochs(run)
        reference = snapshot["training"].get(f"monte_carlo_2_seed_{seed}")
        state = "" if run["finished"] else " (so far)"
        if reference is None:
            mc2_cells, difference = "- | -", "-"
        else:
            mc2_accuracy = accuracy_of_the_last_epochs(reference)
            mc2_cells = f"{mc2_accuracy:.1%} | {reference['parameters'][-1]:,}"
            difference = f"{100 * (accuracy - mc2_accuracy):+.1f} points" if run["finished"] else "-"
        lines.append(f"| {seed} | {accuracy:.1%}{state} | {run['parameters'][-1]:,} | {mc2_cells} | {difference} |")
    lines.append(f"\n> [!CAPTION] Table 6. Validation accuracy as the mean of the last {LAST_EPOCHS} epochs, and "
                 "parameters at the end. Monte Carlo 2 has no result for seed 3: that run of report 017 was stopped.")
    if chart is not None:
        lines.append(f"\n![Experiment 035 training](/assets/experiments/{chart})\n\n> [!CAPTION] Figure 9. Every "
                     "seed of Experiment 035 (blue) next to Monte Carlo 2 on the same seed (orange). Top: validation "
                     "accuracy of every epoch (dotted) and its mean over the last 10 epochs (solid), which ends at the "
                     "number on the right. Middle: training accuracy. Bottom: parameters in thousands. Gray lines: "
                     "generation boundaries (30 epochs each); one action is applied at each.")
    return "\n".join(lines)


def write_experiment_035_section(snapshot: dict) -> None:
    runs = experiment_035_runs(snapshot)
    chart = None
    if runs:
        keys = tuple(f"exp035_seed_{seed}" for seed in sorted(runs))
        chart_training(snapshot, keys, {key: f"monte_carlo_2_seed_{key[-1]}" for key in keys},
                       "023-regression.png")
        chart = "023-regression.png"
    report = REPORT.read_text(encoding="utf-8")
    before, rest = report.split(EXP035_START)
    _, after = rest.split(EXP035_END)
    section = experiment_035_section(snapshot, chart)
    REPORT.write_text(f"{before}{EXP035_START}\n{section}\n{EXP035_END}{after}", encoding="utf-8")
    print(f"wrote the Experiment 035 part of {REPORT.relative_to(ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, default=RUNS, help="the folder that holds the runs")
    arguments = parser.parse_args()
    snapshot = updated_snapshot(arguments.runs)
    draw_tree_search_blocks()
    draw_boltzmann_search_blocks()
    chart_tree_search_first_actions(snapshot)
    chart_replays(snapshot)
    print_tree_search_next_to_monte_carlo_2(snapshot)
    chart_training(snapshot, TREE_SEARCH_PANELS, dict.fromkeys(TREE_SEARCH_PANELS, "monte_carlo_2_seed_1"),
                   "023-tree-search-training.png")
    chart_settings(snapshot)
    chart_training(snapshot, BETTER_PANELS, dict.fromkeys(BETTER_PANELS, "monte_carlo_2_seed_1"), "023-training.png")
    print_first_searches(snapshot)
    chart_both_searches(snapshot)
    write_experiment_035_section(snapshot)


if __name__ == "__main__":
    main()
