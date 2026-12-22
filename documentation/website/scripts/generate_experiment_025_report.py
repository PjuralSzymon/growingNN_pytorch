"""Report 025 (Boltzmann search): its charts, and its part on Experiment 035.

The report text is written by hand, except the part between EXP035_START and EXP035_END: this script writes it from
the results of Experiment 035 (experiments/exp035_boltzmann_search_regression.py), finished or still running.

Everything is drawn from the snapshot SNAPSHOT. Every part of it whose run files are in the runs folder is first read
again from them: the replays of Experiments 029 and 032, the training of every Boltzmann search run (Experiments 030,
031, 033 and 035), and every search of the run with 7 rollouts per action. The Monte Carlo 2 runs of report 017 come
only from the snapshot: their run files are not in this repository. The script only reads run files.

    python documentation/website/scripts/generate_experiment_025_report.py
    python documentation/website/scripts/generate_experiment_025_report.py --runs <folder that holds the runs>
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator, MultipleLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-025-boltzmann-search.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-025-boltzmann-search.json"
RUNS = ROOT / "experiments/output/train_cifar10/runs"
REPLAYS_029 = "exp029_searches_on_measured_actions/results.json"
REPLAYS_032 = "exp032_rollouts_per_action/choices/results.json"
MEASURED_RUN = "exp033_boltzmann_search_settings/base/seed_1"
EXP035 = "exp035_boltzmann_search_regression"
EXP035_START = "<!-- Experiment 035: written by documentation/website/scripts/generate_experiment_025_report.py -->"
EXP035_END = "<!-- end of Experiment 035 -->"

MONTE_CARLO_2 = "Monte Carlo 2 (report 017)"
TRAINING_RUNS = {  # key: (the search, seed, run folder in the runs folder; None: the run is only in the snapshot)
    "monte_carlo_2_seed_1": (MONTE_CARLO_2, 1, None),
    "monte_carlo_2_seed_2": (MONTE_CARLO_2, 2, None),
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
SETTING_PANELS = ("exp033_rollouts_7_seed_1", "exp033_rollouts_4_seed_1", "exp033_rollouts_10_seed_1",
                  "exp033_temperature_0.00125_seed_1", "exp033_temperature_0.005_seed_1", "exp033_scoring_5_seed_1",
                  "exp033_scoring_20_seed_1")
STOPPED_RUN = "exp030_seed_2"  # stopped after 8 generations: only its first search is used
FIRST_SEARCHES = (  # from top to bottom in the chart: the searches that measured most first
    "exp033_rollouts_10_seed_1", "exp033_rollouts_7_seed_1", "exp033_temperature_0.00125_seed_1",
    "exp033_temperature_0.005_seed_1", "exp033_scoring_20_seed_1", "exp033_scoring_5_seed_1",
    "exp033_rollouts_4_seed_1", "exp031_seed_1", "exp031_seed_2", "exp031_seed_3", "exp030_seed_1", STOPPED_RUN)
SAME_NETWORK_AND_SCORING = FIRST_SEARCHES[:4] + ("exp033_rollouts_4_seed_1",)  # Exp 033 with 10 scoring epochs
REPLAYED_SEARCHES = {  # Experiment 029: the search, and its name in the chart
    "Tree search: Today": "tree search, settings of report 022",
    "Tree search: and patience 8, decay 0.8 (proposed)": "tree search, settings proposed in report 024",
    "Boltzmann search": "Boltzmann search (T 0.005)",
}
TEMPERATURES_032 = (0.0025, 0.005, 0.01, 0.02)
EXP031_REPLAY = "4 rollouts per action, at most 4 for one (031)"

EPOCHS_PER_GENERATION, GENERATIONS = 30, 10
LAST_EPOCHS = 10
WIDENED_FIRST = 5_000  # parameters after the first action: widening to 32 channels gives 10,528, others at most 2,960
BOLTZMANN_COLOR, MONTE_CARLO_2_COLOR, RUNNER_UP_COLOR, OTHER_COLOR = "tab:blue", "tab:orange", "tab:green", "#bbbbbb"
TEMPERATURE_COLOR = dict(zip(TEMPERATURES_032, ("tab:blue", "tab:purple", "tab:brown", "tab:gray")))
REPLAY_COLOR = dict(zip(REPLAYED_SEARCHES.values(), ("tab:gray", "tab:brown", "tab:blue")))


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
    folders = {key: folder for key, (_, _, folder) in TRAINING_RUNS.items()}
    folders[STOPPED_RUN] = "exp030_boltzmann_search/seed_2"
    for key in FIRST_SEARCHES:
        if (runs / folders[key] / "board/simulations/simulation_gen_0.json").is_file():
            snapshot.setdefault("first_searches", {})[key] = searches_of_run(runs / folders[key])[0]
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


# Charts -----------------------------------------------------------------------------------------

def chart_replays(snapshot: dict) -> None:
    """Left: tree searches and the Boltzmann search replayed on measured actions (Experiment 029). Right: the
    Boltzmann search with more rollouts and other temperatures (Experiment 032)."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4))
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
    left.legend(fontsize=8, loc="upper left")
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
               label="4 rollouts, an action measured at most 4 times (Exp 031)")
    print(f"Experiment 032, Exp 031 settings: {100 * exp031['mean']:.2f}")
    right.set_xlabel("Rollouts per possible action")
    right.set_ylabel("Gain over a random action (accuracy points)")
    right.set_title("b) Boltzmann search: rollouts and temperature (Exp 032)", fontsize=10)
    right.legend(fontsize=8, loc="lower right")
    for axis in (left, right):
        axis.grid(True, alpha=.3)
    fig.tight_layout()
    save(fig, "025-replays.png")


def mark_generations(axes) -> None:
    """Ticks and gray lines at every generation boundary, generation numbers on top of the first axis."""
    total = EPOCHS_PER_GENERATION * GENERATIONS
    for axis in axes:
        axis.set_xlim(0, total)
        axis.xaxis.set_major_locator(MultipleLocator(EPOCHS_PER_GENERATION))
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.3)
        for boundary in range(EPOCHS_PER_GENERATION, total, EPOCHS_PER_GENERATION):
            axis.axvline(boundary + .5, color="#cccccc", lw=.8, zorder=0)
    top = axes[0].secondary_xaxis("top")
    top.set_xticks([EPOCHS_PER_GENERATION * (generation + .5) for generation in range(GENERATIONS)],
                   [str(generation) for generation in range(GENERATIONS)])
    top.tick_params(length=0, labelsize=7)
    top.set_xlabel("Generation", fontsize=8)


def plot_run(accuracy, size, run: dict, color: str, name: str) -> tuple[int, float, str, str]:
    """Training accuracy bold, validation accuracy dotted, parameters (thousands) below. Returns where the line ends,
    its last-epochs accuracy, its color and the label for its end."""
    epochs = range(1, len(run["val_acc"]) + 1)
    accuracy.plot(epochs, run["train_acc"], color=color, lw=2.2, zorder=4)
    accuracy.plot(epochs, run["val_acc"], color=color, lw=1, ls=":", alpha=.7, zorder=3)
    size.plot(epochs, [parameters / 1000 for parameters in run["parameters"]], color=color, lw=2.2,
              drawstyle="steps-mid")
    last = accuracy_of_the_last_epochs(run)
    label = f"{last:.1%}" if run["finished"] else f"{last:.1%} so far"
    ends = [round(value, 3) for value in run["val_acc"][EPOCHS_PER_GENERATION - 1::EPOCHS_PER_GENERATION]]
    print(f"{name}: {len(run['val_acc'])} epochs, validation of the last {LAST_EPOCHS} epochs {last:.4f}, "
          f"{run['parameters'][-1]:,} parameters{'' if run['finished'] else ' (not finished)'}; validation at the "
          f"end of each generation {ends}; parameters per generation {run['parameters'][::EPOCHS_PER_GENERATION]}")
    return len(run["val_acc"]), last, color, label


def label_line_ends(axis, endings: list[tuple[int, float, str, str]]) -> None:
    """The label of each line at its end; of two close labels the higher one moves up and the lower one down."""
    best_first = sorted(endings, key=lambda ending: -ending[1])
    close = len(best_first) == 2 and best_first[0][1] - best_first[1][1] < .03
    for position, (epoch, last, color, label) in enumerate(best_first):
        shift = (6 if position == 0 else -6) if close else 0
        axis.annotate(label, (epoch, last), xytext=(4, shift), textcoords="offset points", color=color, fontsize=8,
                      va="center")


def chart_training(snapshot: dict, panels: tuple[str, ...], references: dict[str, str], name: str) -> None:
    """One panel per run in *panels*, each next to the Monte Carlo 2 run *references* names for it (if any)."""
    training = snapshot["training"]
    columns = 3
    rows = math.ceil((len(panels) + 1) / columns)
    fig = plt.figure(figsize=(14, 5.6 * rows))
    grid = fig.add_gridspec(rows, columns, hspace=.4, wspace=.22)
    for position, key in enumerate(panels):
        panel = grid[position // columns, position % columns].subgridspec(2, 1, height_ratios=(3, 1.4), hspace=.08)
        accuracy = fig.add_subplot(panel[0])
        size = fig.add_subplot(panel[1], sharex=accuracy)
        reference = references.get(key)
        endings = [plot_run(accuracy, size, training[key], BOLTZMANN_COLOR, key)]
        if reference in training:
            endings.append(plot_run(accuracy, size, training[reference], MONTE_CARLO_2_COLOR,
                                    f"{reference} (panel of {key})"))
        label_line_ends(accuracy, endings)
        accuracy.set_title(f"{training[key]['search']}, seed {training[key]['seed']}", fontsize=9.5, pad=24)
        accuracy.set_ylim(.25, .97)
        accuracy.tick_params(labelbottom=False)
        size.set_ylim(0, 1100)
        size.set_xlabel(f"Epoch ({EPOCHS_PER_GENERATION} per generation)")
        if position % columns == 0:
            accuracy.set_ylabel("Accuracy")
            size.set_ylabel("Parameters\n(thousands)")
        else:
            accuracy.tick_params(labelleft=False)
            size.tick_params(labelleft=False)
        mark_generations([accuracy, size])
    legend = fig.add_subplot(grid[(len(panels)) // columns, len(panels) % columns])
    legend.axis("off")
    legend.legend(handles=[
        Line2D([], [], color=BOLTZMANN_COLOR, lw=2.2, label="Boltzmann search, the run of the panel"),
        Line2D([], [], color=MONTE_CARLO_2_COLOR, lw=2.2, label=f"{MONTE_CARLO_2}, the same seed"),
        Line2D([], [], color="gray", lw=2.2, label="training accuracy"),
        Line2D([], [], color="gray", lw=1, ls=":", label="validation accuracy")], loc="upper left", fontsize=9)
    legend.text(0, .35, f"Numbers at the line ends: validation accuracy,\nmean of the last {LAST_EPOCHS} epochs.",
                transform=legend.transAxes, fontsize=9, color="gray", va="top")
    save(fig, name)


def chart_size_and_accuracy(snapshot: dict) -> None:
    """Final size against final accuracy of every finished run, numbered from small to large with a key at the side;
    the marker says what the first action was."""
    fig, axis = plt.subplots(figsize=(8, 5))
    finished = sorted((run for run in snapshot["training"].values() if run["finished"]),
                      key=lambda run: run["parameters"][-1])
    points = [(run["parameters"][-1] / 1000, accuracy_of_the_last_epochs(run)) for run in finished]
    key = []
    for number, (run, (x, y)) in enumerate(zip(finished, points), start=1):
        color = MONTE_CARLO_2_COLOR if run["search"] == MONTE_CARLO_2 else BOLTZMANN_COLOR
        axis.plot(x, y, "o" if widened_first(run) else "^", color=color, ms=9, mec="white")
        neighbour_on_the_right = any(0 < other_x - x < 60 and abs(other_y - y) < .01 for other_x, other_y in points)
        axis.annotate(str(number), (x, y), xytext=(-7 if neighbour_on_the_right else 7, 0), textcoords="offset points",
                      ha="right" if neighbour_on_the_right else "left", va="center", fontsize=8)
        key.append(f"{number}  {run['search']}, seed {run['seed']}: {y:.1%}")
        print(f"{key[-1]}; {run['parameters'][-1]:,} parameters, {'widened' if widened_first(run) else 'small action'} "
              f"first ({run['parameters'][EPOCHS_PER_GENERATION]:,} parameters after it)")
    axis.text(1.03, 1, "\n".join(key), transform=axis.transAxes, va="top", fontsize=8, linespacing=1.7)
    axis.legend(handles=[
        Line2D([], [], marker="o", ls="", color=BOLTZMANN_COLOR, ms=8, label="Boltzmann search"),
        Line2D([], [], marker="o", ls="", color=MONTE_CARLO_2_COLOR, ms=8, label=MONTE_CARLO_2),
        Line2D([], [], marker="o", ls="", color="gray", ms=8, label="first action: widen to 32 channels (10,528 parameters)"),
        Line2D([], [], marker="^", ls="", color="gray", ms=8, label="first action: a small one (1,504 to 2,960)")],
        fontsize=8, loc="lower right")
    axis.set_xlabel("Parameters at the end (thousands)")
    axis.set_ylabel(f"Validation accuracy, mean of the last {LAST_EPOCHS} epochs")
    axis.grid(True, alpha=.3)
    save(fig, "025-size-and-accuracy.png")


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


def chart_first_searches(snapshot: dict) -> None:
    """How far widening was ahead of the best small action in the first search of every run, which of the two the
    search chose, and where the run ended."""
    fig, axis = plt.subplots(figsize=(11, 5.6))
    labels = []
    for position, key in enumerate(FIRST_SEARCHES):
        candidates = snapshot["first_searches"][key]["candidates"]
        chosen = next(candidate for candidate in candidates if candidate["chosen"])
        chose_widening = chosen["parameters"] > WIDENED_FIRST
        widening, small = best_mean_score(candidates, large=True), best_mean_score(candidates, large=False)
        run = snapshot["training"].get(key)
        if run is None:
            labels.append("1 rollout per action, T 0.005 (Exp 030), seed 2")
            ending = "stopped"
        else:
            labels.append(f"{run['search']}, seed {run['seed']}")
            ending = f"{accuracy_of_the_last_epochs(run):.1%}" + ("" if run["finished"] else " so far")
        lead = None if widening is None or small is None else 100 * (widening - small)
        if lead is None:
            axis.text(.03, position, "widening was not measured twice", va="center", fontsize=8, color="gray")
        else:
            axis.barh(position, lead, color=BOLTZMANN_COLOR if chose_widening else "gray", height=.6)
        axis.text(1.02, position, ending, transform=axis.get_yaxis_transform(), va="center", fontsize=9)
        print(f"first search of {key}: chose {short_action_name(chosen['action'])} ({chosen['parameters']:,}); best "
              f"widening {widening}, best small action {small}; run: {ending}")
    axis.text(1.02, -1, "end of the run", transform=axis.get_yaxis_transform(), va="center", fontsize=8, color="gray")
    axis.set_yticks(range(len(labels)), labels, fontsize=8)
    axis.set_ylim(len(labels) - .4, -1.4)
    axis.axvline(0, color="black", lw=.8)
    axis.set_xlabel("Lead of widening to 32 channels over the best small action in the first search (accuracy points)")
    axis.grid(True, axis="x", alpha=.3)
    axis.legend(handles=[
        Line2D([], [], color=BOLTZMANN_COLOR, lw=7, label="the search chose widening"),
        Line2D([], [], color="gray", lw=7, label="the search chose a small action")], fontsize=8, loc="lower left")
    save(fig, "025-first-search.png")
    print_pooled_first_scores(snapshot["first_searches"])


def running_means(scores: list[float]) -> list[float]:
    """The mean of the first 1, 2, 3, ... scores: what the search knew of the action after each measurement."""
    return [total / count for count, total in enumerate(itertools.accumulate(scores), start=1)]


def chosen_and_runner_up(candidates: list[dict]) -> tuple[dict, dict]:
    """The chosen action, and the other action with the best mean among those measured more than once."""
    chosen = next(candidate for candidate in candidates if candidate["chosen"])
    measured_again = [candidate for candidate in candidates if len(candidate["scores"]) > 1 and candidate is not chosen]
    return chosen, max(measured_again, key=lambda candidate: statistics.fmean(candidate["scores"]))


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


def draw_search_measurements(axis, search: dict) -> None:
    """The mean score of every action after each of its measurements in one search; the chosen action stands out."""
    candidates = search["candidates"]
    chosen, runner_up = chosen_and_runner_up(candidates)
    for candidate in candidates:
        if candidate is chosen or candidate is runner_up:
            continue
        means = running_means(candidate["scores"])
        style = {"marker": "o", "ms": 3, "ls": ""} if len(means) == 1 else {"lw": .9}
        axis.plot(range(1, len(means) + 1), means, color=OTHER_COLOR, zorder=1, **style)
    measurements = range(1, len(chosen["scores"]) + 1)
    axis.plot(measurements, chosen["scores"], "o", color=BOLTZMANN_COLOR, ms=3.5, alpha=.45, zorder=2)
    axis.plot(range(1, len(runner_up["scores"]) + 1), running_means(runner_up["scores"]), color=RUNNER_UP_COLOR,
              lw=2, zorder=3)
    axis.plot(measurements, running_means(chosen["scores"]), color=BOLTZMANN_COLOR, lw=2.2, zorder=4)
    chosen_mean, runner_up_mean = statistics.fmean(chosen["scores"]), statistics.fmean(runner_up["scores"])
    axis.set_title(f"After generation {search['generation']}: {len(candidates)} actions, {search['rollouts']} "
                   f"rollouts, {search['minutes']:.0f} min", fontsize=9.5)
    axis.text(.98, .03, f"chosen: {short_action_name(chosen['action'])}, {chosen['parameters']:,} p., "
                        f"mean {chosen_mean:.4f} (n={len(chosen['scores'])})\n"
                        f"2nd: {short_action_name(runner_up['action'])}, {runner_up['parameters']:,} p., "
                        f"mean {runner_up_mean:.4f} (n={len(runner_up['scores'])})",
              transform=axis.transAxes, ha="right", va="bottom", fontsize=7.5, zorder=1.5,
              bbox={"facecolor": "white", "edgecolor": "none", "alpha": .85, "pad": 2})
    axis.grid(True, axis="y", alpha=.3)
    axis.set_xlim(.5, max(len(candidate["scores"]) for candidate in candidates) + .5)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    print(f"search after generation {search['generation']}: {len(candidates)} actions, {search['rollouts']} "
          f"rollouts, {search['minutes']} min; chosen {short_action_name(chosen['action'])} mean {chosen_mean:.4f} "
          f"of {len(chosen['scores'])}; 2nd {short_action_name(runner_up['action'])} mean {runner_up_mean:.4f} of "
          f"{len(runner_up['scores'])}; difference {chosen_mean - runner_up_mean:+.4f}; the shared seed explains "
          f"{share_of_noise_from_the_shared_seed(candidates):.0%} of the spread of one score")


def chart_measurements(snapshot: dict) -> None:
    """One panel per search of the 7-rollout run: the mean score of every action after each of its measurements."""
    searches = snapshot["measurements"]
    rows = math.ceil(len(searches) / 3)
    fig, axes = plt.subplots(rows, 3, figsize=(16, 4.3 * rows), squeeze=False)
    for axis, search in zip(axes.flat, searches):
        draw_search_measurements(axis, search)
    for axis in axes.flat[len(searches):]:
        axis.axis("off")
    for axis in axes[:, 0]:
        axis.set_ylabel("Score (accuracy after 10 epochs)")
    for axis in axes[-1]:
        axis.set_xlabel("Measurement of the action (1st, 2nd, ...)")
    fig.legend(handles=[
        Line2D([], [], color=BOLTZMANN_COLOR, lw=2.2, label="chosen action: mean of its scores so far"),
        Line2D([], [], color=BOLTZMANN_COLOR, marker="o", ms=4, ls="", alpha=.45, label="chosen action: each score"),
        Line2D([], [], color=RUNNER_UP_COLOR, lw=2.2, label="second best mean at the end: mean so far"),
        Line2D([], [], color=OTHER_COLOR, lw=1, label="every other action: mean so far"),
        Line2D([], [], color=OTHER_COLOR, marker="o", ms=4, ls="", label="action measured only once")],
        loc="upper center", bbox_to_anchor=(.5, .015), ncol=3, fontsize=9)
    fig.tight_layout(h_pad=1.6)
    save(fig, "025-measurements.png")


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
    lines.append(f"\n> [!CAPTION] Table 5. Validation accuracy as the mean of the last {LAST_EPOCHS} epochs, and "
                 "parameters at the end. Monte Carlo 2 has no result for seed 3: that run of report 017 was stopped.")
    if chart is not None:
        lines.append(f"\n![Experiment 035 training](/assets/experiments/{chart})\n\n> [!CAPTION] Figure 6. Every "
                     "seed of Experiment 035 (blue) next to Monte Carlo 2 on the same seed (orange). Top: training "
                     "accuracy (bold) and validation accuracy (thin dotted). Bottom: parameters in thousands. Gray "
                     "lines: generation boundaries (30 epochs each); one action is applied at each.")
    return "\n".join(lines)


def write_experiment_035_section(snapshot: dict) -> None:
    runs = experiment_035_runs(snapshot)
    chart = None
    if runs:
        keys = tuple(f"exp035_seed_{seed}" for seed in sorted(runs))
        chart_training(snapshot, keys, {key: f"monte_carlo_2_seed_{key[-1]}" for key in keys},
                       "025-regression.png")
        chart = "025-regression.png"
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
    chart_replays(snapshot)
    chart_training(snapshot, SETTING_PANELS, dict.fromkeys(SETTING_PANELS, "monte_carlo_2_seed_1"),
                   "025-training.png")
    chart_size_and_accuracy(snapshot)
    chart_first_searches(snapshot)
    chart_measurements(snapshot)
    write_experiment_035_section(snapshot)


if __name__ == "__main__":
    main()
