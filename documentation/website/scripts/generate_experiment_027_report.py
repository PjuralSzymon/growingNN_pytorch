"""Report 027 (variants of the search): its charts, and every number of its text. Experiments 035, 037 and 045.

The report text is written by hand; this script draws its charts and prints the numbers it uses. Everything comes from
the snapshot SNAPSHOT, which is first read again from the run files when all of them are there (not in git). The runs
are those of commits d542638 (Experiments 035 and 037) and c5b66d4 (045), which also have their scripts; seed 1 of
Experiment 035 ran at fafa10e. The runs of Experiment 013 have their own small snapshot,
SNAPSHOT_013. SNAPSHOT_VALUES (Figure 7) is written by replay_searches_for_report_027.py.

    python documentation/website/scripts/generate_experiment_027_report.py
    python documentation/website/scripts/generate_experiment_027_report.py --runs <folder with the three experiments>
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import generate_experiment_023_report as report_023
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

SNAPSHOT = report_023.ROOT / "documentation/website/data/experiments/experiment-027-search-variants.json"
SNAPSHOT_013 = report_023.ROOT / "documentation/website/data/experiments/experiment-027-experiment-013-runs.json"
FOLDER_013 = "train_cifar10/runs/exp013_action_replay/v1/mc_comparison_mc2"  # Phase 18, seeds 1 and 2
SNAPSHOT_VALUES = report_023.ROOT / "documentation/website/data/experiments/experiment-027-values-of-actions.json"
RUNS = report_023.ROOT / "experiments/output"
SEARCHES = {  # key: name in the report, color
    "monte_carlo_2": ("Monte Carlo 2", "tab:orange"),
    "default": ("Default", "tab:blue"),
    "maximum": ("Maximum", "tab:purple"),
    "longer": ("Longer", "tab:brown"),
    "growing": ("Growing", "tab:red"),
}
EXP037 = "exp037_which_search_for_the_final_runs"
RUN_FOLDERS = [  # experiment, search, dataset, seeds, folder that holds the seeds
    ("035", "default", "cifar10", (1, 2, 3, 4), "exp035_boltzmann_search_regression"),
    ("037", "monte_carlo_2", "cifar10", (1, 2, 3, 4, 5), f"{EXP037}/cifar10/A_monte_carlo_2"),
    ("037", "default", "cifar10", (1, 2, 3, 4, 5), f"{EXP037}/cifar10/B_boltzmann"),
    ("037", "maximum", "cifar10", (1, 2, 3, 4, 5), f"{EXP037}/cifar10/C_boltzmann_maximum"),
    ("037", "longer", "cifar10", (1, 2, 3, 4, 5), f"{EXP037}/cifar10/D_boltzmann_longer_scoring"),
    ("037", "monte_carlo_2", "cifar100", (1, 2, 3), f"{EXP037}/cifar100/A_monte_carlo_2"),
    ("037", "default", "cifar100", (1, 2, 3), f"{EXP037}/cifar100/B_boltzmann"),
    ("045", "default", "cifar10", (1, 2, 3), "exp045_growing_scoring_epochs/cifar10/B_constant_scoring"),
    ("045", "growing", "cifar10", (1, 2, 3), "exp045_growing_scoring_epochs/cifar10/E_growing_scoring"),
]
EXPERIMENT_MARKERS = {"035": "^", "037": "o", "045": "s"}
SHORTEST, LONGEST = 3, 17  # scoring epochs of the growing search
WIDENED_TO_32 = 10_528  # parameters after a first action that widens a convolution to 32 channels
SCORING_LENGTHS = ((3, 5), (6, 8), (9, 11), (12, 14), (15, 17))  # groups of scoring epochs of the growing search
ROLLOUTS_PER_ACTION = 7  # of the Boltzmann search, times the possible actions; its run files leave out unmeasured ones
OWN_MEASUREMENTS = 2  # Monte Carlo 2 measures an action itself twice; then its rollouts add further ones
GENERATION = report_023.EPOCHS_PER_GENERATION


# Reading the runs -------------------------------------------------------------------------------

def searches_of_run(folder: Path) -> list[dict]:
    """Every search of a run: its time, and each action with its scores and their scoring epochs. Monte Carlo 2 keeps
    only the mean score of an action. The runs of Experiment 035 have no scoring epochs: all of them were 10."""
    searches = []
    for generation in range(report_023.GENERATIONS - 1):
        record = report_023.read_json(folder / f"board/simulations/simulation_gen_{generation}.json")
        actions = []
        for candidate in record["candidates"]:
            action = {"action": candidate["action"].strip("( ")[:70], "parameters": candidate["paramCount"],
                      "mean_on_one_scale": candidate["score"], "measurements": candidate["visits"],
                      "chosen": bool(candidate["chosen"])}
            if "measuredScores" in candidate:
                action["scores"] = candidate["measuredScores"]
                action["scoring_epochs"] = candidate.get("scoringEpochs", [10] * len(action["scores"]))
            if "finalistScores" in candidate:
                action["finalist_scores"] = candidate["finalistScores"]
            actions.append(action)
        searches.append({"generation": generation, "seconds": record["durationSec"],
                         "parameters_before": record["paramCountBefore"], "actions": actions})
    return searches


def rounded(value):
    """The value with every decimal number in it rounded to 5 places, which keeps the snapshot small."""
    if isinstance(value, float):
        return round(value, 5)
    if isinstance(value, dict):
        return {key: rounded(part) for key, part in value.items()}
    return [rounded(part) for part in value] if isinstance(value, list) else value


def updated_snapshot(runs: Path) -> list[dict]:
    """All runs, read again from the run files when all of them are in *runs*."""
    folders = [(experiment, search, dataset, seed, runs / folder / f"seed_{seed}")
               for experiment, search, dataset, seeds, folder in RUN_FOLDERS for seed in seeds]
    if all((folder / "run.json").is_file() for *_names, folder in folders):
        snapshot = []
        for experiment, search, dataset, seed, folder in folders:
            run = report_023.read_json(folder / "run.json")
            snapshot.append({"experiment": experiment, "search": search, "dataset": dataset, "seed": seed,
                             **{key: run.get(key) for key in ("final_test_accuracy", "actions", "seconds", "gpu",
                                                              "commit")},
                             **report_023.curves_of_run(folder), "searches": searches_of_run(folder)})
        SNAPSHOT.write_text(json.dumps(rounded(snapshot), separators=(",", ":")), encoding="utf-8")
    return report_023.read_json(SNAPSHOT)


def updated_snapshot_013(runs: Path) -> list[dict]:
    """The two runs of Monte Carlo 2 in Experiment 013, up to the length of the runs of this report. Seed 2 crashed."""
    folders = [runs / FOLDER_013 / f"seed_{seed}" for seed in (1, 2)]
    if all((folder / "board/metrics/training.json").is_file() for folder in folders):
        snapshot, length = [], GENERATION * report_023.GENERATIONS
        for folder in folders:
            curves = report_023.curves_of_run(folder)
            searches = [report_023.read_json(path) for generation in range(report_023.GENERATIONS - 1)
                        if (path := folder / f"board/simulations/simulation_gen_{generation}.json").is_file()]
            snapshot.append({**{key: curves[key][:length] for key in ("train_acc", "val_acc", "parameters")},
                             "searches": [{"seconds": search["durationSec"], "rollouts": search["rollouts"]}
                                          for search in searches]})
        SNAPSHOT_013.write_text(json.dumps(rounded(snapshot), separators=(",", ":")), encoding="utf-8")
    return report_023.read_json(SNAPSHOT_013)


def select(runs: list[dict], search: str, dataset: str = "cifar10", experiment: str | None = None) -> list[dict]:
    return [run for run in runs if run["search"] == search and run["dataset"] == dataset
            and experiment in (None, run["experiment"])]


def searches_of(runs: list[dict]) -> list[dict]:
    return [search for run in runs for search in run["searches"]]


# Numbers of a run -------------------------------------------------------------------------------

def validation(run: dict) -> float:
    return 100 * report_023.accuracy_of_the_last_epochs(run)


def test(run: dict) -> float:
    return 100 * run["final_test_accuracy"]


def training(run: dict) -> float:
    return 100 * statistics.fmean(run["train_acc"][-10:])


def trainings_of_a_search(search: dict) -> int:
    """How many networks a search trained: its rollouts, and the new measurements of the finalists in Monte Carlo 2."""
    return sum(action["measurements"] + len(action.get("finalist_scores", [])) for action in search["actions"])


def scoring_epochs_of_a_search(search: dict) -> int:
    """All epochs a search trained. Monte Carlo 2 keeps no list of them: it always trains 10."""
    return sum(sum(action["scoring_epochs"]) if "scoring_epochs" in action
               else 10 * (action["measurements"] + len(action.get("finalist_scores", [])))
               for action in search["actions"])


def thousand_trainings(run: dict) -> float:
    return sum(map(trainings_of_a_search, run["searches"])) / 1000


def thousand_scoring_epochs(run: dict) -> float:
    return sum(map(scoring_epochs_of_a_search, run["searches"])) / 1000


def search_hours(run: dict) -> float:
    return sum(search["seconds"] for search in run["searches"]) / 3600


def accuracy_of_generations(run: dict) -> list[float]:
    """Validation accuracy at the end of every generation, as the mean of its last 10 epochs."""
    return [100 * value for value in report_023.mean_of_the_last_epochs(run["val_acc"])[GENERATION - 1::GENERATION]]


def widened_first(run: dict) -> bool:
    return run["parameters"][GENERATION] >= WIDENED_TO_32


def mean_and_error(values: list[float]) -> tuple[float, float]:
    return statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))


def fit_accuracy_by_size(runs: list[dict]) -> tuple[float, float, np.ndarray]:
    """Points for every doubling of the final size, the accuracy at one parameter, and what the fit leaves over."""
    doublings = np.log2([run["parameters"][-1] for run in runs])
    accuracies = np.array([validation(run) for run in runs])
    slope, start = np.polyfit(doublings, accuracies, 1)
    return slope, start, accuracies - start - slope * doublings


# What a search knew at its end ------------------------------------------------------------------

def scale_of_search(search: dict) -> dict:
    """The least squares fit of the Boltzmann search (typical score of every number of scoring epochs, and how good
    every action is), written as weights: each typical score and each mean on one scale is a weighted sum of all single
    scores."""
    actions = search["actions"]
    epochs_used = sorted({epochs for action in actions for epochs in action["scoring_epochs"]})
    measurements = [(number, epochs_used.index(epochs), score) for number, action in enumerate(actions)
                    for epochs, score in zip(action["scoring_epochs"], action["scores"])]
    equations = np.zeros((len(measurements) + len(actions), len(epochs_used) + len(actions)))
    share_of_epochs = np.zeros((len(actions), len(epochs_used)))
    weights_in_mean = np.zeros((len(actions), len(measurements)))
    for row, (number, epochs_column, _score) in enumerate(measurements):
        equations[row, epochs_column] = equations[row, len(epochs_used) + number] = 1
        weights_in_mean[number, row] = 1 / len(actions[number]["scores"])
        share_of_epochs[number, epochs_column] += 1 / len(actions[number]["scores"])
    equations[len(measurements):, len(epochs_used):] = np.eye(len(actions))  # one additional average measurement each
    typical_weights = np.linalg.pinv(equations)[:len(epochs_used), :len(measurements)]
    mean_weights = weights_in_mean + typical_weights[-1] - share_of_epochs @ typical_weights
    scores = np.array([score for _number, _column, score in measurements])
    recorded = np.array([action["mean_on_one_scale"] for action in actions])
    if not np.allclose(mean_weights @ scores, recorded, atol=1e-4):
        raise ValueError("The fit of this script does not give the scores the search recorded.")
    return {"epochs_used": epochs_used, "typical_scores": 100 * typical_weights @ scores}


def lead_of_the_winner(search: dict) -> float:
    """Points between the chosen action and the best other action that could win."""
    winner = next(action["mean_on_one_scale"] for action in search["actions"] if action["chosen"])
    return 100 * (winner - max(action["mean_on_one_scale"] for action in search["actions"]
                               if len(action["scores"]) > 1 and not action["chosen"]))


def noise_of_one_score(searches: list[dict], shortest: int = 0, longest: int = 100) -> float:
    """Spread (standard deviation, in points) of repeated scores of the same action with the same scoring epochs,
    from the trainings of *shortest* to *longest* epochs."""
    squares, freedom = 0.0, 0
    for search in searches:
        for action in search["actions"]:
            for epochs in {length for length in action["scoring_epochs"] if shortest <= length <= longest}:
                scores = [100 * score for score, length in zip(action["scores"], action["scoring_epochs"])
                          if length == epochs]
                squares += sum((score - statistics.fmean(scores)) ** 2 for score in scores)
                freedom += len(scores) - 1
    return math.sqrt(squares / freedom)


def estimated_increase_from_longer_scoring(runs: list[dict], search: str) -> list[float]:
    """For every search: its estimate of how many points the longest scoring gives above the shortest."""
    typical = [scale_of_search(one)["typical_scores"] for one in searches_of(select(runs, search))]
    return [float(scores[-1] - scores[0]) for scores in typical]


# Which kinds of actions helped? ------------------------------------------------------------------

def kind_of_action(action: dict, parameters_before: int) -> str:
    name = action["action"].split(" Action")[0]
    if name != "Widen Conv":
        return name
    if "'kernel'" in action["action"]:
        return "kernel"
    return "wide" if action["parameters"] >= 2 * parameters_before else "narrow"


def choices_of_run(run: dict) -> list[dict]:
    """For every search: the kind of the chosen action, and the points the network gained by the end of the next
    generation."""
    accuracies, choices = accuracy_of_generations(run), []
    for generation, search in enumerate(run["searches"]):
        chosen = next(action for action in search["actions"] if action["chosen"])
        choices.append({"generation": generation, "chosen": kind_of_action(chosen, search["parameters_before"]),
                        "gain": accuracies[generation + 1] - accuracies[generation]})
    return choices


def benefits_of_kinds(choices: list[dict]) -> dict[str, list[float]]:
    """For every kind, what its chosen actions gained above the mean gain after the same generation."""
    mean_gain = {generation: statistics.fmean(choice["gain"] for choice in choices if choice["generation"] == generation)
                 for generation in {choice["generation"] for choice in choices}}
    benefits = {}
    for choice in choices:
        benefits.setdefault(choice["chosen"], []).append(choice["gain"] - mean_gain[choice["generation"]])
    return benefits


# Numbers of the report --------------------------------------------------------------------------

def print_comparison(name: str, runs: list[dict], others: list[dict]) -> None:
    """Seed by seed, the rule fixed before the runs."""
    for measure in (validation, test, training):
        differences = [measure(run) - measure(other) for run, other in zip(runs, others, strict=True)]
        mean, error = mean_and_error(differences)
        print(f"{name}, {measure.__name__}: {[round(value, 1) for value in differences]} {mean:+.2f} +- {error:.2f}")


def print_runs(runs: list[dict]) -> None:
    for run in runs:
        hours = run["seconds"] / 3600
        print("   end of every generation:", [round(value, 1) for value in accuracy_of_generations(run)])
        print(f"{run['experiment']} {run['dataset']} {run['search']} seed {run['seed']}: validation {validation(run):.1f}, "
              f"test {test(run):.1f}, {run['parameters'][-1]:,} parameters, {hours:.2f} h, {run['gpu']}, after the first "
              f"action {run['parameters'][GENERATION]:,} ({run['actions'][0]})")
    for dataset in ("cifar10", "cifar100"):
        for search in SEARCHES:
            selected = select(runs, search, dataset)
            if not selected:
                continue
            for name, group in [("all", selected)] + [(e, [r for r in selected if r["experiment"] == e])
                                                      for e in EXPERIMENT_MARKERS]:
                if len(group) < 2:
                    continue
                rollouts = [sum(a["measurements"] for s in run["searches"] for a in s["actions"]) for run in group]
                print(f"{dataset} {search} ({name}, {len(group)} runs): validation %.2f +- %.2f" %
                      mean_and_error([validation(run) for run in group]),
                      f"spread {statistics.stdev(validation(run) for run in group):.1f}, "
                      "test %.2f +- %.2f," % mean_and_error([test(run) for run in group]),
                      f"{statistics.fmean(run['parameters'][-1] for run in group):,.0f} parameters, "
                      f"{statistics.fmean(run['seconds'] for run in group) / 3600:.2f} h, searches "
                      f"{statistics.fmean(sum(s['seconds'] for s in run['searches']) for run in group) / 3600:.2f} h, "
                      f"{statistics.fmean(rollouts):,.0f} measurements, widened to 32 first "
                      f"{sum(map(widened_first, group))}")
    print_comparison("default - Monte Carlo 2", select(runs, "default", experiment="037"), select(runs, "monte_carlo_2"))
    print_comparison("default - Monte Carlo 2, CIFAR-100", select(runs, "default", "cifar100"),
                     select(runs, "monte_carlo_2", "cifar100"))
    print_comparison("maximum - default", select(runs, "maximum"), select(runs, "default", experiment="037"))
    print_comparison("longer - default", select(runs, "longer"), select(runs, "default", experiment="037"))
    print_comparison("growing - default", select(runs, "growing"), select(runs, "default", experiment="045"))


def print_cost(runs: list[dict]) -> None:
    """What the searches cost, for every experiment alone: the experiments ran on different GPUs."""
    for experiment, search, dataset, _seeds, _folder in RUN_FOLDERS:
        group = select(runs, search, dataset, experiment)
        searches = searches_of(group)
        trainings = [round(1000 * thousand_trainings(run)) for run in group]
        epochs = [1000 * thousand_scoring_epochs(run) for run in group]
        hours = [search_hours(run) for run in group]
        measured = [len(one["actions"]) for one in searches]
        possible = measured if search == "monte_carlo_2" else [trainings_of_a_search(one) // ROLLOUTS_PER_ACTION
                                                               for one in searches]
        own = [min(a["measurements"], OWN_MEASUREMENTS) + len(a.get("finalist_scores", [])) if search == "monte_carlo_2"
               else a["measurements"] for one in searches for a in one["actions"]]
        print(f"cost {experiment} {dataset} {search}: {statistics.fmean(trainings):,.0f} trainings a run "
              f"({min(trainings):,} to {max(trainings):,}), {statistics.fmean(trainings) / 9:.0f} a search, "
              f"{statistics.fmean(possible):.1f} possible actions, {sum(trainings) / sum(possible):.1f} trainings for "
              f"each, {statistics.fmean(measured):.1f} of them measured (not all in "
              f"{sum(few < all_of_them for few, all_of_them in zip(measured, possible))} of {len(searches)} searches), "
              f"of the action itself {statistics.fmean(own):.1f} ({100 * sum(own) / sum(trainings):.0f}%), "
              f"{statistics.fmean(epochs):,.0f} scoring epochs a run, {sum(epochs) / sum(trainings):.2f} a training, "
              f"{statistics.fmean(hours):.2f} h of search ({min(hours):.2f} to {max(hours):.2f}), "
              f"{60 * statistics.fmean(hours) / 9:.1f} min a search, share of the run "
              f"{100 * sum(hours) * 3600 / sum(run['seconds'] for run in group):.0f}%, "
              f"{3.6e6 * sum(hours) / sum(epochs):.0f} ms per scoring epoch, "
              f"validation {statistics.fmean(map(validation, group)):.1f}, training "
              f"{statistics.fmean(map(training, group)):.1f}")
        minutes = [statistics.fmean(run["searches"][generation]["seconds"] for run in group) / 60
                   for generation in range(9)]
        print("   minutes after every generation:", [round(value, 1) for value in minutes])
    cifar10 = [run for run in runs if run["dataset"] == "cifar10"]
    boltzmann = [run for run in cifar10 if run["search"] != "monte_carlo_2"]
    print(f"correlation of the validation accuracy with the training accuracy of {len(cifar10)} CIFAR-10 runs "
          f"{np.corrcoef([validation(r) for r in cifar10], [training(r) for r in cifar10])[0, 1]:.2f}, with the hours of "
          f"search of the {len(boltzmann)} Boltzmann runs "
          f"{np.corrcoef([validation(r) for r in boltzmann], [search_hours(r) for r in boltzmann])[0, 1]:.2f}")
    for dataset in ("cifar10", "cifar100"):
        for search in SEARCHES:
            if group := select(runs, search, dataset):
                print(f"{dataset} {search}: training %.2f +- %.2f" % mean_and_error([training(run) for run in group]),
                      f"{[round(training(run), 1) for run in group]}, above validation "
                      f"{statistics.fmean(training(run) - validation(run) for run in group):.1f}")


def print_spread_and_size(runs: list[dict]) -> None:
    default = select(runs, "default")
    by_seed = {}
    for run in default:
        by_seed.setdefault(run["seed"], []).append(validation(run))
    squares = sum((value - statistics.fmean(values)) ** 2 for values in by_seed.values() for value in values)
    print(f"default by seed {({seed: [round(value, 1) for value in values] for seed, values in by_seed.items()})}; "
          f"spread of all {statistics.stdev(map(validation, default)):.2f}, inside a seed "
          f"{math.sqrt(squares / (len(default) - len(by_seed))):.2f}")
    cifar10 = [run for run in runs if run["dataset"] == "cifar10"]
    slope, _start, left_over = fit_accuracy_by_size(cifar10)
    sizes = np.log2([run["parameters"][-1] for run in cifar10])
    accuracies = [validation(run) for run in cifar10]
    print(f"accuracy and size, {len(cifar10)} runs: correlation {np.corrcoef(sizes, accuracies)[0, 1]:.2f}, {slope:.1f} "
          f"points per doubling, spread {statistics.stdev(accuracies):.1f}, left over {left_over.std(ddof=2):.1f}")
    for search in SEARCHES:
        rest = [value for value, run in zip(left_over, cifar10) if run["search"] == search]
        print(f"   {search}, against the fit: %+.1f +- %.1f" % mean_and_error(rest))
    for name, group in (("widened to 32 first", [run for run in cifar10 if widened_first(run)]),
                        ("smaller first action", [run for run in cifar10 if not widened_first(run)])):
        values = [validation(run) for run in group]
        gain = [accuracy_of_generations(run)[1] - accuracy_of_generations(run)[0] for run in group]
        print(f"{name}: {len(group)} runs, validation %.1f +- %.1f" % mean_and_error(values),
              f"spread {statistics.stdev(values):.1f} from {min(values):.1f} to {max(values):.1f}, gain of the next "
              f"generation {statistics.fmean(gain):.1f}")


def print_searches(runs: list[dict]) -> None:
    for search in ("default", "longer", "growing"):
        searches = searches_of(select(runs, search))
        leads = [lead_of_the_winner(one) for one in searches]
        print(f"{search} ({len(searches)} searches): noise of one score {noise_of_one_score(searches):.2f}, lead of the "
              f"winner {statistics.fmean(leads):.2f}")
        if search != "default":
            increases = estimated_increase_from_longer_scoring(runs, search)
            print(f"   longest against shortest: {statistics.fmean(increases):+.2f}, {min(increases):+.2f} to "
                  f"{max(increases):+.2f}, below zero in {sum(increase < 0 for increase in increases)}")


def print_kinds(runs: list[dict]) -> None:
    cifar10 = [run for run in runs if run["dataset"] == "cifar10"]
    for kind, values in benefits_of_kinds([choice for run in cifar10 for choice in choices_of_run(run)]).items():
        print(f"kind {kind}: chosen {len(values)} times, gain %+.2f +- %.2f" % mean_and_error(values))


def values_above_the_mean(network: dict) -> list[float]:
    values = [100 * action["value"] for action in network["actions"]]
    return [value - statistics.fmean(values) for value in values]


def print_values(networks: list[dict]) -> None:
    for network in networks:
        above, best = values_above_the_mean(network), max(network["actions"], key=lambda action: action["value"])
        print(f"{network['network']}: {len(above)} actions, the best {max(above):+.1f} ({best['action'][:60]}, "
              f"{best['parameters'] / network['parameters']:.1f} times bigger), "
              f"{({name: round(100 * gain, 2) for name, gain in network['gains'].items()})}")
    print(f"   mean of the best {statistics.fmean(max(values_above_the_mean(network)) for network in networks):+.2f}")
    for name in networks[0]["gains"]:
        gains = [100 * network["gains"][name] for network in networks]
        against_default = [gain - 100 * network["gains"]["default"] for gain, network in zip(gains, networks)]
        closeness, (difference, error) = closeness_to_the_best(networks, name), mean_and_error(against_default)
        print(f"   {name}: closeness {statistics.fmean(closeness):.0f}% {[round(value) for value in closeness]}, mean gain "
              f"{statistics.fmean(gains):+.2f}, against default {difference:+.2f} +- {error:.2f}")


def print_experiment_013(runs: list[dict], runs_013: list[dict]) -> None:
    for run in runs_013:
        last = 100 * report_023.mean_of_the_last_epochs(run["val_acc"])[-1]
        print(f"Experiment 013: {len(run['val_acc'])} epochs, validation {last:.1f}, training {training(run):.1f}, "
              f"{run['parameters'][-1]:,} parameters, {search_hours(run):.1f} h of search, "
              f"{sum(search['rollouts'] for search in run['searches'])} rollouts")
    print("   at the end of every generation, Experiment 013:", [round(v, 1) for v in accuracy_of_generations(runs_013[0])])
    for search in ("monte_carlo_2", "default", "growing"):
        ends = np.mean([accuracy_of_generations(run) for run in select(runs, search)], axis=0)
        print(f"   {search}:", [round(float(value), 1) for value in ends])


# Charts -----------------------------------------------------------------------------------------

def draw_runs(axis, runs: list[dict], dataset: str, measure) -> None:
    """Every run as a dot, one column per search; filled when its first action widened a convolution to 32 channels."""
    names = [search for search in SEARCHES if select(runs, search, dataset)]
    for column, search in enumerate(names):
        selected, color = select(runs, search, dataset), SEARCHES[search][1]
        for position, run in enumerate(selected):
            across = column + .5 * ((position + .5) / len(selected) - .5)
            axis.plot(across, measure(run), EXPERIMENT_MARKERS[run["experiment"]], ms=7, color=color,
                      mfc=color if widened_first(run) else "white", mew=1.5)
        mean = statistics.fmean(map(measure, selected))
        axis.plot([column - .35, column + .35], [mean, mean], color=color, lw=2)
        axis.text(column + .37, mean, f"{mean:.1f}", color=color, va="center", fontsize=8.5)
    axis.set_xticks(range(len(names)), [f"{SEARCHES[s][0]}\n{len(select(runs, s, dataset))} runs" for s in names])
    axis.set_xlim(-.5, len(names) - .3)
    axis.grid(axis="y", alpha=.3)


def add_run_legend(fig, below: float) -> None:
    handles = [Line2D([], [], color="gray", marker=marker, ls="", mfc="white", mew=1.5, label=f"Experiment {name}")
               for name, marker in EXPERIMENT_MARKERS.items()]
    handles += [Line2D([], [], color="gray", marker="o", ls="", label="filled: widened to 32 channels first"),
                Line2D([], [], color="gray", lw=2, label="mean")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, below), ncol=5, fontsize=8.5)


def chart_all_runs(runs: list[dict]) -> None:
    """The validation and the training accuracy of every run, on both datasets."""
    fig, grid = plt.subplots(2, 2, figsize=(10, 7.6), sharey="col", width_ratios=(5, 2),
                             gridspec_kw={"wspace": .2, "hspace": .3})
    titles = (("a) CIFAR-10, validation", "b) CIFAR-100, validation"),
              ("c) CIFAR-10, training", "d) CIFAR-100, training"))
    for axes, measure, label, row in zip(grid, (validation, training), ("Validation", "Training"), titles):
        for axis, dataset, title in zip(axes, ("cifar10", "cifar100"), row):
            draw_runs(axis, runs, dataset, measure)
            axis.set_title(title, fontsize=10)
        axes[0].set_ylabel(f"{label} accuracy (%)")
    add_run_legend(fig, .04)
    report_023.save(fig, "027-all-runs.png")


def chart_cost(runs: list[dict]) -> None:
    """What the searches of every CIFAR-10 run cost, and the accuracy that the run reached with it."""
    fig, grid = plt.subplots(2, 2, figsize=(12, 7.6), gridspec_kw={"wspace": .16, "hspace": .32})
    measures = ((thousand_trainings, "a) Rollouts: networks trained by the searches", "Rollouts per run (thousands)"),
                (thousand_scoring_epochs, "b) Epochs of these trainings", "Scoring epochs per run (thousands)"),
                (search_hours, "c) Time of the searches", "Hours of search per run"))
    for axis, (measure, title, label) in zip(grid.flat, measures):
        draw_runs(axis, runs, "cifar10", measure)
        axis.tick_params(axis="x", labelsize=8)
        axis.set_title(title, fontsize=10)
        axis.set_ylabel(label)
        axis.set_ylim(0)
    axis = grid[1, 1]
    for search, (_name, color) in SEARCHES.items():
        selected = select(runs, search)
        hours, accuracies = [search_hours(run) for run in selected], [validation(run) for run in selected]
        axis.plot(hours, accuracies, "o", ms=5.5, color=color, alpha=.5, mew=0)
        axis.plot(statistics.fmean(hours), statistics.fmean(accuracies), "D", ms=7, color=color, mec="black", mew=1)
    axis.set(title="d) Mean accuracy against the mean time of the searches", xlabel="Hours of search per run",
             ylabel="Validation accuracy (%)", xlim=(0, 4.2))
    axis.title.set_fontsize(10)
    axis.grid(alpha=.3)
    add_run_legend(fig, .04)
    report_023.save(fig, "027-cost.png")


def chart_training(runs: list[dict]) -> None:
    """One column per search with all its CIFAR-10 runs: validation accuracy, training accuracy and parameters."""
    fig, grid = plt.subplots(3, len(SEARCHES), figsize=(13, 6.8), sharex=True, sharey="row", height_ratios=(3, 2, 2),
                             gridspec_kw={"hspace": .1, "wspace": .16})
    for column, (search, (name, color)) in enumerate(SEARCHES.items()):
        axes, selected = grid[:, column], select(runs, search)
        lines = ([report_023.mean_of_the_last_epochs(run["val_acc"]) for run in selected],
                 [run["train_acc"] for run in selected],
                 [[parameters / 1000 for parameters in run["parameters"]] for run in selected])
        epochs = range(1, GENERATION * report_023.GENERATIONS + 1)
        for axis, of_runs in zip(axes, lines):
            for line in of_runs:
                axis.plot(epochs, line, color=color, lw=.9, alpha=.45)
            axis.plot(epochs, np.mean(of_runs, axis=0), color=color, lw=2.4)
        axes[0].set_title(f"{name} ({len(selected)} runs)", fontsize=10, pad=26)
        axes[2].set_xlabel("Epoch")
        report_023.mark_generations(axes)
    for axis, label in zip(grid[:, 0], ("Validation accuracy", "Training accuracy", "Parameters\n(thousands)")):
        axis.set_ylabel(label)
    grid[0, 0].set_ylim(.35, .88)
    grid[1, 0].set_ylim(.35, .95)
    grid[2, 0].set_ylim(bottom=0)
    report_023.save(fig, "027-training.png")


def chart_size(runs: list[dict]) -> None:
    """Final accuracy against final size of every CIFAR-10 run, with the fitted curve."""
    cifar10 = [run for run in runs if run["dataset"] == "cifar10"]
    slope, start, _left_over = fit_accuracy_by_size(cifar10)
    fig, axis = plt.subplots(figsize=(7.4, 4.2))
    sizes = np.linspace(8_000, 400_000, 400)
    axis.plot(sizes / 1000, start + slope * np.log2(sizes), color="black", lw=1.4,
              label=f"fit: {slope:.1f} points for every doubling")
    for search, (name, color) in SEARCHES.items():
        selected = select(runs, search)
        axis.scatter([run["parameters"][-1] / 1000 for run in selected], [validation(run) for run in selected],
                     color=color, s=42, alpha=.85, zorder=3, label=name)
    axis.set_xlabel("Parameters at the end of the run (thousands)")
    axis.set_ylabel("Validation accuracy (%)")
    axis.set_xlim(left=0)
    axis.grid(alpha=.3)
    axis.legend(loc="lower right", fontsize=9)
    report_023.save(fig, "027-size.png")


def chart_noise(runs: list[dict]) -> None:
    """How much repeated scores of one action differ, for short and long scoring, next to what they have to decide."""
    searches = searches_of(select(runs, "growing"))
    noise = [noise_of_one_score(searches, *lengths) for lengths in SCORING_LENGTHS]
    lead = statistics.fmean(map(lead_of_the_winner, searches_of(select(runs, "default"))))
    print("noise by scoring epochs", dict(zip(SCORING_LENGTHS, (round(value, 2) for value in noise))))
    fig, axis = plt.subplots(figsize=(7.4, 3.8))
    bars = axis.bar(range(len(noise)), noise, width=.62, color=SEARCHES["growing"][1], alpha=.8)
    axis.bar_label(bars, fmt="%.1f", padding=3)
    axis.plot([-.45, len(noise) - .5], [lead, lead], color="black", lw=2, ls="--")
    axis.text(len(noise) - .42, lead, f"gap between the\nbest two actions: {lead:.1f}", va="center", fontsize=9)
    axis.set_xticks(range(len(noise)), [f"{low} to {high}" for low, high in SCORING_LENGTHS])
    axis.set(xlabel="Scoring epochs", ylabel="Difference between\nrepeated scores (points)", xlim=(-.5, len(noise) + .75),
             ylim=(0, 3.6))
    axis.spines[["top", "right"]].set_visible(False)
    report_023.save(fig, "027-noise.png")


def chart_estimated_increase(runs: list[dict]) -> None:
    """One bar per growing search: the score increase from 3 to 17 scoring epochs that it estimated and corrected by."""
    increases = sorted(estimated_increase_from_longer_scoring(runs, "growing"))
    fig, axis = plt.subplots(figsize=(7.4, 3.8))
    axis.bar(range(1, len(increases) + 1), increases,
             color=["tab:red" if increase < 0 else "tab:gray" for increase in increases])
    axis.axhline(0, color="black", lw=1)
    negative = sum(increase < 0 for increase in increases)
    axis.text(negative + .8, -2.6, f"{negative} searches: negative estimate\n(a longer training would lower the score)",
              color="tab:red", fontsize=9.5, va="center")
    axis.text(negative + .8, 5, f"{len(increases) - negative} searches:\npositive estimate", color="dimgray", fontsize=9.5,
              va="center")
    axis.set(xlabel=f"The {len(increases)} searches of Growing, sorted by their estimate", xticks=[],
             ylabel=f"Estimated score increase\nfrom {SHORTEST} to {LONGEST} epochs (points)")
    axis.spines[["top", "right"]].set_visible(False)
    report_023.save(fig, "027-estimated-increase.png")


def closeness_to_the_best(networks: list[dict], search: str) -> list[float]:
    """For every test, how good the choices of *search* are: 0 is choosing at random, 100 always the best action."""
    return [100 * 100 * network["gains"][search] / max(values_above_the_mean(network)) for network in networks]


def draw_values(axis, networks: list[dict]) -> None:
    """One row per test: what every tested action was worth, and the actions the Boltzmann searches choose."""
    for row, network in enumerate(networks):
        above = values_above_the_mean(network)
        axis.plot(above, [row] * len(above), "o", color="gray", alpha=.4, ms=6, mew=0,
                  label=None if row else "every tested action")
        axis.plot(max(above), row, "o", color="tab:green", ms=9, label=None if row else "the best action")
        for position, (search, gain) in enumerate(network["gains"].items()):  # one below the other
            name, color = SEARCHES[search]
            axis.plot(100 * gain, row + .17 * (position - 1.5), "D", color=color, mec="black", mew=.8, ms=7,
                      label=None if row else f"choice of {name}")
    axis.axvline(0, color="black", lw=1.4, label="choosing at random (mean of all tested actions)")
    for boundary in (1.5, 3.5):  # two rows for every network
        axis.axhline(boundary, color="#cccccc", lw=1)
    axis.set_yticks(range(len(networks)), [f"{network['network'].capitalize().replace(', ', ', after ')}\n"
                                           f"({network['parameters']:,} parameters)" for network in networks], fontsize=9)
    axis.invert_yaxis()
    axis.set_xlabel("Validation accuracy after a whole generation with the action,\n"
                    "compared with the mean of all tested actions of the network (points)")
    axis.legend(loc="upper center", bbox_to_anchor=(.42, -.15), ncol=3, fontsize=9)


def draw_closeness(axis, networks: list[dict]) -> None:
    """One bar per search: how close its choices come to the best action, on average over the tests."""
    names = list(networks[0]["gains"])
    for row, search in enumerate(names):
        name, color = SEARCHES[search]
        mean = statistics.fmean(closeness_to_the_best(networks, search))
        axis.barh(row, mean, height=.6, color=color, alpha=.85)
        axis.text(mean + 1.5, row, f"{mean:.0f}%", color=color, va="center", fontsize=12, fontweight="bold")
    axis.axvline(0, color="black", lw=1.4)
    axis.axvline(100, color="tab:green", lw=2.5)
    axis.set_yticks(range(len(names)), [SEARCHES[search][0] for search in names], fontsize=11)
    axis.invert_yaxis()
    axis.set_xlim(0, 104)
    axis.set_xticks((0, 25, 50, 75, 100), ["0%\nchoosing\nat random", "25%", "50%", "75%", "100%\nalways the\nbest action"])


def chart_values(networks: list[dict]) -> None:
    """The choices of the Boltzmann searches in every test, and below them their average closeness to the best action."""
    fig, (tests, average) = plt.subplots(2, 1, figsize=(9, 9.6), height_ratios=(2.5, 1), gridspec_kw={"hspace": .58})
    draw_values(tests, networks)
    draw_closeness(average, networks)
    tests.set_title("a) The choices of the searches in each of the six tests", fontsize=11, loc="left")
    average.set_title("b) How close they come to the best action, on average", fontsize=11, loc="left")
    for axis in (tests, average):
        axis.grid(axis="x", alpha=.3)
        axis.spines[["top", "right"]].set_visible(False)
    report_023.save(fig, "027-values.png")


def chart_seed_by_seed(runs: list[dict], runs_013: list[dict]) -> None:
    """One row per seed: training and validation accuracy of Monte Carlo 2 and Growing, and the hours of their searches.
    The runs of Experiment 013 with the same seed are the thin black lines."""
    fig, grid = plt.subplots(3, 3, figsize=(13, 7.4), sharex="col", width_ratios=(1.25, 1.25, 1),
                             gridspec_kw={"hspace": .14, "wspace": .2})
    for row, seed in enumerate((1, 2, 3)):
        lines = [(name, color, 2.2, run) for name, color, run in (
            (SEARCHES[search][0], SEARCHES[search][1], next(run for run in select(runs, search) if run["seed"] == seed))
            for search in ("monte_carlo_2", "growing"))]
        if row < len(runs_013):
            lines.append(("Monte Carlo 2 in Experiment 013", "black", 1.1, runs_013[row]))
        train, val, time = grid[row]
        for position, (name, color, width, run) in enumerate(lines):
            epochs = range(1, len(run["val_acc"]) + 1)
            train.plot(epochs, run["train_acc"], color=color, lw=width, label=name)
            val.plot(epochs, report_023.mean_of_the_last_epochs(run["val_acc"]), color=color, lw=width)
            crashed = len(run["val_acc"]) < GENERATION * report_023.GENERATIONS
            time.barh(position, search_hours(run), color=color, height=.62, alpha=.5 if crashed else 1)
            time.text(search_hours(run) + .12, position, f"{search_hours(run):.1f} h" + (" until the crash" if crashed else ""),
                      va="center", fontsize=10)
        train.set_ylabel(f"Seed {seed}", fontsize=12, fontweight="bold")
        time.set_ylim(2.6, -.6)
        time.set_yticks([])
        time.set_xlim(0, 9.4)
        time.spines[["top", "right"]].set_visible(False)
    for column, title in enumerate(("Training accuracy", "Validation accuracy")):
        report_023.mark_generations(grid[:, column])
        grid[0, column].set_title(title, fontsize=11.5, pad=26)
        grid[2, column].set_xlabel("Epoch")
        for axis in grid[:, column]:
            axis.set_ylim(.35, .95 if column == 0 else .88)
    grid[0, 2].set_title("Time of all searches of the run", fontsize=11.5, pad=26)
    grid[2, 2].set_xlabel("Hours")
    fig.legend(*grid[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .04), ncol=3, fontsize=10)
    report_023.save(fig, "027-seed-by-seed.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, default=RUNS)
    folder = parser.parse_args().runs
    runs, runs_013 = updated_snapshot(folder), updated_snapshot_013(folder)
    networks = report_023.read_json(SNAPSHOT_VALUES)
    print_runs(runs)
    print_cost(runs)
    print_spread_and_size(runs)
    print_searches(runs)
    print_kinds(runs)
    print_values(networks)
    print_experiment_013(runs, runs_013)
    chart_all_runs(runs)
    chart_cost(runs)
    chart_training(runs)
    chart_noise(runs)
    chart_estimated_increase(runs)
    chart_size(runs)
    chart_values(networks)
    chart_seed_by_seed(runs, runs_013)


if __name__ == "__main__":
    main()
