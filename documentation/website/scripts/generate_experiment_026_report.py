"""Build the report of Experiment 038 (how much the size of a network should count in the score of a search), with
the probe of Experiment 026.

Experiment 038 trained 11 settings of the score with two searches on three seeds on CIFAR-10 (66 runs). Experiment 026
trained the log accuracy difference with four small size weights against the old score on six datasets, one seed.
This script reads what the runs wrote (the result of every run, its history, and every candidate of every search),
draws the charts and writes the report and its data snapshot. The run output is not in git: when it is not on this
machine, the same report is built from the snapshot.

    python documentation/website/scripts/generate_experiment_026_report.py
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullFormatter, NullLocator

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-026-size-weight-in-the-score.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-026-size-weight-in-the-score.json"
RUNS_038 = ROOT / "experiments/output/exp038_parameter_weight_in_the_score"
RUNS_046 = ROOT / "experiments/output/exp046_score_normalization_probe"
LEARNING_PARTS_CHART = "026-learning-parts.png"
SIZE_PART_CHART = "026-size-part-and-weight.png"
BY_WEIGHT_CHART = "026-learning-parts-by-size-weight.png"
GRID_CHART = "026-accuracy-and-size.png"
SIZE_WEIGHT_CHART = "026-effect-of-the-size-weight.png"
TRAINING_CHART = "026-training.png"
PRICE_CHART = "026-price-of-a-doubling.png"
PROBE_CHART = "026-probe-on-six-datasets.png"
BREAKING_CHART = "026-actions-that-break-the-network.png"
BREAKING_WITH_WEIGHT_CHART = "026-actions-that-break-the-network-with-a-size-weight.png"
TINYSTORIES_HISTORY_CHART = "026-probe-tinystories-histories.png"
TINYSTORIES_CHART = "026-probe-tinystories.png"
TINYSTORIES_SCORES_CHART = "026-probe-tinystories-scores.png"
TEMPERATURE_CHART = "026-scores-in-temperatures.png"

EXPERIMENT_038, EXPERIMENT_046 = "038", "046"
BOLTZMANN, MONTE_CARLO_2 = "boltzmann", "monte_carlo_2"
SEARCHES = {BOLTZMANN: "Boltzmann search", MONTE_CARLO_2: "Monte Carlo 2"}
# the scores of the candidates for every generation, one chart for each simulation algorithm
DISTRIBUTION_CHARTS = {BOLTZMANN: "026-scores-by-generation-boltzmann.png", MONTE_CARLO_2: "026-scores-by-generation-monte-carlo-2.png"}

# The figures, the numbered sections and the tables in the order of the report. The text takes every number from
# here, so a figure, a section or a table can be moved or removed without counting again.
FIGURE_ORDER = (LEARNING_PARTS_CHART, SIZE_PART_CHART, BY_WEIGHT_CHART, GRID_CHART, SIZE_WEIGHT_CHART, TRAINING_CHART,
                *DISTRIBUTION_CHARTS.values(), PRICE_CHART, BREAKING_CHART, BREAKING_WITH_WEIGHT_CHART, PROBE_CHART, TINYSTORIES_HISTORY_CHART, TINYSTORIES_SCORES_CHART, TINYSTORIES_CHART, TEMPERATURE_CHART)
FIGURE = {chart: number for number, chart in enumerate(FIGURE_ORDER, start=1)}
SECTION_ORDER = ("best_learning_part", "effect_of_size_weight", "distributions", "weights_to_test", "difference_parts", "probe", "tinystories", "temperature")
SECTION = {name: number for number, name in enumerate(SECTION_ORDER, start=1)}
TABLE_ORDER = ("parts", "scorings", "settings", "spread", "weights", "probe", "temperatures", "ways", "next")
TABLE = {name: number for number, name in enumerate(TABLE_ORDER, start=1)}
# The learning part of a score: the part with the weight 1.
ACCURACY, LOSS, DIFFERENCE, LOG_DIFFERENCE = "accuracy", "loss", "difference", "log_difference"
PARTS = {ACCURACY: "accuracy", DIFFERENCE: "accuracy difference", LOG_DIFFERENCE: "log accuracy difference"}
SIZE = "size"
# weight of a learning part in the search records -> the learning part
WEIGHT_NAMES = {"weight_acc_difference_log": LOG_DIFFERENCE, "weight_acc_difference": DIFFERENCE, "weight_loss": LOSS,
                "weight_acc": ACCURACY}
# the same parts as the Monte Carlo 2 records name them
TERM_NAMES = {"accuracyDifferenceLog": LOG_DIFFERENCE, "accuracyDifference": DIFFERENCE, "loss": LOSS, "accuracy": ACCURACY}
SIZE_WEIGHTS_038 = {ACCURACY: (0.0, 0.1, 0.25, 0.5, 1.0), DIFFERENCE: (0.0, 0.25, 1.0), LOG_DIFFERENCE: (0.0, 0.25, 1.0)}
SEEDS = (1, 2, 3)
PROBE_DATASETS = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "tinystories": "TinyStories", "strawberry": "Strawberry",
                  "ecg5000": "ECG5000", "epilepsy": "Epilepsy"}
TIME_SERIES = ("strawberry", "ecg5000", "epilepsy")
PROBE_WEIGHTS = (0.0, 0.05, 0.1, 0.15)

# Settings of the two experiments that the statistics below need (growingnn/core/config.py at the runs' commits).
BOLTZMANN_TEMPERATURE = 0.0025  # BS_TEMPERATURE
# With its scores about this many temperatures apart (the accuracy on CIFAR-10) the Boltzmann search still measured
# every possible action; a temperature "fits" a score when it puts the scores of a search this far apart.
FITTING_SPREAD_IN_TEMPERATURES = 10
# points of accuracy: the chart of the chosen actions counts how many lowered the accuracy by more than each of these
FALLS_COUNTED = (1, 2, 3, 5, 10, 20, 30, 40, 50, 60)
# The temperatures that the report proposes to run, the same for every dataset and every score.
TEMPERATURES_TO_RUN = (0.0001, 0.0005, BOLTZMANN_TEMPERATURE, 0.01)
BOLTZMANN_MEASUREMENTS_PER_ACTION = 7  # BS_ROLLOUTS_PER_ACTION: a search measures this many times the possible actions
LOGARITHM_SCALE = 100.0  # ACCURACY_DIFFERENCE_LOGARITHM_SCALE
STANDARD_ERRORS = 2  # the rule of both experiments: a difference counts beyond this many standard errors
BROKEN_BY = 0.01  # an action "broke the network" when the validation accuracy fell by more than this as it was applied
ADDS_LITTLE = 1.1  # a candidate "adds little" when it has at most this many times the parameters of before
LARGE_NETWORK = 30_000  # the runs above this size are looked at alone
IN_BETWEEN_WEIGHT = 0.25  # next to the log accuracy difference, the only size weight that ended between the two groups
SIZE_WEIGHTS_COMPARED = (0.0, 0.25, 1.0)  # the size weights that all three learning parts ran with
# the size weights above 0 that all three learning parts ran with
SIZE_WEIGHTS_ABOVE_ZERO = tuple(size_weight for size_weight in SIZE_WEIGHTS_COMPARED if size_weight > 0)
SIZE_WEIGHTS_TO_TEST = (0.005, 0.01, 0.02, 0.05)  # next to the accuracy, what the report proposes for the next experiment
FEWEST_CANDIDATES_FOR_A_SLOPE = 6
GENERATIONS_AFTER_A_SEARCH = 9  # a run of 10 generations has 9 searches

# The examples of the two figures of the Setup. They are not measurements; their numbers are chosen like those of the experiment.
EXAMPLE_NETWORK_ACCURACY = 0.60  # validation accuracy of the example network before its search
# Its candidates keep what the network learned and end the scoring training lower, as most candidates of the experiment
# did: their accuracy after it is spread like a bell around this mean, with this standard deviation.
EXAMPLE_MEAN_ACCURACY = 0.54
EXAMPLE_SPREAD_OF_ACCURACY = 0.035
EXAMPLE_BROKEN_CANDIDATE = (0.35, 0.53)  # one more candidate: its action lowers the accuracy first; (after the action, after the training)
MIDDLE_SHARE = 0.90  # the bracket of the figure spans this share of the candidates
NORMAL_QUANTILE_OF_THE_MIDDLE_SHARE = 1.645  # the middle 90% of a bell lies within this many standard deviations
SIZE_WEIGHTS_DRAWN = (0.1, 0.25, 0.5, 1.0)
EXAMPLE_PARTS = (ACCURACY, DIFFERENCE, LOG_DIFFERENCE)  # the panels of the first Setup figure, in their order

# Same palette as the other reports (checked with the dataviz validator); the numbers are also in tables.
BLUE, ORANGE, GREEN, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#7b5cc4"
INK, MUTED, GRID, LINE = "#0b0b0b", "#6b6a66", "#e4e3df", "#cccccc"
PART_COLOR = {ACCURACY: BLUE, LOSS: BLUE, DIFFERENCE: PURPLE, LOG_DIFFERENCE: ORANGE, SIZE: GREEN}
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "font.size": 9, "legend.frameon": False,
})


# ---------------------------------------------------------------- the formulas of the score

def size_part(size_ratio: float) -> float:
    """The size part of a score, ``score_count_weights`` of growingnn: 1 / (1 + log2(parameters after / before))."""
    return 1.0 / (1.0 + max(0.0, math.log2(size_ratio)))


def log_difference_part(difference: float) -> float:
    """The log accuracy difference of growingnn (``accuracy_difference_smoothed_by_logarithm``)."""
    smoothed = math.log1p(LOGARITHM_SCALE * min(abs(difference), 1.0)) / math.log1p(LOGARITHM_SCALE)
    return 0.5 + 0.5 * math.copysign(smoothed, difference)


def difference_behind(part: str, value: float) -> float:
    """The change of the accuracy in the scoring training that gives *value* in a difference part."""
    centred = 2 * (value - 0.5)
    if part == DIFFERENCE:
        return centred
    return math.copysign((math.exp(abs(centred) * math.log1p(LOGARITHM_SCALE)) - 1) / LOGARITHM_SCALE, centred)


# ---------------------------------------------------------------- reading the run output

def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def learning_part_of(weights: dict) -> str:
    """The learning part that has a weight in the score of a search."""
    return next(part for name, part in WEIGHT_NAMES.items() if weights.get(name, 0.0) > 0)


def rounded(value: float | None, digits: int = 5) -> float | None:
    return None if value is None else round(float(value), digits)


def candidate_record(candidate: dict, parameters_before: int, size_weight: float) -> list | None:
    """[size ratio, learning part, measurements, standard deviation of the measurements, chosen, score].

    The Boltzmann search keeps every measured score of a candidate. A score is (learning part + weight x size part)
    / (1 + weight), and the size part of a candidate is the same in every measurement, so the learning part of every
    measurement follows from its score. Monte Carlo 2 keeps the parts of the latest measurement only.
    """
    ratio = candidate["paramCount"] / parameters_before
    measured = candidate.get("measuredScores")
    if measured:
        learning = [score * (1 + size_weight) - size_weight * size_part(ratio) for score in measured]
        value, count = statistics.fmean(learning), len(learning)
        deviation = statistics.stdev(learning) if count > 1 else None
    else:
        terms = (candidate.get("scoreBreakdown") or {}).get("terms", {})
        values = [terms[name]["raw"] for name in TERM_NAMES if name in terms]
        if not values:
            return None
        value, count, deviation = values[0], candidate["visits"], None
    return [rounded(ratio), rounded(value), count, rounded(deviation), int(candidate["chosen"]), rounded(candidate["score"])]


def search_record(simulation: dict, search: str) -> dict:
    """One search of a run: its candidates and, for Monte Carlo 2, the share of its visits that the most visited
    candidate got and the scores of its finalists (two measurements each, then the mean that the choice used)."""
    weights = simulation["scoreWeights"]
    before = simulation["paramCountBefore"]
    candidates = [candidate_record(candidate, before, weights["weight_countW"]) for candidate in simulation["candidates"]]
    record = {"generation": simulation["generation"], "parameters_before": before, "measurements": simulation["rollouts"],
              "candidates": [candidate for candidate in candidates if candidate is not None]}
    if search == MONTE_CARLO_2:
        record["most_visited_share"] = rounded(max(candidate["visits"] for candidate in simulation["candidates"])
                                               / sum(candidate["visits"] for candidate in simulation["candidates"]), 4)
        record["finalists"] = [[rounded(score) for score in candidate["finalistScores"]] + [rounded(candidate["selectionScore"])]
                               for candidate in simulation["candidates"] if candidate.get("finalistScores")]
    return record


def generation_number(path: Path) -> int:
    return int(path.stem.split("_")[-1])


def run_record(folder: Path, experiment: str, dataset: str, search: str, scoring: str) -> dict:
    """What the report needs of one run. A run that has not finished has no history file yet: its epochs so far
    come from the board, and it has no result."""
    board = folder / "board"
    settings = read_json(board / "main.json")["trainingParameters"]
    simulations = [read_json(path) for path in sorted((board / "simulations").glob("simulation_gen_*.json"), key=generation_number)]
    weights = simulations[0]["scoreWeights"] if simulations else settings["scoreWeights"]
    record = {
        "experiment": experiment, "dataset": dataset, "search": search, "scoring": scoring,
        "seed": int(folder.name.split("_")[1]), "finished": (folder / "run.json").exists(),
        "part": learning_part_of(weights), "size_weight": weights["weight_countW"],
        "epochs_per_generation": settings["epochsPerGeneration"], "generations": settings["totalGenerations"],
        "searches": [search_record(simulation, search) for simulation in simulations if simulation["candidates"]],
    }
    if record["finished"]:
        run = read_json(folder / "run.json")
        history = torch.load(folder / "history.pt", weights_only=False)
        record.update(
            result=run.get("validation_accuracy_of_the_last_epochs", run.get("measure_of_the_last_epochs")),
            judged_by=run.get("judged_by", "val_acc"), test_accuracy=run["final_test_accuracy"],
            starting_parameters=run["starting_parameters"], parameters=run["parameters"], seconds=run["seconds"],
            search_seconds=run.get("search_seconds"), gpu=run.get("gpu"),
            validation_accuracy=[rounded(value, 4) for value in history["val_acc"]],
            training_accuracy=[rounded(value, 4) for value in history["train_acc"]],
            validation_loss=[rounded(value, 4) for value in history["val_loss"]],
            parameters_of_every_epoch=history["param_count"],
            actions=[{"name": name, "accuracy_before": rounded(before, 4), "accuracy_after": rounded(after, 4)}
                     for name, before, after in zip(history["action_name"], history["action_val_acc_before"],
                                                    history["action_val_acc_after"])],
        )
    else:
        epochs = read_json(board / "metrics/training.json")["epochs"]
        record.update(
            result=None, judged_by="val_acc", test_accuracy=None, seconds=None, search_seconds=None, gpu=None, actions=[],
            starting_parameters=epochs[0]["paramCount"], parameters=epochs[-1]["paramCount"],
            validation_accuracy=[rounded(epoch["valAcc"], 4) for epoch in epochs],
            training_accuracy=[rounded(epoch["trainAcc"], 4) for epoch in epochs],
            validation_loss=[rounded(epoch["valLoss"], 4) for epoch in epochs],
            parameters_of_every_epoch=[epoch["paramCount"] for epoch in epochs],
        )
    return record


def collected_from_run_output() -> dict:
    runs = []
    for folder in sorted(RUNS_038.glob("cifar10/*/*/seed_*")):
        runs.append(run_record(folder, EXPERIMENT_038, "cifar10", folder.parts[-3], folder.parts[-2]))
    for dataset in PROBE_DATASETS:
        for folder in sorted((RUNS_046 / dataset).glob("*/seed_*")):
            runs.append(run_record(folder, EXPERIMENT_046, dataset, BOLTZMANN, folder.parts[-2]))
    return {"runs": runs}


def collected() -> dict:
    """The data of the report: from the run output when it is on this machine, else from the snapshot."""
    if RUNS_038.is_dir() and RUNS_046.is_dir():
        return collected_from_run_output()
    return read_json(SNAPSHOT)


# ---------------------------------------------------------------- choosing runs and searches

def runs_with(data: dict, **wanted) -> list[dict]:
    """The runs whose fields have the *wanted* values, in the order of the seeds."""
    return [run for run in data["runs"] if all(run[key] == value for key, value in wanted.items())]


def runs_of_038(data: dict, search: str, part: str, size_weight: float) -> list[dict]:
    return runs_with(data, experiment=EXPERIMENT_038, search=search, part=part, size_weight=size_weight)


def runs_that_stopped_growing(data: dict) -> list[dict]:
    """The runs of Experiment 038 with a size weight, except those of the one scoring that ended in between: the log
    accuracy difference with the size weight 0.25."""
    return [run for run in runs_with(data, experiment=EXPERIMENT_038)
            if run["size_weight"] > 0 and not (run["part"] == LOG_DIFFERENCE and run["size_weight"] == IN_BETWEEN_WEIGHT)]


def probe_run(data: dict, dataset: str, size_weight: float | None) -> dict | None:
    """The run of the probe on *dataset* with the log accuracy difference and *size_weight*; None for the size weight
    names the run with the old score. None when the run was not started."""
    runs = runs_with(data, experiment=EXPERIMENT_046, dataset=dataset)
    if size_weight is None:
        found = [run for run in runs if run["part"] != LOG_DIFFERENCE]
    else:
        found = [run for run in runs if run["part"] == LOG_DIFFERENCE and run["size_weight"] == size_weight]
    return found[0] if found else None


def searches_of(runs: list[dict]) -> list[dict]:
    return [search for run in runs for search in run["searches"]]


def column(search: dict, position: int) -> np.ndarray:
    """One number of every candidate of *search*: 0 size ratio, 1 learning part, 2 measurements, 5 score."""
    return np.array([candidate[position] for candidate in search["candidates"]], dtype=float)


def size_parts(search: dict) -> np.ndarray:
    return np.array([size_part(ratio) for ratio in column(search, 0)])


def chosen_candidate(search: dict) -> list | None:
    return next((candidate for candidate in search["candidates"] if candidate[4]), None)


def median_of(values) -> float:
    kept = [value for value in values if value is not None and not math.isnan(value)]
    return float(np.median(kept))


def mean(values) -> float:
    return statistics.fmean(values)


# ---------------------------------------------------------------- statistics of the searches

def spread_of_learning(search: dict) -> float:
    """How far apart the candidates of one search lie in the learning part: the standard deviation."""
    return float(np.std(column(search, 1)))


def spread_of_size(search: dict) -> float:
    return float(np.std(size_parts(search)))


def spread_of_scores_in_temperatures(search: dict) -> float:
    return float(np.std(column(search, 5))) / BOLTZMANN_TEMPERATURE


def measured_twice(search: dict) -> list[list]:
    return [candidate for candidate in search["candidates"] if candidate[2] >= 2 and candidate[3] is not None]


def noise_of_one_measurement(search: dict) -> float | None:
    """How much two measurements of the same candidate differ, as a standard deviation, pooled over the candidates
    of *search* that were measured at least twice."""
    repeated = measured_twice(search)
    if len(repeated) < 5:
        return None
    return math.sqrt(np.average([candidate[3] ** 2 for candidate in repeated], weights=[candidate[2] - 1 for candidate in repeated]))


def real_spread_of_learning(search: dict) -> float | None:
    """The spread of the candidates' means with the part that their noise explains taken out."""
    repeated = measured_twice(search)
    noise = noise_of_one_measurement(search)
    if noise is None:
        return None
    of_the_means = np.var([candidate[1] for candidate in repeated], ddof=1)
    explained_by_noise = mean(noise ** 2 / candidate[2] for candidate in repeated)
    return math.sqrt(max(of_the_means - explained_by_noise, 0.0))


def chose_the_smallest(search: dict) -> bool:
    return chosen_candidate(search)[0] <= column(search, 0).min() + 1e-9


def share_of_possible_actions_measured(search: dict) -> float:
    """The Boltzmann search makes BOLTZMANN_MEASUREMENTS_PER_ACTION measurements for every possible action, so the
    number of possible actions follows from its measurements."""
    return len(search["candidates"]) / (search["measurements"] / BOLTZMANN_MEASUREMENTS_PER_ACTION)


def accuracy_gained_by_a_doubling(search: dict) -> float | None:
    """The slope of the candidates' learning part against log2 of their size ratio, in one search."""
    doublings = np.log2(column(search, 0))
    if len(doublings) < FEWEST_CANDIDATES_FOR_A_SLOPE or doublings.std() < 0.05:
        return None
    return float(np.polyfit(doublings, column(search, 1), 1)[0])


def part_statistics(data: dict, search: str, part: str) -> dict:
    """The medians over all searches of Experiment 038 with *search* and the learning part *part*, at every size
    weight: the spread of the candidates in both parts, the noise and the real spread (Boltzmann search only)."""
    searches = searches_of(runs_with(data, experiment=EXPERIMENT_038, search=search, part=part))
    result = {"searches": len(searches),
              "learning": median_of(spread_of_learning(one) for one in searches),
              "size": median_of(spread_of_size(one) for one in searches)}
    if search == BOLTZMANN:
        result["noise"] = median_of(noise_of_one_measurement(one) for one in searches)
        result["real"] = median_of(real_spread_of_learning(one) for one in searches)
    return result


def chosen_actions(data: dict, runs: list[dict]) -> list[dict]:
    """Every action that the searches of *runs* chose: how much the validation accuracy fell when it was applied, and
    for the difference parts the rise that its score saw."""
    rows = []
    for run in runs:
        for search, action in zip(run["searches"], run["actions"]):
            chosen = chosen_candidate(search)
            rows.append({
                "fall": action["accuracy_before"] - action["accuracy_after"], "name": action["name"],
                "accuracy_before": action["accuracy_before"], "accuracy_after": action["accuracy_after"],
                "size_ratio": chosen[0], "generation": search["generation"],
                "rise": difference_behind(run["part"], chosen[1]) if run["part"] in (DIFFERENCE, LOG_DIFFERENCE) else None,
                "gain_in_the_next_generation": gain_in_the_next_generation(run, search["generation"]),
            })
    return rows


def accuracy_at_the_end_of(run: dict, generation: int) -> float:
    """Validation accuracy as the mean of the last three epochs of a generation."""
    end = (generation + 1) * run["epochs_per_generation"]
    return mean(run["validation_accuracy"][end - 3:end])


def gain_in_the_next_generation(run: dict, generation: int) -> float:
    return accuracy_at_the_end_of(run, generation + 1) - accuracy_at_the_end_of(run, generation)


def broke(action: dict) -> bool:
    return action["fall"] > BROKEN_BY


# ---------------------------------------------------------------- statistics of the runs

def line_through_the_runs(runs: list[dict]) -> dict:
    """Accuracy (in points) against log2 of the parameters over *runs*: the slope is the points that come with a
    doubling of the network."""
    doublings = np.log2([run["parameters"] for run in runs])
    accuracy = np.array([100 * run["result"] for run in runs])
    slope, start = np.polyfit(doublings, accuracy, 1)
    left = accuracy - (start + slope * doublings)
    return {"slope": float(slope), "start": float(start), "correlation": float(np.corrcoef(doublings, accuracy)[0, 1]),
            "left_over": float(left.std()), "distances": [float(one) for one in left]}


def compared_by_the_rule(runs: list[dict], against: list[dict]) -> dict:
    """The rule of Experiment 038 for one scoring against another, seed by seed: it makes the networks smaller when
    they are smaller with every seed; it costs or gains accuracy when the mean difference is beyond twice its
    standard error."""
    differences = [100 * (run["result"] - other["result"]) for run, other in zip(runs, against)]
    error = statistics.stdev(differences) / len(differences) ** 0.5
    average = mean(differences)
    verdict = "gains" if average > STANDARD_ERRORS * error else "costs" if average < -STANDARD_ERRORS * error else "same"
    return {"difference": average, "error": error, "accuracy": verdict,
            "smaller_with_every_seed": all(run["parameters"] < other["parameters"] for run, other in zip(runs, against))}


def geometric_mean(values) -> float:
    return float(np.exp(np.mean(np.log(list(values)))))


# ---------------------------------------------------------------- replaying the recorded searches

def searches_scored_by_accuracy_alone(data: dict) -> list[dict]:
    """The searches of Experiment 038 that the replays use: Boltzmann search, accuracy, no size weight."""
    return searches_of(runs_of_038(data, BOLTZMANN, ACCURACY, 0.0))


def standard_scores(values: np.ndarray) -> np.ndarray:
    deviation = values.std()
    return (values - values.mean()) / deviation if deviation > 0 else np.zeros_like(values)


def ranks_from_0_to_1(values: np.ndarray) -> np.ndarray:
    return values.argsort().argsort() / max(len(values) - 1, 1)


def scores_with_the_present_formula(search: dict, weight: float) -> np.ndarray:
    return column(search, 1) + weight * size_parts(search)


def scores_with_standard_scores(search: dict, weight: float) -> np.ndarray:
    return standard_scores(column(search, 1)) + weight * standard_scores(size_parts(search))


def scores_with_ranks(search: dict, weight: float) -> np.ndarray:
    return ranks_from_0_to_1(column(search, 1)) + weight * ranks_from_0_to_1(-column(search, 0))


def scores_with_a_price(search: dict, points_for_a_doubling: float) -> np.ndarray:
    return column(search, 1) - points_for_a_doubling / 100 * np.log2(np.maximum(column(search, 0), 1.0))


def replayed(data: dict, scores_of, weight: float) -> dict:
    """What the recorded searches would have chosen with the scores of *scores_of* at *weight*: the size ratio of the
    choice, the growth of a run in which every search chooses so, and the accuracy the choice gives up against the
    best candidate of its search."""
    ratios, given_up = [], []
    for search in searches_scored_by_accuracy_alone(data):
        choice = int(np.argmax(scores_of(search, weight)))
        ratios.append(column(search, 0)[choice])
        given_up.append(column(search, 1).max() - column(search, 1)[choice])
    return {"size_ratio": float(np.median(ratios)), "growth": geometric_mean(ratios) ** GENERATIONS_AFTER_A_SEARCH,
            "given_up": 100 * mean(given_up)}


def weight_that_halves_the_growth(data: dict, scores_of) -> float:
    """The lowest weight at which the replayed runs grow by the square root of what they grow by without a weight:
    half as many doublings."""
    target = math.sqrt(replayed(data, scores_of, 0.0)["growth"])
    for weight in np.geomspace(0.001, 20, 400):
        if replayed(data, scores_of, float(weight))["growth"] <= target:
            return float(weight)
    raise ValueError("no weight up to 20 halves the growth")


# ---------------------------------------------------------------- charts

def save(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def tint(color: str, strength: float) -> tuple:
    """*color* mixed with white: 1 is the color itself, 0 is white."""
    return tuple(1 - strength * (1 - part) for part in to_rgb(color))


def thousands(number: float) -> str:
    return f"{round(number):,}"


def short_size(number: float) -> str:
    """1,234 -> 1.2k, 257,136 -> 257k, 1,200,000 -> 1.2M."""
    if number >= 1_000_000:
        return f"{number / 1_000_000:.1f}M"
    return f"{number / 1000:.0f}k" if number >= 10_000 else f"{number / 1000:.1f}k"


def size_tick(value: float, _position) -> str:
    return short_size(value) if value >= 1000 else f"{value:.0f}"


def ratio_tick(value: float, _position) -> str:
    return f"×{value:g}"


def mark_generations(axes, epochs_per_generation: int, generations: int, label_top: bool = True) -> None:
    """Ticks and gray lines at every generation boundary of *axes*, the generation numbers above each."""
    total = epochs_per_generation * generations
    for axis in axes:
        axis.set_xlim(0, total)
        axis.xaxis.set_major_locator(MultipleLocator(2 * epochs_per_generation))
        axis.xaxis.set_minor_locator(MultipleLocator(epochs_per_generation))
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.5)
        for boundary in range(epochs_per_generation, total, epochs_per_generation):
            axis.axvline(boundary + .5, color=LINE, lw=.8, zorder=0)
        if label_top:
            top = axis.secondary_xaxis("top")
            top.set_xticks([epochs_per_generation * (generation + .5) for generation in range(generations)],
                           [str(generation) for generation in range(generations)])
            top.tick_params(length=0, labelsize=7, colors=MUTED)
            top.set_xlabel("Generation", fontsize=8, color=MUTED)


def learning_parts_of_example(candidate: tuple[float, float]) -> tuple[float, float, float]:
    """The accuracy, the accuracy difference and the log accuracy difference of an example candidate, given as its
    accuracy right after the action and after the scoring training."""
    after_the_action, after_the_training = candidate
    difference = after_the_training - after_the_action
    return after_the_training, 0.5 + 0.5 * difference, log_difference_part(difference)


def learning_part_of_change(part: str, change: float) -> float:
    """The value of *part* for an example candidate that keeps what the network learned and changes the accuracy by
    *change* in the scoring training."""
    return learning_parts_of_example((EXAMPLE_NETWORK_ACCURACY, EXAMPLE_NETWORK_ACCURACY + change))[EXAMPLE_PARTS.index(part)]


def bell(values: np.ndarray, middle: float, deviation: float) -> np.ndarray:
    """The normal distribution: how many candidates lie at each of *values*."""
    return np.exp(-0.5 * ((values - middle) / deviation) ** 2) / (deviation * math.sqrt(2 * math.pi))


def candidates_at(part: str, values: np.ndarray) -> np.ndarray:
    """How many example candidates get each of *values* in *part*, when their accuracy after the scoring training is
    spread like a bell. The accuracy keeps the bell. The accuracy difference halves its width. For the log accuracy
    difference the bell of the changes is stretched by the slope of the logarithm at every change."""
    mean_change = EXAMPLE_MEAN_ACCURACY - EXAMPLE_NETWORK_ACCURACY
    if part == ACCURACY:
        return bell(values, EXAMPLE_MEAN_ACCURACY, EXAMPLE_SPREAD_OF_ACCURACY)
    if part == DIFFERENCE:
        return bell(values, 0.5 + 0.5 * mean_change, 0.5 * EXAMPLE_SPREAD_OF_ACCURACY)
    changes = np.array([difference_behind(LOG_DIFFERENCE, value) for value in values])
    change_for_one_step_of_the_part = (1 + LOGARITHM_SCALE * np.abs(changes)) * math.log1p(LOGARITHM_SCALE) / (0.5 * LOGARITHM_SCALE)
    return bell(changes, mean_change, EXAMPLE_SPREAD_OF_ACCURACY) * change_for_one_step_of_the_part


def middle_of_example(part: str) -> tuple[float, float]:
    """Between which two values of *part* the middle 90% of the example candidates lie."""
    mean_change = EXAMPLE_MEAN_ACCURACY - EXAMPLE_NETWORK_ACCURACY
    reach = NORMAL_QUANTILE_OF_THE_MIDDLE_SHARE * EXAMPLE_SPREAD_OF_ACCURACY
    return learning_part_of_change(part, mean_change - reach), learning_part_of_change(part, mean_change + reach)


def width_of_example(part: str) -> float:
    low, high = middle_of_example(part)
    return high - low


def chart_learning_parts() -> None:
    """The same example candidates in each learning part: how many get which value, the width of the middle 90%, and
    the one candidate whose action lowers the accuracy first."""
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.7), sharex=True, sharey=True, gridspec_kw={"wspace": .06})
    values = np.linspace(.1, .9, 1601)
    tallest = max(candidates_at(part, values).max() for part in EXAMPLE_PARTS)
    broken = learning_parts_of_example(EXAMPLE_BROKEN_CANDIDATE)
    titles = {ACCURACY: "accuracy (the old score)", DIFFERENCE: "accuracy difference", LOG_DIFFERENCE: "log accuracy difference"}
    for position, (axis, part) in enumerate(zip(axes, EXAMPLE_PARTS)):
        color = PART_COLOR[part]
        share = candidates_at(part, values)
        axis.fill_between(values, share, color=tint(color, .3), linewidth=0, zorder=2)
        axis.plot(values, share, color=color, lw=2, zorder=3)
        low, high = middle_of_example(part)
        bracket = share.max() + .06 * tallest
        axis.plot([low, low, high, high], [bracket - .02 * tallest, bracket, bracket, bracket - .02 * tallest], color=INK, lw=1, zorder=4)
        axis.text((low + high) / 2, bracket + .015 * tallest, f"{high - low:.2f} wide", ha="center", va="bottom", fontsize=9, color=INK)
        reference = EXAMPLE_NETWORK_ACCURACY if part == ACCURACY else 0.5
        axis.axvline(reference, color=MUTED, lw=.9, ls=(0, (4, 3)), zorder=1)
        axis.text(reference + .012, 1.17 * tallest, f"the network before\nthe search: {100 * EXAMPLE_NETWORK_ACCURACY:.0f}%" if part == ACCURACY else "no change: 0.5",
                  ha="left", va="top", fontsize=8, color=MUTED)
        axis.scatter(broken[position], .035 * tallest, s=70, marker="D", color=color, edgecolor=INK, linewidth=1.1, zorder=5, clip_on=False)
        axis.set_title(titles[part], fontsize=10, color=INK)
        axis.set_xlim(.1, .9)
        axis.set_ylim(0, 1.2 * tallest)
        axis.set_yticks([])
        axis.set_xticks([.2, .3, .4, .5, .6, .7, .8])
        axis.grid(True, axis="x", alpha=.5)
        axis.set_xlabel("Value of the learning part")
    axes[0].set_ylabel("How many candidates")
    axes[0].annotate("one more candidate:\nits action lowers\nthe accuracy first", (broken[0], .035 * tallest), xytext=(.125, .34 * tallest),
                     fontsize=8, color=INK, ha="left", va="center", arrowprops={"arrowstyle": "-", "color": MUTED, "lw": .8})
    for axis, position in ((axes[1], 1), (axes[2], 2)):
        axis.annotate("the same\ncandidate", (broken[position], .035 * tallest), xytext=(broken[position], .3 * tallest), fontsize=8, color=INK,
                      ha="center", va="bottom", arrowprops={"arrowstyle": "-", "color": MUTED, "lw": .8})
    save(fig, LEARNING_PARTS_CHART)


def cost_of_size(size_weight: float, size_ratio) -> np.ndarray:
    """What a candidate of *size_ratio* loses against one that adds nothing, counted in its learning part."""
    return size_weight * (1 - 1 / (1 + np.log2(size_ratio)))


def chart_size_part_and_weight() -> None:
    """The accuracy a candidate must gain to make up for its size, against its size, for four size weights."""
    fig, axis = plt.subplots(figsize=(7.6, 4.2))
    ratios = np.geomspace(1, 16, 200)
    axis.plot(ratios, np.zeros_like(ratios), color=MUTED, lw=1.6)
    axis.text(17, 0, "no size weight", fontsize=8.5, color=INK, va="center")
    for strength, size_weight in zip((.4, .6, .8, 1), SIZE_WEIGHTS_DRAWN):
        axis.plot(ratios, 100 * cost_of_size(size_weight, ratios), color=tint(GREEN, strength), lw=2)
        axis.text(17, 100 * cost_of_size(size_weight, 16), f"size weight {size_weight:g}", fontsize=8.5, color=INK, va="center")
        axis.scatter(2, 100 * cost_of_size(size_weight, 2), s=26, color=tint(GREEN, strength), zorder=3)
        axis.annotate(f"{100 * cost_of_size(size_weight, 2):g}", (2, 100 * cost_of_size(size_weight, 2)), textcoords="offset points",
                      xytext=(-6, 4), ha="right", fontsize=8.5, color=INK)
    axis.axvline(2, color=LINE, lw=.8, zorder=0)
    axis.set_xscale("log", base=2)
    axis.set_xlim(.92, 44)
    axis.set_ylim(-3, 88)
    axis.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16]))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.xaxis.set_major_formatter(FuncFormatter(ratio_tick))
    axis.set_xlabel("Size of the candidate (the network before the search = ×1)")
    axis.set_ylabel("Accuracy it must gain to make up\nfor its size (points)")
    axis.grid(True, axis="y", alpha=.5)
    save(fig, SIZE_PART_CHART)


SEED_OFFSET = {1: -.13, 2: 0.0, 3: .13}  # the seeds of one group side by side
SIZE_WEIGHT_POSITION = {0.0: 0, 0.1: 1, 0.25: 2, 0.5: 3, 1.0: 4}  # the size weights at equal distances
PART_OFFSET = {ACCURACY: -.1, DIFFERENCE: 0.0, LOG_DIFFERENCE: .1}  # the learning parts of one size weight side by side


def hours_of(runs: list[dict]) -> float:
    """The time of a whole run, training and searches together, as the mean of *runs* in hours."""
    return mean(run["seconds"] for run in runs) / 3600


def measurements_of(runs: list[dict]) -> float:
    """How many times a run measured a candidate in all its searches, as the mean of *runs*."""
    return mean(sum(search["measurements"] for search in run["searches"]) for run in runs)


def chart_learning_parts_by_size_weight(data: dict) -> None:
    """The three learning parts at the size weights 0, 0.25 and 1, next to each other: accuracy, parameters and time
    of every seed, and their means."""
    fig, axes = plt.subplots(3, 2, figsize=(11.4, 8.8), sharex=True, gridspec_kw={"hspace": .1, "wspace": .16})
    for column, (search, name) in enumerate(SEARCHES.items()):
        accuracy_axis, size_axis, time_axis = axes[0][column], axes[1][column], axes[2][column]
        for group, size_weight in enumerate(SIZE_WEIGHTS_COMPARED):
            for position, part in enumerate(PARTS):
                x = 4 * group + position
                runs = runs_of_038(data, search, part, size_weight)
                accuracies = [100 * run["result"] for run in runs]
                sizes = [run["parameters"] for run in runs]
                hours = [run["seconds"] / 3600 for run in runs]
                # for each row: the axis, the values of the seeds, the mean as text, and where the text goes
                rows = ((accuracy_axis, accuracies, f"{mean(accuracies):.1f}", max(accuracies) + 1.3),
                        (size_axis, sizes, short_size(mean(sizes)), max(sizes) * 1.45),
                        (time_axis, hours, f"{mean(hours):.1f}", max(hours) + .17))
                for axis, values, text, text_height in rows:
                    for run, value in zip(runs, values):
                        axis.scatter(x + 1.6 * SEED_OFFSET[run["seed"]], value, s=34, color=PART_COLOR[part], edgecolor="white", linewidth=.6, zorder=3)
                    axis.plot([x - .36, x + .36], [mean(values), mean(values)], color=INK, lw=1.5, zorder=2)
                    axis.text(x, text_height, text, ha="center", va="bottom", fontsize=8, color=INK)
        accuracy_axis.set_title(name, fontsize=10, color=INK)
        accuracy_axis.set_ylim(45, 88)
        size_axis.set_yscale("log")
        size_axis.set_ylim(800, 2_500_000)
        size_axis.yaxis.set_major_formatter(FuncFormatter(size_tick))
        time_axis.set_ylim(0, 5.3)
        time_axis.set_xlim(-.8, 10.8)
        time_axis.set_xticks([4 * group + 1 for group in range(len(SIZE_WEIGHTS_COMPARED))],
                             [f"size weight {size_weight:g}" for size_weight in SIZE_WEIGHTS_COMPARED])
        for axis in (accuracy_axis, size_axis, time_axis):
            for group in range(1, len(SIZE_WEIGHTS_COMPARED)):
                axis.axvline(4 * group - 1, color=LINE, lw=.8, zorder=0)
            axis.tick_params(axis="x", length=0, labelcolor=INK)
            axis.grid(True, axis="y", alpha=.5)
    axes[0][0].set_ylabel("Validation accuracy (%)")
    axes[1][0].set_ylabel("Parameters at the end (log scale)")
    axes[2][0].set_ylabel("Time of the whole run (hours)")
    handles = [Line2D([], [], marker="o", ls="", markerfacecolor=PART_COLOR[part], markeredgecolor=PART_COLOR[part], markersize=7, label=name)
               for part, name in PARTS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(.5, .02), title="Learning part of the score", title_fontsize=9)
    save(fig, BY_WEIGHT_CHART)


def runs_of_both_algorithms(data: dict, part: str, size_weight: float) -> list[dict]:
    """The six runs of Experiment 038 with *part* and *size_weight*: three seeds with each simulation algorithm."""
    return [run for search in SEARCHES for run in runs_of_038(data, search, part, size_weight)]


WEIGHT_MARKER = {0.0: "o", 0.25: "s", 1.0: "^"}  # the mark of a size weight in the chart of accuracy against size


def chart_accuracy_and_size(data: dict) -> None:
    """Every run with the size weight 0, 0.25 or 1 on the whole scale: its accuracy against its parameters, and the
    mean of each learning part at each size weight."""
    fig, axis = plt.subplots(figsize=(8.6, 4.9))
    for part in PARTS:
        for size_weight in SIZE_WEIGHTS_COMPARED:
            runs = runs_of_both_algorithms(data, part, size_weight)
            axis.scatter([run["parameters"] for run in runs], [100 * run["result"] for run in runs], s=22, marker=WEIGHT_MARKER[size_weight],
                         color=PART_COLOR[part], alpha=.4, linewidth=0, zorder=2)
            axis.scatter(parameters_of(runs), 100 * accuracy_of(runs), s=170, marker=WEIGHT_MARKER[size_weight], color=PART_COLOR[part],
                         edgecolor=INK, linewidth=1.3, zorder=4)
    axis.set_xscale("log")
    axis.set_xlim(900, 800_000)
    axis.set_ylim(45, 85)
    axis.xaxis.set_major_formatter(FuncFormatter(size_tick))
    axis.set_xlabel("Parameters at the end (log scale)")
    axis.set_ylabel("Validation accuracy (%)")
    axis.grid(True, alpha=.5)
    handles = [Line2D([], [], marker="o", ls="", markerfacecolor=PART_COLOR[part], markeredgecolor=PART_COLOR[part], markersize=8, label=name)
               for part, name in PARTS.items()]
    handles += [Line2D([], [], marker=marker, ls="", markerfacecolor=MUTED, markeredgecolor=MUTED, markersize=8, label=f"size weight {size_weight:g}")
                for size_weight, marker in WEIGHT_MARKER.items()]
    axis.legend(handles=handles, loc="lower right", fontsize=8.5, ncol=2)
    save(fig, GRID_CHART)


def searches_after_generation(data: dict, search: str, part: str, generation: int) -> list[dict]:
    """The searches after *generation* of the runs with *part* and no size weight: one of each seed."""
    return [one for run in runs_of_038(data, search, part, 0.0) for one in run["searches"] if one["generation"] == generation]


def scores_in_generation(data: dict, search: str, part: str, generation: int) -> np.ndarray:
    """The learning part of every candidate in the searches after *generation*, the three seeds together."""
    return np.concatenate([column(one, 1) for one in searches_after_generation(data, search, part, generation)])


def spread_in_generation(data: dict, search: str, part: str, generation: int) -> float:
    """How far apart the candidates of one search lie after *generation*: the median of the three seeds."""
    return median_of(spread_of_learning(one) for one in searches_after_generation(data, search, part, generation))


def write_spread(axis, tallest: float, spread: str, room: float = 1.5) -> None:
    """Leaves room above the bars of a small histogram (*room* times the tallest bar) and writes the spread of its
    scores there."""
    axis.set_ylim(0, room * tallest)
    axis.text(.98, .95, f"spread {spread}", transform=axis.transAxes, ha="right", va="top", fontsize=8.5, color=INK)


def chart_scores_by_generation(data: dict, search: str) -> None:
    """How many candidates get which score, for each learning part (columns) and each generation (rows), with one
    simulation algorithm."""
    generations = range(GENERATIONS_AFTER_A_SEARCH)
    fig, axes = plt.subplots(len(generations), len(PARTS), figsize=(10.4, 11.6), sharex=True, gridspec_kw={"hspace": .16, "wspace": .05})
    edges = np.linspace(.1, .9, 41)
    for generation in generations:
        for axis, (part, title) in zip(axes[generation], PARTS.items()):
            counts, _edges, _bars = axis.hist(scores_in_generation(data, search, part, generation), bins=edges, color=tint(PART_COLOR[part], .4),
                                              edgecolor=PART_COLOR[part], linewidth=.9, zorder=2)
            if part != ACCURACY:  # 0.5 is a candidate whose accuracy did not change
                axis.axvline(.5, color=MUTED, lw=.8, ls=(0, (4, 3)), zorder=1)
            write_spread(axis, counts.max(), f"{spread_in_generation(data, search, part, generation):.3f}")
            axis.set_xlim(.1, .9)
            axis.set_xticks([.2, .4, .6, .8])
            axis.set_yticks([])
            axis.grid(True, axis="x", alpha=.5)
            if generation == 0:
                axis.set_title(title, fontsize=10, color=INK)
        axes[generation][0].set_ylabel(f"generation {generation}", rotation=0, ha="right", va="center", fontsize=9)
    fig.supxlabel("Score of a candidate", fontsize=9, y=.065)
    save(fig, DISTRIBUTION_CHARTS[search])


def chart_effect_of_size_weight(data: dict) -> None:
    """Accuracy and parameters of each learning part against its size weight, with both searches."""
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.3), sharex=True, gridspec_kw={"hspace": .1, "wspace": .2})
    for column, (search, name) in enumerate(SEARCHES.items()):
        accuracy_axis, size_axis = axes[0][column], axes[1][column]
        for part, size_weights in SIZE_WEIGHTS_038.items():
            positions = [SIZE_WEIGHT_POSITION[size_weight] + PART_OFFSET[part] for size_weight in size_weights]
            groups = [runs_of_038(data, search, part, size_weight) for size_weight in size_weights]
            for position, runs in zip(positions, groups):
                accuracy_axis.scatter([position] * len(runs), [100 * run["result"] for run in runs], s=14, color=PART_COLOR[part], alpha=.45, linewidth=0, zorder=2)
                size_axis.scatter([position] * len(runs), [run["parameters"] for run in runs], s=14, color=PART_COLOR[part], alpha=.45, linewidth=0, zorder=2)
            accuracy_axis.plot(positions, [100 * accuracy_of(runs) for runs in groups], color=PART_COLOR[part], lw=1.9, marker="o", markersize=5.5,
                               markeredgecolor="white", markeredgewidth=.7, zorder=3, label=PARTS[part])
            size_axis.plot(positions, [parameters_of(runs) for runs in groups], color=PART_COLOR[part], lw=1.9, marker="o", markersize=5.5,
                           markeredgecolor="white", markeredgewidth=.7, zorder=3)
        for axis in (accuracy_axis, size_axis):  # between the weights 0 and 0.1 nothing was tested
            axis.axvspan(SIZE_WEIGHT_POSITION[0.0] + .16, SIZE_WEIGHT_POSITION[0.1] - .16, color=GRID, zorder=0)
        accuracy_axis.text((SIZE_WEIGHT_POSITION[0.0] + SIZE_WEIGHT_POSITION[0.1]) / 2, 82.5, "not\ntested", ha="center", va="top", fontsize=8.5, color=MUTED)
        accuracy_axis.set_title(name, fontsize=10, color=INK)
        accuracy_axis.set_ylim(44, 84)
        size_axis.set_yscale("log")
        size_axis.set_ylim(800, 900_000)
        size_axis.yaxis.set_major_formatter(FuncFormatter(size_tick))
        size_axis.set_xlim(-.4, 4.4)
        size_axis.set_xticks(list(SIZE_WEIGHT_POSITION.values()), [f"{size_weight:g}" for size_weight in SIZE_WEIGHT_POSITION])
        size_axis.set_xlabel("Size weight")
        for axis in (accuracy_axis, size_axis):
            axis.grid(True, axis="y", alpha=.5)
    axes[0][0].set_ylabel("Validation accuracy (%)")
    axes[1][0].set_ylabel("Parameters at the end (log scale)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(.5, -.06),
               title="Learning part of the score", title_fontsize=9)
    save(fig, SIZE_WEIGHT_CHART)


# scoring of the training chart -> (learning part, size weight, line style)
TRAINING_GROUPS = ((ACCURACY, 0.0, "-"), (ACCURACY, 0.25, (0, (4, 2))), (LOG_DIFFERENCE, 0.0, "-"), (LOG_DIFFERENCE, 0.25, (0, (4, 2))))


def scoring_name(part: str, size_weight: float) -> str:
    return f"{PARTS[part]}, {'no size weight' if size_weight == 0 else f'size weight {size_weight:g}'}"


def chart_training(data: dict) -> None:
    """Training accuracy and parameters of every epoch for four scorings, as the mean of the seeds, with both
    simulation algorithms. The training accuracy, because the validation accuracy jumps too much from epoch to epoch."""
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 5.9), sharex=True, gridspec_kw={"hspace": .12, "wspace": .16})
    any_run = runs_with(data, experiment=EXPERIMENT_038)[0]
    for position, (search, name) in enumerate(SEARCHES.items()):
        accuracy_axis, size_axis = axes[0][position], axes[1][position]
        for part, size_weight, style in TRAINING_GROUPS:
            color = PART_COLOR[part] if size_weight == 0 else tint(PART_COLOR[part], .55)
            runs = runs_of_038(data, search, part, size_weight)
            epochs = np.arange(1, len(runs[0]["training_accuracy"]) + 1)
            accuracy_axis.plot(epochs, 100 * np.mean([run["training_accuracy"] for run in runs], axis=0), color=color, lw=1.8,
                               ls=style, label=scoring_name(part, size_weight))
            size_axis.plot(epochs, np.exp(np.mean(np.log([run["parameters_of_every_epoch"] for run in runs]), axis=0)),
                           color=color, lw=1.8, ls=style)
        size_axis.set_yscale("log")
        size_axis.set_ylim(700, 900_000)
        size_axis.yaxis.set_major_formatter(FuncFormatter(size_tick))
        size_axis.set_xlabel("Epoch")
        accuracy_axis.set_title(name, fontsize=10, color=INK, pad=26)
        mark_generations([accuracy_axis], any_run["epochs_per_generation"], any_run["generations"])
        mark_generations([size_axis], any_run["epochs_per_generation"], any_run["generations"], label_top=False)
    axes[0][0].set_ylabel("Training accuracy (%)")
    axes[1][0].set_ylabel("Parameters (log scale)")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(.5, -.04))
    save(fig, TRAINING_CHART)


def candidates_against_the_small_ones(data: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """For the searches scored by accuracy alone that have a candidate adding little: the size ratio of every
    candidate and its accuracy in points above the best candidate that adds little. Also the number of searches."""
    ratios, above, used = [], [], 0
    for search in searches_scored_by_accuracy_alone(data):
        small = column(search, 1)[column(search, 0) <= ADDS_LITTLE]
        if len(small) == 0:
            continue
        used += 1
        ratios.append(column(search, 0))
        above.append(100 * (column(search, 1) - small.max()))
    return np.concatenate(ratios), np.concatenate(above), used


def accuracy_asked_for_size(size_weight: float, size_ratio) -> np.ndarray:
    """Points of accuracy by which a candidate of *size_ratio* must beat one that adds nothing, at *size_weight*."""
    return 100 * size_weight * (1 - 1 / (1 + np.log2(size_ratio)))


PRICE_LINE_WEIGHTS = (0.01, 0.1, 0.25)  # the size weights whose price is compared with the candidates
PRICE_LINES_DRAWN = (0.01, 0.1)  # those that the chart draws


def chart_price_of_a_doubling(data: dict) -> None:
    """The candidates of the searches scored by accuracy alone, and what two size weights ask of them."""
    ratios, above, _used = candidates_against_the_small_ones(data)
    fig, axis = plt.subplots(figsize=(8.2, 4.5))
    larger = ratios > ADDS_LITTLE
    axis.scatter(ratios[larger], above[larger], s=16, color=BLUE, alpha=.55, linewidth=0, zorder=2)
    axis.scatter(ratios[~larger], above[~larger], s=16, color=tint(BLUE, .45), linewidth=0, zorder=2)
    line_ratios = np.geomspace(1, 16, 200)
    for size_weight, style in zip(PRICE_LINES_DRAWN, ((0, (4, 3)), "-")):
        asked = accuracy_asked_for_size(size_weight, line_ratios)
        axis.plot(line_ratios, asked, color=GREEN, lw=1.8, ls=style, zorder=3)
        axis.text(17, asked[-1], f"size weight {size_weight:g}", fontsize=9, color=INK, ha="left", va="center")
    axis.axhline(0, color=LINE, lw=.8, zorder=0)
    axis.set_xscale("log", base=2)
    axis.set_xlim(.97, 34)
    axis.set_ylim(-9, 10)
    axis.xaxis.set_major_locator(FixedLocator([1, 2, 4, 8, 16]))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.xaxis.set_major_formatter(FuncFormatter(ratio_tick))
    axis.set_xlabel("Size of the candidate (the network before the search = ×1)")
    axis.set_ylabel("Accuracy above the best\nsmall candidate (points)")
    axis.grid(True, axis="y", alpha=.5)
    save(fig, PRICE_CHART)


def probe_result_text(run: dict) -> str:
    """The result of a probe run as the charts and tables print it: loss on TinyStories, else accuracy."""
    if not run["finished"]:
        return "running"
    return f"{run['result']:.2f}" if run["judged_by"] == "val_loss" else f"{100 * run['result']:.1f}%"


def chart_probe(data: dict) -> None:
    """The parameters at the end of every run of the probe, with its result written at it."""
    fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.0), sharey=True, sharex=True, gridspec_kw={"hspace": .22, "wspace": .07})
    columns = [None, *PROBE_WEIGHTS]
    for axis, (dataset, name) in zip(axes.flat, PROBE_DATASETS.items()):
        axis.axhline(probe_run(data, dataset, None)["starting_parameters"], color=INK, lw=1, ls=(0, (5, 4)), zorder=1)
        for position, size_weight in enumerate(columns):
            run = probe_run(data, dataset, size_weight)
            if run is None:
                continue
            color = BLUE if size_weight is None else ORANGE
            axis.scatter(position, run["parameters"], s=58, zorder=3, facecolor=color if run["finished"] else "white",
                         edgecolor=color, linewidth=1.5)
            if run["finished"]:
                axis.text(position, run["parameters"] * 1.35, probe_result_text(run), fontsize=8, color=INK, ha="center", va="bottom")
        axis.set_title(name, fontsize=10, color=INK)
        axis.set_yscale("log")
        axis.set_ylim(700, 2_500_000)
        axis.set_xlim(-.6, 4.6)
        axis.set_xticks(range(len(columns)), ["old\nscore", *[f"{weight:g}" for weight in PROBE_WEIGHTS]])
        axis.yaxis.set_major_formatter(FuncFormatter(size_tick))
        axis.grid(True, axis="y", alpha=.5)
    axes[1][1].set_xlabel("Size weight next to the log accuracy difference")
    for axis in axes[:, 0]:
        axis.set_ylabel("Parameters at the end")
    save(fig, PROBE_CHART)


def chosen_actions_that_lowered(actions: list[dict], points: float) -> int:
    """How many of *actions* lowered the validation accuracy by more than *points* when they were applied."""
    return sum(100 * action["fall"] > points for action in actions)


def chart_actions_that_break(data: dict, size_weights: tuple[float, ...], name: str) -> None:
    """How many of the chosen actions lowered the validation accuracy by more than 1, 2, 3 ... points when they were
    applied: one panel for each of *size_weights*, one line of dots for each learning part."""
    fig, axes = plt.subplots(1, len(size_weights), figsize=(8.8 if len(size_weights) == 1 else 11.4, 4.1), sharey=True, squeeze=False,
                             gridspec_kw={"wspace": .09})
    positions = list(range(len(FALLS_COUNTED)))
    chosen = len(actions_at_size_weight(data, ACCURACY, size_weights[0]))
    for axis, size_weight in zip(axes[0], size_weights):
        written = set()
        for part, part_name in PARTS.items():
            actions = actions_at_size_weight(data, part, size_weight)
            counts = [chosen_actions_that_lowered(actions, points) for points in FALLS_COUNTED]
            axis.plot(positions, counts, color=PART_COLOR[part], lw=2, marker="o", markersize=9, markeredgecolor="white", markeredgewidth=1.2,
                      label=part_name, zorder=3, clip_on=False)
            if counts[0] > 0 and counts[0] not in written:  # two lines that start at the same count get one number
                axis.text(0, counts[0] + 1.7, str(counts[0]), ha="center", va="bottom", fontsize=9, color=INK)
                written.add(counts[0])
        axis.set_title(f"size weight {size_weight:g}", fontsize=10, color=INK)
        axis.set_xticks(positions, [str(points) for points in FALLS_COUNTED])
        axis.set_xlim(-.7, len(FALLS_COUNTED) - .6)
        axis.set_ylim(0, chosen)
        axis.set_yticks([0, 10, 20, 30, 40, chosen])
        axis.grid(True, axis="y", alpha=.5)
    axes[0][0].set_ylabel(f"Chosen actions (of {chosen})")
    axes[0][-1].legend(frameon=False, fontsize=9, loc="upper right")
    fig.supxlabel("The action lowered the validation accuracy by more than this many points", fontsize=10, y=-.02)
    save(fig, name)


# line style of each size weight of the probe, for charts that draw its runs one by one
PROBE_WEIGHT_STYLE = {0.0: "-", 0.05: (0, (5, 2)), 0.1: (0, (1, 1.5)), 0.15: (0, (5, 2, 1, 2))}


def change_of_training_accuracy_at_actions(run: dict) -> list[float]:
    """For every action of *run*: the training accuracy of the first epoch after it minus that of the last epoch
    before it, in points."""
    length, accuracy = run["epochs_per_generation"], run["training_accuracy"]
    return [100 * (accuracy[length * generation] - accuracy[length * generation - 1]) for generation in range(1, run["generations"])]


def chart_tinystories_histories(data: dict) -> None:
    """The training accuracy and the parameters of every epoch of the five TinyStories runs of the probe, one line
    for each run."""
    fig, (accuracy_axis, size_axis) = plt.subplots(2, 1, figsize=(9.4, 6.2), sharex=True, gridspec_kw={"hspace": .1, "height_ratios": [1.6, 1]})
    old = probe_run(data, "tinystories", None)
    for size_weight in (None, *PROBE_WEIGHTS):
        run = probe_run(data, "tinystories", size_weight)
        with_old_score = size_weight is None
        epochs = np.arange(1, len(run["training_accuracy"]) + 1)
        look = {"color": BLUE if with_old_score else ORANGE, "lw": 2 if with_old_score else 1.4,
                "ls": "-" if with_old_score else PROBE_WEIGHT_STYLE[size_weight]}
        accuracy_axis.plot(epochs, 100 * np.array(run["training_accuracy"]), zorder=3, **look,
                           label="old score, 1 / (loss + 1)" if with_old_score else f"log accuracy difference, size weight {size_weight:g}")
        size_axis.plot(epochs, run["parameters_of_every_epoch"], zorder=3, **look)
    size_axis.set_yscale("log")
    size_axis.set_ylim(5000, 150_000)
    size_axis.yaxis.set_major_formatter(FuncFormatter(size_tick))
    size_axis.yaxis.set_minor_formatter(NullFormatter())
    size_axis.set_xlabel("Epoch")
    size_axis.set_ylabel("Parameters (log scale)")
    accuracy_axis.set_ylabel("Training accuracy (%)")
    mark_generations([accuracy_axis], old["epochs_per_generation"], old["generations"])
    mark_generations([size_axis], old["epochs_per_generation"], old["generations"], label_top=False)
    fig.legend(*accuracy_axis.get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(.5, -.07))
    save(fig, TINYSTORIES_HISTORY_CHART)


def searches_of_generation(runs: list[dict], generation: int) -> list[dict]:
    """The searches after *generation* of *runs*."""
    return [one for run in runs for one in run["searches"] if one["generation"] == generation]


def chart_tinystories_scores(data: dict) -> None:
    """How many candidates get which value of the learning part on TinyStories, for the two scores of the probe
    (columns) in the search after each generation (rows), and which candidates the searches chose. Drawn like the
    charts of the scores of Experiment 038."""
    generations = range(GENERATIONS_AFTER_A_SEARCH)
    # title, color, runs, and the value of a candidate whose accuracy did not change (where the score has one)
    columns = [("old score, 1 / (loss + 1)", BLUE, [probe_run(data, "tinystories", None)], None),
               ("log accuracy difference", ORANGE, probe_log_runs(data, "tinystories"), .5)]
    fig, axes = plt.subplots(len(generations), len(columns), figsize=(7.6, 11.6), sharex=True, gridspec_kw={"hspace": .16, "wspace": .05})
    edges = np.linspace(.1, .9, 41)
    for generation in generations:
        for axis, (title, color, runs, unchanged) in zip(axes[generation], columns):
            searches = searches_of_generation(runs, generation)
            counts, _edges, _bars = axis.hist(np.concatenate([column(one, 1) for one in searches]), bins=edges, color=tint(color, .4), edgecolor=color,
                                              linewidth=.9, zorder=2)
            if unchanged is not None:
                axis.axvline(unchanged, color=MUTED, lw=.8, ls=(0, (4, 3)), zorder=1)
            axis.scatter([chosen_candidate(one)[1] for one in searches], [1.14 * counts.max()] * len(searches), marker="v", s=34, color=INK,
                         edgecolor="white", linewidth=.5, zorder=5)
            spread = median_of(spread_of_learning(one) for one in searches)
            write_spread(axis, counts.max(), f"{spread:.4f}" if spread < .01 else f"{spread:.3f}", room=1.8)  # room for the triangles too
            axis.set_xlim(.1, .9)
            axis.set_xticks([.2, .4, .6, .8])
            axis.set_yticks([])
            axis.grid(True, axis="x", alpha=.5)
            if generation == 0:
                axis.set_title(title, fontsize=10, color=INK)
        axes[generation][0].set_ylabel(f"generation {generation}", rotation=0, ha="right", va="center", fontsize=9)
    fig.supxlabel("Score of a candidate (its learning part)", fontsize=9, y=.065)
    fig.legend(handles=[Line2D([], [], marker="v", ls="", markerfacecolor=INK, markeredgecolor=INK, markersize=6, label="a candidate that the search chose")],
               loc="lower center", bbox_to_anchor=(.55, .028), frameon=False, fontsize=8.5)
    save(fig, TINYSTORIES_SCORES_CHART)


def scores_from_the_middle_in_temperatures(searches: list[dict]) -> np.ndarray:
    """The score of every candidate minus the median score of its search, counted in temperatures of the Boltzmann
    search."""
    return np.concatenate([(column(one, 5) - np.median(column(one, 5))) / BOLTZMANN_TEMPERATURE for one in searches])


def temperature_columns(data: dict) -> list[tuple[str, str, list[dict], float]]:
    """The columns of the chart of scores in temperatures: title, color, the runs, and how many temperatures the
    axis reaches to each side."""
    return [
        ("CIFAR-10, accuracy", BLUE, runs_of_038(data, BOLTZMANN, ACCURACY, 0.0), 45),
        ("TinyStories, old score", BLUE, [probe_run(data, "tinystories", None)], 45),
        ("TinyStories, log accuracy difference", ORANGE, probe_log_runs(data, "tinystories"), 260),
    ]


def chart_scores_in_temperatures(data: dict) -> None:
    """How far the scores of the candidates lie from the middle candidate of their search, in temperatures, for the
    search after each generation (rows): the accuracy on CIFAR-10, where the temperature fits, and the two scores on
    TinyStories. The gray band is the fitting number of temperatures to each side."""
    generations = range(GENERATIONS_AFTER_A_SEARCH)
    columns = temperature_columns(data)
    fig, axes = plt.subplots(len(generations), len(columns), figsize=(10.6, 11.6), sharex="col", gridspec_kw={"hspace": .16, "wspace": .05})
    for generation in generations:
        for axis, (title, color, runs, reach) in zip(axes[generation], columns):
            searches = searches_of_generation(runs, generation)
            distances = np.clip(scores_from_the_middle_in_temperatures(searches), -reach, reach)
            axis.axvspan(-FITTING_SPREAD_IN_TEMPERATURES, FITTING_SPREAD_IN_TEMPERATURES, color=GRID, zorder=0)
            counts, _edges, _bars = axis.hist(distances, bins=np.linspace(-reach, reach, 46), color=tint(color, .4), edgecolor=color, linewidth=.9,
                                              zorder=2)
            spread = median_of(spread_of_scores_in_temperatures(one) for one in searches)
            write_spread(axis, counts.max(), f"{spread:.0f}" if spread >= 10 else f"{spread:.1f}")
            axis.set_xlim(-reach, reach)
            axis.set_yticks([])
            if generation == 0:
                axis.set_title(title, fontsize=10, color=INK)
        axes[generation][0].set_ylabel(f"generation {generation}", rotation=0, ha="right", va="center", fontsize=9)
    fig.supxlabel("Score of a candidate minus the middle candidate of its search, in temperatures", fontsize=9, y=.065)
    save(fig, TEMPERATURE_CHART)


def chart_probe_tinystories(data: dict) -> None:
    """TinyStories in the probe: the validation accuracy of every epoch with the old score and with the log accuracy
    difference (the mean of its four runs), and where the chosen actions put it."""
    fig, axis = plt.subplots(figsize=(9.4, 4.4))
    old = probe_run(data, "tinystories", None)
    with_difference = [probe_run(data, "tinystories", size_weight) for size_weight in PROBE_WEIGHTS]
    # for each line: its runs, its color and its name in the legend
    lines = (([old], BLUE, "old score, 1 / (loss + 1)"),
             (with_difference, ORANGE, f"log accuracy difference (mean of its {len(with_difference)} runs)"))
    for runs, color, name in lines:
        epochs = np.arange(1, len(runs[0]["validation_accuracy"]) + 1)
        axis.plot(epochs, 100 * np.mean([run["validation_accuracy"] for run in runs], axis=0), color=color, lw=2, zorder=3, label=name)
        for generation in range(len(runs[0]["actions"])):
            boundary = runs[0]["epochs_per_generation"] * (generation + 1) + .5
            before = 100 * mean(run["actions"][generation]["accuracy_before"] for run in runs)
            after = 100 * mean(run["actions"][generation]["accuracy_after"] for run in runs)
            axis.plot([boundary, boundary], [before, after], color=color, lw=1, zorder=2)
            axis.scatter(boundary, after, s=42, marker="v", color=color, edgecolor="white", linewidth=.6, zorder=4)
    mark_generations([axis], old["epochs_per_generation"], old["generations"])
    axis.set_ylim(0, 45)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Validation accuracy (%)")
    handles, labels = axis.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="v", ls="", markerfacecolor=MUTED, markeredgecolor=MUTED, markersize=7))
    labels.append("accuracy right after an action was applied")
    axis.legend(handles, labels, loc="center right", fontsize=9, bbox_to_anchor=(1.0, .62))
    save(fig, TINYSTORIES_CHART)


# ---------------------------------------------------------------- the numbers of the text

def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def accuracy_of(runs: list[dict]) -> float:
    return mean(run["result"] for run in runs)


def parameters_of(runs: list[dict]) -> float:
    return mean(run["parameters"] for run in runs)


def share_that_chose_the_smallest(searches: list[dict]) -> float:
    return mean(chose_the_smallest(search) for search in searches)


def size_ratio_of_the_choice(searches: list[dict]) -> float:
    return median_of(chosen_candidate(search)[0] for search in searches)


def slopes_in_the_scoring(data: dict, search: str) -> list[float]:
    """Accuracy gained by a doubling in every search of *search* that is scored by the accuracy (any size weight)."""
    slopes = [accuracy_gained_by_a_doubling(one)
              for one in searches_of(runs_with(data, experiment=EXPERIMENT_038, search=search, part=ACCURACY))]
    return [100 * slope for slope in slopes if slope is not None]


def widest_gap_between_seeds(data: dict) -> float:
    """The largest difference, in points, between two seeds of the same scoring and search in Experiment 038."""
    gaps = []
    for search in SEARCHES:
        for part, size_weights in SIZE_WEIGHTS_038.items():
            for size_weight in size_weights:
                results = [run["result"] for run in runs_of_038(data, search, part, size_weight)]
                gaps.append(100 * (max(results) - min(results)))
    return max(gaps)


def actions_at_size_weight(data: dict, part: str, size_weight: float) -> list[dict]:
    """The actions chosen in the runs of Experiment 038 with *part* and *size_weight*, both searches."""
    return chosen_actions(data, runs_with(data, experiment=EXPERIMENT_038, part=part, size_weight=size_weight))


def correlation_of_rise_and_fall(actions: list[dict]) -> float:
    return float(np.corrcoef([action["fall"] for action in actions], [action["rise"] for action in actions])[0, 1])


def changes_in_the_scoring_training(data: dict, generation: int | None = None, without_size_weight: bool = False) -> list[float]:
    """The change of the accuracy in the scoring training, in points, of every candidate that a difference part
    scored in Experiment 038; of the searches after *generation* only when it is given."""
    return [100 * difference_behind(run["part"], candidate[1])
            for run in runs_with(data, experiment=EXPERIMENT_038) if run["part"] in (DIFFERENCE, LOG_DIFFERENCE)
            if not without_size_weight or run["size_weight"] == 0
            for search in run["searches"] if generation is None or search["generation"] == generation
            for candidate in search["candidates"]]


def probe_log_runs(data: dict, dataset: str, finished_only: bool = True) -> list[dict]:
    runs = [probe_run(data, dataset, size_weight) for size_weight in PROBE_WEIGHTS]
    return [run for run in runs if run is not None and (run["finished"] or not finished_only)]


def broken_actions(data: dict, run: dict) -> int:
    return sum(broke(action) for action in chosen_actions(data, [run]))


def accuracy_span(runs: list[dict]) -> str:
    results = [run["result"] for run in runs]
    return f"{percent(min(results))} to {percent(max(results))}"


def runs_still_training(data: dict) -> str:
    """The runs of the probe that have not finished, as a part of a sentence; empty when all have."""
    unfinished = [f"{PROBE_DATASETS[run['dataset']]} with {run['size_weight']:g} after {len(run['validation_accuracy'])} of "
                  f"{run['epochs_per_generation'] * run['generations']} epochs"
                  for run in runs_with(data, experiment=EXPERIMENT_046, finished=False)]
    return ", ".join(unfinished)


def facts(data: dict) -> dict:
    """Every number that the text of the report states and ``check_claims`` checks."""
    runs = runs_with(data, experiment=EXPERIMENT_038)
    stopped = runs_that_stopped_growing(data)
    ratios, above, searches_in_the_cloud = candidates_against_the_small_ones(data)
    larger = ratios > ADDS_LITTLE
    tinystories = probe_log_runs(data, "tinystories")
    tinystories_actions = chosen_actions(data, tinystories)
    tinystories_searches = searches_of(tinystories)
    tinystories_old = probe_run(data, "tinystories", None)
    return {
        "runs": len(runs),
        "line": line_through_the_runs(runs),
        "large": [run for run in runs if run["parameters"] > LARGE_NETWORK],
        "small": [run for run in runs if run["parameters"] <= LARGE_NETWORK],
        "stopped": stopped,
        "accuracy_after_the_first_generation": mean(accuracy_at_the_end_of(run, 0) for run in runs),
        "widest_gap_between_seeds": widest_gap_between_seeds(data),
        "statistics": {search: {part: part_statistics(data, search, part) for part in PARTS} for search in SEARCHES},
        "size_spread_by_network_size": [
            median_of(spread_of_size(one) for one in searches_of(runs) if low <= one["parameters_before"] < high)
            for low, high in ((0, 3000), (3000, LARGE_NETWORK), (LARGE_NETWORK, math.inf))],
        "slopes": {search: slopes_in_the_scoring(data, search) for search in SEARCHES},
        "searches_in_the_cloud": searches_in_the_cloud,
        "candidates_in_the_cloud": len(ratios),
        "larger_candidates": int(larger.sum()),
        "above_the_line": {size_weight: int((above[larger] > accuracy_asked_for_size(size_weight, ratios[larger])).sum())
                           for size_weight in PRICE_LINE_WEIGHTS},
        "actions": {part: actions_at_size_weight(data, part, 0.0) for part in PARTS},
        "changes": changes_in_the_scoring_training(data),
        "change_by_search": [float(np.median(changes_in_the_scoring_training(data, generation, without_size_weight=True)))
                             for generation in range(GENERATIONS_AFTER_A_SEARCH)],
        "most_visited": [median_of(one["most_visited_share"] for one in searches_of(runs_of_038(data, MONTE_CARLO_2, part, size_weight)))
                         for part, size_weights in SIZE_WEIGHTS_038.items() for size_weight in size_weights],
        "tinystories_runs": tinystories,
        "tinystories_actions": tinystories_actions,
        "tinystories_rise_of_the_candidates": median_of(difference_behind(LOG_DIFFERENCE, candidate[1])
                                                        for one in tinystories_searches for candidate in one["candidates"]),
        "tinystories_rise_of_the_chosen": mean(difference_behind(LOG_DIFFERENCE, chosen_candidate(one)[1]) for one in tinystories_searches),
        "tinystories_old": tinystories_old,
        "halving_weight": {"present": weight_that_halves_the_growth(data, scores_with_the_present_formula),
                           "standard": weight_that_halves_the_growth(data, scores_with_standard_scores),
                           "rank": weight_that_halves_the_growth(data, scores_with_ranks),
                           "price": weight_that_halves_the_growth(data, scores_with_a_price)},
    }


def check_claims(data: dict, known: dict) -> None:
    """The statements of the text that are written in words ("every", "none", "only") still hold in the data."""
    runs = runs_with(data, experiment=EXPERIMENT_038)
    assert len(runs) == 66 and all(run["finished"] for run in runs)
    for search in SEARCHES:
        for part, size_weights in SIZE_WEIGHTS_038.items():
            for size_weight in size_weights:
                assert [run["seed"] for run in runs_of_038(data, search, part, size_weight)] == list(SEEDS)
    # the runs that stopped growing stayed small and weak; without a size weight the networks grew and learned
    assert max(run["parameters"] for run in known["stopped"]) < 3000 and max(run["result"] for run in known["stopped"]) < .58
    for search in SEARCHES:
        for part in PARTS:
            assert accuracy_of(runs_of_038(data, search, part, 0.0)) > .65
            assert parameters_of(runs_of_038(data, search, part, 0.0)) > 30_000
        between = runs_of_038(data, search, LOG_DIFFERENCE, IN_BETWEEN_WEIGHT)
        assert .58 < accuracy_of(between) < .61 and 6000 < parameters_of(between) < 9000
        # the straight-line difference is the worst of the three learning parts without a size weight
        assert accuracy_of(runs_of_038(data, search, DIFFERENCE, 0.0)) < min(
            accuracy_of(runs_of_038(data, search, part, 0.0)) for part in (ACCURACY, LOG_DIFFERENCE))
    verdicts = {search: compared_by_the_rule(runs_of_038(data, search, LOG_DIFFERENCE, 0.0), runs_of_038(data, search, ACCURACY, 0.0))["accuracy"]
                for search in SEARCHES}
    assert verdicts == {BOLTZMANN: "same", MONTE_CARLO_2: "costs"}  # level in one search, behind in the other
    for search in SEARCHES:
        for part in (DIFFERENCE, LOG_DIFFERENCE):  # the difference parts grew smaller networks without a size weight
            assert parameters_of(runs_of_038(data, search, part, 0.0)) < parameters_of(runs_of_038(data, search, ACCURACY, 0.0))
        # with the size weight 1 the three learning parts end the same; at 0.25 the log accuracy difference is the best
        assert all(parameters_of(runs_of_038(data, search, part, 1.0)) < 2000 for part in PARTS)
        assert max(accuracy_of(runs_of_038(data, search, part, 1.0)) for part in PARTS) - min(
            accuracy_of(runs_of_038(data, search, part, 1.0)) for part in PARTS) < .02
        assert accuracy_of(runs_of_038(data, search, LOG_DIFFERENCE, IN_BETWEEN_WEIGHT)) > .05 + max(
            accuracy_of(runs_of_038(data, search, part, IN_BETWEEN_WEIGHT)) for part in (ACCURACY, DIFFERENCE))
        assert compared_by_the_rule(runs_of_038(data, search, LOG_DIFFERENCE, IN_BETWEEN_WEIGHT),
                                    runs_of_038(data, search, ACCURACY, IN_BETWEEN_WEIGHT))["accuracy"] != "costs"
    # with the size weight 0.25 the log accuracy difference has the highest accuracy and the largest networks
    at_the_weight_between = {part: runs_of_both_algorithms(data, part, IN_BETWEEN_WEIGHT) for part in PARTS}
    assert all(accuracy_of(at_the_weight_between[LOG_DIFFERENCE]) > accuracy_of(at_the_weight_between[part]) + .05 for part in (ACCURACY, DIFFERENCE))
    assert all(parameters_of(at_the_weight_between[LOG_DIFFERENCE]) > 3 * parameters_of(at_the_weight_between[part]) for part in (ACCURACY, DIFFERENCE))
    # without a size weight the accuracy has the highest accuracy and the largest networks, over both simulation algorithms
    without = {part: runs_of_both_algorithms(data, part, 0.0) for part in PARTS}
    assert all(accuracy_of(without[ACCURACY]) > accuracy_of(without[part]) for part in (DIFFERENCE, LOG_DIFFERENCE))
    assert all(parameters_of(without[ACCURACY]) > parameters_of(without[part]) for part in (DIFFERENCE, LOG_DIFFERENCE))
    # the means lie at two ends, and only the log accuracy difference with 0.25 lies between them
    low = [parameters_of(runs_of_both_algorithms(data, part, size_weight)) for part in PARTS for size_weight in (IN_BETWEEN_WEIGHT, 1.0)
           if not (part == LOG_DIFFERENCE and size_weight == IN_BETWEEN_WEIGHT)]
    assert max(low) < 2000 < parameters_of(at_the_weight_between[LOG_DIFFERENCE]) < 10_000 < 80_000 < min(parameters_of(runs) for runs in without.values())
    for search in SEARCHES:
        for generation in range(GENERATIONS_AFTER_A_SEARCH):  # the log accuracy difference lies widest in every generation
            spreads = {part: spread_in_generation(data, search, part, generation) for part in PARTS}
            assert spreads[LOG_DIFFERENCE] > max(spreads[ACCURACY], spreads[DIFFERENCE])
        first = {part: spread_in_generation(data, search, part, 0) for part in PARTS}
        assert first[DIFFERENCE] < first[ACCURACY]  # in the first search the accuracy difference lies closest together
        # the accuracy moves up during a run, both differences move below 0.5
        assert np.median(scores_in_generation(data, search, ACCURACY, 8)) > np.median(scores_in_generation(data, search, ACCURACY, 0)) + .1
        assert all(np.median(scores_in_generation(data, search, part, 8)) < .46 for part in (DIFFERENCE, LOG_DIFFERENCE))
        assert len({one["parameters_before"] for part in PARTS for one in searches_after_generation(data, search, part, 0)}) == 1
    assert share_of_larger_candidates_that_can_win(data, 0.25) == 0 and share_of_larger_candidates_that_can_win(data, 0.1) < .1
    assert all(share_of_larger_candidates_that_can_win(data, size_weight) > .2 for size_weight in SIZE_WEIGHTS_TO_TEST)
    verdicts_with_weight = {search: compared_by_the_rule(runs_of_038(data, search, LOG_DIFFERENCE, IN_BETWEEN_WEIGHT),
                                                          runs_of_038(data, search, ACCURACY, IN_BETWEEN_WEIGHT))["accuracy"] for search in SEARCHES}
    assert verdicts_with_weight == {BOLTZMANN: "same", MONTE_CARLO_2: "gains"}
    # one of the proposed temperatures fits every dataset and score; the lowest one is needed for TinyStories with the old score only
    spreads = spreads_in_the_probe(data)
    assert all(FITTING_SPREAD_IN_TEMPERATURES / 2 < spread / best_temperature(spread) < 2 * FITTING_SPREAD_IN_TEMPERATURES for _dataset, _score, spread in spreads)
    assert [(dataset, score) for dataset, score, spread in spreads if best_temperature(spread) == TEMPERATURES_TO_RUN[0]] == [("TinyStories", "1 / (loss + 1)")]
    assert all(best_temperature(spread) == BOLTZMANN_TEMPERATURE for dataset, score, spread in spreads if score == "accuracy")
    # TinyStories: with the old score the training accuracy more than doubles and jumps after actions; with the log accuracy difference it stays low
    old_run = known["tinystories_old"]
    assert old_run["training_accuracy"][-1] > 2 * old_run["training_accuracy"][0] and mean(change_of_training_accuracy_at_actions(old_run)) > 0
    assert all(max(run["training_accuracy"]) < .2 for run in known["tinystories_runs"])
    assert mean(change for run in known["tinystories_runs"] for change in change_of_training_accuracy_at_actions(run)) < 0
    # the three columns of the chart of scores in temperatures: fitting, too close together, too far apart
    for generation in range(GENERATIONS_AFTER_A_SEARCH):
        (_, _, fitting_runs, _), (_, _, old_runs, _), (_, _, wide_runs, _) = temperature_columns(data)
        fitting_spread = median_of(spread_of_scores_in_temperatures(one) for one in searches_of_generation(fitting_runs, generation))
        old_spread = median_of(spread_of_scores_in_temperatures(one) for one in searches_of_generation(old_runs, generation))
        wide_spread = median_of(spread_of_scores_in_temperatures(one) for one in searches_of_generation(wide_runs, generation))
        assert 4 < fitting_spread < 20 and old_spread < 1.5 and wide_spread > 20, (generation, fitting_spread, old_spread, wide_spread)
    # every TinyStories search had the same number of measurements; the old score spread them over far more candidates
    tinystories_searches = [one for run in (known["tinystories_old"], *known["tinystories_runs"]) for one in run["searches"]]
    assert len({one["measurements"] for one in tinystories_searches}) == 1
    # the chosen TinyStories candidates lie in the upper group, and their rise is larger than any real first epoch after an action
    chosen_parts = [chosen_candidate(one)[1] for run in known["tinystories_runs"] for one in run["searches"]]
    assert min(chosen_parts) > .7
    assert 100 * difference_behind(LOG_DIFFERENCE, min(chosen_parts)) > max(change_of_training_accuracy_at_actions(known["tinystories_old"])) + 2
    all_parts = np.concatenate([column(one, 1) for run in known["tinystories_runs"] for one in run["searches"]])
    assert np.mean((all_parts > .55) & (all_parts < .6)) < .02  # two groups with almost nothing between them
    assert known["tinystories_old"]["parameters"] > 5 * known["tinystories_old"]["starting_parameters"]  # it grew with the old score
    assert min(len(one["candidates"]) for one in known["tinystories_old"]["searches"]) > 4 * max(len(one["candidates"]) for run in known["tinystories_runs"] for one in run["searches"])
    # the accuracy almost never chose an action that lowers the accuracy; the difference parts did so often, and gained less after it
    broken_choices = {part: sum(broke(action) for action in known["actions"][part]) for part in PARTS}
    assert broken_choices[ACCURACY] <= 1 and min(broken_choices[DIFFERENCE], broken_choices[LOG_DIFFERENCE]) >= 15
    for part in (DIFFERENCE, LOG_DIFFERENCE):
        assert mean(action["gain_in_the_next_generation"] for action in known["actions"][part] if broke(action)) \
            < mean(action["gain_in_the_next_generation"] for action in known["actions"][part] if not broke(action)) - .02
    # with a size weight: the accuracy chose no action that lowers the accuracy, the difference parts chose several
    for size_weight in SIZE_WEIGHTS_ABOVE_ZERO:
        assert all(len(actions_at_size_weight(data, part, size_weight)) == len(known["actions"][ACCURACY]) for part in PARTS)
        assert chosen_actions_that_lowered(actions_at_size_weight(data, ACCURACY, size_weight), 1) == 0
        assert min(chosen_actions_that_lowered(actions_at_size_weight(data, part, size_weight), 1) for part in (DIFFERENCE, LOG_DIFFERENCE)) >= 8
    # the figure of the actions that break the network: the same number of chosen actions with each learning part
    assert len({len(known["actions"][part]) for part in PARTS}) == 1
    assert known["line"]["correlation"] > .97
    assert line_through_the_runs(known["large"])["slope"] < line_through_the_runs(known["small"])["slope"] / 2
    # time: all runs of Experiment 038 on one kind of GPU; with the Boltzmann search the accuracy is the fastest
    assert len({run["gpu"] for run in runs}) == 1
    assert hours_of(runs_of_038(data, BOLTZMANN, ACCURACY, 0.0)) < min(hours_of(runs_of_038(data, BOLTZMANN, part, 0.0)) for part in (DIFFERENCE, LOG_DIFFERENCE))
    assert measurements_of(runs_of_038(data, BOLTZMANN, ACCURACY, 0.0)) < min(
        measurements_of(runs_of_038(data, BOLTZMANN, part, 0.0)) for part in (DIFFERENCE, LOG_DIFFERENCE))
    # the size part spreads the candidates about ten times further than the accuracy, with both searches
    for search in SEARCHES:
        statistics_of = known["statistics"][search]
        assert 8 < statistics_of[ACCURACY]["size"] / statistics_of[ACCURACY]["learning"] < 11
        assert statistics_of[DIFFERENCE]["learning"] < statistics_of[ACCURACY]["learning"] < statistics_of[LOG_DIFFERENCE]["learning"]
    boltzmann = known["statistics"][BOLTZMANN]
    assert boltzmann[ACCURACY]["noise"] > boltzmann[ACCURACY]["learning"]  # one measurement is noisier than the candidates differ
    assert all(boltzmann[part]["real"] < boltzmann[part]["noise"] for part in PARTS)
    assert max(known["size_spread_by_network_size"]) < 1.25 * min(known["size_spread_by_network_size"])
    assert known["above_the_line"][0.25] == 0
    for size_weight in SIZE_WEIGHTS_038[ACCURACY][1:]:  # with a size weight next to the accuracy most searches chose the smallest
        searches = searches_of(runs_with(data, experiment=EXPERIMENT_038, part=ACCURACY, size_weight=size_weight))
        assert share_that_chose_the_smallest(searches) > .5 and size_ratio_of_the_choice(searches) < 1.07
    # the accuracy alone chose one action that broke the network, the difference parts many
    assert sum(broke(action) for action in known["actions"][ACCURACY]) == 1
    assert sum(broke(action) for action in known["actions"][DIFFERENCE]) > sum(broke(action) for action in known["actions"][LOG_DIFFERENCE]) > 15
    for part in (DIFFERENCE, LOG_DIFFERENCE):
        assert correlation_of_rise_and_fall(known["actions"][part]) > .9
    # most candidates lose accuracy in the scoring training, more the later the search
    assert np.mean(np.array(known["changes"]) < 0) > .8 and np.median(known["changes"]) < -5
    assert abs(known["change_by_search"][0]) < .5 and known["change_by_search"][-1] == min(known["change_by_search"]) < -10
    # the example of the learning parts chart: by accuracy the candidate that breaks the network is in the middle, by both differences first
    broken = learning_parts_of_example(EXAMPLE_BROKEN_CANDIDATE)
    assert abs(broken[0] - EXAMPLE_MEAN_ACCURACY) < EXAMPLE_SPREAD_OF_ACCURACY  # in the middle of the others by accuracy
    furthest_change = EXAMPLE_MEAN_ACCURACY - EXAMPLE_NETWORK_ACCURACY + 3 * EXAMPLE_SPREAD_OF_ACCURACY
    assert all(broken[position] > learning_part_of_change(part, furthest_change) for position, part in enumerate(EXAMPLE_PARTS) if part != ACCURACY)
    assert width_of_example(DIFFERENCE) < width_of_example(ACCURACY) < width_of_example(LOG_DIFFERENCE)
    assert middle_of_example(DIFFERENCE)[1] < 0.5 and middle_of_example(LOG_DIFFERENCE)[1] < 0.5  # they lost accuracy: below 0.5
    # the Boltzmann search measured every possible action with the accuracy alone, and fewer the wider the scores lie
    assert median_of(share_of_possible_actions_measured(one) for one in searches_of(runs_of_038(data, BOLTZMANN, ACCURACY, 0.0))) == 1
    for part in PARTS:
        assert median_of(share_of_possible_actions_measured(one) for one in searches_of(runs_of_038(data, BOLTZMANN, part, 1.0))) < .36
    assert max(known["most_visited"]) < .08
    # the probe: TinyStories did not grow with the log accuracy difference
    assert all(run["finished"] for run in runs_with(data, experiment=EXPERIMENT_046, dataset="tinystories"))
    assert len(known["tinystories_actions"]) == 36 and all(broke(action) for action in known["tinystories_actions"])
    assert all(run["parameters"] < 1.03 * run["starting_parameters"] for run in known["tinystories_runs"])
    assert known["tinystories_old"]["result"] < min(run["result"] for run in known["tinystories_runs"]) - 1
    # on CIFAR the two log runs that chose no breaking action grew largest and ended best on their dataset
    for dataset in ("cifar10", "cifar100"):
        log_runs = probe_log_runs(data, dataset)
        unbroken = [run for run in log_runs if broken_actions(data, run) == 0]
        assert len(unbroken) == 1
        assert unbroken[0]["parameters"] == max(run["parameters"] for run in log_runs)
        assert unbroken[0]["result"] == max(run["result"] for run in log_runs)
        assert all(3 <= broken_actions(data, run) <= 6 for run in log_runs if run is not unbroken[0])
    for dataset in TIME_SERIES:  # every finished run of a time series ended within 1.5 points of the others
        finished = [run for run in runs_with(data, experiment=EXPERIMENT_046, dataset=dataset) if run["finished"]]
        assert max(run["result"] for run in finished) - min(run["result"] for run in finished) < .015
        assert probe_run(data, dataset, 0.1)["parameters"] < probe_run(data, dataset, None)["parameters"] / 2
    assert known["halving_weight"]["present"] < known["halving_weight"]["standard"] < known["halving_weight"]["rank"]


# ---------------------------------------------------------------- tables

# The two accuracies of a candidate that the difference parts compare, as the formulas of the report write them.
ACCURACY_AFTER = r"\text{accuracy}_{\text{after}}"  # after the scoring training
ACCURACY_BEFORE = r"\text{accuracy}_{\text{before}}"  # right after the action, before the scoring training
DIFFERENCE_OF_ACCURACIES = rf"({ACCURACY_AFTER} - {ACCURACY_BEFORE})"
ACCURACY_ROOT = r"\text{accuracy}_{\text{root}}"  # of the network before the action
LOSS_AFTER = r"\text{loss}_{\text{after}}"  # after the scoring training
LOSS_ROOT = r"\text{loss}_{\text{root}}"  # of the network before the action


def log_loss_difference_part(loss_of_the_root: float, loss_after: float) -> float:
    """A learning part that the report proposes and growingnn does not have: half the loss gives 1, the same loss 0.5,
    twice the loss 0."""
    return min(1.0, max(0.0, 0.5 + 0.5 * math.log2(loss_of_the_root / loss_after)))


def log_accuracy_part(accuracy: float) -> float:
    """A learning part that the report proposes and growingnn does not have: the accuracy smoothed by the logarithm of
    the log accuracy difference."""
    return math.log1p(LOGARITHM_SCALE * accuracy) / math.log1p(LOGARITHM_SCALE)


def red(text: str) -> str:
    """*text* in red on the website. It must not hold a "]", which ends the marker."""
    assert "]" not in text, text
    return f":r[{text}]:"


def proposed_rows() -> list[str]:
    """The rows of learning parts that this experiment did not test and that its results make worth testing, in red."""
    root, kept, lost = 0.60, 0.61, 0.54  # the example: the network before the action, and two candidates after their scoring training
    rows = [
        ("**Not part of this experiment**",
         f"The rows below were not tested. After the results of Section {SECTION['difference_parts']} they are worth testing.", ""),
        ("**log accuracy**",
         f"$\\log(1 + 100 \\times {ACCURACY_AFTER}) \\,/\\, \\log(101)$: the accuracy itself, with no difference, smoothed by the same logarithm. "
         "It lies between 0 and 1, spreads the low accuracies and pulls the high ones together",
         f"0% gives 0; 10%, {log_accuracy_part(.10):.2f}; 47%, {log_accuracy_part(.47):.2f}; 80%, {log_accuracy_part(.80):.2f}"),
        ("**accuracy difference from the root**",
         f"$0.5 + 0.5 \\times ({ACCURACY_AFTER} - {ACCURACY_ROOT})$, where ${ACCURACY_ROOT}$ is the accuracy of the network before the action "
         "(the root of the search). The two differences above count from the accuracy right after the action, so they see only the scoring "
         "training. Within one search this one orders the candidates as the accuracy does",
         f"network at {100 * root:.0f}%: a candidate that ends at {100 * kept:.0f}% gets {0.5 + 0.5 * (kept - root):.3f}; "
         f"at {100 * lost:.0f}%, {0.5 + 0.5 * (lost - root):.2f}"),
        ("**log accuracy difference from the root**",
         "the same difference from the root, smoothed by the logarithm of the log accuracy difference. It spreads the candidates that end "
         "close to the network",
         f"network at {100 * root:.0f}%: a candidate that ends at {100 * kept:.0f}% gets {log_difference_part(kept - root):.3f}; "
         f"at {100 * lost:.0f}%, {log_difference_part(lost - root):.3f}"),
        ("**log loss**",
         f"$1 \\,/\\, (1 + \\log_2(1 + {LOSS_AFTER}))$: the formula of the size part with the loss of the candidate after its scoring training. "
         "No accuracy",
         f"loss 0 gives 1; loss 1, {size_part(1 + 1):.1f}; loss 3, {size_part(1 + 3):.2f}; loss 7, {size_part(1 + 7):.2f}"),
        ("**log loss difference**",
         f"$0.5 + 0.5 \\times (\\log_2({LOSS_ROOT}) - \\log_2({LOSS_AFTER}))$, kept between 0 and 1: the loss of the network before the action "
         "against the loss of the candidate after its scoring training. The same relative change counts the same at every loss, as the size "
         "part does for the parameters. No accuracy",
         f"the same loss 0.5; 10% lower {log_loss_difference_part(1.0, 0.9):.3f}; half the loss {log_loss_difference_part(1.0, 0.5):g}; "
         f"twice the loss {log_loss_difference_part(1.0, 2.0):g}"),
    ]
    return ["| " + " | ".join(red(cell) if cell else "" for cell in row) + " |" for row in rows]


def parts_table() -> str:
    """The parts of the score. The formulas are mathematics between dollars, which the website renders. No "|" in a
    table cell: the website splits the cell there."""
    one, five, ten = (log_difference_part(points / 100) for points in (1, 5, 10))
    size_formula = r"$1 \,/\, (1 + \log_2(\text{parameters}_{\text{after}} \,/\, \text{parameters}_{\text{before}}))$"
    return "\n".join([
        "| Part of the score | What it is | Examples |",
        "| --- | --- | --- |",
        f"| **accuracy** | ${ACCURACY_AFTER}$: the validation accuracy of the candidate after its scoring training | 0.47 for 47% |",
        f"| **accuracy difference** | $0.5 + 0.5 \\times {DIFFERENCE_OF_ACCURACIES}$, where ${ACCURACY_BEFORE}$ is the accuracy of the candidate "
        "right after the action, before its scoring training | no change 0.5; a rise of 1 point 0.505; 5 points 0.525 |",
        f"| **log accuracy difference** | the same difference of the two accuracies, smoothed by a logarithm: "
        f"$0.5 + 0.5 \\times \\log(1 + 100 \\times {DIFFERENCE_OF_ACCURACIES}) \\,/\\, \\log(101)$ for a rise; "
        "a fall of the same size lies as far below 0.5. The logarithm spreads the small differences and flattens the large ones "
        f"| no change 0.5; a rise of 1 point {one:.3f}; 5 points {five:.3f}; 10 points {ten:.3f}; a fall of 1 point {log_difference_part(-.01):.3f} |",
        f"| **size part** | {size_formula}: the parameters of the candidate after the action, and of the network before the search "
        f"| a candidate that adds nothing 1; twice as large {size_part(2):.1f}; four times as large {size_part(4):.2f} |",
        *proposed_rows(),
    ])


def scorings_table() -> str:
    rows = ["| Learning part (weight 1) | Size weights | Scorings |", "| --- | --- | ---: |"]
    for part, size_weights in SIZE_WEIGHTS_038.items():
        rows.append(f"| {PARTS[part]} | {', '.join(f'{weight:g}' for weight in size_weights)} | {len(size_weights)} |")
    return "\n".join(rows)


def settings_table(data: dict) -> str:
    starts = {dataset: probe_run(data, dataset, None)["starting_parameters"] for dataset in PROBE_DATASETS}
    series_starts = sorted(starts[dataset] for dataset in TIME_SERIES)
    probe = runs_with(data, experiment=EXPERIMENT_046)
    return "\n".join([
        "| Setting | Experiment 038 | Probe (Experiment 026) |",
        "| --- | --- | --- |",
        "| Data | CIFAR-10: 45,000 training images (random crop, flip, random erasing), 5,000 validation images "
        "| CIFAR-10, CIFAR-100, TinyStories and three time series (Strawberry, ECG5000, Epilepsy) |",
        f"| Start network | one convolution and one residual block, 8 channels: {thousands(starts['cifar10'])} parameters "
        f"| {thousands(starts['cifar10'])} (CIFAR-10), {thousands(starts['cifar100'])} (CIFAR-100), {thousands(starts['tinystories'])} "
        f"(TinyStories), {thousands(series_starts[0])} to {thousands(series_starts[-1])} (time series) |",
        "| Training | 10 generations of 30 epochs, SGD with momentum, one cosine learning rate from 0.1 "
        "| images as in Experiment 038; TinyStories 10 generations of 10 epochs, AdamW; time series 10 generations of 15 epochs, SGD at 0.025 |",
        f"| Scorings | the 11 of Table {TABLE['scorings']} | the old score of the dataset (accuracy on the images, 1 / (loss + 1) on the others, no size weight), "
        "and the log accuracy difference with the size weights 0, 0.05, 0.1 and 0.15 |",
        "| Simulation algorithms | **Boltzmann search**: 7 measurements for every possible action, temperature 0.0025, 10 scoring epochs. "
        "**Monte Carlo 2**: 25 minutes a search, 10 scoring epochs, then its best 4 candidates are measured twice more "
        "| the Boltzmann search of the current library: its scoring trainings grow from 3 to 17 epochs during a search "
        "(TinyStories: 2 epochs, at most 400 measurements) |",
        "| Scoring training | on a simulation set of 4,500 training images; the accuracy is the mean of its last 2 epochs | as each dataset was scored before |",
        "| Seeds | 1, 2 and 3 | 1 |",
        f"| Runs | {len(runs_with(data, experiment=EXPERIMENT_038))}, all finished | {len(probe)} started, "
        f"{sum(run['finished'] for run in probe)} finished |",
        "| How a run counts | validation accuracy as the mean of the last 10 epochs, and the parameters at the end "
        "| the same; on TinyStories the validation loss |",
        "| Code | branch `work/score-normalization`, commit `1c5b002` | branch `work/new-year-exp-probe`, commit `1c1de6a`, "
        "with the attention and feed-forward actions on (offered on TinyStories only) |",
    ])


def spread_table(known: dict) -> str:
    rows = ["| Learning part | Spread of the candidates | Noise of one measurement | Real differences | Spread of the size part "
            "| Size weight of equal say |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for part, name in PARTS.items():
        one = known["statistics"][BOLTZMANN][part]
        rows.append(f"| {name} | {one['learning']:.3f} | {one['noise']:.3f} | {one['real']:.3f} | {one['size']:.3f} "
                    f"| **{one['learning'] / one['size']:.2f}** |")
    return "\n".join(rows)


def probe_cell(run: dict | None) -> str:
    if run is None:
        return "not started"
    if run["finished"]:
        return f"{probe_result_text(run)} · {thousands(run['parameters'])}"
    epochs, planned = len(run["validation_accuracy"]), run["epochs_per_generation"] * run["generations"]
    return f"*{percent(run['validation_accuracy'][-1])} · {thousands(run['parameters'])} after {epochs} of {planned} epochs*"


def probe_table(data: dict) -> str:
    rows = ["| Dataset | Old score | Log accuracy difference, size weight 0 | 0.05 | 0.1 | 0.15 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for dataset, name in PROBE_DATASETS.items():
        cells = [probe_cell(probe_run(data, dataset, size_weight)) for size_weight in (None, *PROBE_WEIGHTS)]
        rows.append(f"| **{name}** | {' | '.join(cells)} |")
    return "\n".join(rows)


def spread_of_scores(searches: list[dict]) -> float:
    """How far apart the scores of the candidates of one search lie (standard deviation), as the median of *searches*."""
    return median_of(float(np.std(column(one, 5))) for one in searches)


def spreads_in_the_probe(data: dict) -> list[tuple[str, str, float]]:
    """(dataset, score, spread of the scores of one search) for every dataset of the probe and both of its scores:
    its old score and the log accuracy difference."""
    rows = []
    for dataset, name in PROBE_DATASETS.items():
        old = probe_run(data, dataset, None)
        rows.append((name, "accuracy" if old["part"] == ACCURACY else "1 / (loss + 1)", spread_of_scores(old["searches"])))
        rows.append((name, PARTS[LOG_DIFFERENCE], spread_of_scores(searches_of(probe_log_runs(data, dataset)))))
    return rows


def distance_from_fitting(spread: float, temperature: float) -> float:
    """How many times too far apart or too close together scores that lie *spread* apart are at *temperature*, as a
    logarithm: 0 when they lie exactly the fitting number of temperatures apart."""
    return abs(math.log(spread / temperature / FITTING_SPREAD_IN_TEMPERATURES))


def best_temperature(spread: float) -> float:
    """The proposed temperature at which scores that lie *spread* apart come closest to the fitting number of
    temperatures."""
    distances = [distance_from_fitting(spread, temperature) for temperature in TEMPERATURES_TO_RUN]
    return TEMPERATURES_TO_RUN[distances.index(min(distances))]


def temperatures_apart(spread: float, temperature: float) -> str:
    """How many temperatures apart the scores lie, as the table prints it."""
    apart = spread / temperature
    return f"{apart:.0f}" if apart >= 10 else f"{apart:.1f}"


def temperatures_table(data: dict) -> str:
    """One row for each dataset and score of the probe: how many temperatures apart its scores lie at each proposed
    temperature. The one that fits best is bold."""
    columns = " | ".join(f"at {temperature:g}" + (" (default)" if temperature == BOLTZMANN_TEMPERATURE else "") for temperature in TEMPERATURES_TO_RUN)
    rows = [f"| Dataset | Score | Scores lie apart by | {columns} |", "| --- | --- | ---: |" + " ---: |" * len(TEMPERATURES_TO_RUN)]
    for dataset, score, spread in spreads_in_the_probe(data):
        cells = [f"**{temperatures_apart(spread, temperature)}**" if temperature == best_temperature(spread) else temperatures_apart(spread, temperature)
                 for temperature in TEMPERATURES_TO_RUN]
        rows.append(f"| {dataset} | {score} | {spread:.2g} | {' | '.join(cells)} |")
    return "\n".join(rows)


def ways_table(known: dict) -> str:
    halving = known["halving_weight"]
    return "\n".join([
        "| Way | How it scales a part | Weight that halves the growth | What speaks against it |",
        "| --- | --- | ---: | --- |",
        f"| **1. A fixed formula for every part** (what growingnn does) | its own formula between 0 and 1 | {halving['present']:.2f} "
        "| one weight means something else for every part and every task |",
        "| **2. A logarithm of the difference** | spreads the small differences | not replayed | spreads the noise as much |",
        f"| **3. The rank within the search** | the best candidate 1, the worst 0 | {halving['rank']:.2f} | loses how large a difference is; "
        "grew worse networks in [Experiment 019](/experiments/experiment-019-score-by-loss-rank) (one seed) |",
        f"| **4. Dividing by the spread of the search** | each part divided by its spread | {halving['standard']:.2f} "
        "| scales the noise up like a real difference |",
        f"| **5. One unit: a price** | the size is paid in accuracy: `accuracy − p × log2(size ratio)` | {halving['price']:.1f} points for twice the size "
        "| keeps the noise; not trained yet |",
    ])


REPLAYED_WEIGHTS = (0.0, *SIZE_WEIGHTS_TO_TEST, 0.1, 0.25)


def share_of_larger_candidates_that_can_win(data: dict, size_weight: float) -> float:
    """Of the candidates that add more than 10%, in the searches scored by the accuracy alone, the share that scores
    higher at *size_weight* than a candidate of the best small candidate's accuracy that adds nothing."""
    ratios, above, _used = candidates_against_the_small_ones(data)
    larger = ratios > ADDS_LITTLE
    return float(np.mean(above[larger] > accuracy_asked_for_size(size_weight, ratios[larger])))


def weights_table(data: dict) -> str:
    """One row for each size weight next to the accuracy: what it asks, how many candidates can pay it, and what the
    recorded searches would have chosen with it. The proposed weights are bold."""
    rows = ["| Size weight next to the accuracy | Accuracy a candidate twice as large must gain (points) | Larger candidates that can still win "
            "| Size of the chosen action | Growth of a run of 9 such actions |", "| ---: | ---: | ---: | ---: | ---: |"]
    for size_weight in REPLAYED_WEIGHTS:
        one = replayed(data, scores_with_the_present_formula, size_weight)
        name = f"**{size_weight:g}**" if size_weight in SIZE_WEIGHTS_TO_TEST else f"{size_weight:g}"
        rows.append(f"| {name} | {100 * cost_of_size(size_weight, 2):g} | {100 * share_of_larger_candidates_that_can_win(data, size_weight):.0f}% "
                    f"| ×{one['size_ratio']:.2f} | ×{one['growth']:.0f} |")
    return "\n".join(rows)


def next_experiment_table(known: dict) -> str:
    """What the next experiment should run, one row for each setting, with the result of this report behind it."""
    size_weights = ", ".join(f"{size_weight:g}" for size_weight in (0.0, *SIZE_WEIGHTS_TO_TEST))
    temperatures = ", ".join(f"{temperature:g}" for temperature in TEMPERATURES_TO_RUN)
    return "\n".join([
        "| Setting | Next experiment | Why |", "| --- | --- | --- |",
        f"| Learning part | the accuracy | the two difference parts reward actions that break the network (Section {SECTION['difference_parts']}) |",
        f"| Size weight | {size_weights} | every tested weight, 0.1 to 1, stopped the growth (Table {TABLE['weights']}) |",
        f"| Temperature of the Boltzmann search | {temperatures} | the same temperature gives a different search with every score; not known whether that matters (Section {SECTION['temperature']}) |",
        f"| Seeds | at least 5, the same for every setting | two seeds of one scoring ended up to {known['widest_gap_between_seeds']:.1f} points apart |",
        "| Tasks | CIFAR-10, and a time series from a start network that is clearly too small | one task where growth pays, one where the right size is small |",
        "| Generations | more than 10 | to see whether the growth stops by itself |",
        f"| How to judge | accuracy and parameters together | we look for the upper left of Figure {FIGURE[GRID_CHART]} |",
    ])


# ---------------------------------------------------------------- the report

def report(data: dict, known: dict) -> str:
    line = known["line"]
    stopped = known["stopped"]
    boltzmann = known["statistics"][BOLTZMANN]
    accuracy_runs = {search: runs_of_038(data, search, ACCURACY, 0.0) for search in SEARCHES}
    both_searches = {part: runs_of_both_algorithms(data, part, 0.0) for part in PARTS}
    with_weight = {part: runs_of_both_algorithms(data, part, IN_BETWEEN_WEIGHT) for part in PARTS}
    # the rule of the experiment for the log accuracy difference against the accuracy, at the same size weight
    rule = {(search, size_weight): compared_by_the_rule(runs_of_038(data, search, LOG_DIFFERENCE, size_weight),
                                                         runs_of_038(data, search, ACCURACY, size_weight))
            for search in SEARCHES for size_weight in (0.0, IN_BETWEEN_WEIGHT)}
    heaviest_accuracies = [accuracy_of(runs_of_038(data, search, part, 1.0)) for search in SEARCHES for part in PARTS]
    actions = known["actions"]
    broke_or_kept = {kept: [action for part in (DIFFERENCE, LOG_DIFFERENCE) for action in actions[part] if broke(action) != kept] for kept in (True, False)}
    gain_after_kept = [100 * mean(action["gain_in_the_next_generation"] for action in actions[part] if not broke(action)) for part in (DIFFERENCE, LOG_DIFFERENCE)]
    tinystories = known["tinystories_runs"]
    tinystories_actions = known["tinystories_actions"]
    tinystories_old = known["tinystories_old"]
    tinystories_names = [action["name"] for action in tinystories_actions]
    old = {dataset: probe_run(data, dataset, None) for dataset in PROBE_DATASETS}
    probe = {(dataset, size_weight): probe_run(data, dataset, size_weight) for dataset in PROBE_DATASETS for size_weight in PROBE_WEIGHTS}
    ecg_first_generation = [accuracy_at_the_end_of(run, 0) for run in runs_with(data, experiment=EXPERIMENT_046, dataset="ecg5000")]
    still_training = runs_still_training(data)
    hollow_dots = f" Hollow dots are the runs that were still training: {still_training}." if still_training else ""
    in_italics = " In italics the runs that were still training, with their latest epoch." if still_training else ""
    halving = known["halving_weight"]
    growth_without_weight = replayed(data, scores_with_the_present_formula, 0.0)["growth"]
    real_growth_at_01 = sorted(run["parameters"] / run["starting_parameters"] for run in runs_of_038(data, BOLTZMANN, ACCURACY, 0.1))
    old_score_spread = median_of(float(np.std(column(one, 5))) for one in tinystories_old["searches"])
    # how many temperatures apart the scores of each dataset and score lie at the proposed temperature that fits best
    best_fits = [spread / best_temperature(spread) for _dataset, _score, spread in spreads_in_the_probe(data)]
    return f"""# Experiment 026: how much should the size of a network count in the score of a search?

## Context

growingnn grows a small network step by step. After every generation of training, a **simulation algorithm** tries the possible changes (actions) for a short time, gives every changed network (a **candidate**) a **score**, and applies the best action; one such round is a **search**. We want a network that is as small as possible and still learns its task, so the score has a part for how well a candidate learns and a part for how small it is, joined by a weight. Experiment 038 tests a new size part and two new learning parts on CIFAR-10. A short probe on six datasets (Experiment 026) looks at where to go next.

> [!NOTE] **Result.** Without a size weight the accuracy is still the best: {percent(accuracy_of(both_searches[ACCURACY]))} with {thousands(parameters_of(both_searches[ACCURACY]))} parameters (means of six runs), against {percent(accuracy_of(both_searches[LOG_DIFFERENCE]))} with {thousands(parameters_of(both_searches[LOG_DIFFERENCE]))} for the log accuracy difference and {percent(accuracy_of(both_searches[DIFFERENCE]))} with {thousands(parameters_of(both_searches[DIFFERENCE]))} for the accuracy difference. With a size weight the log accuracy difference is the best: {percent(accuracy_of(with_weight[LOG_DIFFERENCE]))} with {thousands(parameters_of(with_weight[LOG_DIFFERENCE]))} parameters at the weight {IN_BETWEEN_WEIGHT:g}, against {percent(accuracy_of(with_weight[ACCURACY]))} with {thousands(parameters_of(with_weight[ACCURACY]))} for the accuracy. But every tested size weight was too high: the weights to test next lie between 0 and 0.1.

## Setup

### What we check

**The score.** A simulation algorithm trains every candidate for a short time on a small part of the training data (the **scoring training**) and then scores it:

`score = (learning part + w × size part) / (1 + w)`

w is the **size weight**. Both parts lie between 0 and 1, and a higher score is better. One setting of the parts and the weight is a **scoring**.

{parts_table()}

> [!CAPTION] Table {TABLE['parts']}. The parts of the score. Each scoring uses one of the three learning parts with the weight 1. The size part and the two difference parts are new. The red rows are not part of this experiment: the results of Section {SECTION['difference_parts']} make them worth testing.

![Example candidates of one network in each of the three learning parts](/assets/experiments/{LEARNING_PARTS_CHART})

> [!CAPTION] Figure {FIGURE[LEARNING_PARTS_CHART]}. An example, not a measurement: a network with {100 * EXAMPLE_NETWORK_ACCURACY:.0f}% accuracy and its candidates, which end the scoring training at {100 * EXAMPLE_MEAN_ACCURACY:.0f}% on average. Each panel shows how many candidates get which score in one learning part; the bracket spans the middle {100 * MIDDLE_SHARE:.0f}%. The diamond is one more candidate: its action lowers the accuracy to {100 * EXAMPLE_BROKEN_CANDIDATE[0]:.0f}% first, and it ends at {100 * EXAMPLE_BROKEN_CANDIDATE[1]:.0f}%.

The accuracy is the old score: a candidate that reaches 56% gets 0.56. The accuracy difference gives 0.5 for no change and pulls the candidates together ({width_of_example(DIFFERENCE):.2f} wide instead of {width_of_example(ACCURACY):.2f}); the log accuracy difference spreads them apart ({width_of_example(LOG_DIFFERENCE):.2f} wide). Both differences count from the accuracy right after the action, so the candidate with the diamond is in the middle by accuracy and first by both differences (Section {SECTION['difference_parts']}).

![The accuracy a candidate must gain to make up for its size, for four size weights](/assets/experiments/{SIZE_PART_CHART})

> [!CAPTION] Figure {FIGURE[SIZE_PART_CHART]}. What the size weight asks. Across: the size of a candidate, as a multiple of the network before the search (log scale). Up: how many points of accuracy the candidate must gain to make up for its size, when the learning part is the accuracy. The numbers are the points for a candidate twice as large.

For example, with the size weight 0.1 a candidate twice as large as the network must gain {100 * cost_of_size(0.1, 2):g} points of accuracy to make up for its size, and a candidate four times as large {100 * cost_of_size(0.1, 4):.1f} points. With the size weight 1 it is {100 * cost_of_size(1.0, 2):g} and {100 * cost_of_size(1.0, 4):.1f} points.

### Analyzed metaparameters

**Experiment 038** trains {known["runs"]} runs on CIFAR-10:

`{known["runs"]} runs = ({" + ".join(str(len(size_weights)) for size_weights in SIZE_WEIGHTS_038.values())}) scorings × {len(SEARCHES)} simulation algorithms × {len(SEEDS)} seeds`

The accuracy is tested with five size weights and each of the two difference parts with three (Table {TABLE['scorings']}). Every scoring ran with both simulation algorithms, the Boltzmann search and Monte Carlo 2, and with the seeds 1, 2 and 3. So every scoring has three seeds with each algorithm.

{scorings_table()}

> [!CAPTION] Table {TABLE['scorings']}. The 11 scorings of Experiment 038. The accuracy with the size weight 0 is the score that growingnn used on CIFAR-10 before. Only the size weights 0, 0.25 and 1 ran with all three learning parts.

**The probe (Experiment 026)** trains the log accuracy difference with four small size weights, and the old score of each dataset, on six datasets with one seed. It was made to show a direction, not to decide anything.

{settings_table(data)}

> [!CAPTION] Table {TABLE['settings']}. Settings of the two experiments.

**The rule, fixed before the runs:** a scoring makes the networks smaller when they are smaller with every seed. It costs (or gains) accuracy when the mean difference of the seeds is larger than twice its standard error.

## Part 1: eleven scorings on CIFAR-10 (Experiment 038)

### {SECTION['best_learning_part']}. Which learning part grows the best networks, without and with a size weight?

The three learning parts can be compared at the size weights 0, 0.25 and 1: only these ran with all three. The size weights 0.1 and 0.5 ran with the accuracy alone and come in Section {SECTION['effect_of_size_weight']}.

![The three learning parts at the size weights 0, 0.25 and 1: accuracy, parameters and time](/assets/experiments/{BY_WEIGHT_CHART})

> [!CAPTION] Figure {FIGURE[BY_WEIGHT_CHART]}. The three learning parts at the size weights 0, 0.25 and 1, with the Boltzmann search (left) and Monte Carlo 2 (right). Top: validation accuracy as the mean of the last 10 epochs. Middle: parameters at the end (log scale). Bottom: the time of the whole run in hours, on the same kind of GPU; each search of Monte Carlo 2 has a fixed time of 25 minutes. Dots are the three seeds; the line with the number is their mean.

![Validation accuracy against parameters of every run with the size weight 0, 0.25 or 1, and the mean of each learning part](/assets/experiments/{GRID_CHART})

> [!CAPTION] Figure {FIGURE[GRID_CHART]}. The same runs in one picture: validation accuracy against parameters at the end. A small mark is a run. A large mark is the mean of the six runs of one learning part at one size weight (both simulation algorithms). The shape is the size weight. The best place is the upper left: high accuracy with few parameters.

**Answer: without a size weight the accuracy, with a size weight the log accuracy difference.**

- **Size weight 0:** the two difference parts grow smaller networks and end lower. Section {SECTION['difference_parts']} shows why.
- **Size weight {IN_BETWEEN_WEIGHT:g}:** only the log accuracy difference still grows. At the weight 1 all three stay near the start network: {percent(min(heaviest_accuracies))} to {percent(max(heaviest_accuracies))}, where the start network alone reaches {percent(known["accuracy_after_the_first_generation"])}.
- **By the rule fixed before the runs,** only Monte Carlo 2 shows a difference to the accuracy: the log accuracy difference costs {abs(rule[(MONTE_CARLO_2, 0.0)]["difference"]):.1f} ± {rule[(MONTE_CARLO_2, 0.0)]["error"]:.1f} points without a size weight and gains {rule[(MONTE_CARLO_2, IN_BETWEEN_WEIGHT)]["difference"]:.1f} ± {rule[(MONTE_CARLO_2, IN_BETWEEN_WEIGHT)]["error"]:.1f} with {IN_BETWEEN_WEIGHT:g}. With the Boltzmann search both are within chance.
- **The middle is almost empty** (Figure {FIGURE[GRID_CHART]}): only the log accuracy difference with the size weight {IN_BETWEEN_WEIGHT:g} lies between the two ends. The networks we look for lie there and above.

### {SECTION['effect_of_size_weight']}. How does the size weight change each of the three?

![Validation accuracy and parameters against the size weight, for each learning part](/assets/experiments/{SIZE_WEIGHT_CHART})

> [!CAPTION] Figure {FIGURE[SIZE_WEIGHT_CHART]}. Each learning part against its size weight, with the Boltzmann search (left) and Monte Carlo 2 (right). Top: validation accuracy as the mean of the last 10 epochs. Bottom: parameters at the end (log scale). Small dots are the three seeds, a line joins their means. The accuracy ran with five size weights, the two difference parts with three. The gray band marks the size weights between 0 and 0.1, which were not tested.

**Answer: every tested size weight was too high. The accuracy has already stopped growing at 0.1, the lowest weight that was tested, so the size weights that matter lie between 0 and 0.1.**

With the weight 0.1 the accuracy ends at {percent(accuracy_of(runs_of_038(data, BOLTZMANN, ACCURACY, 0.1)))} and {percent(accuracy_of(runs_of_038(data, MONTE_CARLO_2, ACCURACY, 0.1)))} instead of {percent(accuracy_of(accuracy_runs[BOLTZMANN]))} and {percent(accuracy_of(accuracy_runs[MONTE_CARLO_2]))}, with {thousands(parameters_of(runs_of_038(data, BOLTZMANN, ACCURACY, 0.1)))} and {thousands(parameters_of(runs_of_038(data, MONTE_CARLO_2, ACCURACY, 0.1)))} parameters. The two difference parts were not tested between 0 and 0.25 at all.

![Training accuracy and parameters of every epoch for four scorings](/assets/experiments/{TRAINING_CHART})

> [!CAPTION] Figure {FIGURE[TRAINING_CHART]}. Training accuracy (top) and parameters (bottom, log scale) of every epoch, for the accuracy and the log accuracy difference without a size weight (solid) and with the size weight {IN_BETWEEN_WEIGHT:g} (dashed), as the mean of three seeds (for the parameters the geometric mean), with the Boltzmann search (left) and Monte Carlo 2 (right). Gray vertical lines are the generation boundaries (30 epochs a generation); one action is applied at each of them.

With the size weight {IN_BETWEEN_WEIGHT:g} the accuracy stops growing at the first search: the network takes nine small actions and stays close to its start size. The log accuracy difference still grows a little with the same weight.

### {SECTION['distributions']}. How are the scores of the candidates distributed, generation by generation?

**What we check.** A simulation algorithm only compares the candidates of one search with each other. So what counts is how far apart they lie: the **spread** of a score is its standard deviation over the candidates of one search. The two figures show the measured version of Figure {FIGURE[LEARNING_PARTS_CHART]} for the search after every generation.

![The scores of the candidates for every generation, Boltzmann search](/assets/experiments/{DISTRIBUTION_CHARTS[BOLTZMANN]})

> [!CAPTION] Figure {FIGURE[DISTRIBUTION_CHARTS[BOLTZMANN]]}. Boltzmann search: how many candidates get which score, for each learning part (columns) in the search after each generation (rows), in the runs without a size weight, the three seeds together. The number in a panel is the **spread**: the standard deviation of the scores of the candidates of one search (the median of the three seeds). A larger spread means that the candidates lie further apart. The dashed line at 0.5 is a candidate whose accuracy does not change.

![The scores of the candidates for every generation, Monte Carlo 2](/assets/experiments/{DISTRIBUTION_CHARTS[MONTE_CARLO_2]})

> [!CAPTION] Figure {FIGURE[DISTRIBUTION_CHARTS[MONTE_CARLO_2]]}. The same with Monte Carlo 2.

{spread_table(known)}

> [!CAPTION] Table {TABLE['spread']}. The Boltzmann search, medians over all its searches ({boltzmann[ACCURACY]["searches"]} with the accuracy, {boltzmann[DIFFERENCE]["searches"]} with each difference part). Noise of one measurement: how much the measurements of the same candidate differ. Real differences: the spread of the candidates with the noise taken out. Size weight of equal say: the weight at which the size part spreads the candidates as far as the learning part does.

**Answer: the accuracy and the accuracy difference stay narrow in every generation, and the log accuracy difference is the widest. The size part is about ten times wider than the accuracy ({boltzmann[ACCURACY]["size"]:.3f} against {boltzmann[ACCURACY]["learning"]:.3f}), so a size weight counts ten times more than its number says.**

- **The scores are mostly noise:** measuring the same candidate again changes its accuracy by {100 * boltzmann[ACCURACY]["noise"]:.1f} points, and the candidates really differ by {100 * boltzmann[ACCURACY]["real"]:.1f}.
- **Wider is not more exact:** the logarithm spreads the candidates {boltzmann[LOG_DIFFERENCE]["learning"] / boltzmann[DIFFERENCE]["learning"]:.1f} times further and the noise {boltzmann[LOG_DIFFERENCE]["noise"] / boltzmann[DIFFERENCE]["noise"]:.1f} times. It only moves the balance against the size, which is why the log accuracy difference still grew at {IN_BETWEEN_WEIGHT:g}.

### {SECTION['weights_to_test']}. Which size weights should be tested next?

**What we check.** A size weight is a price for size: next to the accuracy, a candidate twice as large as the network must gain 100 × w × {1 - size_part(2):.1f} points of accuracy to win against a candidate that adds nothing. Figure {FIGURE[PRICE_CHART]} compares this price with what the candidates of the simulations show.

![The candidates of the searches scored by accuracy alone, and what two size weights ask of them](/assets/experiments/{PRICE_CHART})

> [!CAPTION] Figure {FIGURE[PRICE_CHART]}. The candidates of the searches that were scored by the accuracy alone (Boltzmann search, three seeds; the {known["searches_in_the_cloud"]} of 27 searches that have a candidate adding under 10%; {known["candidates_in_the_cloud"]} candidates). Across: how many times larger the candidate is than the network before the search. Up: its accuracy after the scoring training (the mean of its measurements), in points above the best candidate of the same search that adds under 10% (pale dots). A candidate must lie above the green line of a size weight to win.

{weights_table(data)}

> [!CAPTION] Table {TABLE['weights']}. Size weights next to the accuracy; the proposed ones are bold. Can still win: of the {known["larger_candidates"]} candidates of Figure {FIGURE[PRICE_CHART]} that add more than 10%, the share above the line of the weight. The last two columns replay the recorded searches with the weight; nothing is trained again. The real runs with the weight 0.1 grew {real_growth_at_01[0]:.1f} to {real_growth_at_01[-1]:.1f} times, less than the replay says, so the replay shows only the direction.

**Answer: next to the accuracy, the size weights {", ".join(f"{size_weight:g}" for size_weight in SIZE_WEIGHTS_TO_TEST[:-1])} and {SIZE_WEIGHTS_TO_TEST[-1]:g}. They ask {100 * cost_of_size(SIZE_WEIGHTS_TO_TEST[0], 2):g} to {100 * cost_of_size(SIZE_WEIGHTS_TO_TEST[-1], 2):g} points of accuracy from a candidate twice as large, and {100 * share_of_larger_candidates_that_can_win(data, SIZE_WEIGHTS_TO_TEST[-1]):.0f}% to {100 * share_of_larger_candidates_that_can_win(data, SIZE_WEIGHTS_TO_TEST[0]):.0f}% of the larger candidates can still win. The tested weight 0.1 asks {100 * cost_of_size(0.1, 2):g} points, and only {100 * share_of_larger_candidates_that_can_win(data, 0.1):.0f}% can win.**

- **What a larger candidate shows:** twice as large gives {np.median(known["slopes"][BOLTZMANN]):.2f} points more accuracy after the scoring training (median of {len(known["slopes"][BOLTZMANN])} searches), but {line["slope"]:.1f} points at the end of a run. So a size weight has to be judged by the networks it grows.
- **Next to the log accuracy difference** the same range is about {boltzmann[LOG_DIFFERENCE]["learning"] / boltzmann[LOG_DIFFERENCE]["size"] / (boltzmann[ACCURACY]["learning"] / boltzmann[ACCURACY]["size"]):.0f} times as high, because the size counts that much less next to it (Table {TABLE['spread']}).

### {SECTION['difference_parts']}. Do the two difference parts reward the right actions?

**What we check.** Both difference parts count the rise during the scoring training from the accuracy right after the action. So an action that lowers the accuracy first gets its way back counted as a rise. Figure {FIGURE[BREAKING_CHART]} counts how many of the chosen actions lowered the accuracy, and by how much, in the runs without a size weight. Figure {FIGURE[BREAKING_WITH_WEIGHT_CHART]} does the same for the runs with a size weight.

![How many chosen actions lowered the accuracy by more than 1, 2, 3 and more points, for each learning part, without a size weight](/assets/experiments/{BREAKING_CHART})

> [!CAPTION] Figure {FIGURE[BREAKING_CHART]}. The runs with the size weight 0 only. Measured on the actions that the simulations chose: {len(actions[ACCURACY])} with each learning part (both simulation algorithms, three seeds, 9 actions a run). A dot is how many of them lowered the validation accuracy by more than the number of points across, at the moment the action was applied, before any training. The number above the first dot of a line is its count for more than 1 point.

![The same counts for the runs with the size weights 0.25 and 1](/assets/experiments/{BREAKING_WITH_WEIGHT_CHART})

> [!CAPTION] Figure {FIGURE[BREAKING_WITH_WEIGHT_CHART]}. The same for the runs with a size weight: {" and ".join(f"{size_weight:g}" for size_weight in SIZE_WEIGHTS_ABOVE_ZERO)}, the two that ran with all three learning parts ({len(actions[ACCURACY])} chosen actions with each learning part and weight). The accuracy also ran with the size weights 0.1 and 0.5: {chosen_actions_that_lowered(actions_at_size_weight(data, ACCURACY, 0.1), 1)} and {chosen_actions_that_lowered(actions_at_size_weight(data, ACCURACY, 0.5), 1)} of its chosen actions lowered the accuracy by more than 1 point.

**Answer: no, with and without a size weight. Without one the accuracy chose an action that lowers the accuracy in {chosen_actions_that_lowered(actions[ACCURACY], 1)} of {len(actions[ACCURACY])} cases, the accuracy difference in {chosen_actions_that_lowered(actions[DIFFERENCE], 1)} and the log accuracy difference in {chosen_actions_that_lowered(actions[LOG_DIFFERENCE], 1)}. At the size weights {" and ".join(f"{size_weight:g}" for size_weight in SIZE_WEIGHTS_ABOVE_ZERO)} the accuracy chose none, the accuracy difference {" and ".join(str(chosen_actions_that_lowered(actions_at_size_weight(data, DIFFERENCE, size_weight), 1)) for size_weight in SIZE_WEIGHTS_ABOVE_ZERO)} and the log accuracy difference {" and ".join(str(chosen_actions_that_lowered(actions_at_size_weight(data, LOG_DIFFERENCE, size_weight), 1)) for size_weight in SIZE_WEIGHTS_ABOVE_ZERO)}. The difference parts count the way back from such a fall as a large rise.**

- **A rise is mostly a way back:** {100 * np.mean(np.array(known["changes"]) < 0):.0f}% of the {thousands(len(known["changes"]))} candidates that the two difference parts scored ended the scoring training below where they started, and the rise that the score saw follows the fall almost exactly (correlation {correlation_of_rise_and_fall(actions[DIFFERENCE]):.2f} and {correlation_of_rise_and_fall(actions[LOG_DIFFERENCE]):.2f}).
- **These actions bring less:** in the runs without a size weight, the generation after them raised the accuracy by {100 * mean(action["gain_in_the_next_generation"] for action in broke_or_kept[False]):.1f} points, against {min(gain_after_kept):.1f} to {max(gain_after_kept):.1f} after the others. They are also smaller ({median_of(action["size_ratio"] for action in broke_or_kept[False]):.2f} times the network against {median_of(action["size_ratio"] for action in broke_or_kept[True]):.2f}, median), which is why the two difference parts grow smaller networks even without a size weight.
- **How to repair it:** count the rise from the accuracy of the network before the action. Then the difference orders the candidates exactly as the accuracy does.

## Part 2: the probe on six datasets (Experiment 026)

### {SECTION['probe']}. Do small size weights next to the log accuracy difference grow small networks that are still good?

**What we check.** The probe tries smaller size weights next to the log accuracy difference (0, 0.05, 0.1 and 0.15) on six datasets: two image sets, a language model (TinyStories) and three time series. On every dataset one more run uses the old score of that dataset. Every run has one seed, so the probe shows a direction and decides nothing. A good result ends with fewer parameters than the old score and the same accuracy.

![Parameters at the end of every run of the probe](/assets/experiments/{PROBE_CHART})

> [!CAPTION] Figure {FIGURE[PROBE_CHART]}. The probe: parameters at the end of every run (log scale), one panel for each dataset. Blue: the old score. Orange: the log accuracy difference with the size weight written below. The number at a dot is the validation accuracy (on TinyStories the validation loss, where lower is better).{hollow_dots} Dashed line: the start network.

{probe_table(data)}

> [!CAPTION] Table {TABLE['probe']}. The runs of Figure {FIGURE[PROBE_CHART]}: validation accuracy (on TinyStories validation loss) and parameters at the end.{in_italics}

**Answer: on the time series yes, but these tasks hardly needed growth. On CIFAR-10 and CIFAR-100 the size weights have no order. On TinyStories nothing grew (Section {SECTION['tinystories']}).**

- **Time series:** the same accuracy with far smaller networks, for example on Epilepsy {thousands(probe[("epilepsy", 0.1)]["parameters"])} parameters instead of {thousands(old["epilepsy"]["parameters"])}, both at {percent(old["epilepsy"]["result"])}. But on ECG5000 the start network reached {percent(min(ecg_first_generation))} to {percent(max(ecg_first_generation))} before any action.
- **CIFAR:** on CIFAR-10 the size weights 0.05 and 0.1 stayed at {thousands(probe[("cifar10", 0.05)]["parameters"])} and {thousands(probe[("cifar10", 0.1)]["parameters"])} parameters, and the larger weight 0.15 grew to {thousands(probe[("cifar10", 0.15)]["parameters"])}. One seed cannot put the weights in an order.
- **The fault of Section {SECTION['difference_parts']} decides more than the weight:** the two CIFAR runs whose simulations chose no action that breaks the network grew largest and ended best.

### {SECTION['tinystories']}. Why did TinyStories not grow?

![TinyStories in the probe: training accuracy and parameters of every epoch, for all five runs](/assets/experiments/{TINYSTORIES_HISTORY_CHART})

> [!CAPTION] Figure {FIGURE[TINYSTORIES_HISTORY_CHART]}. TinyStories in the probe: training accuracy (top) and parameters (bottom, log scale) of every epoch, one line for each of the five runs: the old score (blue) and the log accuracy difference with the size weights 0, 0.05, 0.1 and 0.15 (orange, one line style each). Gray vertical lines are the generation boundaries (10 epochs a generation); one action is applied at each of them.

With the old score the training accuracy rises from {percent(tinystories_old["training_accuracy"][0])} to {percent(tinystories_old["training_accuracy"][-1])} and the network grows to {thousands(tinystories_old["parameters"])} parameters. With the log accuracy difference the four runs stay at {percent(max(run["training_accuracy"][-1] for run in tinystories))} or below and at {thousands(min(run["parameters"] for run in tinystories))} to {thousands(max(run["parameters"] for run in tinystories))} parameters, and the first epoch after an action is a little worse than the one before it ({mean(change for run in tinystories for change in change_of_training_accuracy_at_actions(run)):+.1f} points on average).

**What we check.** First whether the search could tell the candidates apart and which ones it chose (Figure {FIGURE[TINYSTORIES_SCORES_CHART]}), then what the chosen actions did to the network (Figure {FIGURE[TINYSTORIES_CHART]}).

![The scores of the TinyStories candidates for every generation, with the old score and with the log accuracy difference, and the chosen candidates](/assets/experiments/{TINYSTORIES_SCORES_CHART})

> [!CAPTION] Figure {FIGURE[TINYSTORIES_SCORES_CHART]}. TinyStories in the probe, drawn like Figure {FIGURE[DISTRIBUTION_CHARTS[BOLTZMANN]]}: how many candidates get which value of the learning part, with the old score (left, one run) and with the log accuracy difference (right, its four runs together), in the search after each generation (rows). A black triangle is a candidate that the search chose. The dashed line at 0.5 is a candidate whose accuracy does not change. The number in a panel is the spread: the standard deviation over the candidates of one search (the median of the searches in the panel).

- **The log accuracy difference tells the candidates apart:** they lie {median_of(spread_of_learning(one) for run in tinystories for one in run["searches"]):.2f} apart, against about {old_score_spread:.2g} with the old score.
- **The search chose the top of the distribution every time:** all {len(tinystories_actions)} chosen candidates lie between {min(chosen_candidate(one)[1] for run in tinystories for one in run["searches"]):.2f} and {max(chosen_candidate(one)[1] for run in tinystories for one in run["searches"]):.2f}, in the upper of the two groups.
- **But the upper group is not a group of good actions.** A value of {min(chosen_candidate(one)[1] for run in tinystories for one in run["searches"]):.2f} to {max(chosen_candidate(one)[1] for run in tinystories for one in run["searches"]):.2f} is a rise of {100 * difference_behind(LOG_DIFFERENCE, min(chosen_candidate(one)[1] for run in tinystories for one in run["searches"])):.1f} to {100 * difference_behind(LOG_DIFFERENCE, max(chosen_candidate(one)[1] for run in tinystories for one in run["searches"])):.1f} points of accuracy within the 78 training steps of a scoring training. For comparison, with the old score the largest gain in the whole first epoch after an action was {max(change_of_training_accuracy_at_actions(tinystories_old)):.1f} points of training accuracy.

![TinyStories in the probe: validation accuracy of every epoch and right after every action](/assets/experiments/{TINYSTORIES_CHART})

> [!CAPTION] Figure {FIGURE[TINYSTORIES_CHART]}. TinyStories in the probe: validation accuracy of every epoch with the old score (blue) and with the log accuracy difference (orange, the mean of its four runs with the size weights 0 to 0.15). A triangle is the accuracy right after an action was applied, before any training; a thin line joins it to the accuracy before the action. Gray vertical lines are the generation boundaries (10 epochs a generation).

**Answer: the search worked, the score did not. Every one of the {len(tinystories_actions)} chosen actions broke the network: the validation accuracy fell from {percent(mean(action["accuracy_before"] for action in tinystories_actions))} to {percent(mean(action["accuracy_after"] for action in tinystories_actions))} on average when the action was applied, the scoring training brought it back, and the score counted the way back as a rise of {100 * known["tinystories_rise_of_the_chosen"]:.1f} points.**

- **A candidate that keeps what the network learned cannot win:** in its scoring training it rose by {100 * known["tinystories_rise_of_the_candidates"]:.1f} points (median of all candidates), the chosen ones by {100 * known["tinystories_rise_of_the_chosen"]:.1f}.
- **The chosen actions added almost nothing:** {tinystories_names.count("AddResLinearLayer")} of the {len(tinystories_actions)} were `AddResLinearLayer`, a small linear layer on a side path, and {tinystories_names.count("AddNormalization")} a normalization. A whole run added {min(run["parameters"] - run["starting_parameters"] for run in tinystories)} to {max(run["parameters"] - run["starting_parameters"] for run in tinystories)} parameters.

### {SECTION['temperature']}. A side question: does one temperature of the Boltzmann search fit every score?

**What we check.** This is not why TinyStories did not grow. The Boltzmann search prefers better candidates by a fixed temperature, {BOLTZMANN_TEMPERATURE}, which was chosen for accuracies on CIFAR-10. How strongly it prefers them depends on how many temperatures apart the scores lie, so Figure {FIGURE[TEMPERATURE_CHART]} counts the scores in temperatures.

![How far the scores of the candidates lie from the middle of their search, in temperatures, for every generation](/assets/experiments/{TEMPERATURE_CHART})

> [!CAPTION] Figure {FIGURE[TEMPERATURE_CHART]}. How far the score of every candidate lies from the middle candidate (the median) of its search, counted in temperatures of the Boltzmann search ({BOLTZMANN_TEMPERATURE}), in the search after each generation (rows). Left: the accuracy on CIFAR-10 (Experiment 038, three seeds). Middle and right: the TinyStories searches of Figure {FIGURE[TINYSTORIES_SCORES_CHART]}. The gray band reaches {FITTING_SPREAD_IN_TEMPERATURES} temperatures to each side. The number in a panel is the spread, counted in temperatures. The right column has a wider axis; candidates beyond an axis are counted at its end.

**Answer: no. The same temperature gives a different search with every score. No result here shows that this did harm, so it is a setting to test and not a finding.**

- **Left, about {FITTING_SPREAD_IN_TEMPERATURES} temperatures apart:** the search can tell the candidates apart and still measured every possible action.
- **Middle, {old_score_spread / BOLTZMANN_TEMPERATURE:.1f}:** the search draws almost evenly: it spread the {tinystories_old["searches"][0]["measurements"]} measurements of a search over {min(len(one["candidates"]) for one in tinystories_old["searches"])} to {max(len(one["candidates"]) for one in tinystories_old["searches"])} candidates. TinyStories still grew with this score.
- **Right, {min(median_of(spread_of_scores_in_temperatures(one) for one in run["searches"]) for run in tinystories):.0f} to {max(median_of(spread_of_scores_in_temperatures(one) for one in run["searches"]) for run in tinystories):.0f}:** the search stays with the few best candidates: the same number of measurements went to {min(len(one["candidates"]) for run in tinystories for one in run["searches"])} to {max(len(one["candidates"]) for run in tinystories for one in run["searches"])} candidates.

A temperature that follows the spread of the scores would remove this, but that is a change to the algorithm and is not made now. The temperature is a setting of `gnn.BoltzmannSearch`, so the next experiments can run the same {len(TEMPERATURES_TO_RUN)} temperatures for every dataset and every score: {", ".join(f"{temperature:g}" for temperature in TEMPERATURES_TO_RUN[:-1])} and {TEMPERATURES_TO_RUN[-1]:g}; {BOLTZMANN_TEMPERATURE} is the default.

{temperatures_table(data)}

> [!CAPTION] Table {TABLE['temperatures']}. How many temperatures apart the scores of one search lie at each proposed temperature, for every dataset of the probe and both of its scores. About {FITTING_SPREAD_IN_TEMPERATURES} is where the search still measured every action; the temperature that comes closest is bold. Scores lie apart by: the standard deviation of the scores of one search, as the median over the recorded searches.

Every dataset and score has a temperature at which its scores lie {min(best_fits):.1f} to {max(best_fits):.0f} temperatures apart. The lowest one, {TEMPERATURES_TO_RUN[0]:g}, is needed for TinyStories with the old score only. Run every temperature with the same seeds, so that two temperatures can be compared seed by seed.

## Part 3: how should the parts of the score be put on one scale?

**What we check.** Five ways to bring the learning part and the size part to one scale, tried on the 27 recorded searches that were scored by the accuracy alone (Boltzmann search). Nothing is trained again: each search chooses again among the candidates it measured. Without a weight these runs grew {growth_without_weight:.0f} times; for each way we look for the weight at which they grow {math.sqrt(growth_without_weight):.0f} times.

{ways_table(known)}

> [!CAPTION] Table {TABLE['ways']}. Five ways to put the learning part and the size part on one scale, replayed on recorded searches. A replay cannot show how a network would have gone on after another choice.

**Answer: every way can halve the growth, with weights from {halving["present"]:.2f} to {halving["rank"]:.2f}, so a weight means nothing without its scale. The results speak for the fifth way: both parts in the unit of the accuracy.** None of the five was trained here, so this is a direction and not a result.

For a score that gives the smallest network that still learns, the results ask for three things: the same starting value for every candidate of a search (Section {SECTION['difference_parts']}), both parts in one unit, and a size weight that the candidates can pay (Table {TABLE['weights']}).

## Summary

- **Without a size weight the accuracy is still the best** ({percent(accuracy_of(both_searches[ACCURACY]))} with {thousands(parameters_of(both_searches[ACCURACY]))} parameters). **With a size weight the log accuracy difference is the best** ({percent(accuracy_of(with_weight[LOG_DIFFERENCE]))} with {thousands(parameters_of(with_weight[LOG_DIFFERENCE]))} at the weight {IN_BETWEEN_WEIGHT:g}).
- **Every tested size weight, 0.1 to 1, stopped the growth** ({accuracy_span(stopped)} at {thousands(min(run["parameters"] for run in stopped))} to {thousands(max(run["parameters"] for run in stopped))} parameters). The weights to test lie between 0 and 0.1.
- **The size part spreads the candidates about ten times further than the accuracy,** so a size weight counts ten times more than its number says. The new size part costs the same at every size of the network, as intended.
- **The two difference parts reward actions that break the network.** The log accuracy difference stays an option that is off by default; as it is, it should not be used.
- **The probe** (one seed) decides nothing: fewer parameters at the same accuracy on the time series, no order on CIFAR, no growth on TinyStories.

**Direction of the next experiment.** The goal stays a network that grows from very small to the size its task needs and no further. Table {TABLE['next']} lists what to run; nothing in it needs a change to the algorithm.

{next_experiment_table(known)}

> [!CAPTION] Table {TABLE['next']}. The next experiment. Every size weight is compared with the size weight 0, the accuracy alone.

If no size weight gives small and good networks, the next thing to change is the scoring training: it shows a small part of what size is worth at the end of a run. Two changes to the algorithm are left for later: counting the rise from the network before the action, and a temperature that follows the spread of the scores.

> [!WARNING] **Core change, not proven yet: the new size part, with the default size weight 0 instead of 0.5.** We wanted to show that a size weight gives smaller networks that are still good. This is not shown: every tested weight, 0.1 to 1, stopped the growth. Still to check: size weights between 0 and 0.1.
"""


def main() -> None:
    data = collected()
    known = facts(data)
    check_claims(data, known)
    chart_learning_parts()
    chart_size_part_and_weight()
    chart_learning_parts_by_size_weight(data)
    chart_accuracy_and_size(data)
    chart_effect_of_size_weight(data)
    chart_training(data)
    for search in SEARCHES:
        chart_scores_by_generation(data, search)
    chart_price_of_a_doubling(data)
    chart_actions_that_break(data, (0.0,), BREAKING_CHART)
    chart_actions_that_break(data, SIZE_WEIGHTS_ABOVE_ZERO, BREAKING_WITH_WEIGHT_CHART)
    chart_probe(data)
    chart_tinystories_histories(data)
    chart_probe_tinystories(data)
    chart_tinystories_scores(data)
    chart_scores_in_temperatures(data)
    REPORT.write_text(report(data, known), encoding="utf-8")
    SNAPSHOT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
