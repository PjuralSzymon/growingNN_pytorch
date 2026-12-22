"""Build the Experiment 020 report: the current algorithm on images and time series, from easy to hard.

The three parts of script exp025 (exp025_1_images, exp025_2_time_series, exp025_3_hard_images) grow a
network on each dataset and then train it on without growing. The report has one section for each part.
Tiny ImageNet and ImageNet were planned in part 3 and have no results; two time series runs did not finish.

The layers of the final networks and the pictures of three networks come from
generate_experiment_020_networks.py, which reads the saved networks. Run that one first when the runs change.

    pipenv run python documentation/website/scripts/generate_experiment_020_report.py
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, MultipleLocator, PercentFormatter

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-020-from-mnist-to-cifar100.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-020-from-mnist-to-cifar100.json"
NETWORKS = ROOT / "documentation/website/data/experiments/experiment-020-networks.json"
RUNS = ROOT / "experiments/output/exp025_results"
# Two CIFAR-10 runs of the older setup (the CIFAR-10 growth regression) with the same growing code, 17 December 2026.
OLDER_SETUP_RUNS = ROOT / "experiments/output/attention_2065954/exp025_regression_check_for_attention_actions/without_new_actions"
ACTIONS_CHART = "020-action-types.png"
JUMPS_CHART = "020-older-setup-and-this-one.png"
SEARCH_CHART = "020-searches-of-one-run.png"
CRITICAL_DIFFERENCE_CHART = "020-critical-difference.png"
SIZES_CHART = "020-accuracy-and-size.png"
FINISH_CHART = "020-gain-from-the-finish.png"
SERIES_HISTORY_CHART = "020-time-series-history.png"
ROCKET_CHART = "020-time-series-against-rocket.png"

EASY_IMAGES = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST", "cifar10": "CIFAR-10"}
CIFAR100 = "cifar100"
IMAGES = {**EASY_IMAGES, CIFAR100: "CIFAR-100"}
IMAGE_HISTORY_CHARTS = {dataset: f"020-{dataset.replace('_', '-')}-history.png" for dataset in IMAGES}
UNIVARIATE = ("Coffee", "Computers", "DiatomSizeReduction", "DistalPhalanxTW", "Earthquakes", "ECG5000", "GunPoint",
              "MiddlePhalanxOutlineCorrect", "OliveOil", "Plane", "Strawberry", "ToeSegmentation2")
MULTIVARIATE = ("ArticularyWordRecognition", "Epilepsy", "Heartbeat", "NATOPS", "RacketSports", "UWaveGestureLibrary")
TIME_SERIES = (*UNIVARIATE, *MULTIVARIATE)
PART_OF = {**{dataset: "exp025_1_images" for dataset in EASY_IMAGES}, CIFAR100: "exp025_3_hard_images",
           **{dataset: "exp025_2_time_series" for dataset in TIME_SERIES}}
CONVOLUTIONS_PER_STAGE_AT_START = 2

# Test accuracy (100 - error) with random erasing in Table 1 of arXiv 1708.04896, read on 22 December 2026.
RESNET_20 = {"fashion_mnist": 95.98, "cifar10": 93.27, CIFAR100: 70.03}
RESNET_110 = {"fashion_mnist": 95.99, "cifar10": 95.39, CIFAR100: 77.90}
# Mean test accuracy of ten runs on the same training and test series, computed from results/results-uea.csv in
# github.com/hfawaz/dl-4-tsc (Ismail Fawaz et al., arXiv 1809.04356), read on 22 December 2026.
PUBLISHED_METHODS = ("FCN", "ResNet", "Encoder")
PUBLISHED_SERIES_RESULTS = {
    "Coffee": (100.0000, 100.0000, 97.8571),
    "Computers": (82.2000, 81.4800, 57.4400),
    "DiatomSizeReduction": (31.3399, 30.1307, 91.2745),
    "DistalPhalanxTW": (68.9928, 66.4748, 68.7770),
    "Earthquakes": (72.7338, 71.1511, 74.8201),
    "ECG5000": (93.9800, 93.4178, 94.0133),
    "GunPoint": (100.0000, 99.0667, 93.6000),
    "MiddlePhalanxOutlineCorrect": (80.1375, 80.8935, 76.0825),
    "OliveOil": (72.3333, 83.0000, 40.0000),
    "Plane": (100.0000, 100.0000, 97.6190),
    "Strawberry": (97.1892, 98.0541, 94.5676),
    "ToeSegmentation2": (88.0000, 90.6154, 79.5385),
}
# Parameters for two classes and one variable, counted from the code of the three networks in the same repository. The
# last layer of the Encoder grows with the length of the series; this is its smallest size on the twelve datasets.
SERIES_NETWORK_PARAMETERS = {"FCN": 264_962, "ResNet": 504_258, "Encoder": 3_193_730}
NEMENYI_Q = 2.728  # five methods, 5% level: the studentized range quantile divided by the square root of 2 (Demsar 2006)

# Known networks: name, parameters, test accuracy in percent. With random erasing (arXiv 1708.04896, Table 1) where that
# paper has the network, else with shifts and mirroring. All read on 22 December 2026. The figure draws every one of
# them: leaving out networks that are smaller or better than ours would make our results look better than they are.
KNOWN_NETWORKS = {
    "mnist": (
        ("LeNet-5", 60_000, 99.20),  # LeCun et al. 1998, with distortions; yann.lecun.com/exdb/mnist
        ("CapsNet", 8_200_000, 99.75), ("CNN of the CapsNet paper", 35_400_000, 99.61),  # arXiv 1710.09829, Table 1 and section 5
    ),
    "fashion_mnist": (
        ("ResNet-20", 270_000, 95.98), ("ResNet-110", 1_700_000, 95.99), ("WRN-28-10", 36_500_000, 96.35),
        # The list in github.com/zalandoresearch/fashion-mnist. Its ResNet-18 leaves out the last stage; the size is counted from its code.
        ("DenseNet-BC", 768_000, 95.40), ("ResNet-18, 3 stages", 2_776_522, 94.90), ("VGG-16", 26_000_000, 93.50),
    ),
    "cifar10": (
        ("ResNet-20", 270_000, 93.27), ("ResNet-110", 1_700_000, 95.39), ("WRN-28-10", 36_500_000, 96.92),
        ("DenseNet-BC", 800_000, 95.49), ("ResNet-1001", 10_200_000, 95.08),  # arXiv 1608.06993, Table 2; 1605.07146, Table 5
        ("VGG-16", 15_000_000, 93.25),  # arXiv 1608.08710, Table 1
        # The list in github.com/kuangliu/pytorch-cifar, which gives no sizes; counted from torchvision's with a 3x3 first layer.
        ("ResNet-50", 23_520_842, 93.62), ("ResNet-101", 42_512_970, 93.75),
    ),
    "cifar100": (
        ("ResNet-20", 270_000, 70.03), ("ResNet-110", 1_700_000, 77.90), ("WRN-28-10", 36_500_000, 82.27),
        ("DenseNet-BC", 800_000, 77.73), ("ResNet-1001", 10_200_000, 77.29),  # as for CIFAR-10
        # The list in github.com/weiaicunzai/pytorch-cifar100
        ("ShuffleNet", 1_000_000, 70.06), ("MobileNetV2", 2_360_000, 68.08), ("ResNet-18", 11_200_000, 75.61), ("VGG-16", 34_000_000, 72.93),
        ("ResNet-50", 23_700_000, 77.39), ("ResNet-101", 42_700_000, 77.78),
    ),
}
SIMILAR_ACCURACY = 1  # percentage points: networks closer than this count as similar in accuracy
# For every image dataset a known network that is still better than ours: what a later version should reach.
NEXT_GOALS = {"mnist": "CapsNet", "fashion_mnist": "ResNet-20", "cifar10": "DenseNet-BC", "cifar100": "DenseNet-BC"}
# Two-sided 95% quantiles of Student's t for the mean of 2, 3, 9 and 10 seeds.
STUDENT_T = {2: 12.706, 3: 4.303, 9: 2.306, 10: 2.262}

# Same palette as the other reports (checked with the dataviz validator); the numbers are also in the text.
SEED_COLOR = {1: "#2a78d6", 2: "#eb6834", 3: "#1baf7a"}
BETTER, WORSE, UNDECIDED = "#2a78d6", "#eb6834", "#b9b7b0"
TRAINING_COLOR, VALIDATION_COLOR = "#3568a8", "#4f8a63"  # of the action charts since Experiment 001
FINALIST_COLOR, CHOSEN_COLOR = "#2a78d6", "#1baf7a"
FINISH_BACKGROUND = "#f5f4f0"
TRAINING_LINE = {"lw": 2.2, "ls": "-"}
VALIDATION_LINE = {"lw": 1.1, "ls": ":", "alpha": .85}
INK, MUTED, GRID, LINE = "#0b0b0b", "#6b6a66", "#e4e3df", "#cccccc"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "font.size": 9, "legend.frameon": False,
})


# ---------------------------------------------------------------- reading run files

def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class FinishedRun:
    """One finished run: its results, the history of both phases and the record of every search."""

    name: str
    result: dict
    growth: dict
    finish: dict
    searches: list[dict]
    settings: dict  # of the growing phase, as its board recorded them

    @property
    def epochs_per_generation(self) -> int:
        return self.settings["epochsPerGeneration"]

    @property
    def planned_generations(self) -> int:
        return self.settings["totalGenerations"]

    @property
    def seed(self) -> int:
        return self.result["seed"]

    @property
    def test(self) -> float:
        return 100 * self.result["test_accuracy"]

    @property
    def planned_growth_epochs(self) -> int:
        return self.epochs_per_generation * self.planned_generations

    @property
    def hours(self) -> float:
        return self.result["seconds"] / 3600

    @property
    def search_share(self) -> float:
        return sum(search["durationSec"] for search in self.searches) / self.result["seconds"]


def read_run(folder: Path) -> FinishedRun:
    settings = read_json(folder / "board_growth/main.json")["trainingParameters"]
    growth = read_json(folder / "growth.json")
    searches = [read_json(folder / f"board_growth/simulations/simulation_gen_{index}.json")
                for index in range(len(growth["action_name"]))]
    return FinishedRun(folder.name, read_json(folder / "run.json"), growth, read_json(folder / "finish.json"), searches, settings)


def read_all_runs() -> dict[str, list[FinishedRun]]:
    """Dataset -> its finished runs in seed order."""
    runs = {}
    for dataset, part in PART_OF.items():
        folders = [folder for folder in (RUNS / part).glob(f"{dataset}_seed*") if (folder / "run.json").is_file()]
        runs[dataset] = sorted((read_run(folder) for folder in folders), key=lambda run: run.seed)
    return runs


def read_older_setup_run(folder: Path) -> FinishedRun:
    """A run that only grew: no finish, and its searches are not read. An action follows every generation but the last."""
    epochs = read_json(folder / "board/metrics/training.json")["epochs"]
    growth = {name: [epoch[key] for epoch in epochs]
              for name, key in (("train_acc", "trainAcc"), ("val_acc", "valAcc"), ("param_count", "paramCount"))}
    growth["action_generation"] = list(range(epochs[-1]["generation"]))
    settings = read_json(folder / "board/main.json")["trainingParameters"]
    return FinishedRun(f"older_setup_{folder.name}", read_json(folder / "run.json"), growth, {}, [], settings)


def read_older_setup_runs() -> list[FinishedRun]:
    return [read_older_setup_run(folder) for folder in sorted(OLDER_SETUP_RUNS.glob("seed_*"))]


def mean_result(runs: list[FinishedRun], value: str) -> float:
    """The mean of one accuracy over the seeds, in percent."""
    return 100 * mean(run.result[value] for run in runs)


# ---------------------------------------------------------------- what the searches did


def finalists(search: dict) -> list[list[float]]:
    """The two repeated measurements of each of the best four candidates, on all validation images."""
    return [candidate["finalistScores"] for candidate in search["candidates"] if candidate.get("finalistScores")]


def best_finalist_against_the_network(run: FinishedRun) -> list[float]:
    """For every search: the best repeated measurement of a candidate minus the accuracy the network had before
    the search. Both are on all validation images, in percentage points."""
    return [100 * (max(mean(scores) for scores in finalists(search)) - before)
            for search, before in zip(run.searches, run.growth["action_val_acc_before"])]


def losses_when_an_action_is_applied(runs: dict[str, list[FinishedRun]]) -> dict[tuple[str, int], float]:
    """(Run, generation) -> the validation accuracy an action cost at the moment it was applied, before any further
    training, in percentage points."""
    return {(run.name, generation): 100 * (before - after)
            for finished in runs.values() for run in finished
            for generation, (before, after) in enumerate(zip(run.growth["action_val_acc_before"], run.growth["action_val_acc_after"]))}


def ranks(values: list[float]) -> np.ndarray:
    """The rank of every value; equal values share their mean rank."""
    numbers = np.asarray(values)
    order = np.empty(len(numbers))
    order[np.argsort(numbers, kind="stable")] = np.arange(len(numbers))
    for value in np.unique(numbers):
        order[numbers == value] = order[numbers == value].mean()
    return order


# The names of the actions in the charts, in the way earlier reports write them.
ACTION_NAMES = {
    "AddSeqConvLayer": "+Seq Conv Layer", "AddResConvLayer": "+Res Conv Layer", "WidenConv": "Widen Conv Layer",
    "ResidualBlockAction": "+Copied Residual Block", "AddSeqLinearLayer": "+Seq Linear Layer",
    "AddResLinearLayer": "+Res Linear Layer", "AddNormalization": "+Normalization", "AddNeurons": "+Neurons",
}


def changes_after_actions(runs: list[FinishedRun]) -> dict[str, list[tuple[float, float]]]:
    """Action type -> for every action of that type, how training and validation accuracy changed from the end of the
    generation that chose it to the end of the next generation, in percentage points."""
    changes = {}
    for run in runs:
        for generation, action in zip(run.growth["action_generation"], run.growth["action_name"]):
            chosen_at = (generation + 1) * run.epochs_per_generation - 1
            next_end = min(chosen_at + run.epochs_per_generation, len(run.growth["val_acc"]) - 1)
            changes.setdefault(action, []).append(tuple(
                100 * (run.growth[key][next_end] - run.growth[key][chosen_at]) for key in ("train_acc", "val_acc")))
    return changes


def measurements_per_candidate(search: dict) -> list[int]:
    """How often the search measured every candidate, with the measurements of actions tried after it."""
    return [candidate["visits"] for candidate in search["searchTree"]["children"]]


def measured_all_candidates_alike(search: dict) -> bool:
    measurements = measurements_per_candidate(search)
    return max(measurements) - min(measurements) <= 1


def leader_was_chosen(search: dict) -> bool:
    """True when the candidate with the best score of the search also won the last comparison of the best four."""
    return max(search["candidates"], key=lambda candidate: candidate["score"])["chosen"]


def share_added_by_widening(run: FinishedRun) -> float:
    """The part of all added parameters that came from actions that widened a convolution."""
    added = {True: 0, False: 0}
    sizes = run.growth["param_count"]
    for generation, action in zip(run.growth["action_generation"], run.growth["action_name"]):
        before = (generation + 1) * run.epochs_per_generation - 1
        added[action == "WidenConv"] += sizes[before + 1] - sizes[before]
    return added[True] / sum(added.values())


def convolutions_per_stage(layers: dict) -> list[int]:
    """How many convolutions a network has in each stage, the first stage first."""
    counts = Counter(layer["image_size"] for layer in layers.values() if layer["image_size"])
    return [counts[size] for size in sorted(counts, reverse=True)]


def finish_gain(runs: list[FinishedRun]) -> float:
    """What the finish adds to the mean test accuracy, in percentage points."""
    return mean_result(runs, "test_accuracy") - mean_result(runs, "test_accuracy_after_growth")


@dataclass(frozen=True)
class FinishEffect:
    """One accuracy of one run, in percent: after the last epoch of growing and after the last epoch of the finish."""

    before: float
    after: float

    @property
    def gain(self) -> float:
        return self.after - self.before


def effects_of_the_finish(runs: list[FinishedRun], accuracy: str) -> list[FinishEffect]:
    """One entry for every run; *accuracy* is the name of its history, "train_acc" or "test_acc"."""
    return [FinishEffect(100 * run.growth[accuracy][-1], 100 * run.finish[accuracy][-1]) for run in runs]


@dataclass(frozen=True)
class ActionEffect:
    """What the training accuracy (percent) did around one action, and how many times larger the action made the network."""

    accuracy: float  # in the last epoch before the action
    gain_before: float  # over the five epochs before it, in percentage points
    gain_after: float  # over the five epochs after it
    growth: float


def effects_of_actions(runs: list[FinishedRun], epochs: int = 5) -> list[ActionEffect]:
    """One entry for every action. Actions with fewer than *epochs* epochs after them are left out."""
    effects = []
    for run in runs:
        accuracy, sizes = [100 * value for value in run.growth["train_acc"]], run.growth["param_count"]
        for generation in run.growth["action_generation"]:
            last = (generation + 1) * run.epochs_per_generation - 1  # the last epoch before the action
            if last + epochs < len(accuracy):
                effects.append(ActionEffect(accuracy[last], accuracy[last] - accuracy[last - epochs],
                                            accuracy[last + epochs] - accuracy[last], sizes[last + 1] / sizes[last]))
    return effects


def accuracy_before_the_first_action(run: FinishedRun) -> float:
    """Training accuracy at the end of the first generation, in percent."""
    return 100 * run.growth["train_acc"][run.epochs_per_generation - 1]


# ---------------------------------------------------------------- time series against ROCKET

def differences_to_rocket(runs: list[FinishedRun]) -> list[float]:
    """Test accuracy of the grown network minus that of ROCKET, for every seed, in percentage points."""
    return [100 * (run.result["test_accuracy"] - run.result["rocket_test_accuracy"]) for run in runs]


def is_clear(differences: list[float]) -> bool:
    """True when the 95% confidence interval of the mean over the seeds does not hold zero."""
    half_width = STUDENT_T[len(differences)] * np.std(differences, ddof=1) / len(differences) ** .5
    return abs(mean(differences)) > half_width


def accuracy_of_every_method(runs: dict[str, list[FinishedRun]]) -> dict[str, tuple[float, ...]]:
    """Dataset with one variable -> the mean test accuracies in the order of SERIES_METHODS."""
    return {dataset: (*PUBLISHED_SERIES_RESULTS[dataset], mean_result(runs[dataset], "rocket_test_accuracy"),
                      mean_result(runs[dataset], "test_accuracy")) for dataset in UNIVARIATE}


SERIES_METHODS = (*PUBLISHED_METHODS, "ROCKET", "growingnn")


def ranks_per_dataset(accuracies: dict[str, tuple[float, ...]]) -> np.ndarray:
    """One row per dataset: the rank of every method, 1 for the most accurate; equal methods share their mean rank."""
    return np.array([ranks([-round(accuracy, 4) for accuracy in row]) + 1 for row in accuracies.values()])


def friedman_p_value(rank_table: np.ndarray) -> float:
    """The Friedman test: how likely are mean ranks this different when all methods are equally good? With the
    correction for equal ranks. The closed form of the chi-squared tail holds for an odd number of methods."""
    datasets, methods = rank_table.shape
    assert methods % 2 == 1
    statistic = 12 * datasets / (methods * (methods + 1)) * np.sum((rank_table.mean(axis=0) - (methods + 1) / 2) ** 2)
    shared = sum(count ** 3 - count for row in rank_table for count in np.unique(row, return_counts=True)[1])
    half = statistic / (1 - shared / (datasets * methods * (methods ** 2 - 1))) / 2
    return float(math.exp(-half) * sum(half ** term / math.factorial(term) for term in range((methods - 1) // 2)))


def critical_difference(datasets: int, methods: int) -> float:
    """The Nemenyi test: mean ranks closer than this are not different at the 5% level."""
    assert methods == len(SERIES_METHODS), "NEMENYI_Q is the value for five methods"
    return NEMENYI_Q * (methods * (methods + 1) / (6 * datasets)) ** .5


def groups_without_a_clear_difference(mean_ranks: list[float], difference: float) -> list[tuple[int, int]]:
    """First and last position of every largest group of methods, in the order of their mean rank, whose ranks are
    all closer than the critical difference."""
    groups = []
    for first in range(len(mean_ranks)):
        last = max(position for position in range(first, len(mean_ranks)) if mean_ranks[position] - mean_ranks[first] < difference)
        if last > first and (not groups or last > groups[-1][1]):
            groups.append((first, last))
    return groups


def networks_to_compare(runs: dict[str, list[FinishedRun]]) -> list[tuple[str, str, float, float]]:
    """Label, dataset, accuracy and parameters of our networks: the mean of the seeds, but both seeds of CIFAR-100,
    which ended far apart."""
    rows = [(IMAGES[dataset], dataset, mean_result(runs[dataset], "test_accuracy"), mean(run.result["parameters"] for run in runs[dataset]))
            for dataset in EASY_IMAGES]
    return rows + [(f"CIFAR-100, seed {run.seed}", CIFAR100, run.test, run.result["parameters"]) for run in runs[CIFAR100]]


def known_network(dataset: str, name: str) -> tuple[str, int, float]:
    return next(known for known in KNOWN_NETWORKS[dataset] if known[0] == name)


def similar_larger_network(dataset: str, accuracy: float, parameters: float) -> tuple[str, int, float]:
    """The larger known network whose accuracy is closest to ours."""
    similar = [known for known in KNOWN_NETWORKS[dataset] if abs(known[2] - accuracy) < SIMILAR_ACCURACY and known[1] > parameters]
    return min(similar, key=lambda known: abs(known[2] - accuracy))


def smallest_network_as_good(dataset: str, accuracy: float) -> tuple[str, int, float]:
    """The smallest known network with a similar or a higher accuracy."""
    return min((known for known in KNOWN_NETWORKS[dataset] if known[2] > accuracy - SIMILAR_ACCURACY), key=lambda known: known[1])


def first_seeds_that_grew(runs: dict[str, list[FinishedRun]]) -> list[FinishedRun]:
    """Seed 1 of every time series dataset, where that run got at least one action."""
    return [runs[dataset][0] for dataset in TIME_SERIES if runs[dataset][0].searches]


# ---------------------------------------------------------------- charts

def save(fig, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def thousands_or_millions(value: float, _position: int | None = None) -> str:
    return "0" if value == 0 else f"{value / 1e6:g}M" if value >= 1e6 else f"{value / 1e3:g}k"


def chart_critical_difference(rank_table: np.ndarray) -> None:
    """The critical difference diagram: methods on the axis of their mean rank, a bar joins those that do not differ."""
    difference = critical_difference(*rank_table.shape)
    order = np.argsort(rank_table.mean(axis=0))
    mean_ranks = [float(rank_table.mean(axis=0)[method]) for method in order]
    fig, axis = plt.subplots(figsize=(8.2, 2.9))
    axis.set_xlim(.45, 5.55)
    axis.set_ylim(-2.95, 1.35)
    axis.axis("off")
    axis.plot((1, 5), (0, 0), color=INK, lw=1.2)
    for tick in range(1, 6):
        axis.plot((tick, tick), (0, .14), color=INK, lw=1.2)
        axis.text(tick, .22, str(tick), ha="center", va="bottom", fontsize=9, color=INK)
    axis.plot((1, 1 + difference), (.92, .92), color=INK, lw=1.6)
    for end in (1, 1 + difference):
        axis.plot((end, end), (.84, 1), color=INK, lw=1.6)
    axis.text(1 + difference / 2, 1.02, f"critical difference = {difference:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
    left = (len(mean_ranks) + 1) // 2  # the better half is named on the left, the others on the right
    for position, (rank, method) in enumerate(zip(mean_ranks, order)):
        on_the_left = position < left
        height = -1.15 - .65 * (position if on_the_left else len(mean_ranks) - 1 - position)
        edge = .95 if on_the_left else 5.05
        name = SERIES_METHODS[method]
        color, width = (BETTER, 2) if name == "growingnn" else (MUTED, 1.1)
        axis.plot((rank, rank, edge), (0, height, height), color=color, lw=width, solid_joinstyle="miter")
        axis.text(edge + (-.05 if on_the_left else .05), height, f"{name}  {rank:.2f}", ha="right" if on_the_left else "left", va="center",
                  fontsize=9, color=INK, fontweight="bold" if name == "growingnn" else "normal", clip_on=False)
    for level, (first, last) in enumerate(groups_without_a_clear_difference(mean_ranks, difference)):
        axis.plot((mean_ranks[first] - .04, mean_ranks[last] + .04), (-.3 - .3 * level,) * 2, color=INK, lw=4.5, solid_capstyle="butt", zorder=4)
    save(fig, CRITICAL_DIFFERENCE_CHART)


def label_generations(axis, run: FinishedRun, label_every: int) -> None:
    """The number of every generation above the chart, and the name of the finish."""
    length, grown = run.epochs_per_generation, run.planned_growth_epochs
    labelled = range(0, run.planned_generations, label_every)
    top = axis.secondary_xaxis("top")
    top.set_xticks([length * (generation + .5) for generation in labelled] + [grown + len(run.finish["val_acc"]) / 2],
                   [*map(str, labelled), "finish"])
    top.tick_params(length=0, labelsize=9, colors=MUTED)


def mark_generations(axes, run: FinishedRun, tick_every: int) -> None:
    """Gray lines where a generation ends, a dark one where growing ends, and a light background for the finish."""
    length, grown = run.epochs_per_generation, run.planned_growth_epochs
    end = grown + len(run.finish["val_acc"])
    for axis in axes:
        axis.set_xlim(0, end)
        axis.xaxis.set_major_locator(MultipleLocator(tick_every))
        axis.grid(False, axis="x")
        axis.grid(True, axis="y", alpha=.5)
        axis.set_axisbelow(True)
        for boundary in range(length, grown, length):
            axis.axvline(boundary + .5, color=LINE, lw=.8, zorder=0)
        axis.axvspan(grown + .5, end, color=FINISH_BACKGROUND, zorder=0, lw=0)
        axis.axvline(grown + .5, color=INK, lw=1, zorder=1)


def draw_both_phases(axis, run: FinishedRun, key: str, scale: float = 1, **style) -> None:
    """One value of the history per epoch. The finish starts at the planned end of growing in every run, so a run
    that ended its growth early has a gap."""
    growth, finish = run.growth[key], run.finish[key]
    axis.plot(range(1, len(growth) + 1), [scale * value for value in growth], color=SEED_COLOR[run.seed], **style)
    start = run.planned_growth_epochs + 1
    axis.plot(range(start, start + len(finish)), [scale * value for value in finish], color=SEED_COLOR[run.seed], **style)


@dataclass(frozen=True)
class HistoryView:
    """How the history chart of one image dataset is cut: the shown range of both accuracies in percent, the step of
    their axis, the epochs between two ticks and the generations between two labels."""

    training: tuple[float, float]
    validation: tuple[float, float]
    accuracy_step: float
    tick_every: int
    label_every: int


HISTORY_VIEWS = {
    "mnist": HistoryView((97, 100), (98, 99.75), .5, 10, 1),
    "fashion_mnist": HistoryView((84, 98.5), (84, 96), 4, 10, 1),
    "cifar10": HistoryView((70, 100), (70, 96), 5, 10, 1),
    CIFAR100: HistoryView((25, 85), (25, 80), 10, 50, 5),
}


def chart_image_history(dataset: str, runs: list[FinishedRun]) -> None:
    """One wide image per dataset: training accuracy, validation accuracy and parameters under each other."""
    view = HISTORY_VIEWS[dataset]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8.4), sharex=True, height_ratios=(2.2, 2.2, 1.4))
    training, validation, parameters = axes
    for run in runs:
        draw_both_phases(training, run, "train_acc", 100, lw=1.7)
        draw_both_phases(validation, run, "val_acc", 100, lw=1.7)
        draw_both_phases(parameters, run, "param_count", lw=2, drawstyle="steps-mid")
    mark_generations(axes, runs[0], view.tick_every)
    label_generations(training, runs[0], view.label_every)
    for axis, limits, name in ((training, view.training, "Training accuracy"), (validation, view.validation, "Validation accuracy")):
        axis.set_ylim(*limits)
        axis.yaxis.set_major_locator(MultipleLocator(view.accuracy_step))
        axis.yaxis.set_major_formatter(PercentFormatter(decimals=1 if view.accuracy_step < 1 else 0))
        axis.set_ylabel(name, fontsize=10)
    largest = max(run.result["parameters"] for run in runs)
    parameters.set_ylim(0, 1.12 * largest)
    parameters.yaxis.set_major_formatter(FuncFormatter(thousands_or_millions))
    parameters.yaxis.set_major_locator(MaxNLocator(4))
    parameters.set_ylabel("Parameters", fontsize=10)
    parameters.set_xlabel("Epoch", fontsize=10)
    handles = [plt.Line2D([], [], color=SEED_COLOR[run.seed], lw=2.4) for run in runs]
    names = [f"seed {run.seed}: {run.test:.1f}% on test images, {millions(run.result['parameters'])}" for run in runs]
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(.5, .055), ncol=len(runs), fontsize=9.5, columnspacing=1.6, handlelength=1.6)
    fig.align_ylabels(axes)
    fig.subplots_adjust(hspace=.09)
    save(fig, IMAGE_HISTORY_CHARTS[dataset])


def chart_action_types(changes: dict[str, list[tuple[float, float]]]) -> None:
    """How often every action type was chosen and how the accuracy changed over the next generation."""
    names = sorted(changes, key=lambda name: len(changes[name]))
    fig, axis = plt.subplots(figsize=(9.5, 5.2))
    for row, name in enumerate(names):
        for series, offset, color in ((0, -.2, TRAINING_COLOR), (1, .2, VALIDATION_COLOR)):
            values = [change[series] for change in changes[name]]
            axis.barh(row + offset, mean(values), height=.36, color=color, alpha=.4, linewidth=0)
            spread = np.linspace(-.1, .1, len(values)) if len(values) > 1 else np.zeros(1)
            axis.scatter(values, row + offset + spread, s=20, color=color, alpha=.8, edgecolor=INK, linewidth=.3, zorder=3)
    axis.axvline(0, color=INK, lw=1.1)
    axis.set_yticks(range(len(names)), [f"{ACTION_NAMES[name]}\nchosen {len(changes[name])}×" for name in names], fontsize=10, color=INK)
    axis.tick_params(axis="y", length=0)
    axis.grid(True, axis="x", alpha=.5)
    axis.set_axisbelow(True)
    axis.set_xlabel("Accuracy change over the next generation (percentage points)", fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, alpha=.5) for color in (VALIDATION_COLOR, TRAINING_COLOR)]
    axis.legend(handles, ["Validation accuracy", "Training accuracy"], loc="lower right", fontsize=9)
    save(fig, ACTIONS_CHART)


def chart_older_setup_and_this_one(older: list[FinishedRun], ours: list[FinishedRun]) -> None:
    """CIFAR-10 accuracy while the network grows: the older setup above, this experiment below, on the same scale."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 8.2), sharey=True)
    for axis, runs, name in ((axes[0], older, "Older setup"), (axes[1], ours, "This experiment")):
        length, generations = runs[0].epochs_per_generation, runs[0].planned_generations
        for run in runs:
            for key, style in (("train_acc", TRAINING_LINE), ("val_acc", VALIDATION_LINE)):
                axis.plot(range(1, len(run.growth[key]) + 1), [100 * value for value in run.growth[key]], color=SEED_COLOR[run.seed], **style)
        for boundary in range(length, length * generations, length):
            axis.axvline(boundary + .5, color=LINE, lw=.8, zorder=0)
        axis.set_xlim(0, length * generations)
        axis.xaxis.set_major_locator(MultipleLocator(length))
        axis.grid(True, axis="y", alpha=.5)
        axis.set_axisbelow(True)
        top = axis.secondary_xaxis("top")
        top.set_xticks([length * (generation + .5) for generation in range(generations)], [str(generation) for generation in range(generations)])
        top.tick_params(length=0, labelsize=9, colors=MUTED)
        axis.set_title(f"{name}: starts with {runs[0].growth['param_count'][0]:,} parameters, {length} epochs per generation",
                       loc="left", fontsize=10.5, color=INK, fontweight="bold", pad=8)
        axis.set_ylabel("Accuracy", fontsize=10)
        axis.legend([plt.Line2D([], [], color=SEED_COLOR[run.seed], lw=2.4) for run in runs],
                    [f"seed {run.seed}: grew to {millions(run.growth['param_count'][-1])}" for run in runs], loc="lower right", fontsize=9.5)
    axes[0].set_ylim(20, 100)
    axes[0].yaxis.set_major_formatter(PercentFormatter(decimals=0))
    axes[1].set_xlabel("Epoch", fontsize=10)
    handles = [plt.Line2D([], [], color=MUTED, **style) for style in (TRAINING_LINE, VALIDATION_LINE)]
    fig.legend(handles, ["training accuracy", "validation accuracy"], loc="upper center", bbox_to_anchor=(.5, .055), ncol=2, fontsize=9.5)
    fig.subplots_adjust(hspace=.3)
    save(fig, JUMPS_CHART)


def chart_finish_gains(runs: dict[str, list[FinishedRun]]) -> None:
    """The mean gain of the finish on every dataset: training accuracy on the left, test accuracy on the right."""
    rows = [row + (dataset not in IMAGES) for row, dataset in enumerate(runs)]  # a gap between images and time series
    fig, axes = plt.subplots(1, 2, figsize=(10, 7.4), sharey=True, sharex=True)
    for axis, accuracy, name in ((axes[0], "train_acc", "Training accuracy"), (axes[1], "test_acc", "Test accuracy")):
        for row, finished in zip(rows, runs.values()):
            gains = [effect.gain for effect in effects_of_the_finish(finished, accuracy)]
            gain = mean(gains)
            color = UNDECIDED if not is_clear(gains) else BETTER if gain > 0 else WORSE
            axis.barh(row, gain, height=.66, color=color, linewidth=0)
            axis.text(gain + (.25 if gain >= 0 else -.25), row, signed(gain, 1), ha="left" if gain >= 0 else "right", va="center", fontsize=9, color=INK)
        axis.axvline(0, color=INK, lw=1.1)
        axis.set_title(name, loc="left", fontsize=11, color=INK, fontweight="bold")
        axis.set_xlabel("Gain from the finish (percentage points)", fontsize=10)
        axis.grid(True, axis="x", alpha=.5)
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", length=0)
    axes[0].set_xlim(-3.4, 21.6)
    axes[0].set_yticks(rows, [IMAGES.get(dataset, dataset) for dataset in runs], fontsize=9.5, color=INK)
    axes[0].set_ylim(rows[-1] + .6, -.6)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in (BETTER, UNDECIDED)]
    fig.legend(handles, ["clearly better after the finish", "the seeds do not decide"], loc="upper center", bbox_to_anchor=(.5, .055), ncol=2, fontsize=9.5)
    fig.subplots_adjust(wspace=.06)
    save(fig, FINISH_CHART)


def chart_time_series_history(runs: list[FinishedRun]) -> None:
    """Training and validation accuracy per epoch, one panel per dataset. The finish trains on all series and has
    no validation data; what its history calls validation is measured on the training series and is not drawn."""
    fig, axes = plt.subplots(6, 2, figsize=(10, 12.6), sharex=True, sharey=True)
    for axis, run in zip(axes.flat, runs, strict=True):
        draw_both_phases(axis, run, "train_acc", 100, **TRAINING_LINE)
        axis.plot(range(1, len(run.growth["val_acc"]) + 1), [100 * value for value in run.growth["val_acc"]],
                  color=SEED_COLOR[run.seed], **VALIDATION_LINE)
        mark_generations([axis], run, 3 * run.epochs_per_generation)
        axis.set_title(f"{run.result['dataset']}: {run.test:.1f}% test accuracy", fontsize=10, color=INK, pad=5)
        axis.set_ylim(40, 101.5)
        axis.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    for axis in axes[-1]:
        axis.set_xlabel("Epoch", fontsize=10)
    handles = [plt.Line2D([], [], color=SEED_COLOR[1], **style) for style in (TRAINING_LINE, VALIDATION_LINE)]
    fig.legend(handles, ["training accuracy", "validation accuracy"], loc="upper center", bbox_to_anchor=(.5, .08), ncol=2, fontsize=10)
    fig.subplots_adjust(wspace=.07, hspace=.38)
    save(fig, SERIES_HISTORY_CHART)


def chart_searches_of_one_run(run: FinishedRun) -> None:
    """Every search of one run: each dot is one candidate at its score, the four finalists and the chosen one in color."""
    fig, axis = plt.subplots(figsize=(10, 4.6))
    random = np.random.default_rng(0)  # only moves the dots up and down, so that they do not hide each other
    for row, search in enumerate(run.searches):
        for candidate in search["candidates"]:
            color, size = (CHOSEN_COLOR, 150) if candidate["chosen"] else (FINALIST_COLOR, 60) if candidate.get("finalistScores") else (LINE, 34)
            height = row if candidate["chosen"] else row + random.uniform(-.24, .24)
            axis.scatter([candidate["score"]], [height], s=size, color=color, edgecolor="white" if color != LINE else MUTED,
                         linewidth=1 if color != LINE else .4, zorder=4 if candidate["chosen"] else 3 if color != LINE else 2)
        measured = measurements_per_candidate(search)
        times_each = f"{min(measured)}" if min(measured) == max(measured) else f"{min(measured)}–{max(measured)}"
        axis.text(1.01, row, f"{len(measured)} actions tried,\neach measured {times_each}×\nchosen: {ACTION_NAMES[run.growth['action_name'][row]]}",
                  transform=axis.get_yaxis_transform(), va="center", fontsize=8.5, color=INK)
    axis.set_yticks(range(len(run.searches)), [f"after\ngeneration {generation}" for generation in run.growth["action_generation"]], fontsize=9, color=INK)
    axis.set_ylim(len(run.searches) - .5, -.5)
    axis.tick_params(axis="y", length=0)
    axis.grid(True, axis="x", alpha=.5)
    axis.set_axisbelow(True)
    axis.set_xlabel("Score of the candidate, 1 / (validation loss + 1)          better →", fontsize=10)
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=size, color=color, markeredgecolor="white" if color != LINE else MUTED)
               for color, size in ((LINE, 6), (FINALIST_COLOR, 8), (CHOSEN_COLOR, 11))]
    fig.legend(handles, ["tried", "best four, measured twice more", "chosen"], loc="upper center", bbox_to_anchor=(.45, .02), ncol=3, fontsize=9)
    save(fig, SEARCH_CHART)


# Where the name of a known network stands next to its dot: offset in points, horizontal and vertical alignment.
LABEL_ABOVE, LABEL_BELOW = ((0, 6), "center", "bottom"), ((0, -7), "center", "top")
LABEL_LEFT, LABEL_RIGHT = ((-7, 0), "right", "center"), ((7, 0), "left", "center")
LABEL_PLACES = {
    ("mnist", "CNN of the CapsNet paper"): LABEL_BELOW, ("fashion_mnist", "ResNet-18, 3 stages"): LABEL_BELOW,
    ("cifar10", "DenseNet-BC"): LABEL_LEFT, ("cifar10", "ResNet-1001"): LABEL_RIGHT, ("cifar10", "VGG-16"): LABEL_BELOW,
    ("cifar10", "ResNet-101"): LABEL_RIGHT, (CIFAR100, "DenseNet-BC"): LABEL_LEFT, (CIFAR100, "ResNet-18"): LABEL_BELOW,
    (CIFAR100, "VGG-16"): LABEL_RIGHT, (CIFAR100, "ShuffleNet"): ((8, 5), "left", "bottom"), (CIFAR100, "MobileNetV2"): LABEL_BELOW,
    (CIFAR100, "ResNet-50"): LABEL_BELOW, (CIFAR100, "ResNet-101"): LABEL_RIGHT,
}


def chart_accuracy_and_size(runs: dict[str, list[FinishedRun]]) -> None:
    """One panel per image dataset: parameters and test accuracy of our final networks and of all KNOWN_NETWORKS."""
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6))
    ranges = {"mnist": (99, 100), "fashion_mnist": (93, 97), "cifar10": (92, 98), CIFAR100: (66, 84)}
    for axis, dataset in zip(axes.flat, IMAGES):
        for name, parameters, accuracy in KNOWN_NETWORKS[dataset]:
            axis.scatter([parameters], [accuracy], s=36, color=MUTED, edgecolor="white", linewidth=.8, zorder=4)
            offset, horizontal, vertical = LABEL_PLACES.get((dataset, name), LABEL_ABOVE)
            axis.annotate(name, (parameters, accuracy), xytext=offset, textcoords="offset points", ha=horizontal, va=vertical, fontsize=8, color=INK)
        axis.scatter([run.result["parameters"] for run in runs[dataset]], [run.test for run in runs[dataset]], s=95, color=BETTER,
                     edgecolor="white", linewidth=1.2, zorder=3)
        axis.set_xscale("log")
        axis.set_xlim(3e4, 3e8)
        axis.xaxis.set_major_locator(FixedLocator((1e5, 1e6, 1e7, 1e8)))
        axis.xaxis.set_major_formatter(FuncFormatter(thousands_or_millions))
        axis.set_ylim(*ranges[dataset])
        axis.yaxis.set_major_locator(MultipleLocator({"mnist": .2, CIFAR100: 4}.get(dataset, 1)))
        axis.yaxis.set_major_formatter(PercentFormatter(decimals=1 if dataset == "mnist" else 0))
        axis.grid(True, which="major", alpha=.5)
        axis.set_title(IMAGES[dataset], fontsize=10, color=INK)
    for axis in axes[1]:
        axis.set_xlabel("Parameters (log scale)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Test accuracy")
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=size, color=color) for size, color in ((8, BETTER), (6, MUTED))]
    fig.legend(handles, ["growingnn, one dot per seed", "known networks"], loc="upper center", bbox_to_anchor=(.5, .05), ncol=2)
    fig.subplots_adjust(hspace=.25, wspace=.16)
    save(fig, SIZES_CHART)


def chart_against_rocket(runs: dict[str, list[FinishedRun]]) -> None:
    """One row per dataset: the difference to ROCKET of every seed and of the mean, with the accuracies beside it."""
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 6.6), sharex=True, height_ratios=(len(UNIVARIATE), len(MULTIVARIATE)))
    for axis, datasets, title in zip(axes, (UNIVARIATE, MULTIVARIATE), ("One variable (UCR)", "Several variables (UEA)")):
        rows = sorted(datasets, key=lambda dataset: -mean(differences_to_rocket(runs[dataset])))
        for row, dataset in enumerate(rows):
            differences = differences_to_rocket(runs[dataset])
            average = mean(differences)
            color = MUTED if not is_clear(differences) else BETTER if average > 0 else WORSE
            axis.scatter(differences, [row] * len(differences), s=20, color=color, alpha=.35, linewidth=0, zorder=2)
            axis.scatter([average], [row], s=70, color=color, edgecolor="white", linewidth=1.2, zorder=3)
            texts = (mean_result(runs[dataset], "test_accuracy"), mean_result(runs[dataset], "rocket_test_accuracy"))
            columns = [f"{texts[0]:.1f}%", f"{texts[1]:.1f}%", f"{average:+.1f}".replace("+0.0", "0.0"), str(runs[dataset][0].result["training_series"]),
                       f"{mean(run.result['growth_actions'] for run in runs[dataset]):.1f}"]
            for position, text in zip(COLUMN_POSITIONS, columns):
                axis.text(position, row, text, transform=axis.get_yaxis_transform(), ha="right", va="center", fontsize=8, color=INK)
        axis.axvline(0, color=INK, lw=1, zorder=1)
        axis.set_yticks(range(len(rows)), rows, fontsize=8, color=INK)
        axis.set_ylim(len(rows) - .5, -.7)
        axis.tick_params(axis="y", length=0)
        axis.grid(True, axis="x", alpha=.5)
        axis.set_title(title, loc="left", fontsize=9, color=MUTED)
    for position, header in zip(COLUMN_POSITIONS, ("growingnn", "ROCKET", "difference", "training\nseries", "actions")):
        axes[0].text(position, -.95, header, transform=axes[0].get_yaxis_transform(), ha="right", va="bottom", fontsize=8, color=MUTED)
    axes[1].set_xlabel("Test accuracy of growingnn minus ROCKET, percentage points\n← ROCKET better          growingnn better →")
    fig.subplots_adjust(hspace=.12)
    save(fig, ROCKET_CHART)


COLUMN_POSITIONS = (1.19, 1.36, 1.55, 1.70, 1.85)  # of the text columns right of the plot, in widths of the plot


# ---------------------------------------------------------------- tables

def millions(number: float) -> str:
    return f"{number / 1e6:.2f}M"


def simulation_table(runs: dict[str, list[FinishedRun]]) -> str:
    """How the searches of every part were set up; epochs and minutes come from the recorded settings."""
    columns = {"MNIST, Fashion-MNIST": ("mnist", "fashion_mnist"), "CIFAR-10": ("cifar10",), "Time series": TIME_SERIES, "CIFAR-100": (CIFAR100,)}
    settings = {name: [runs[dataset][0].settings for dataset in datasets] for name, datasets in columns.items()}
    epochs = {name: {setting["simulationEpochs"] for setting in found} for name, found in settings.items()}
    minutes = {name: sorted({setting["simulationTimeSec"] // 60 for setting in found}) for name, found in settings.items()}
    assert all(len(found) == 1 for found in epochs.values()), "one number of epochs per column"
    rows = [f"| | {' | '.join(columns)} |", "| --- |" + " --- |" * len(columns),
            "| Search algorithm |" + " Monte Carlo 2 |" * len(columns),
            f"| Training of every candidate | {' | '.join(f'{found.pop()} epochs' for found in epochs.values())} |",
            "| Training data for it | 10% of the images | 10% of the images | all series | 10% of the images |",
            "| How the data is picked | CCS | Moderate | stratified random | Moderate |",
            "| Scoring function | validation accuracy | validation accuracy | validation loss: 1 / (loss + 1) | validation accuracy |",
            f"| Time for one search | {' | '.join(' and '.join(map(str, found)) + ' minutes' for found in minutes.values())} |"]
    return "\n".join(rows)


def image_results_table(runs: dict[str, list[FinishedRun]]) -> str:
    rows = ["| Dataset | After 10 epochs | After growing | After the finish | Parameters at the start | Parameters at the end, per seed |",
            "| --- | ---: | ---: | ---: | ---: | --- |"]
    for dataset, name in EASY_IMAGES.items():
        finished = runs[dataset]
        accuracies = " | ".join(f"{mean_result(finished, value):.2f}%" for value in ("test_accuracy_before_growth", "test_accuracy_after_growth", "test_accuracy"))
        rows.append(f"| {name} | {accuracies} | {millions(finished[0].result['starting_parameters'])} "
                    f"| {', '.join(millions(run.result['parameters']) for run in finished)} |")
    return "\n".join(rows)


def cifar100_table(runs: list[FinishedRun]) -> str:
    rows = ["| | After 10 epochs | After growing | After the finish | Parameters at the start | Parameters at the end |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for run in runs:
        accuracies = " | ".join(f"{100 * run.result[value]:.2f}%" for value in ("test_accuracy_before_growth", "test_accuracy_after_growth", "test_accuracy"))
        rows.append(f"| Seed {run.seed} | {accuracies} | {millions(run.result['starting_parameters'])} | {millions(run.result['parameters'])} |")
    return "\n".join(rows)


def series_methods_table(accuracies: dict[str, tuple[float, ...]], rank_table: np.ndarray) -> str:
    """The accuracy of every method on every dataset, ours in green where no method is better, then the means."""
    rows = [f"| Dataset | {' | '.join(SERIES_METHODS)} |", "| --- |" + " ---: |" * len(SERIES_METHODS)]
    for dataset, row in accuracies.items():
        cells = [f"{accuracy:.1f}" for accuracy in row]
        if round(row[-1], 4) == max(round(accuracy, 4) for accuracy in row):
            cells[-1] = f":g[{cells[-1]}]:"
        rows.append(f"| {dataset} | {' | '.join(cells)} |")
    means = np.array(list(accuracies.values())).mean(axis=0)
    rows.append(f"| **Mean accuracy** | {' | '.join(f'**{value:.1f}**' for value in means)} |")
    rows.append(f"| **Mean rank** (1 is best) | {' | '.join(f'**{value:.2f}**' for value in rank_table.mean(axis=0))} |")
    return "\n".join(rows)


def times(ratio: float) -> str:
    """A ratio for people: two digits are enough."""
    return f"{ratio:.0f}" if ratio >= 10 else f"{ratio:.1f}"


def signed(value: float, decimals: int) -> str:
    """A difference with its sign; a difference that rounds to zero has none."""
    return f"{value:+.{decimals}f}" if round(value, decimals) else f"{0:.{decimals}f}"


def finish_run_table(runs: dict[str, list[FinishedRun]], accuracy: str) -> str:
    """One row for every run and a mean for every dataset, in a frame that scrolls. Gains above zero are green."""
    rows = [":scroll-table:", "| Dataset | Seed | End of growing | After the finish | Gain, pp |", "| --- | ---: | ---: | ---: | ---: |"]
    for dataset, finished in runs.items():
        effects = effects_of_the_finish(finished, accuracy)
        average = FinishEffect(mean(effect.before for effect in effects), mean(effect.after for effect in effects))
        for label, effect, bold in (*((run.seed, effect, "") for run, effect in zip(finished, effects)), ("mean", average, "**")):
            gain = signed(effect.gain, 2)
            cells = (IMAGES.get(dataset, dataset), str(label), f"{effect.before:.2f}%", f"{effect.after:.2f}%")
            rows.append("| " + " | ".join(f"{bold}{cell}{bold}" for cell in cells) + f" | {f':g[{gain}]:' if gain[0] == '+' else gain} |")
    return "\n".join(rows)


def size_against(ours: float, theirs: float) -> str:
    """Our number of parameters next to that of a known network, in words."""
    if max(ours, theirs) / min(ours, theirs) < 1.1:
        return "the same size"
    return f"{times(theirs / ours)}× smaller" if ours < theirs else f"{times(ours / theirs)}× larger"


def sizes_table(runs: dict[str, list[FinishedRun]]) -> str:
    rows = ["| Dataset | growingnn | The smallest network that is as good | A larger network with similar accuracy |", "| --- | --- | --- | --- |"]
    for label, dataset, accuracy, parameters in networks_to_compare(runs):
        cells = [f"{name}: {their_accuracy:.2f}%, {millions(size)}. **Ours is {size_against(parameters, size)}**" for name, size, their_accuracy
                 in (smallest_network_as_good(dataset, accuracy), similar_larger_network(dataset, accuracy, parameters))]
        rows.append(f"| {label} | {accuracy:.2f}%, {millions(parameters)} | {' | '.join(cells)} |")
    return "\n".join(rows)


def network_pictures(pictures: dict[str, str], runs: dict[str, list[FinishedRun]]) -> str:
    """The pictures of three networks under each other, each in a frame that scrolls sideways, with a line above it."""
    blocks = []
    for name, picture in pictures.items():
        run = next(run for finished in runs.values() for run in finished if run.name == name)
        size = (f"{millions(run.result['starting_parameters'])} → {millions(run.result['parameters'])} parameters" if run.searches
                else f"{millions(run.result['parameters'])} parameters, it never grew")
        blocks.append(f"**{run.result['dataset']}:** {run.test:.1f}% test accuracy, {size}\n\n"
                      f":wide[![The grown network for {run.result['dataset']}](/assets/experiments/{picture})]:")
    return "\n\n".join(blocks)


def baseline_table(runs: dict[str, list[FinishedRun]]) -> str:
    """The numbers a later version is compared with, and a known result that is still better."""
    rows = ["| Task | Test accuracy | Parameters | Hours per run (search) | Next goal |", "| --- | ---: | ---: | ---: | --- |"]
    for dataset, goal in NEXT_GOALS.items():
        name, parameters, accuracy = known_network(dataset, goal)
        rows.append(f"| {IMAGES[dataset]} {baseline_columns([runs[dataset]])} | {name}: {accuracy:.2f}%, {millions(parameters)} |")
        assert accuracy > mean_result(runs[dataset], "test_accuracy")
    for label, datasets in (("Time series, one variable (12 datasets)", UNIVARIATE), ("Time series, several variables (6)", MULTIVARIATE)):
        rocket = mean(mean_result(runs[dataset], "rocket_test_accuracy") for dataset in datasets)
        rows.append(f"| {label} {baseline_columns([runs[dataset] for dataset in datasets])} | ROCKET: {rocket:.2f}% |")
    return "\n".join(rows)


def baseline_columns(groups: list[list[FinishedRun]]) -> str:
    """Mean accuracy, parameters and hours; every dataset counts the same."""
    accuracy = mean(mean_result(group, "test_accuracy") for group in groups)
    parameters = mean(mean(run.result["parameters"] for run in group) for group in groups)
    hours, share = (mean(mean(getattr(run, value) for run in group) for group in groups) for value in ("hours", "search_share"))
    return f"| {accuracy:.2f}% | {millions(parameters)} | {hours:.1f} ({share:.0%})"


# ---------------------------------------------------------------- the page

def check_setup(runs: dict[str, list[FinishedRun]]) -> None:
    """What the Setup says about the search and the learning rate, against the settings and histories of all runs."""
    for run in (run for finished in runs.values() for run in finished):
        is_image = run.result["dataset"] in IMAGES
        assert run.settings["simulationAlgorithm"].endswith(".montecarlo_alg_2"), run.name
        weights = {"weight_acc": float(is_image), "weight_loss": float(not is_image), "weight_time": 0, "weight_countW": 0}
        assert run.settings["scoreWeights"] == weights, "the score is the accuracy or the loss alone; time and size count nothing"
        assert all([len(scores) for scores in finalists(search)] == [2, 2, 2, 2] for search in run.searches), run.name
        highest = .1 if is_image else .025
        assert run.growth["lr"][0] == highest and run.finish["lr"][0] == highest / 2 and round(run.finish["lr"][-1], 3) == .001
        if len(run.growth["lr"]) >= run.planned_growth_epochs - 1:
            lowest_while_growing = .03 if is_image else .007
            assert abs(run.growth["lr"][-1] - lowest_while_growing) < .005, run.name
        assert not run.finish["action_name"] and run.result["test_accuracy"] == run.finish["test_acc"][-1], run.name
        assert is_image or len(run.finish["lr"]) == 150, "no time series finish stopped early"
    for dataset, examples in (("mnist", 55_000), ("fashion_mnist", 55_000), ("cifar10", 45_000), (CIFAR100, 45_000)):
        assert all(run.settings["simulationSetSize"] == examples // 10 for run in runs[dataset])


def check_effects_of_actions(older: list[FinishedRun], ours: list[FinishedRun]) -> None:
    """What the text says about the jumps after actions in the older setup and in this experiment."""
    assert [run.seed for run in older] == [1, 2] and {run.growth["param_count"][0] for run in older} == {904}
    for run in (*older, *ours):
        assert run.settings["simulationAlgorithm"].endswith(".montecarlo_alg_2"), run.name
    before, after = (mean(getattr(effect, value) for effect in effects_of_actions(older)) for value in ("gain_before", "gain_after"))
    assert after > 3 * before, "the older setup jumps after an action"
    before, after = (mean(getattr(effect, value) for effect in effects_of_actions(ours)) for value in ("gain_before", "gain_after"))
    assert after < before, "this experiment does not"


def check_claims(runs: dict[str, list[FinishedRun]], networks: dict, older: list[FinishedRun]) -> None:
    """Statements of the text that are written by hand; an error when the results do not support one."""
    check_setup(runs)
    check_effects_of_actions(older, runs["cifar10"])
    assert [len(runs[dataset]) for dataset in IMAGES] == [3, 3, 3, 2]
    assert {dataset for dataset in TIME_SERIES if len(runs[dataset]) == 9} == {"RacketSports", "UWaveGestureLibrary"}
    for dataset in IMAGES:  # every phase adds accuracy on average
        assert (mean_result(runs[dataset], "test_accuracy_before_growth") < mean_result(runs[dataset], "test_accuracy_after_growth")
                < mean_result(runs[dataset], "test_accuracy"))
    assert {len(run.growth["lr"]) < run.planned_growth_epochs - 1 for run in runs["mnist"][1:]} == {True}, "MNIST seeds 2 and 3 ended early"
    dip = runs["fashion_mnist"][0].finish["val_acc"]
    assert dip[15] < .71 and dip[14] > .93 and dip[16] > .93, "Fashion-MNIST seed 1 drops for one epoch of the finish"

    changes = changes_after_actions([run for dataset in EASY_IMAGES for run in runs[dataset]])
    assert max(changes, key=lambda name: len(changes[name])) == "WidenConv"
    assert max(changes, key=lambda name: mean(change[1] for change in changes[name])) == "AddSeqConvLayer"

    seed_1, seed_2 = runs[CIFAR100]
    assert convolutions_per_stage(networks["layers"][seed_2.name])[1:] == [CONVOLUTIONS_PER_STAGE_AT_START] * 2
    assert min(convolutions_per_stage(networks["layers"][seed_1.name])) > CONVOLUTIONS_PER_STAGE_AT_START, "seed 1 grew in every stage"
    assert seed_1.test > seed_2.test
    for run in runs[CIFAR100]:
        differences = best_finalist_against_the_network(run)
        assert min(differences[:18]) >= 0 > max(differences[18:]), "from search 18 on even the best candidate is below the network"
    large = max(runs["cifar10"], key=lambda run: run.result["parameters"])
    assert large.seed == 2 and large.test < runs["cifar10"][2].test, "the largest CIFAR-10 network is not the best one"
    assert Counter(large.growth["action_name"])["WidenConv"] == 11 and len(large.growth["action_name"]) == 14

    losses = losses_when_an_action_is_applied(runs)
    assert sum(loss > 1 for loss in losses.values()) == 4
    assert len(first_seeds_that_grew(runs)) == 12 and {run.seed for run in first_seeds_that_grew(runs)} == {1}
    assert sum(finish_gain(finished) > 0 for finished in runs.values()) == 19
    for finished in runs.values():
        test, training = effects_of_the_finish(finished, "test_acc"), effects_of_the_finish(finished, "train_acc")
        assert [100 * run.result["test_accuracy_after_growth"] for run in finished] == [effect.before for effect in test]
        assert mean(effect.gain for effect in training) >= 0, "the finish never lowers the mean training accuracy"
        assert finish_gain(finished) > 0 or not is_clear([effect.gain for effect in test]), "no dataset is clearly worse after the finish"
    gains = [finish_gain(runs[dataset]) for dataset in IMAGES]
    assert gains == sorted(gains), "on images the finish adds more the harder the task is"
    assert mean(run.finish["seconds"] for dataset in TIME_SERIES for run in runs[dataset]) < 60
    assert all(run.growth["val_acc"][-1] == 1 for dataset in TIME_SERIES for run in runs[dataset] if not run.searches)

    rank_table = ranks_per_dataset(accuracy_of_every_method(runs))
    mean_ranks = dict(zip(SERIES_METHODS, rank_table.mean(axis=0)))
    difference = critical_difference(*rank_table.shape)
    assert friedman_p_value(rank_table) < .05
    clear = {pair for pair in combinations(SERIES_METHODS, 2) if abs(mean_ranks[pair[0]] - mean_ranks[pair[1]]) > difference}
    assert clear == {("Encoder", "ROCKET")}, "the only clear difference"
    assert sorted(mean_ranks, key=mean_ranks.get)[:2] == ["ROCKET", "growingnn"]
    assert mean_ranks["FCN"] - mean_ranks["growingnn"] < .1, "growingnn and FCN are level"
    for _, dataset, accuracy, parameters in networks_to_compare(runs):
        assert smallest_network_as_good(dataset, accuracy)[1] < parameters, "on every dataset a smaller network is about as good"
        better = [name for name, size, theirs in KNOWN_NETWORKS[dataset] if size < parameters and theirs > accuracy]
        assert dataset == "mnist" or {"ResNet-20", "DenseNet-BC"} & set(better), "and on all but MNIST one is better"

    never_grew = {dataset: sum(not run.searches for run in runs[dataset]) for dataset in STOPPED_BEFORE_GROWING}
    assert never_grew == STOPPED_BEFORE_GROWING, never_grew
    assert min(differences_to_rocket(runs["NATOPS"])) > 0
    assert mean(mean(differences_to_rocket(runs[dataset])) for dataset in MULTIVARIATE if dataset != "NATOPS") < -1, "NATOPS makes the two equal"
    drawn = {name.split("_seed")[0] for name in networks["pictures"]}
    assert all(mean(differences_to_rocket(runs[dataset])) > 0 for dataset in drawn)
    assert [dataset for dataset in drawn if is_clear(differences_to_rocket(runs[dataset]))] == ["Strawberry"]
    assert not next(run for run in runs["ToeSegmentation2"] if run.name in networks["pictures"]).searches


STOPPED_BEFORE_GROWING = {"Coffee": 10, "GunPoint": 10, "Plane": 10, "DiatomSizeReduction": 9, "ToeSegmentation2": 9}
# 1 - "Default rate" of Earthquakes in the summary table of the UCR archive (DataSummary.csv).
EARTHQUAKES_LARGEST_CLASS = 74.82
SEARCHED_RUN = "Strawberry_seed3"  # the run whose searches are drawn; its network is drawn too


def means_without(accuracies: dict[str, tuple[float, ...]], left_out: str) -> dict[str, float]:
    """The mean accuracy of every method when one dataset is not counted."""
    kept = [row for dataset, row in accuracies.items() if dataset != left_out]
    return dict(zip(SERIES_METHODS, np.array(kept).mean(axis=0)))


def report(runs: dict[str, list[FinishedRun]], networks: dict, older: list[FinishedRun]) -> str:
    cifar10, (seed_1, seed_2) = runs["cifar10"], runs[CIFAR100]
    older_effects, our_effects = effects_of_actions(older), effects_of_actions(cifar10)
    older_early = mean(effect.gain_after for effect in older_effects if effect.accuracy < 60)
    older_late = mean(effect.gain_after for effect in older_effects if effect.accuracy > 80)
    every_run = [run for finished in runs.values() for run in finished]
    series_runs = [run for dataset in TIME_SERIES for run in runs[dataset]]
    searches = [search for run in every_run for search in run.searches]
    series_searches = [search for run in series_runs for search in run.searches]
    changes = changes_after_actions([run for dataset in EASY_IMAGES for run in runs[dataset]])
    widened, added = changes["WidenConv"], changes["AddSeqConvLayer"]
    actions = sum(map(len, changes.values()))
    early = sum(action == "AddSeqConvLayer" and generation < 3 for dataset in EASY_IMAGES for run in runs[dataset]
                for generation, action in zip(run.growth["action_generation"], run.growth["action_name"]))
    losses = losses_when_an_action_is_applied(runs)

    averages = {dataset: mean(differences_to_rocket(runs[dataset])) for dataset in TIME_SERIES}
    clear = [dataset for dataset in TIME_SERIES if is_clear(differences_to_rocket(runs[dataset]))]
    better, worse = ([dataset for dataset in clear if (averages[dataset] > 0) == wins] for wins in (True, False))
    group_means = {(group, value): mean(mean_result(runs[dataset], value) for dataset in group)
                   for group in (UNIVARIATE, MULTIVARIATE) for value in ("test_accuracy", "rocket_test_accuracy")}
    learned_by_heart = sum(run.finish["val_acc"][-1] == 1 for run in series_runs)  # the finish "validates" on its training series
    accuracies = accuracy_of_every_method(runs)
    rank_table = ranks_per_dataset(accuracies)
    without_diatom = means_without(accuracies, "DiatomSizeReduction")
    against_fcn = [row[-1] - row[SERIES_METHODS.index("FCN")] for row in accuracies.values()]
    never_grew = sum(not run.searches for run in series_runs)
    finish_effects = {dataset: effects_of_the_finish(finished, "test_acc") for dataset, finished in runs.items()}
    test_gains = [effect.gain for effects in finish_effects.values() for effect in effects]
    rose, fell = sum(gain > 0 for gain in test_gains), sum(gain < 0 for gain in test_gains)
    clearly_better = sum(is_clear([effect.gain for effect in effects]) for effects in finish_effects.values())  # none is clearly worse
    fell_on_average = [dataset for dataset, finished in runs.items() if finish_gain(finished) < 0]
    gain_never_grew, gain_grew = (mean(effect.gain for run, effect in zip(series_runs, effects_of_the_finish(series_runs, "test_acc"))
                                       if bool(run.searches) == grew) for grew in (False, True))
    closer_together = sum(np.std([effect.after for effect in effects]) < np.std([effect.before for effect in effects])
                          for effects in finish_effects.values())
    finish_minutes = [mean(run.finish["seconds"] for run in runs[dataset]) / 60 for dataset in IMAGES]
    series_parameters = mean(mean(run.result["parameters"] for run in runs[dataset]) for dataset in UNIVARIATE)
    alike = sum(map(measured_all_candidates_alike, searches))
    leaders = mean(map(leader_was_chosen, series_searches))
    score_range = mean(max(candidate["score"] for candidate in search["candidates"]) - min(candidate["score"] for candidate in search["candidates"])
                       for search in series_searches)

    sizes = {label: parameters for label, _, _, parameters in networks_to_compare(runs)}
    added_convolutions = {run.seed: [count - CONVOLUTIONS_PER_STAGE_AT_START for count in convolutions_per_stage(networks["layers"][run.name])]
                          for run in (seed_1, seed_2)}
    large, small = cifar10[1], cifar10[2]
    two_largest = sum(sorted(layer["parameters"] for layer in networks["layers"][large.name].values())[-2:])
    widening = [share_added_by_widening(run) for run in cifar10]
    drawn = [int(name.split("_seed")[1]) for name in networks["pictures"]]
    resnet = "[ResNet-20 has 0.27M and ResNet-110 has 1.7M parameters](https://arxiv.org/abs/1512.03385)"
    return f"""# Experiment 020: how good are the networks we grow, from MNIST to CIFAR-100?

## Context

This experiment does two things:

- **It measures how good growingnn is today.** The growing algorithm is not changed. It runs at full length on {len(PART_OF)} datasets, from easy to hard: small images, time series and CIFAR-100. The Summary says what works, what stands out and what to improve, with numbers that later versions can be compared with.
- **It tests one addition after the growing: the finish.** The learning rate schedule is reset, and the grown network trains on with a structure that no longer changes.

> [!IMPORTANT] **These runs started too big, and their generations were too short, to show what growing does.** The idea of growingnn is to grow a small network into a big one. On CIFAR-10 our start network already had {millions(cifar10[0].result['starting_parameters'])} parameters, about as many as ResNet-20. It reached {mean_result(cifar10, 'test_accuracy_before_growth'):.1f}% test accuracy in the first 10 epochs, before anything had grown; the final networks reach {mean_result(cifar10, 'test_accuracy'):.1f}%. In {never_grew} of {len(series_runs)} time series runs the start network reached the target alone and never grew. The final accuracies in this report hold, but they say little about what growing adds. **The next experiments must start with a small network, and train every generation until the accuracy levels off** (Figure 5).

## Setup

Every run has two phases:

1. **Growing.** After every generation the search picks one action that makes the network bigger.
2. **The finish.** Training continues from the structure and the weights the network has after the last generation. The network no longer grows, and the learning rate schedule is reset (Table 1). Nothing else changes, except on time series.

> [!NOTE] **On time series the finish also trains on the validation series.** While the network grows, a third of the training series is kept for validation; the finish adds it to the training data. So this phase has no validation set, and its gain comes from longer training and more data together. The test series were never trained on or used for a choice, so the test accuracies hold.

| | Part 1: easy images | Part 2: time series | Part 3: hard images |
| --- | --- | --- | --- |
| Datasets | MNIST, Fashion-MNIST, CIFAR-10 | 12 with one variable (UCR archive), 6 with several (UEA archive) | CIFAR-100 |
| Why these | tasks we know: does everything work at full length? | very little data, next to a method that is hard to beat | 100 classes, and twice as many generations as CIFAR-10 |
| Training examples | 55,000, 55,000 and 45,000 | {min(run.result['training_series'] for run in series_runs)} to {max(run.result['training_series'] for run in series_runs)} | 45,000 |
| Parameters at the start | {', '.join(millions(runs[dataset][0].result['starting_parameters']) for dataset in ('mnist', 'fashion_mnist'))} and {millions(cifar10[0].result['starting_parameters'])} | {millions(min(run.result['starting_parameters'] for run in series_runs))} to {millions(max(run.result['starting_parameters'] for run in series_runs))} | {millions(seed_1.result['starting_parameters'])} |
| Growing | up to 6, 10 and 15 generations of 10 epochs | up to 6 generations of 15 epochs | 30 generations of 10 epochs |
| Growing ends early at | 99.5%, 95% and 93% validation accuracy | 100% | 90% (never reached) |
| Learning rate while growing | 0.1 → about 0.03 | 0.025 → about 0.007 | 0.1 → about 0.03 |
| Finish | 30, 60 and 100 epochs | 150 epochs | 100 epochs |
| Learning rate in the finish | 0.05 → 0.001 | 0.0125 → 0.001 | 0.05 → 0.001 |
| Seeds | 3 | 10 | 2 |

> [!CAPTION] Table 1. The three parts. Every start network is a residual network with two convolutions in each of its two or three stages. All accuracies are test accuracies after the last epoch, unless a figure says otherwise. {len(series_runs)} of 180 time series runs finished. Tiny ImageNet and ImageNet were planned for Part 3 but have no results.

**How the simulation was set up**

{simulation_table(runs)}

> [!CAPTION] Table 2. The simulation: how the search tests an action before one is chosen. Every dataset has one fixed setting, taken from earlier experiments. The score does not count the size of the network. A search takes longer than its time when it has not measured every candidate once by then.

## Part 1: easy images

**What we check: how accurate are the grown networks?**

![MNIST: training accuracy, validation accuracy and parameters](/assets/experiments/{IMAGE_HISTORY_CHARTS['mnist']})

> [!CAPTION] Figure 1. MNIST, one color per seed. A gray line is the end of a generation (10 epochs), where an action is applied; the shaded part is the finish. Seeds 2 and 3 reached their target early, so their lines have a gap. The legend gives the final test accuracy and the number of parameters. Low values are cut off.

![Fashion-MNIST: training accuracy, validation accuracy and parameters](/assets/experiments/{IMAGE_HISTORY_CHARTS['fashion_mnist']})

> [!CAPTION] Figure 2. Fashion-MNIST, drawn like Figure 1. The deep drop of seed 1 in the finish lasted one epoch.

![CIFAR-10: training accuracy, validation accuracy and parameters](/assets/experiments/{IMAGE_HISTORY_CHARTS['cifar10']})

> [!CAPTION] Figure 3. CIFAR-10, drawn like Figure 1.

{image_results_table(runs)}

> [!CAPTION] Table 3. Mean test accuracy of three seeds, and the size of the networks.

**Answer: good, at the level of a small standard network.** Accuracy rises while the network grows and again in the finish. For comparison: {resnet}. [They reach](https://arxiv.org/abs/1708.04896) {RESNET_20['fashion_mnist']:.2f}% and {RESNET_110['fashion_mnist']:.2f}% on Fashion-MNIST, {RESNET_20['cifar10']:.2f}% and {RESNET_110['cifar10']:.2f}% on CIFAR-10.

**What we check: which actions did the search choose, and what followed?**

![Change of training and validation accuracy after every type of action](/assets/experiments/{ACTIONS_CHART})

> [!CAPTION] Figure 4. All {actions} actions of the nine runs. Bars are means, dots are single actions. The change is measured from the end of the generation that chose the action to the end of the next one.

**Answer: mostly widening and new convolutions, and nothing broke.** Widening a layer was chosen most ({len(widened)} of {actions}). New sequential convolutions were followed by the largest gain, {mean(change[1] for change in added):+.1f} pp validation accuracy against {mean(change[1] for change in widened):+.1f} pp for widening, but {early} of the {len(added)} were chosen in the first three generations, when every action is followed by a larger gain. Over the whole experiment, {sum(loss == 0 for loss in losses.values())} of {len(losses)} actions left the validation accuracy exactly as it was at the moment they were applied, and 4 cost more than 1 pp.

**What we check: does training speed up after an action?**

![CIFAR-10 accuracy per epoch in the older setup and in this experiment](/assets/experiments/{JUMPS_CHART})

> [!CAPTION] Figure 5. CIFAR-10 while the network grows: training accuracy (solid) and validation accuracy (dotted), one color per seed. Top: two runs of our older setup. Bottom: this experiment. Gray lines are the ends of the generations, where an action is applied; the numbers above count the generations. Growing code, search algorithm and training recipe are the same. Besides the start network and the generations, only the length of a search (25 against 20 minutes) and the way its images are picked differ.

**Answer: not here, because the start network was too big and the generations were too short.** In [Experiment 013](/experiments/experiment-013-monte-carlo-2) every action was followed by a visible jump, and the older setup still shows this today: the training accuracy rose by {mean(effect.gain_before for effect in older_effects):.1f} pp in the five epochs before an action and by {mean(effect.gain_after for effect in older_effects):.1f} pp in the five after it. In this experiment it was {mean(effect.gain_before for effect in our_effects):.1f} pp before and {mean(effect.gain_after for effect in our_effects):.1f} pp after. So the algorithm did not get worse; the setup hides what it does:

- **The start network was too big.** It had {mean(map(accuracy_before_the_first_action, cifar10)):.0f}% training accuracy before the first action, against {accuracy_before_the_first_action(older[0]):.0f}% and {accuracy_before_the_first_action(older[1]):.0f}% in the older setup. The less there is left to learn, the less an action can add: in the older setup an action brought {older_early:.1f} pp while the accuracy was below 60%, but only {older_late:.1f} pp above 80%.
- **The actions were small for the network.** A typical action made it {median(effect.growth for effect in our_effects):.1f} times larger, against {median(effect.growth for effect in older_effects):.1f} times in the older setup.
- **The generations were too short.** After 10 epochs the network was still improving by itself, so the effect of an action is lost in that improvement. After 30 epochs the curve is almost flat, and a jump stands out.

The start size and the generation length changed together, so we do not know how much each one did. A small start also has a price: the older runs ended growing at {100 * older[0].growth['val_acc'][-1]:.0f}% and {100 * older[1].growth['val_acc'][-1]:.0f}% validation accuracy, ours at {100 * min(run.growth['val_acc'][-1] for run in cifar10):.0f} to {100 * max(run.growth['val_acc'][-1] for run in cifar10):.0f}%.

## Part 2: time series

**What we check: how do the networks learn, and what do they look like?**

![Training and validation accuracy on time series](/assets/experiments/{SERIES_HISTORY_CHART})

> [!CAPTION] Figure 6. Seed 1 of the 12 datasets where that run got at least one action. Gray lines are the ends of the generations (15 epochs), the shaded part is the finish, which has no validation data. Values below 40% are cut off.

**The data.** A series goes into the network like an image of height 1: one channel per variable, as wide as the series is long, normalized with the mean and deviation of the training series. We use the official training and test series of the archives. In every epoch the network sees about 512 series, each changed at random: scaled, and (except for the three spectra Coffee, OliveOil and Strawberry) stretched or squeezed in a short window.

{network_pictures(networks["pictures"], runs)}

> [!CAPTION] Figure 7. The most accurate of our ten networks on three datasets where growingnn is on average better than ROCKET (seeds {drawn[0]}, {drawn[1]} and {drawn[2]}), from input to output; scroll a picture sideways to see all of it. Gray: layer of the start network. Orange: start layer that was widened. Blue: layer added while growing. "weight (32, 1, 1, 7)" is a convolution with 32 output channels, 1 input channel and a 1 × 7 kernel, so it reads 7 time steps.

**Answer: small networks already learn these datasets completely.** {learned_by_heart} of {len(series_runs)} final networks classify every training series correctly, so a bigger network has little left to learn. Growing stops when all held-out series are right, and on five datasets that happened before the first action in {sum(STOPPED_BEFORE_GROWING.values())} of 50 runs. ToeSegmentation2 is one of them, so its best network is simply the start network.

**What we check: how does growingnn compare with other known methods?**

{series_methods_table(accuracies, rank_table)}

> [!CAPTION] Table 4. Test accuracy in percent on the 12 datasets with one variable. Green: no method is better than growingnn. growingnn and ROCKET are our runs; FCN, ResNet and Encoder are published means of ten runs on the same series ([paper](https://arxiv.org/abs/1809.04356), [results](https://github.com/hfawaz/dl-4-tsc)).

![Critical difference diagram of five methods](/assets/experiments/{CRITICAL_DIFFERENCE_CHART})

> [!CAPTION] Figure 8. Critical difference diagram: every method at its mean rank from Table 4, the best on the left. A thick bar joins methods that do not differ clearly (Nemenyi test, 5% level). The Friedman test says that the methods are not all equal (p = {friedman_p_value(rank_table):.3f}).

**Answer: behind ROCKET, and level with the known neural networks.** Our mean accuracy is higher than that of FCN and ResNet mostly because both fail on DiatomSizeReduction. Without that dataset it is {without_diatom['growingnn']:.1f}% against {without_diatom['ResNet']:.1f}% for ResNet, and FCN is better than growingnn on {sum(value < -1e-4 for value in against_fcn)} datasets and worse on {sum(value > 1e-4 for value in against_fcn)}. The only clear difference in the diagram is ROCKET against the Encoder. Our highest score on Earthquakes means little: always guessing the larger class already gives [{EARTHQUAKES_LARGEST_CLASS:.1f}%](https://www.cs.ucr.edu/~eamonn/time_series_data_2018/).

![Difference to ROCKET on 18 time series datasets](/assets/experiments/{ROCKET_CHART})

> [!CAPTION] Figure 9. All 18 datasets: test accuracy of growingnn minus that of ROCKET, which trains a linear classifier on 10,000 random convolutions. Small dots are seeds, large dots are means. Gray: the seeds do not decide who is better (95% confidence interval).

**Answer: ROCKET is still ahead.** growingnn is clearly better on {len(better)} datasets ({', '.join(better)}) and clearly worse on {len(worse)}. The largest win is NATOPS, where all ten seeds beat ROCKET, by {averages['NATOPS']:.1f} pp on average. That one dataset is why the two are equal on the six with several variables ({group_means[MULTIVARIATE, 'test_accuracy']:.1f}% and {group_means[MULTIVARIATE, 'rocket_test_accuracy']:.1f}%).

**What we check: how does the simulation choose?**

![Every action the search tried in one run](/assets/experiments/{SEARCH_CHART})

> [!CAPTION] Figure 10. The five searches of one run ({SEARCHED_RUN.split('_')[0]}, seed {SEARCHED_RUN[-1]}, the network in Figure 7). Every dot is one action the search tried, further right is better. The best four (blue and green) are measured twice more, and the winner of these new measurements is chosen, so it is not always the dot furthest right.

**Answer: it sorts out bad actions, but it does not focus.** A tree search should spend its time on the promising actions. Here every action gets the same: in {alike} of all {len(searches)} searches no candidate was measured more than once more often than another. The likely reason is the exploration weight (1.0), which is large next to scores that differ by only {score_range:.2f} between the best and the worst. The last step is close to a draw: the leader of the search was chosen in {leaders:.0%} of the time series searches, and a blind pick from four would give 25%.

## Part 3: hard images

**What we check: how accurate are the networks after 30 generations?**

![CIFAR-100: training accuracy, validation accuracy and parameters](/assets/experiments/{IMAGE_HISTORY_CHARTS[CIFAR100]})

> [!CAPTION] Figure 11. CIFAR-100, drawn like Figure 1.

{cifar100_table(runs[CIFAR100])}

> [!CAPTION] Table 5. Test accuracy and size of both CIFAR-100 networks.

For comparison: {resnet}, and they reach {RESNET_20[CIFAR100]:.2f}% and {RESNET_110[CIFAR100]:.2f}%.

**Answer: good, but it depends on where the network grows.** Seed 1 put {added_convolutions[1][1] + added_convolutions[1][2]} of its {sum(added_convolutions[1])} new convolutions into the later parts of the network, which have more channels and work on smaller images, and came close to ResNet-110. Seed 2 put all {sum(added_convolutions[2])} into the first part and ended {seed_1.test - seed_2.test:.0f} pp lower. These are only two seeds, so this is a likely reason, not a proven one.

## How good is the finish?

**What we check: how much better is a network after the finish than at the end of growing?** The end of growing is the last epoch of the last generation. In the finish the network only trains and no longer grows. Every row is one run.

**Training accuracy**

{finish_run_table(runs, "train_acc")}

> [!CAPTION] Table 6. Training accuracy of all {len(every_run)} runs, with the mean of every dataset; scroll inside the table to see them all. Green: higher after the finish. It is measured while the network trains, on images and series that are changed at random, so it can be lower than the test accuracy. On time series the finish also trains on the validation series.

**Test accuracy**

{finish_run_table(runs, "test_acc")}

> [!CAPTION] Table 7. Test accuracy of the same runs, laid out like Table 6. Small test sets move in large steps: one of the {runs['Coffee'][0].result['test_series']} test series of Coffee is {100 / runs['Coffee'][0].result['test_series']:.1f} pp.

![Mean gain of the finish on every dataset](/assets/experiments/{FINISH_CHART})

> [!CAPTION] Figure 12. The mean gain from the finish on every dataset, from Tables 6 and 7. Blue: clearly better after the finish. Gray: the seeds do not decide (95% confidence interval; CIFAR-100 has only two seeds, so there even a large gain can stay gray).

**Answer: good. It improves most networks, makes no dataset clearly worse, and costs little.** The test accuracy rose in {rose} of {len(every_run)} runs, stayed the same in {len(every_run) - rose - fell} and fell in {fell}. The mean rose on 19 of {len(PART_OF)} datasets, clearly so on {clearly_better}.

- **On images it adds more the harder the task is:** {', '.join(f"{signed(finish_gain(runs[dataset]), 2)} pp on {name}" for dataset, name in IMAGES.items())}. On CIFAR-10 it takes {mean(run.finish['seconds'] for run in cifar10) / 60:.0f} minutes of a run of {mean(run.hours for run in cifar10):.1f} hours.
- **On time series the largest gains are partly a repair.** In {never_grew} runs growing stopped before the first action, half of them after {median(len(run.growth['train_acc']) for run in series_runs if not run.searches):.0f} epochs or fewer, so these networks had hardly been trained. The finish added {gain_never_grew:.1f} pp there, against {gain_grew:.1f} pp in the {len(series_runs) - never_grew} runs that grew. A part of both gains comes from the validation series it also trains on.
- **It makes the result depend less on the seed.** On {closer_together} of {len(PART_OF)} datasets the seeds are closer together after the finish.
- **More training accuracy does not always help.** On {', '.join(fell_on_average[:-1])} and {fell_on_average[-1]} the training accuracy did not fall, but the mean test accuracy did, by {min(-finish_gain(runs[dataset]) for dataset in fell_on_average):.1f} to {max(-finish_gain(runs[dataset]) for dataset in fell_on_average):.1f} pp. The seeds do not decide whether these drops are real.

We did not compare the finish with growing for as many epochs more, or with training on without resetting the learning rate.

## How small are the networks?

**What we check: do known networks need more parameters for the same accuracy?**

![Accuracy and parameters of our networks and of known networks](/assets/experiments/{SIZES_CHART})

> [!CAPTION] Figure 13. Test accuracy and parameters of our final networks (blue, one dot per seed) and of known networks (gray). Further left is smaller, further up is more accurate. The gray results are published ones, from networks that were trained differently.

**Answer: the large ones do, but the best small ones do not.** On CIFAR-10 our networks are as accurate as ResNet-50 with {times(known_network('cifar10', 'ResNet-50')[1] / sizes['CIFAR-10'])} times fewer parameters. But ResNet-20 is only {mean_result(cifar10, 'test_accuracy') - RESNET_20['cifar10']:.1f} pp less accurate, and it is {times(sizes['CIFAR-10'] / known_network('cifar10', 'ResNet-20')[1])} times smaller than ours.

> [!NOTE] **Where we should aim: LeNet-5, ResNet-20 and DenseNet-BC.** On Fashion-MNIST, CIFAR-10 and CIFAR-100, ResNet-20 or DenseNet-BC is both smaller and more accurate than our networks are on average. On MNIST, LeNet-5 is smaller, but {mean_result(runs['mnist'], 'test_accuracy') - known_network('mnist', 'LeNet-5')[2]:.1f} pp less accurate.

{sizes_table(runs)}

> [!CAPTION] Table 8. Our networks (means of the seeds, both seeds for CIFAR-100) next to two known networks each. "As good" means at most 1 pp less accurate, "similar" at most 1 pp apart. ResNet-18 was used without its last stage. Sources of all known networks: [CapsNet and its CNN](https://arxiv.org/abs/1710.09829), [LeNet-5](http://yann.lecun.com/exdb/mnist/), [Fashion-MNIST list](https://github.com/zalandoresearch/fashion-mnist), [ResNet-20, ResNet-110 and WRN-28-10](https://arxiv.org/abs/1708.04896), [DenseNet-BC](https://arxiv.org/abs/1608.06993), [ResNet-1001](https://arxiv.org/abs/1605.07146), [VGG-16 on CIFAR-10](https://arxiv.org/abs/1608.08710), [ResNet-50 and ResNet-101 on CIFAR-10](https://github.com/kuangliu/pytorch-cifar), [CIFAR-100 list](https://github.com/weiaicunzai/pytorch-cifar100).

On the 12 time series datasets with one variable our networks have {millions(series_parameters)} parameters on average: {times(SERIES_NETWORK_PARAMETERS['Encoder'] / series_parameters)} times fewer than the Encoder, about as many as ResNet ({millions(SERIES_NETWORK_PARAMETERS['ResNet'])}) and {times(series_parameters / SERIES_NETWORK_PARAMETERS['FCN'])} times more than FCN.

**Why did CIFAR-10 grow so large?** Because the score counts only accuracy, a big action costs the search nothing. Widening a layer brought {min(widening):.0%} to {max(widening):.0%} of all new parameters. In seed 2 it was chosen 11 times out of 14, and two layers with 7 × 7 kernels now hold {two_largest / large.result['parameters']:.0%} of its {millions(large.result['parameters'])} parameters. That did not pay off: seed 3 reached {small.test:.1f}% with {millions(small.result['parameters'])}, seed 2 {large.test:.1f}%.

## Summary: the state of growingnn today

{baseline_table(runs)}

> [!CAPTION] Table 9. The numbers to beat: means over the seeds and datasets of this version, with a known result that is still better.

**What works**

- The same algorithm grows good networks for images and for time series. With one variable they are level with FCN and ResNet, networks that people designed.
- Actions do not disturb what the network has learned: {sum(loss == 0 for loss in losses.values()) / len(losses):.0%} of them changed nothing at the moment they were applied.
- The finish is worth keeping: more accuracy on 19 of {len(PART_OF)} datasets, for {min(finish_minutes):.0f} to {max(finish_minutes):.0f} minutes of training on images and less than one on time series.

**What stands out**

- Our networks are much smaller than large networks with a similar accuracy: {times(known_network('mnist', 'CNN of the CapsNet paper')[1] / sizes['MNIST'])} times smaller than the CNN of the CapsNet paper on MNIST and {times(known_network('cifar10', 'ResNet-50')[1] / sizes['CIFAR-10'])} times smaller than ResNet-50 on CIFAR-10. But the best small networks are smaller still: on CIFAR-10, ResNet-20 has {times(sizes['CIFAR-10'] / known_network('cifar10', 'ResNet-20')[1])} times fewer parameters than ours.
- On NATOPS every seed beats ROCKET, by {averages['NATOPS']:.1f} pp on average.

**What to improve**

- **Start small, and give every generation time.** This comes first: as long as the start network learns most of the task alone, it is hard to see whether any other change makes growing better.
- **The search does not focus.** It measures good and bad actions equally often. A smaller exploration weight could help.
- **The search ignores size.** ResNet-20 and DenseNet-BC show that much smaller networks can be as good or better; that is where we should aim. The score should count parameters.
- **The search can get stuck in one part of the network,** as in the weaker CIFAR-100 seed.
- **Late searches on CIFAR-100 test too roughly.** From generation 18 on, even the best candidate came out of its short test training worse than the network it was copied from.
- **The search takes {mean(run.search_share for run in cifar10):.0%} of the time** on CIFAR-10 and CIFAR-100.
- **Time series:** ROCKET is ahead ({group_means[UNIVARIATE, 'rocket_test_accuracy']:.1f}% against {group_means[UNIVARIATE, 'test_accuracy']:.1f}% with one variable), and in {never_grew} of {len(series_runs)} runs the network never grew, because all held-out series were already right.
- **Not measured yet:** the same networks trained for the same time without growing.
"""


# ---------------------------------------------------------------- the snapshot

def snapshot_of(run: FinishedRun, networks: dict) -> dict:
    """What the report uses of one run, with the histories that its charts draw."""
    kept = {**run.result, "test_accuracy_per_generation": run.growth["test_acc"], "training_accuracy_after_growth": run.growth["train_acc"][-1], "growth_epochs": len(run.growth["val_acc"]),
            "accuracy_on_training_or_validation_at_the_end": run.finish["val_acc"][-1], "search_share_of_time": round(run.search_share, 4),
            "searches": [{"candidates": len(search["candidates"]), "seconds": round(search["durationSec"]),
                          "fewest_and_most_measurements": [min(measurements_per_candidate(search)), max(measurements_per_candidate(search))],
                          "leader_was_chosen": leader_was_chosen(search)} for search in run.searches]}
    is_image = run.result["dataset"] in IMAGES
    if is_image or run.seed == 1:  # seed 1 is drawn for the time series; their finish has no validation data
        kept["training_accuracy_per_epoch"] = {"growth": run.growth["train_acc"], "finish": run.finish["train_acc"]}
        kept["validation_accuracy_per_epoch"] = {"growth": run.growth["val_acc"], **({"finish": run.finish["val_acc"]} if is_image else {})}
    if is_image:
        kept["parameters_per_epoch"] = run.growth["param_count"]
        kept["best_candidate_minus_network_pp"] = [round(value, 3) for value in best_finalist_against_the_network(run)]
        kept["convolutions_per_stage"] = convolutions_per_stage(networks["layers"][run.name])
    if run.name == SEARCHED_RUN:
        kept["candidates_of_every_search"] = [[{key: candidate.get(key) for key in ("action", "score", "finalistScores", "chosen")}
                                               for candidate in search["candidates"]] for search in run.searches]
    return kept


def draw_charts(runs: dict[str, list[FinishedRun]], older: list[FinishedRun]) -> None:
    for dataset in IMAGES:
        chart_image_history(dataset, runs[dataset])
    chart_action_types(changes_after_actions([run for dataset in EASY_IMAGES for run in runs[dataset]]))
    chart_older_setup_and_this_one(older, runs["cifar10"])
    chart_time_series_history(first_seeds_that_grew(runs))
    chart_critical_difference(ranks_per_dataset(accuracy_of_every_method(runs)))
    chart_against_rocket(runs)
    chart_searches_of_one_run(next(run for finished in runs.values() for run in finished if run.name == SEARCHED_RUN))
    chart_finish_gains(runs)
    chart_accuracy_and_size(runs)


def main() -> None:
    runs, networks, older = read_all_runs(), read_json(NETWORKS), read_older_setup_runs()
    check_claims(runs, networks, older)
    draw_charts(runs, older)
    REPORT.write_text(report(runs, networks, older), encoding="utf-8")
    rank_table = ranks_per_dataset(accuracy_of_every_method(runs))
    changes = changes_after_actions([run for dataset in EASY_IMAGES for run in runs[dataset]])
    SNAPSHOT.write_text(json.dumps({
        "scripts": ["experiments/exp025_1_images.py", "experiments/exp025_2_time_series.py", "experiments/exp025_3_hard_images.py"],
        "results": RUNS.relative_to(ROOT).as_posix(),
        "not_finished": ["RacketSports_seed10", "UWaveGestureLibrary_seed10", "tiny_imagenet", "imagenet"],
        "published": {"source": "arXiv 1708.04896, Table 1, with random erasing", "resnet_20": RESNET_20, "resnet_110": RESNET_110},
        "published_time_series": {"source": "github.com/hfawaz/dl-4-tsc, results/results-uea.csv, means of ten runs", "methods": PUBLISHED_METHODS,
                                  "accuracy": PUBLISHED_SERIES_RESULTS, "parameters": SERIES_NETWORK_PARAMETERS},
        "friedman_nemenyi": {"methods": SERIES_METHODS, "mean_ranks": [round(float(value), 4) for value in rank_table.mean(axis=0)],
                             "friedman_p": friedman_p_value(rank_table), "critical_difference": critical_difference(*rank_table.shape)},
        "known_networks": KNOWN_NETWORKS, "next_goals": NEXT_GOALS,
        "accuracy_changes_after_actions_on_easy_images_pp": {name: [[round(value, 3) for value in change] for change in found] for name, found in changes.items()},
        "older_setup": {"results": OLDER_SETUP_RUNS.relative_to(ROOT).as_posix(), "code": (OLDER_SETUP_RUNS.parent / "code_version.txt").read_text(encoding="utf-8").split()[-1],
                        "runs": {run.name: {"epochs_per_generation": run.epochs_per_generation, "training_accuracy_per_epoch": run.growth["train_acc"],
                                            "validation_accuracy_per_epoch": run.growth["val_acc"], "parameters_per_epoch": run.growth["param_count"]}
                                 for run in older}},
        "runs": {run.name: snapshot_of(run, networks) for finished in runs.values() for run in finished},
    }, indent=1), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
