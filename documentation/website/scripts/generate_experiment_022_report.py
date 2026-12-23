"""Build the Experiment 022 report: two simple functions of the difference d, and the best d derived from them.

Trains nothing. ``--collect`` reads the result files of Experiments 024.1, 024.2, 024.5 and 024.6 and writes the snapshot (their
scripts are in the commit c88ebf4; experiments/exp024_1_difference_of_copied_neurons.py is their short version);
``--collect-growingnn`` reads only the runs of growingnn on CIFAR-10 again (Experiments 028 and 036), also while Experiment 036
is running; without both the report is built from the snapshot alone. The text is in experiment_022_report.md, where every [[name]] is filled in
from here:

    python documentation/website/scripts/generate_experiment_022_report.py --collect
    python documentation/website/scripts/generate_experiment_022_report.py --collect-growingnn
    python documentation/website/scripts/generate_experiment_022_report.py
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from functools import cache, partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment-022-learn-more-and-forget-less"
REPORT = ROOT / f"documentation/website/content/experiments/{NAME}.md"
SNAPSHOT = ROOT / f"documentation/website/data/experiments/{NAME}.json"
CHARTS = ROOT / "documentation/website/app/public/assets/experiments"
TEXT = Path(__file__).with_name("experiment_022_report.md")
RESULTS = ROOT / "experiments/output"

TASKS = {"synthetic": "Made-up data", "images": "Images, Adam", "images_sgd": "Images, SGD", "language": "Text"}
TASK_DESCRIPTIONS = {  # what the network does, activation, optimizer, steps after adding
    "synthetic": ("learns to give the same numbers as a bigger random network", "tanh", "Adam", 100), "images": ("says which kind of clothes is in a picture", "ReLU", "Adam", 550),
    "images_sgd": ("the same", "ReLU", "SGD", 400), "language": ("guesses the next piece of a text", "GELU", "Adam", 750)}
MORE_TASKS = {"synthetic_relu": "Made-up data, ReLU", "synthetic_gelu": "Made-up data, GELU"}  # of the networks that were grown with the formula
NUMBER_TASKS = ("synthetic", "synthetic_relu", "synthetic_gelu", "numbers_with_noise")  # the network gives numbers; in all others it chooses between classes or words
HARD_TO_LEARN = ("numbers_with_noise", "classes_by_chance")  # made-up data of which nobody can learn everything
LEARNING_CONSTANT = 150  # L is the loss times n / N, divided by this
TRIED_CONSTANTS = np.geomspace(10, 3000, 300)
TEST_DIFFERENCE = 0.1  # where the answers before and after the small test are compared to get F
OTHER_TESTS = (0.05, 0.2)  # to check that this choice does not matter much
SMALLEST_TEST = 0.01
LONGER_FORMULA = {"numbers": 0.01, "classes": 0.003}  # its two numbers: L of a doubled layer as a part of the loss
CORNER = "relu"  # the activation with a corner: there the forgetting really grows like the third power of a small d
FIXED_NUMBERS = np.round(np.arange(0.01, 0.501, 0.01), 2)
ALL_DIFFERENCES = np.geomspace(0.001, 2, 3000)
LOWEST_FORGETTING = 1e-16  # below it there are only rounding errors
FIXED_DIFFERENCES = 11  # of the new networks
NUMBER_WORDS = {6: "six"}
PARTS_OF_THE_LONG_TRAININGS = (0.1, 0.2, 0.5, 1.0)  # when the 36 other networks are judged
LOW_SCORE = 70  # %
FEW_DIFFERENCES = (0, 0.001, 0.01, 0.03, 0.1, 0.3, 1)  # about the ones at which the other networks were measured

GROWN_BEFORE = RESULTS / "exp028_calculated_difference_cifar10"  # growingnn on CIFAR-10 before the change, and the runs with the same actions
GROWN_NOW = RESULTS / "train_cifar10/runs/exp036_add_neurons_regression"
REGRESSIONS_BEFORE = RESULTS / "train_cifar10/runs/exp019_export_regression/regression_after_widening_fix"
SEEDS, EPOCHS_PER_GENERATION, LAST_EPOCHS = 5, 30, 10
ALLOWED_LOSS_OF_THE_REGRESSION = 0.02  # below the lowest of the three earlier runs, the rule of Experiment 036

EXAMPLE = ("language", 16, 16)
SHOWN_SIZES = (4, 16, 64)
SIZES_WITH_MANY_GROWTHS = (4, 8, 16, 32)

LEARNING_COLOR, FORGETTING_COLOR, MEASURED_BEST_COLOR, EXACT_COPIES_COLOR = "#2a78d6", "#eb6834", "#1baf7a", "#d03b3b"
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
BEFORE_COLOR, NOW_COLOR = "#8a8983", "#4a3aa7"
SHADES = ("#b9d4f5", "#86b5ee", "#5596e2", "#2a68bb", "#0d366b")  # from the start to the end of a training
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "grid.color": GRID, "axes.grid": True, "axes.axisbelow": True, "font.size": 9, "legend.frameon": False,
    "mathtext.fontset": "cm",
})


# ---------------------------------------------------------------- the measurements

@dataclass(frozen=True, eq=False)
class Layer:
    """The measured means of one layer that gets new neurons. The first difference is 0, the exact copies."""

    name: str
    task: str
    activation: str
    neurons: int
    added: int
    networks: int
    loss_before: float
    differences: np.ndarray
    loss: np.ndarray  # at every moment of the training after the growth, for every difference
    forgetting: np.ndarray  # the squared Change of the answers before this training, for every difference; the mean of several random changes
    size_of_the_answers: float  # turns the squared Change into the unit of the loss (Proof 2)
    forgetting_of_the_trained_change: np.ndarray | None = None  # the same with only the change that was then trained
    loss_without_new_neurons: float | None = None  # at the end, of the same network trained on the same batches without new neurons
    hidden_layers: int = 1

    @property
    def kind(self) -> str:
        return "numbers" if self.task in NUMBER_TASKS else "classes"

    @property
    def growth(self) -> float:
        """New neurons for every old one."""
        return self.added / self.neurons

    @property
    def moments(self) -> range:
        return range(len(self.loss))

    def strength_of_forgetting(self, test: float = TEST_DIFFERENCE) -> float:
        """F, from how much the answers change at one small test difference."""
        return float(self.forgetting_at(test) / test**4)

    def change_in_percent(self) -> float:
        """The Change of the answers in the small test."""
        return 100 * math.sqrt(self.forgetting_at(TEST_DIFFERENCE))

    def learning(self, moment: int = -1) -> np.ndarray:
        return self.loss[moment][0] - self.loss[moment]

    def learning_against_no_new_neurons(self) -> np.ndarray:
        """At the end of the training: how much lower the loss is than that of the network that got no new neurons."""
        return self.loss_without_new_neurons - self.loss[-1]

    def learning_at(self, difference: float | np.ndarray, moment: int = -1) -> float | np.ndarray:
        """Measured. Between two measured differences it is a straight line over ln(d), like our function."""
        return np.interp(np.log(difference), np.log(self.differences[1:]), self.learning(moment)[1:])

    def forgetting_at(self, difference: float | np.ndarray) -> float | np.ndarray:
        """Measured. Between two measured differences it is a power of d, like our function."""
        return np.exp(np.interp(np.log(difference), np.log(self.differences[1:]), np.log(np.maximum(self.forgetting[1:], LOWEST_FORGETTING))))

    def net_gain(self, difference: float | np.ndarray, moment: int = -1) -> float | np.ndarray:
        return self.learning_at(difference, moment) - self.forgetting_at(difference)


@cache
def measured_best(layer: Layer, moment: int = -1) -> float:
    """The green line: the difference with the highest measured net gain."""
    return float(ALL_DIFFERENCES[layer.net_gain(ALL_DIFFERENCES, moment).argmax()])


@dataclass(frozen=True, eq=False)
class GrownLayer:
    """New networks of one layer. Each was grown with fixed differences and with two that were calculated for it: first with a longer
    formula, then with ours."""

    layer: Layer  # the means of the networks with the fixed differences
    calculated_differences: np.ndarray  # with our formula, one for every network
    loss: np.ndarray  # with the calculated differences, at every moment of the training
    forgetting: np.ndarray  # with the calculated differences
    matrices: dict[str, float]  # how much the small test changed the weights, the signal to the next layer and the answers
    forgetting_for_the_change: list[float]  # the lowest and the highest rise of the loss in the small test, divided by what Proof 2 says

    def scores(self, unit: float = 1.0) -> np.ndarray:
        """The score of every fixed difference, then of the longer formula and, as the last one, of ours. Here 100% is the best fixed
        difference. A moment at which nothing was gained does not count. The forgetting counts *unit* times."""
        net_gains = np.array([np.append(self.layer.learning(moment) - unit * self.layer.forgetting, self.layer.loss[moment][0] - self.loss[moment] - unit * self.forgetting)
                              for moment in self.layer.moments])
        highest = net_gains[:, :len(self.layer.differences)].max(axis=1)
        return (100 * np.maximum(net_gains, 0)[highest > 0] / highest[highest > 0, None]).mean(axis=0)


@dataclass(frozen=True, eq=False)
class Results:
    layers: list[Layer]  # the 140 layers on which everything was found
    other_networks: list[Layer]  # deeper and different networks
    new_sizes: list[Layer]  # layer sizes and mixes of activation and data that had no part in it
    earlier: list[list[Layer]]  # more networks that helped to choose the constant
    hard_to_learn: list[Layer]
    grown: list[GrownLayer]  # new networks, grown with exactly our formula
    grown_deeper: list[GrownLayer]  # the same with new networks of the same kinds as the other networks
    dead_network: dict  # the one of them that gave the same answer for every example
    small_test: list[dict]  # the Change of trained networks with 2,000 examples, the first 100, and 100 random inputs
    long_training: dict
    growingnn: dict  # the runs of growingnn on CIFAR-10

    @property
    def sets_for_the_constant(self) -> list[list[Layer]]:
        return [self.layers, self.other_networks, self.new_sizes, *self.earlier]


def rounded(value):
    """Numbers with 6 significant digits, to keep the snapshot small."""
    if isinstance(value, dict):
        return {key: rounded(part) for key, part in value.items()}
    if isinstance(value, (list, np.ndarray)):
        return [rounded(part) for part in value]
    return float(f"{value:.6g}") if isinstance(value, (float, np.floating)) else value


def read_networks(folder: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("network*.json"))]


def forgetting_in_the_main_runs(networks: list[dict]) -> dict[str, list]:
    return {"forgetting": [network["forgetting"]["answers"] for network in networks]}


def forgetting_in_the_new_runs(networks: list[dict]) -> dict[str, list]:
    return {"forgetting": [network["answers"] for network in networks], "forgetting_of_the_trained_change": [network["answers_of_the_trained_change"] for network in networks]}


def sizes_of_the_answers(networks: list[dict], task: str, right_answers: dict[str, float]) -> np.ndarray:
    """What turns the squared Change of the answers into the unit of the loss (Proof 2): 2 for classes and words, and for numbers the mean of
    all squared answers. Where a run did not save it, it is the mean of the squared right answers of its data set minus its loss."""
    if task not in NUMBER_TASKS:
        return np.full(len(networks), 2.0)
    return np.array([network["calculation"]["size"] if "calculation" in network else right_answers[str(network["seed"])] - network["loss_before"] for network in networks])


def collected_layers(runs: Path, forgetting_of: Callable[[list[dict]], dict[str, list]], right_answers: dict[str, float]) -> list[dict]:
    """The layers of Experiments 024.2 and 024.5: one folder for every task and layer, one file for every network. They saved the
    forgetting in the unit of the loss."""
    saved = []
    for folder in sorted(runs.glob("*/*")):
        networks, (neurons, factor), task = read_networks(folder), folder.name.split("x"), folder.parent.name
        sizes = sizes_of_the_answers(networks, task, right_answers)
        saved.append({"name": folder.name, "task": task, "activation": networks[0]["settings"]["activation"], "neurons": int(neurons),
                      "added": round(int(neurons) * float(factor)) - int(neurons), "networks": len(networks), "differences": networks[0]["gaps"],
                      "loss_before": np.mean([network["loss_before"] for network in networks]), "size_of_the_answers": sizes.mean(),
                      "loss": np.mean([network["loss"] for network in networks], axis=0)[1:],
                      "loss_without_new_neurons": np.mean([network["loss_without_growth"] for network in networks]) if "loss_without_growth" in networks[0] else None,
                      **{name: np.mean(np.array(forgetting) / sizes[:, None], axis=0) for name, forgetting in forgetting_of(networks).items()}})
    return saved


def collected_other_networks(folder: Path, right_answers: dict[str, float]) -> list[dict]:
    """The deep networks of the older Experiment 024.2: one network for every case, all its layers doubled at once or only one."""
    saved = []
    for name, case in json.loads((folder / "summary.json").read_text(encoding="utf-8"))["cases"].items():
        networks, settings = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((folder / "runs").glob(f"{name}-seed*.json"))], case["settings"]
        sizes = sizes_of_the_answers(networks, settings["task"], right_answers)
        changes = np.array([network["forgetting"]["opposite"] for network in networks]) / sizes[:, None, None]  # networks, random changes, differences
        moments = [round(part * (len(networks[0]["loss"]) - 1)) for part in PARTS_OF_THE_LONG_TRAININGS]
        every_layer = settings["doubled"] in ("every", "inside") and settings["network"] != "convolution"  # there only the middle layer is doubled
        neurons = settings["width"] * (settings["depth"] if every_layer else 1)
        saved.append({"name": name, "task": settings["task"], "activation": settings["activation"], "neurons": neurons, "added": neurons,
                      "networks": len(networks), "differences": case["differences"], "loss_before": np.mean([network["loss_before"] for network in networks]),
                      "size_of_the_answers": sizes.mean(), "loss": np.mean([network["loss"] for network in networks], axis=0)[moments], "forgetting": changes.mean((0, 1)),
                      "forgetting_of_the_trained_change": changes[:, 0].mean(0), "hidden_layers": settings["depth"]})
    return saved


def squared_changes(networks: list[dict]) -> np.ndarray:
    """One row for every network, one column for every difference. The older runs saved the forgetting in the unit of the loss."""
    return np.array([np.square(network["changes"]) if "changes" in network else np.array(network["forgetting"]) / network["calculation"]["size"] for network in networks])


def layer_with_fixed_differences(networks: list[dict], about: dict) -> dict:
    """The differences of a new network are the fixed ones and then the calculated ones."""
    fixed = slice(0, FIXED_DIFFERENCES)
    return about | {"activation": networks[0]["settings"]["activation"], "networks": len(networks), "differences": networks[0]["differences"][fixed],
                    "loss_before": np.mean([network["loss_before"] for network in networks]), "size_of_the_answers": np.mean([network["calculation"]["size"] for network in networks]),
                    "loss": np.mean([network["loss"] for network in networks], axis=0)[1:, fixed], "forgetting": squared_changes(networks)[:, fixed].mean(0)}


def grown_layer(networks: list[dict], about: dict) -> dict:
    said = [network["forgetting_in_the_test"] / (network["calculation"]["size"] * network["calculation"]["change"] ** 2) for network in networks]
    return {"layer": layer_with_fixed_differences(networks, about), "calculated_differences": [network["differences"][-1] for network in networks],
            "loss": np.mean([network["loss"] for network in networks], axis=0)[1:, FIXED_DIFFERENCES:], "forgetting": squared_changes(networks)[:, FIXED_DIFFERENCES:].mean(0),
            "matrices": {name: np.mean([network["matrices"][name] for network in networks]) for name in networks[0]["matrices"]}, "forgetting_for_the_change": [min(said), max(said)]}


def collected_new_layers(runs: Path, collected: Callable[[list[dict], dict], dict]) -> list[dict]:
    """The layers of Experiment 024.6."""
    saved = []
    for folder in sorted(runs.glob("*/*")):
        neurons, factor = folder.name.split("x")
        saved.append(collected(read_networks(folder), {"name": folder.name, "task": folder.parent.name, "neurons": int(neurons), "added": round(int(neurons) * float(factor)) - int(neurons)}))
    return saved


def collected_deeper_networks(runs: Path, collected: Callable[[list[dict], dict], dict]) -> list[dict]:
    """New networks of the same kinds as the other networks, grown like the layers of Experiment 024.6."""
    saved = []
    for folder in sorted(runs.glob("*")):
        networks = read_networks(folder)
        saved.append(collected(networks, {"name": folder.name, "task": networks[0]["settings"]["task"], "neurons": networks[0]["neurons"], "added": networks[0]["neurons"],
                                          "hidden_layers": networks[0]["settings"]["depth"]}))
    return saved


def collected_long_training(summary: Path) -> dict:
    """The networks of 4 neurons that were doubled and then trained for a very long time."""
    cases = json.loads(summary.read_text(encoding="utf-8"))["cases"]
    return {task: {"networks": case["opposite"]["seeds"], "steps": case["opposite"]["steps"], "differences": case["opposite"]["differences"],
                   "learning": case["opposite"]["improvement"]}
            for task, case in cases.items()}


def grown_run(file: Path) -> dict:
    """A run of growingnn in which the search chose the actions, and how much each action changed the validation accuracy at once."""
    run = json.loads(file.read_text(encoding="utf-8"))
    actions = [[action["name"], action.get("validation_accuracy_right_after", action.get("validation_accuracy_after")) - action["validation_accuracy_before"]] for action in run["actions"]]
    return {"test": run["final_test_accuracy"], "parameters": run["history"]["param_count"], "validation": run["history"]["val_acc"], "actions": actions}


def grown_runs(folder: Path) -> dict[str, dict]:
    return {file.parent.name.removeprefix("seed_"): grown_run(file) for file in sorted(folder.glob("seed_*/run.json"))}


def accuracy_of_an_earlier_regression(run: Path) -> float:
    epochs = json.loads((run / "board/metrics/training.json").read_text(encoding="utf-8"))["epochs"]
    return statistics.mean(epoch["valAcc"] for epoch in epochs[-LAST_EPOCHS:])


def collected_growingnn() -> dict:
    """The finished runs. The regressions are judged by the validation accuracy, as the mean of the last epochs."""
    same_actions = json.loads((GROWN_BEFORE / "same_actions/summary.json").read_text(encoding="utf-8"))["test_accuracy"]
    on_20_december = json.loads((GROWN_BEFORE / "summary.json").read_text(encoding="utf-8"))["comparisons"]["short_formula against before"]
    regressions = {file.parent.name.removeprefix("seed_"): json.loads(file.read_text(encoding="utf-8")) for file in (GROWN_NOW / "regression").glob("seed_*/run.json")}
    return {
        "search": {"before": grown_runs(GROWN_BEFORE / "before"), "now": grown_runs(GROWN_NOW / "add_neurons")},
        "same_actions": {"before": same_actions["before"], "now": same_actions["short_formula"]},
        "search_on_20_december": on_20_december["differences"],
        "regression": {"earlier": [accuracy_of_an_earlier_regression(run) for run in (REGRESSIONS_BEFORE / "seed_1", REGRESSIONS_BEFORE / "seed_2", GROWN_BEFORE / "regression/seed_1")],
                       "now": {seed: run["mean_validation_accuracy_of_last_epochs"] for seed, run in regressions.items()}},
        "updated": datetime.now().isoformat(timespec="minutes"),
    }


def collect_growingnn() -> None:
    """Only this part of the snapshot, because the other results are finished."""
    saved = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    SNAPSHOT.write_text(json.dumps(saved | {"growingnn": rounded(collected_growingnn())}), encoding="utf-8")


def collect() -> None:
    grown = RESULTS / "exp024_6_grown_with_the_formula"
    right_answers = json.loads((grown / "mean_squared_answers.json").read_text(encoding="utf-8"))
    first_round = collected_new_layers(grown / "first_round/runs", layer_with_fixed_differences)
    SNAPSHOT.write_text(json.dumps(rounded({
        "layers": collected_layers(RESULTS / "exp024_2_layer_size_and_growth/runs", forgetting_in_the_main_runs, right_answers["small_networks"]),
        "other_networks": collected_other_networks(RESULTS / "exp024_2_neuron_difference_deep", right_answers["deeper_networks"]),
        "new_sizes": collected_layers(RESULTS / "exp024_5_formula_on_new_layers/runs", forgetting_in_the_new_runs, right_answers["small_networks"]),
        "earlier": [[layer for layer in first_round if layer["task"] in TASKS | MORE_TASKS], collected_new_layers(grown / "runs", layer_with_fixed_differences),
                    collected_deeper_networks(grown / "deeper_networks/runs", layer_with_fixed_differences)],
        "hard_to_learn": [layer for layer in first_round if layer["task"] in HARD_TO_LEARN],
        "grown": collected_new_layers(grown / "short_formula/runs", grown_layer), "grown_deeper": collected_deeper_networks(grown / "short_formula/deeper_networks/runs", grown_layer),
        "dead_network": json.loads((grown / "short_formula/deeper_networks/dead_network.json").read_text(encoding="utf-8")),
        "small_test": json.loads((grown / "small_test_size.json").read_text(encoding="utf-8"))["networks"], "long_training": collected_long_training(RESULTS / "exp024_1_neuron_difference/summary.json"),
        "growingnn": collected_growingnn(),
    })), encoding="utf-8")


def layers_from_snapshot(saved: list[dict]) -> list[Layer]:
    return [Layer(**{name: np.array(value) if isinstance(value, list) else value for name, value in layer.items()}) for layer in saved]


def grown_layers_from_snapshot(saved: list[dict]) -> list[GrownLayer]:
    return [GrownLayer(**{**one, "layer": layers_from_snapshot([one["layer"]])[0], "loss": np.array(one["loss"]), "forgetting": np.array(one["forgetting"])}) for one in saved]


def read_results() -> Results:
    saved = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    return Results(*(layers_from_snapshot(saved[group]) for group in ("layers", "other_networks", "new_sizes")), [layers_from_snapshot(group) for group in saved["earlier"]],
                   layers_from_snapshot(saved["hard_to_learn"]), *(grown_layers_from_snapshot(saved[group]) for group in ("grown", "grown_deeper")), saved["dead_network"], saved["small_test"], saved["long_training"], saved["growingnn"])


def neurons_of(layer: Layer) -> int:
    return layer.neurons


def of_task(layers: list[Layer], task: str) -> list[Layer]:
    return sorted((layer for layer in layers if layer.task == task), key=neurons_of)


def doubled(layers: list[Layer], task: str) -> list[Layer]:
    return [layer for layer in of_task(layers, task) if layer.added == layer.neurons]


def named(layers: list[Layer], task: str, neurons: int, added: int) -> Layer:
    return next(layer for layer in layers if (layer.task, layer.neurons, layer.added) == (task, neurons, added))


def by_growth(layers: list[Layer], task: str) -> dict[float, list[Layer]]:
    """The layers of 4, 8, 16 and 32 neurons by the number of new neurons for every old one, where all four were measured."""
    found: dict[float, list[Layer]] = {}
    for layer in of_task(layers, task):
        if layer.neurons in SIZES_WITH_MANY_GROWTHS:
            found.setdefault(layer.growth, []).append(layer)
    return {growth: found[growth] for growth in sorted(found) if len(found[growth]) == len(SIZES_WITH_MANY_GROWTHS)}


# ---------------------------------------------------------------- the two functions

def logarithm(differences: np.ndarray, start: np.ndarray) -> np.ndarray:
    """ln(d / d0), and 0 below d0."""
    return np.log(np.maximum(differences / start, 1))


def power_of(differences: np.ndarray, power: np.ndarray) -> np.ndarray:
    return differences**power


def hyperbola(differences: np.ndarray, half: np.ndarray) -> np.ndarray:
    return differences / (differences + half)


def exponential(differences: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return 1 - np.exp(-differences / scale)


LEARNING_SHAPES = {  # every shape, and the values that are tried for its second number
    "logarithm": (logarithm, np.geomspace(1e-5, 1.5, 600)), "power": (power_of, np.arange(0.02, 1.6, 0.01)),
    "hyperbola": (hyperbola, np.geomspace(1e-4, 30, 600)), "exponential": (exponential, np.geomspace(1e-4, 30, 600)),
    "root": (power_of, np.array([0.5])),
}


@dataclass(frozen=True)
class LearningFit:
    strength: float  # L, or the height of another shape
    second: float  # d0, or the second number of another shape
    error: float  # the typical distance from the measurements, as a part of the highest learning


def weights_of(differences: np.ndarray) -> np.ndarray:
    """A measurement counts as much as the part of the d axis around it, because small differences were measured more densely."""
    return np.gradient(differences) / np.gradient(differences).sum()


@cache
def learning_fit(layer: Layer, moment: int = -1, shape: str = "logarithm") -> LearningFit:
    """The shape with the two numbers that are closest to the measured learning, up to its highest value."""
    function, tried = LEARNING_SHAPES[shape]
    learning = layer.learning(moment)
    rising = slice(1, max(3, int(learning.argmax())) + 1)
    differences, measured = layer.differences[rising], learning[rising]
    heights, weights = function(differences[None], tried[:, None]), weights_of(differences)
    strengths = heights @ (weights * measured) / np.maximum(heights**2 @ weights, 1e-12)
    errors = (measured - strengths[:, None] * heights) ** 2 @ weights
    best = int(errors.argmin())
    return LearningFit(float(strengths[best]), float(tried[best]), float(math.sqrt(errors[best]) / learning.max()))


@dataclass(frozen=True)
class TrainingFit:
    """One strength of learning for the whole training. The start of the learning gets smaller with the time t (1 at the
    end): d0 = first_start x exp(-times_smaller x t)."""

    strength: float
    first_start: float
    times_smaller: float
    error: float

    def start_at(self, time: float) -> float:
        return self.first_start * math.exp(-self.times_smaller * time)


@cache
def training_fit(layer: Layer) -> TrainingFit:
    """The three numbers that are closest to the measured learning at all moments."""
    starts, rates = (grid.ravel() for grid in np.meshgrid(np.geomspace(0.02, 5, 90), np.linspace(0, 14, 90)))
    heights, measured, weights = [], [], []
    for moment in layer.moments:
        learning = layer.learning(moment)
        rising = slice(1, max(3, int(learning.argmax())) + 1)
        start = starts * np.exp(-rates * (moment + 1) / len(layer.moments))
        heights.append(logarithm(layer.differences[rising][None], start[:, None]))
        measured.append(learning[rising])
        weights.append(weights_of(layer.differences[rising]) / len(layer.moments))
    heights, measured, weights = np.hstack(heights), np.hstack(measured), np.hstack(weights)
    strengths = heights @ (weights * measured) / np.maximum(heights**2 @ weights, 1e-12)
    errors = (measured - strengths[:, None] * heights) ** 2 @ weights
    best = int(errors.argmin())
    return TrainingFit(float(strengths[best]), float(starts[best]), float(rates[best]), float(math.sqrt(errors[best]) / measured.max()))


def waits(case: dict) -> np.ndarray:
    """How many steps later half of the highest learning is reached, every time the difference is 10 times smaller: from 0.01 to 0.000001."""
    differences, learning = np.array(case["differences"]), np.array(case["learning"])
    learning = learning - learning[:, [0]]  # the first difference is 0, the exact copies
    shown = np.maximum.accumulate(learning[:, [np.abs(differences - 10.0**-power).argmin() for power in range(2, 7)]])
    return np.diff([np.interp(shown[:, 0].max() / 2, one, case["steps"]) for one in shown.T])


def measured_power(layer: Layer) -> float:
    """The power of the forgetting for small differences: between 0.01 and 0.1 for ReLU, where enough examples are close to the
    corner, and between 0.01 and 0.03 for tanh and GELU."""
    low, high = 0.01, 0.1 if layer.activation == CORNER else 10**-1.5
    return float(np.log(layer.forgetting_at(high) / layer.forgetting_at(low)) / np.log(high / low))


# ---------------------------------------------------------------- the strengths before the training

def strength_before_training(layer: Layer, constant: float | np.ndarray = LEARNING_CONSTANT) -> float | np.ndarray:
    """L from what is known when the neurons are added."""
    return layer.added * layer.loss_before / (constant * layer.neurons)


def read_against_calculated(layers: list[Layer]) -> list[float]:
    """The L that was read from the trainings, divided by the calculated one: the lowest and the highest of the middle 8 of 10 layers,
    and between them the middle layer."""
    return np.quantile([training_fit(layer).strength / strength_before_training(layer) for layer in layers], [0.1, 0.5, 0.9]).tolist()


def change_of_the_weights(layer: Layer) -> float:
    """How much the weights of the layer change when its new neurons are exact copies and were zero before. check_claims compares
    it with real matrices at the difference of the small test."""
    return math.sqrt(layer.added / (layer.neurons + layer.added))


# ---------------------------------------------------------------- the best difference

Rule = Callable[[Layer, int], float]  # a layer and a moment of its training -> the difference


def best_difference(learning: float | np.ndarray, forgetting: float) -> float | np.ndarray:
    """Where L ln(d / d0) and F d^4 are equally steep."""
    return (learning / (4 * forgetting)) ** (1 / 4)


def derived_difference(layer: Layer, moment: int = -1) -> float:
    """With L from the measured learning of this layer, so after trainings."""
    return best_difference(learning_fit(layer, moment).strength, layer.strength_of_forgetting())


def difference_before_training(layer: Layer, moment: int = -1, constant: float | np.ndarray = LEARNING_CONSTANT, test: float = TEST_DIFFERENCE) -> float | np.ndarray:
    """With the calculated L, so the moment does not matter."""
    return best_difference(strength_before_training(layer, constant), layer.strength_of_forgetting(test))


def difference_in_one_line(layer: Layer) -> float:
    """The same as difference_before_training, with everything put in."""
    return (layer.added * layer.loss_before / (4 * LEARNING_CONSTANT * layer.neurons * layer.change_in_percent() ** 2)) ** (1 / 4)


def difference_with_the_real_power(layer: Layer, moment: int = -1, constant: float | np.ndarray = LEARNING_CONSTANT) -> float | np.ndarray:
    """With a forgetting that grows like the third power of d for ReLU."""
    if layer.activation != CORNER:
        return difference_before_training(layer, moment, constant)
    return (strength_before_training(layer, constant) / (3 * layer.forgetting_at(TEST_DIFFERENCE) / TEST_DIFFERENCE**3)) ** (1 / 3)


def longer_formula(layer: Layer, moment: int = -1) -> float:
    """It counts the forgetting as a rise of the loss, with its real power, and takes another number for numbers than for classes."""
    power = 3 if layer.activation == CORNER else 4
    strength_of_forgetting = layer.size_of_the_answers * layer.forgetting_at(TEST_DIFFERENCE) / TEST_DIFFERENCE**power
    return (LONGER_FORMULA[layer.kind] * layer.growth * layer.loss_before / (power * strength_of_forgetting)) ** (1 / power)


def fixed_number(layer: Layer, moment: int = -1, difference: float | np.ndarray = 0.1) -> float | np.ndarray:
    return difference


def derived_with_another_shape(layer: Layer, moment: int = -1, shape: str = "root") -> float:
    """The same derivation with another shape of the learning: the widest place between the two functions, found by trying."""
    fit, function = learning_fit(layer, moment, shape), LEARNING_SHAPES[shape][0]
    net_gain = fit.strength * function(ALL_DIFFERENCES, fit.second) - layer.strength_of_forgetting() * ALL_DIFFERENCES**4
    return float(ALL_DIFFERENCES[net_gain.argmax()])


def meeting_of_the_functions(layer: Layer, moment: int = -1) -> float:
    """The largest difference where the learning function is still above the forgetting function."""
    fit, tried = learning_fit(layer, moment), np.geomspace(1e-4, 20, 4000)
    above = fit.strength * logarithm(tried, fit.second) >= layer.strength_of_forgetting() * tried**4
    return float(tried[np.flatnonzero(above)[-1]])


# ---------------------------------------------------------------- how good a rule is

def score(layer: Layer, difference: float | np.ndarray, moment: int) -> float | np.ndarray:
    """The net gain at this difference, in % of the one at the green line. Below 0 counts as 0. There is no score (nan) when the
    net gain is not above 0 at any difference, because the new neurons have learned nothing yet."""
    highest = layer.net_gain(measured_best(layer, moment), moment)
    reached = layer.net_gain(difference, moment)
    return 100 * np.maximum(0, reached / highest) if highest > 0 else reached * math.nan


def scores(layers: list[Layer], rule: Rule) -> np.ndarray:
    """One row for every layer, one column for every moment of the training. With a rule that gives several differences there is
    a third axis for them."""
    return np.array([[score(layer, rule(layer, moment), moment) for moment in layer.moments] for layer in layers])


def mean_score(layers: list[Layer], rule: Rule) -> float:
    return float(np.nanmean(scores(layers, rule)))


def mean_score_of_each(layers: list[Layer], rule: Rule) -> np.ndarray:
    """One mean score for every difference that the rule gives."""
    return np.nanmean(scores(layers, rule), axis=(0, 1))


def best_fixed_number(layers: list[Layer]) -> float:
    return float(FIXED_NUMBERS[mean_score_of_each(layers, partial(fixed_number, difference=FIXED_NUMBERS)).argmax()])


@cache
def scores_of_the_constants(results: Results, rule: Rule = difference_before_training) -> np.ndarray:
    """One row for every set of layers, one column for every tried constant."""
    return np.array([mean_score_of_each(layers, partial(rule, constant=TRIED_CONSTANTS)) for layers in results.sets_for_the_constant])


def constants_that_are_almost_as_good(results: Results) -> np.ndarray:
    """All constants with a mean score at most one point below the best one."""
    reached = scores_of_the_constants(results).mean(axis=0)
    return TRIED_CONSTANTS[reached > reached.max() - 1]


def constants_without_one_set(results: Results) -> list[tuple[float, float]]:
    """For every set the constant that is best on the others, and how many points this one loses on the set against its own best constant."""
    reached = scores_of_the_constants(results)
    chosen = [np.delete(reached, number, axis=0).mean(axis=0).argmax() for number in range(len(reached))]
    return [(float(TRIED_CONSTANTS[place]), float(row.max() - row[place])) for row, place in zip(reached, chosen)]


def best_over_the_training(layer: Layer) -> float:
    """The difference with the highest mean score of all moments."""
    return float(ALL_DIFFERENCES[np.nanmean([score(layer, ALL_DIFFERENCES, moment) for moment in layer.moments], axis=0).argmax()])


def logarithms_of_the_known_things(layer: Layer) -> np.ndarray:
    return np.array([1, *np.log([layer.added, layer.neurons, layer.loss_before, layer.forgetting_at(TEST_DIFFERENCE)])])


def powers_of_the_best_difference(layers: list[Layer]) -> np.ndarray:
    """A factor, and the powers of n, N, the loss and the squared Change, that describe the measured best difference most closely when
    all of them are free."""
    return np.linalg.lstsq(np.array(list(map(logarithms_of_the_known_things, layers))), np.log([best_over_the_training(layer) for layer in layers]), rcond=None)[0]


def difference_with_free_powers(layer: Layer, moment: int = -1, powers: np.ndarray | None = None) -> float:
    return float(np.exp(logarithms_of_the_known_things(layer) @ powers))


def mean_score_of_the_sets(sets: list[list[Layer]], rule: Rule) -> float:
    """Every set counts the same."""
    return float(np.mean([mean_score(layers, rule) for layers in sets]))


def best_fixed_number_for_the_sets(sets: list[list[Layer]]) -> float:
    return float(FIXED_NUMBERS[np.mean([mean_score_of_each(layers, partial(fixed_number, difference=FIXED_NUMBERS)) for layers in sets], axis=0).argmax()])


def part_of_the_highest_learning(layer: Layer, difference: float) -> float:
    """What the network has learned with this difference at the end of the training, in % of the highest learning."""
    return float(100 * layer.learning_at(difference) / layer.learning().max())


def real_forgetting(layer: Layer) -> float:
    """The measured forgetting at our difference as a part of what our function says there."""
    return float(layer.forgetting_at(difference_before_training(layer)) / (layer.strength_of_forgetting() * difference_before_training(layer) ** 4))


def counted_as_a_loss(layers: list[Layer]) -> list[Layer]:
    """The same layers when the forgetting is what the loss would rise if the old answers were the right ones."""
    return [replace(layer, forgetting=layer.size_of_the_answers * layer.forgetting) for layer in layers]


def scores_when_forgetting_counts_as_a_loss(results: Results) -> np.ndarray:
    """One score of our formula for every tried constant, when the forgetting is a rise of the loss. Every set counts the same."""
    reached = []
    for layers in results.sets_for_the_constant:
        judged = zip(layers, counted_as_a_loss(layers))
        reached.append(np.nanmean([[score(one, difference_before_training(layer, constant=TRIED_CONSTANTS), moment) for moment in layer.moments] for layer, one in judged], axis=(0, 1)))
    return np.mean(reached, axis=0)


def score_of_the_longer_formula(results: Results) -> float:
    """With the forgetting as a rise of the loss, because it was made for this. Every set counts the same."""
    return float(np.mean([np.nanmean([[score(one, longer_formula(layer), moment) for moment in layer.moments] for layer, one in zip(layers, counted_as_a_loss(layers))])
                          for layers in results.sets_for_the_constant]))


def with_few_differences(layers: list[Layer]) -> list[Layer]:
    """The same layers measured at as few differences as the other networks, to check what is drawn between the measured ones."""
    kept = [np.isin(layer.differences, FEW_DIFFERENCES) for layer in layers]
    return [replace(layer, differences=layer.differences[few], loss=layer.loss[:, few], forgetting=layer.forgetting[few]) for layer, few in zip(layers, kept)]


def with_one_random_change(layers: list[Layer]) -> list[Layer]:
    """The same layers, judged and calculated with the forgetting of only the one change that was trained."""
    return [replace(layer, forgetting=layer.forgetting_of_the_trained_change) for layer in layers]


def gain_of_a_new_neuron(layers: list[Layer], layer: Layer) -> float:
    """The highest net gain for every new neuron, in % of what it is when the layer is doubled."""
    when_doubled = named(layers, layer.task, layer.neurons, layer.neurons)
    gains = [one.net_gain(measured_best(one)) / one.added for one in (layer, when_doubled)]
    return float(100 * gains[0] / gains[1])


def mean_of(layers: list[Layer], values: Callable[[Layer], float]) -> float:
    return float(np.mean(list(map(values, layers))))


# ---------------------------------------------------------------- the charts

def save_chart(figure, name: str) -> None:
    figure.savefig(CHARTS / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def legend_above(figure, axis, columns: int) -> None:
    figure.tight_layout()
    figure.legend(*axis.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=columns)


# The made-up network of Figure 1: the inputs, and for every neuron its weights from the inputs and to the output.
COPY_INPUTS = {"x1": 1.0, "x2": 0.5}
COPY_NEURONS = {"n1": ((0.6, 0.4), 1.5), "n2": ((-0.1, 0.8), 2.0), "n3": ((0.3, 0.4), -1.0)}
BOTH_FUNCTIONS = "learning and forgetting"
NEURON_FILLS = {EXACT_COPIES_COLOR: "#fbe4e2", MEASURED_BEST_COLOR: "#dcf3ea", MUTED: "#f1f0ec"}


def draw_neuron(axis, center: tuple, name: str, value: float, color: str) -> None:
    axis.add_patch(plt.Circle(center, 0.22, facecolor=NEURON_FILLS[color], edgecolor=color, lw=1.4, zorder=3))
    axis.text(center[0], center[1] + 0.07, name, ha="center", va="center", fontsize=8, color=INK, zorder=4)
    axis.text(center[0], center[1] - 0.08, f"{value:g}", ha="center", va="center", fontsize=9, fontweight="bold", color=INK, zorder=4)


def draw_connection(axis, start: tuple, end: tuple, weight: float, color: str, place: float) -> None:
    """A line from *start* to *end* with its weight written at *place*, a part of the way."""
    axis.plot([start[0], end[0]], [start[1], end[1]], lw=1.3, color=color, zorder=1)
    axis.text(start[0] + place * (end[0] - start[0]), start[1] + place * (end[1] - start[1]), f"{weight:g}", ha="center", va="center", fontsize=8,
              zorder=2, color=INK if color == MUTED else color, fontweight="normal" if color == MUTED else "bold",
              bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none"})


def draw_small_network(axis, neurons: list[tuple], title: str) -> float:
    """Inputs, one hidden layer and one output. *neurons* are (name, weights from the inputs, weight to the output, color) from
    the top down. Each neuron gives the weighted sum of its inputs. Returns the output."""
    input_places, output_place = [(0, 2.5), (0, 1.5)], (3.2, 2.0)
    top, output, terms = 2.0 + (len(neurons) - 1) / 2, 0.0, []
    for row, (name, weights, weight_to_output, color) in enumerate(neurons):
        place = (1.6, top - row)
        value = round(sum(weight * value for weight, value in zip(weights, COPY_INPUTS.values())), 6)
        for weight, input_place in zip(weights, input_places):
            draw_connection(axis, input_place, place, weight, color, 0.75)
        draw_connection(axis, place, output_place, weight_to_output, color, 0.5)
        draw_neuron(axis, place, name, value, color)
        output += weight_to_output * value
        terms.append(("− " if weight_to_output < 0 else "+ ") + f"{abs(weight_to_output):g}×{value:g}")
    for (name, value), place in zip(COPY_INPUTS.items(), input_places):
        draw_neuron(axis, place, name, value, MUTED)
    output = round(output, 6)
    draw_neuron(axis, output_place, "out", output, MUTED)
    axis.text(1.6, -0.2, "out = " + " ".join(terms)[2:] + f" = {output:g}", ha="center", fontsize=8.5, color=INK)
    axis.set_title(title, fontsize=10)
    axis.set(xlim=(-0.4, 3.6), ylim=(-0.45, 3.85), aspect="equal")
    axis.axis("off")
    return output


def chart_copying_a_neuron() -> None:
    """A made-up network, with an exact copy of n1, and with a copy that is different by d = 0.5."""
    (inputs, output), n2, n3 = COPY_NEURONS.values()
    others = [("n2", *n2, MUTED), ("n3", *n3, MUTED)]
    change = (0.5 * inputs[1], -0.5 * inputs[0])  # at a right angle to n1 and half as long
    plus, minus = (tuple(round(weight + sign * part, 2) for weight, part in zip(inputs, change)) for sign in (1, -1))
    figure, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    outputs = [draw_small_network(axis, [*first, *others], title) for axis, first, title in zip(axes, (
        [("n1", inputs, output, EXACT_COPIES_COLOR)],
        [("n1'", inputs, output / 2, MEASURED_BEST_COLOR), ("n1", inputs, output / 2, EXACT_COPIES_COLOR)],
        [("n1'", plus, output / 2, MEASURED_BEST_COLOR), ("n1", minus, output / 2, EXACT_COPIES_COLOR)]),
        ("Before adding neurons", "An exact copy, d = 0", "A changed copy, d = 0.5"))]
    assert len(set(outputs)) == 1, "a straight line forgets nothing"
    figure.tight_layout()
    save_chart(figure, "022-copying-a-neuron.png")


def draw_measured(axis, layer: Layer, largest: float, size: float = 4, unit: float = 1.0) -> None:
    shown = (layer.differences > 0) & (layer.differences <= largest)
    axis.plot(layer.differences[shown], unit * layer.learning()[shown], "o", ms=size, color=LEARNING_COLOR, label="learning, measured")
    axis.plot(layer.differences[shown], unit * layer.forgetting[shown], "o", ms=size, color=FORGETTING_COLOR, label="forgetting, measured")


def draw_best_places(axis, layer: Layer) -> None:
    axis.axvline(measured_best(layer), color=MEASURED_BEST_COLOR, lw=3.5, zorder=1, label="best place, from the measurements")
    axis.axvline(difference_before_training(layer), color=INK, lw=1.6, zorder=1, label="best place, from our formula")


def measured_layers(layers: list[Layer], height: float) -> tuple:
    """A figure with the measurements of 16 neurons that get 16 more, one picture for every task."""
    figure, axes = plt.subplots(2, 2, figsize=(9, height))
    pictures = list(zip(axes.flat, [named(layers, task, 16, 16) for task in TASKS]))
    for axis, layer in pictures:
        highest = layer.learning().max()
        draw_measured(axis, layer, 1.0, 4.5)
        axis.set(title=TASKS[layer.task], xlim=(-0.02, 1.02), ylim=(-0.07 * highest, 1.2 * highest))
    plt.setp(axes[-1], xlabel="difference d")
    plt.setp(axes[:, 0], ylabel=BOTH_FUNCTIONS)
    return figure, pictures


def chart_measurements(layers: list[Layer]) -> None:
    """Only the dots, which the two functions have to describe."""
    figure, pictures = measured_layers(layers, 6)
    for axis, _ in pictures:
        axis.plot(0, 0, "o", ms=7.5, color=EXACT_COPIES_COLOR, zorder=4, label="exact copies, d = 0")
    legend_above(figure, pictures[0][0], 3)
    save_chart(figure, "022-measurements.png")


def chart_learning_against_no_new_neurons(layers: list[Layer]) -> None:
    """The layers of Figure 2, with the learning measured against the same network that got no new neurons. Only at the end of the
    training: the network without new neurons was measured only there."""
    figure, axes = plt.subplots(2, 2, figsize=(9, 6.4))
    pictures = list(zip(axes.flat, [named(layers, task, 16, 16) for task in TASKS]))
    for axis, layer in pictures:
        shown = (layer.differences > 0) & (layer.differences <= 1.0)
        against_copies, against_nothing = layer.learning(), layer.learning_against_no_new_neurons()
        axis.axhline(0, color=INK, lw=1.4, zorder=1)
        axis.text(0.95, 0, "no new neurons ", color=INK, fontsize=8, ha="right", va="top")
        axis.plot(layer.differences[shown], against_copies[shown], "o", ms=4.5, mfc="white", mec=SHADES[1], mew=1.2, label="learning against exact copies (Figure 2)")
        axis.plot(layer.differences[shown], against_nothing[shown], "o", ms=4.5, color=LEARNING_COLOR, label="learning against no new neurons")
        axis.plot(layer.differences[shown], layer.forgetting[shown], "o", ms=4.5, color=FORGETTING_COLOR, label="forgetting, measured")
        axis.plot(0, against_nothing[0], "o", ms=7.5, color=EXACT_COPIES_COLOR, zorder=4, label="exact copies against no new neurons")
        lowest, highest = min(0.0, against_nothing[0], against_nothing[shown].min()), max(against_copies[shown].max(), against_nothing[shown].max())
        axis.set(title=TASKS[layer.task], xlim=(-0.02, 1.02), ylim=(lowest - 0.1 * (highest - lowest), highest + 0.15 * (highest - lowest)))
    plt.setp(axes[-1], xlabel="difference d")
    plt.setp(axes[:, 0], ylabel=BOTH_FUNCTIONS)
    legend_above(figure, pictures[0][0], 2)
    save_chart(figure, "022-learning-against-no-new-neurons.png")


def chart_two_functions(layers: list[Layer]) -> None:
    """The same dots with our two functions and their numbers."""
    figure, pictures = measured_layers(layers, 6.4)
    for axis, layer in pictures:
        fit, forgetting = learning_fit(layer), layer.strength_of_forgetting()
        rising, line = np.linspace(fit.second, layer.differences[layer.learning().argmax()], 300), np.linspace(0, 1, 300)
        axis.plot(rising, fit.strength * logarithm(rising, fit.second), color=INK, lw=1.8, label="our two functions")
        axis.plot(line, forgetting * line**4, color=INK, lw=1.8)
        axis.set_title(f"{TASKS[layer.task]}\n$L$ = {number(fit.strength, 2)},  $d_0$ = {number(fit.second, 2)},  $F$ = {number(forgetting, 2)}", fontsize=10)
    legend_above(figure, pictures[0][0], 3)
    save_chart(figure, "022-two-functions.png")


def chart_long_training(long: dict) -> None:
    """A smaller difference learns the same, only later."""
    figure, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for axis, (task, end) in zip(axes, (("synthetic", 500), ("language", 5000))):
        steps, learning, differences = np.array(long[task]["steps"]), np.array(long[task]["learning"]), np.array(long[task]["differences"])
        shown = steps <= end
        for difference, color in ((1e-2, SHADES[4]), (1e-4, SHADES[2]), (1e-6, SHADES[0]), (0, EXACT_COPIES_COLOR)):
            axis.plot(steps[shown], learning[shown, np.abs(differences - difference).argmin()], lw=2.2, color=color,
                      label=f"d = {np.format_float_positional(difference, trim='-')}" if difference else "exact copies, d = 0")
        axis.set(title=TASKS[task], xlabel="training steps after adding the neurons", xlim=(0, end))
    axes[0].set_ylabel("how much the loss fell\nsince the neurons were added")
    legend_above(figure, axes[0], 4)
    save_chart(figure, "022-long-training.png")


def chart_derivation(layer: Layer) -> None:
    """The derivation in two pictures below each other: the two functions and their net gain."""
    fit, forgetting, best, meeting = learning_fit(layer), layer.strength_of_forgetting(), derived_difference(layer), meeting_of_the_functions(layer)
    line = np.linspace(0.001, 0.68, 1000)
    learned, forgotten = fit.strength * logarithm(line, fit.second), forgetting * line**4
    top, bottom, height_of_meeting = np.interp(best, line, learned), np.interp(best, line, forgotten), np.interp(meeting, line, learned)
    figure, (functions, net_gain) = plt.subplots(2, 1, figsize=(8.2, 5.8), sharex=True)
    for axis in (functions, net_gain):
        axis.axvline(best, color=MUTED, lw=1.3, ls="--", zorder=1)
    words, white = {"color": INK, "fontsize": 10, "va": "center"}, {"facecolor": "white", "edgecolor": "none", "pad": 1.5}

    functions.plot(line, learned, color=LEARNING_COLOR, lw=2.6)
    functions.plot(line, forgotten, color=FORGETTING_COLOR, lw=2.6)
    functions.annotate("", (best, top), (best, bottom), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.6, "shrinkA": 0, "shrinkB": 0})
    functions.text(best - 0.008, (top + bottom) / 2, "the largest\nnet gain", ha="right", **words)
    functions.plot(meeting, height_of_meeting, "o", ms=7, color=INK, zorder=4)
    functions.annotate("here both functions\nare equal: no net gain", (meeting, height_of_meeting), (0.52, 1.3 * height_of_meeting), ha="right", arrowprops={"arrowstyle": "->", "color": INK}, **words)
    functions.text(0.04, 0.052, "learning$(d) = L \\cdot \\ln(d\\, /\\, d_0)$", **words)
    functions.text(0.5, 0.013, "forgetting$(d) = F \\cdot d^{\\,4}$", **words)
    functions.text(best, 0.085, "best difference", ha="center", bbox=white, **words)
    functions.set(title="1. The two functions", ylabel=BOTH_FUNCTIONS, ylim=(0, 0.11))

    net_gain.plot(line, learned - forgotten, color=INK, lw=2.6)
    net_gain.plot([best - 0.06, best + 0.06], [top - bottom] * 2, color=MUTED, lw=2.2, zorder=4)
    net_gain.plot([best, meeting], [top - bottom, 0], "o", ms=7, color=INK, clip_on=False, zorder=5)
    net_gain.text(best, 0.6 * (top - bottom), "highest point: the curve is flat,\nits derivative is zero", ha="center", bbox=white, **words)
    net_gain.set(title="2. The net gain: learning$(d)$ minus forgetting$(d)$", ylabel="net gain", xlabel="difference d", xlim=(0, 0.68), ylim=(0, 1.2 * (top - bottom)))

    figure.align_ylabels()
    figure.tight_layout()
    save_chart(figure, "022-derivation.png")


# Figure 5: every letter with its place, what it is, and its color; and what is calculated from what.
LETTERS = {  # place, letter, words, color
    "loss": ((0, 2), "loss", "how wrong the answers are", MUTED), "neurons": ((0, 1), "$n$ and $N$", "new and old neurons", MUTED),
    "change": ((0, 0), "Change", "of the answers in a small test", MUTED),
    "learning": ((1, 1.5), "$L$", "strength of learning", LEARNING_COLOR), "forgetting": ((1, 0), "$F$", "strength of forgetting", FORGETTING_COLOR),
    "best": ((2, 0.75), "$d_{\\mathrm{best}}$", "the best difference", INK)}
CALCULATED_FROM = {"learning": ("loss", "neurons"), "forgetting": ("change",), "best": ("learning", "forgetting")}
LETTER_FILLS = {MUTED: "#f1f0ec", LEARNING_COLOR: "#e3eefb", FORGETTING_COLOR: "#fde9e0", INK: "white"}
HALF_WIDTH, HALF_HEIGHT = 0.36, 0.36  # of a frame


def chart_what_comes_from_what() -> None:
    """All letters of the formula with arrows from what is known to what is calculated."""
    figure, axis = plt.subplots(figsize=(9.6, 3.2))
    for (x, y), letter, words, color in LETTERS.values():
        axis.add_patch(matplotlib.patches.FancyBboxPatch((x - HALF_WIDTH, y - HALF_HEIGHT), 2 * HALF_WIDTH, 2 * HALF_HEIGHT, boxstyle="round,pad=0,rounding_size=0.06",
                                                         facecolor=LETTER_FILLS[color], edgecolor=color, lw=1.5, zorder=3))
        axis.text(x, y + 0.11, letter, ha="center", va="center", fontsize=13, color=INK, zorder=4)
        axis.text(x, y - 0.19, words, ha="center", va="center", fontsize=8.5, color=INK, zorder=4)
    for result, sources in CALCULATED_FROM.items():
        (end_x, end_y), _, _, color = LETTERS[result]
        for source in sources:
            (start_x, start_y), *_ = LETTERS[source]
            axis.annotate("", (end_x - HALF_WIDTH - 0.01, end_y), (start_x + HALF_WIDTH, start_y), zorder=2, arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.6, "shrinkA": 0, "shrinkB": 0})
    for x, title in enumerate(("known or measured before", "calculated", "the result")):
        axis.text(x, 2.62, title, ha="center", fontsize=10, color=MUTED)
    axis.set(xlim=(-0.38, 2.38), ylim=(-0.42, 2.85))
    axis.axis("off")
    save_chart(figure, "022-what-comes-from-what.png")


def chart_best_places(layers: list[Layer]) -> None:
    """Twelve measured layers, everything in % of the highest learning of the layer."""
    figure, axes = plt.subplots(len(SHOWN_SIZES), len(TASKS), figsize=(11.5, 7.6), sharex=True, sharey=True)
    for row, neurons in zip(axes, SHOWN_SIZES):
        for axis, (task, title) in zip(row, TASKS.items()):
            layer = named(layers, task, neurons, neurons)
            draw_best_places(axis, layer)
            draw_measured(axis, layer, 0.8, 3.2, 100 / layer.learning().max())
            places = f"measured {measured_best(layer):.2f}, formula {difference_before_training(layer):.2f}"
            axis.set_title(f"{title}\n{places}" if neurons == SHOWN_SIZES[0] else places, fontsize=9)
            axis.set(xlim=(0, 0.82), ylim=(-12, 112))
        row[0].set_ylabel(f"{neurons} neurons\n\n% of the highest learning")
    for axis in axes[-1]:
        axis.set_xlabel("difference d")
    legend_above(figure, axes[0, 0], 4)
    save_chart(figure, "022-best-place-in-12-layers.png")


def chart_how_many(layers: list[Layer]) -> None:
    """What every new neuron brings, in % of what it brings when the layer is doubled."""
    figure, axes = plt.subplots(1, len(TASKS), figsize=(11.5, 2.9), sharey=True)
    for axis, (task, title) in zip(axes, TASKS.items()):
        grown = by_growth(layers, task)
        axis.axvline(1, color=MUTED, lw=1.2, ls="--")
        axis.plot(list(grown), [mean_of(group, partial(gain_of_a_new_neuron, layers)) for group in grown.values()], "o-", ms=6, lw=1.8, color=INK)
        axis.set(title=title, xlabel="new neurons for every old one", xlim=(0.2, 4.2), ylim=(0, 125))
    axes[0].text(1.06, 10, "doubled", fontsize=9, color=MUTED)
    axes[0].set_ylabel("net gain of every new neuron,\n% of that when doubled")
    figure.tight_layout()
    save_chart(figure, "022-how-many-neurons.png")


def mark_generations(axis, generations: int, numbered: bool) -> None:
    """Ticks and gray lines where a generation ends, and the numbers of the generations above."""
    axis.set(xlim=(0, EPOCHS_PER_GENERATION * generations), xticks=range(0, EPOCHS_PER_GENERATION * generations + 1, EPOCHS_PER_GENERATION))
    axis.grid(False, axis="x")
    for end in range(EPOCHS_PER_GENERATION, EPOCHS_PER_GENERATION * generations, EPOCHS_PER_GENERATION):
        axis.axvline(end + 0.5, color="#cccccc", lw=0.8, zorder=0)
    if numbered:
        above = axis.secondary_xaxis("top")
        above.set_xticks([EPOCHS_PER_GENERATION * (generation + 0.5) for generation in range(generations)], range(1, generations + 1))
        above.tick_params(length=0)
        above.set_xlabel("generation")


def chart_before_and_now(search: dict[str, dict]) -> None:
    """The test accuracy of every seed that is finished in both versions, and the two means."""
    figure, axis = plt.subplots(figsize=(8.6, 4.2))
    before, now = (100 * np.array(list(of_version.values())) for of_version in test_accuracies(search))
    axis.plot([0, 1], [before, now], color="#c9c8c3", lw=1.2, zorder=1)
    for place, accuracies, color, side in ((0, before, BEFORE_COLOR, -1), (1, now, NOW_COLOR, 1)):
        axis.plot([place] * len(accuracies), accuracies, "o", ms=8, color=color, mec="white", mew=1, zorder=3)
        axis.plot([place - 0.14, place + 0.14], [accuracies.mean()] * 2, color=color, lw=6, solid_capstyle="butt", zorder=2)
        axis.text(place + 0.19 * side, accuracies.mean(), f"{accuracies.mean():.1f}%", ha="right" if side < 0 else "left", va="center", fontsize=22, fontweight="bold", color=INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 3})
    axis.set(xlim=(-0.7, 1.7), ylim=(math.floor(before.min()) - 1, math.ceil(now.max()) + 1), ylabel="test accuracy, %")
    axis.set_xticks([0, 1], ["Before:\nold way to add neurons", "Now:\ncopies with the calculated difference"], fontsize=12, color=INK)
    axis.tick_params(axis="x", length=0)
    axis.grid(False, axis="x")
    figure.tight_layout()
    save_chart(figure, "022-before-and-now.png")


def chart_growingnn(search: dict[str, dict]) -> None:
    """Every whole training, one row for every seed that is finished in both versions. Dots under the curves: the search added neurons."""
    seeds = list(search["now"])
    figure, rows = plt.subplots(len(seeds), 2, figsize=(8.6, 0.9 + 1.95 * len(seeds)), sharex=True, sharey="col", squeeze=False, width_ratios=(3, 2))
    for (left, right), seed in zip(rows, seeds):
        for version, color, title, height in (("before", BEFORE_COLOR, "before: old way to add neurons", 21), ("now", NOW_COLOR, "now: copies with the calculated difference", 27)):
            run = search[version][seed]
            epochs, validation = np.arange(1, len(run["validation"]) + 1), 100 * np.array(run["validation"])
            grown = [EPOCHS_PER_GENERATION * (generation + 1) for generation, (name, _) in enumerate(run["actions"]) if name == "AddNeurons"]
            left.plot(epochs, validation, color=color, lw=1.5, label=title)
            left.plot(grown, [height] * len(grown), "o", ms=7, color=color, zorder=3)
            right.plot(epochs, np.array(run["parameters"]) / 1000, color=color, lw=1.8)
        for axis in (left, right):
            mark_generations(axis, len(epochs) // EPOCHS_PER_GENERATION, numbered=seed == seeds[0])
        left.set_ylabel(f"seed {seed}", fontsize=12, fontweight="bold")
    rows[0, 0].plot([], [], "o", ms=7, color=MUTED, label="neurons added here")
    rows[0, 0].set(ylim=(17, 80), yticks=(40, 50, 60, 70, 80))
    rows[0, 1].set_ylim(0, None)
    rows[0, 1].set_xticks(epochs[2 * EPOCHS_PER_GENERATION - 1::2 * EPOCHS_PER_GENERATION])
    for axis, title in zip(rows[0], ("validation accuracy, %", "parameters, thousands")):
        axis.set_title(title, fontsize=12, pad=8)
    for axis in rows[-1]:
        axis.set_xlabel("epoch")
    legend_above(figure, rows[0, 0], 3)
    save_chart(figure, "022-growingnn-training.png")


def draw_charts(results: Results) -> None:
    layers, example = results.layers, named(results.layers, *EXAMPLE)
    chart_copying_a_neuron()
    chart_measurements(layers)
    chart_two_functions(layers)
    chart_long_training(results.long_training)
    chart_what_comes_from_what()
    chart_derivation(example)
    chart_best_places(layers)
    chart_before_and_now(results.growingnn["search"])
    chart_growingnn(results.growingnn["search"])
    chart_how_many(layers)
    chart_learning_against_no_new_neurons(layers)


# ---------------------------------------------------------------- the numbers and the tables of the text

def number(value: float, digits: int = 3) -> str:
    """With this many significant digits and never with an exponent."""
    return np.format_float_positional(value, digits, fractional=False, trim="-")


def span(values, digits: int = 2) -> str:
    values = list(values)
    return f"{number(min(values), digits)} to {number(max(values), digits)}"


def listed(values) -> str:
    *first, last = values
    return f"{', '.join(first)} and {last}"


def table(rows: list[tuple]) -> str:
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def task_rows(layers: list[Layer]) -> str:
    return table([(title, *TASK_DESCRIPTIONS[task], " or ".join(map(str, sorted({layer.networks for layer in of_task(layers, task)})))) for task, title in TASKS.items()])


SHAPE_NAMES = {"logarithm": ("**Logarithm**", "${[[L]] \\cdot \\ln(d / d_0)}$"), "power": ("Power", "${a \\cdot d^{\\,b}}$"),
               "hyperbola": ("Hyperbola", "${a \\cdot d / (d + b)}$"), "exponential": ("Exponential", "${a \\cdot (1 - e^{-d / b})}$"),
               "root": ("Square root", "${a \\cdot \\sqrt{d}}$")}  # with {} around it a formula stays on one line


def rule_of_a_shape(shape: str) -> Rule:
    return derived_difference if shape == "logarithm" else partial(derived_with_another_shape, shape=shape)


def shape_rows(layers: list[Layer]) -> str:
    errors = {shape: np.mean([learning_fit(layer, moment, shape).error for layer in layers for moment in layer.moments]) for shape in LEARNING_SHAPES}
    return table([(*names, f"{100 * errors[shape]:.1f}%", f"{mean_score(layers, rule_of_a_shape(shape)):.1f}%") for shape, names in SHAPE_NAMES.items()])


def example_calculation(layer: Layer) -> dict[str, str]:
    """F, L and the best difference of one layer. Every step uses the rounded numbers of the steps before, like a reader with a calculator."""
    loss, change = number(layer.loss_before, 4), number(layer.change_in_percent())
    forgetting, learning = number(float(change) ** 2), number(layer.added * float(loss) / (LEARNING_CONSTANT * layer.neurons))
    best = {f"{difference:.2f}" for difference in (best_difference(float(learning), float(forgetting)), difference_before_training(layer),
                                                   (layer.added * float(loss) / (4 * LEARNING_CONSTANT * layer.neurons * float(change) ** 2)) ** (1 / 4))}
    assert len(best) == 1, "the rounded numbers must lead to the same difference"
    return {"example_loss": loss, "example_change": change, "example_forgetting": forgetting, "example_learning": learning, "example_best": best.pop()}


def move_with_another_test(layer: Layer, test: float) -> float:
    """How far our difference moves, in %, when the small test is made with another difference."""
    return 100 * abs(difference_before_training(layer, test=test) / difference_before_training(layer) - 1)


def score_rows(results: Results) -> str:
    """Our formula, two fixed numbers, and two rules that need many trainings."""
    layers = results.layers
    fixed, for_all = best_fixed_number(layers), best_fixed_number_for_the_sets(results.sets_for_the_constant)
    rules = {"**our formula**": difference_before_training, f"always {fixed:g}, the best fixed number for the {len(layers)} layers": partial(fixed_number, difference=fixed),
             f"always {for_all:g}, the best fixed number for all sets together": partial(fixed_number, difference=for_all), "our formula with the measured $[[L]]$": derived_difference}
    rows = [(name, *(f"{mean_score(group, rule):.1f}" for group in (layers, results.other_networks, results.new_sizes))) for name, rule in rules.items()]
    rows[0] = (rows[0][0], *(f"**{value}**" for value in rows[0][1:]))
    return table([*rows, ("the place where learning(d) = forgetting(d), with the measured $[[L]]$ and $d_0$", f"{mean_score(layers, meeting_of_the_functions):.1f}", "–", "–")])


def grown_scores(grown: list[GrownLayer]) -> dict[str, np.ndarray]:
    """For every task the mean score of every fixed difference, of the longer formula and, as the last one, of ours."""
    return {task: np.mean([one.scores() for one in grown if one.layer.task == task], axis=0) for task in (TASKS | MORE_TASKS)}


def scores_of_both_groups(results: Results) -> tuple[np.ndarray, np.ndarray]:
    """The same for all tasks of the small networks together, where every task counts the same, and for the deeper networks."""
    return np.mean(list(grown_scores(results.grown).values()), axis=0), np.nanmean([one.scores() for one in results.grown_deeper], axis=0)


def scores_of_two_formulas(grown: list[GrownLayer], as_a_loss: bool) -> list[float]:
    """The longer formula and ours, with both ways to count the forgetting."""
    return np.nanmean([one.scores(one.layer.size_of_the_answers if as_a_loss else 1)[FIXED_DIFFERENCES:] for one in grown], axis=0).tolist()


def two_lowest(deeper: list[GrownLayer]) -> list[GrownLayer]:
    """The two kinds of deeper networks in which our formula has the lowest scores."""
    return sorted(deeper, key=lambda one: one.scores()[-1])[:2]


def scores_of_a_matrix(grown: list[GrownLayer], name: str, constants: np.ndarray) -> np.ndarray:
    """The score when the Change of our formula is that of another matrix, or another norm of it: one row for every layer, one column for
    every constant."""
    reached = []
    for one in grown:
        difference = best_difference(strength_before_training(one.layer, constants), (100 * one.matrices[name]) ** 2)
        reached.append(np.nanmean([score(one.layer, difference, moment) for moment in one.layer.moments], axis=0))
    return np.array(reached)


def best_constant(grown: list[GrownLayer], name: str) -> float:
    """The constant with which this matrix gives the best mean score."""
    tried = np.geomspace(1e-5, 1e5, 800)
    return float(tried[np.nanmean(scores_of_a_matrix(grown, name, tried), axis=0).argmax()])


def score_of_a_matrix(grown: list[GrownLayer], name: str, constant: float) -> float:
    return float(np.nanmean(scores_of_a_matrix(grown, name, np.array([constant]))))


def one_after_another(deeper: list[GrownLayer]) -> list[GrownLayer]:
    """The deeper networks in which every layer sends its signal only to the next one."""
    return [one for one in deeper if "sent_to_the_next_layer" in one.matrices]


def gains_of_a_new_neuron(layers: list[Layer], growth: float) -> list[float]:
    """One mean for every task."""
    return [mean_of(by_growth(layers, task)[growth], partial(gain_of_a_new_neuron, layers)) for task in TASKS]


def facts_about_the_choices(results: Results) -> dict[str, str]:
    """Everything behind the four things in the formula, its one constant and the forgetting like the fourth power."""
    sets, in_the_loss = results.sets_for_the_constant, scores_when_forgetting_counts_as_a_loss(results)
    measured, near, without = sum(sets, []), constants_that_are_almost_as_good(results), constants_without_one_set(results)
    powers = powers_of_the_best_difference(measured)
    _, added, neurons, loss, change = powers
    return {
        "all_count": str(len(measured)), "earlier_count": str(sum(map(len, results.earlier))), "set_count": NUMBER_WORDS[len(sets)],
        "power_added": f"{added:.2f}", "power_neurons": f"{-neurons:.2f}", "power_loss": f"{loss:.2f}", "power_change": f"{-change:.2f}",
        "best_constant": f"{TRIED_CONSTANTS[scores_of_the_constants(results).mean(axis=0).argmax()]:.0f}", "constant_low": f"{near.min():.0f}", "constant_high": f"{near.max():.0f}",
        "constants_without": f"{min(constant for constant, _ in without):.0f} to {max(constant for constant, _ in without):.0f}", "lost_without": f"{max(lost for _, lost in without):.0f}",
        "real_power_score": f"{scores_of_the_constants(results, difference_with_the_real_power).mean(axis=0).max():.1f}",
        "ours_all_sets": f"{mean_score_of_the_sets(sets, difference_before_training):.1f}",
        "constant_in_the_loss": f"{TRIED_CONSTANTS[in_the_loss.argmax()]:.0f}", "score_in_the_loss": f"{in_the_loss.max():.1f}",
        "smaller_in_the_loss": f"{(TRIED_CONSTANTS[in_the_loss.argmax()] / TRIED_CONSTANTS[scores_of_the_constants(results).mean(axis=0).argmax()]) ** (1 / 4):.1f}",
        "free_score": f"{mean_score_of_the_sets(sets, partial(difference_with_free_powers, powers=powers)):.1f}", "longer_score": f"{score_of_the_longer_formula(results):.1f}",
        **{name: " and ".join(f"{reached:.0f}" for reached in reversed(scores_of_two_formulas(results.grown, as_a_loss))) for name, as_a_loss in (("short_and_long", False), ("short_and_long_as_a_loss", True))},
    }


KINDS_OF_THE_SMALL_TEST = {"numbers": ("synthetic",), "pictures": ("images", "images_sgd"), "text": ("language",)}


def difference_with_fewer_examples(networks: list[dict], kind: str, examples: str) -> np.ndarray:
    """The best difference with *examples* ("first_100" or "random_100") as a multiple of the one with 2,000 examples. It
    grows like Change^(-1/2)."""
    return np.array([(network[examples] / network["examples_2000"]) ** -0.5 for network in networks if network["task"] in KINDS_OF_THE_SMALL_TEST[kind]])


def facts_about_the_number_of_examples(networks: list[dict]) -> dict[str, str]:
    """In 8 of 10 networks, and in all of them."""
    middle, everything = {}, {}
    for kind in KINDS_OF_THE_SMALL_TEST:
        ratios = difference_with_fewer_examples(networks, kind, "first_100")
        middle[kind], everything[kind] = span(np.quantile(ratios, [0.1, 0.9])), span(ratios)
    random_pictures = difference_with_fewer_examples(networks, "pictures", "random_100")
    return {"small_test_networks": str(len(networks)), "small_test_numbers": everything["numbers"], "small_test_text": everything["text"],
            "small_test_pictures": middle["pictures"], "small_test_pictures_all": everything["pictures"], "random_pictures": span(random_pictures)}


def facts_about_the_small_test(layers: list[Layer]) -> dict[str, str]:
    """What another difference in the small test would change."""
    with_a_corner, smooth = ([layer for layer in layers if (layer.activation == CORNER) == corner] for corner in (True, False))
    return {
        **{name: f"{max(move_with_another_test(layer, test) for layer in group for test in OTHER_TESTS):.0f}" for name, group in (("test_moves_corner", with_a_corner), ("test_moves_smooth", smooth))},
        "score_other_tests": " and ".join(f"{mean_score(layers, partial(difference_before_training, test=test)):.0f}" for test in OTHER_TESTS),
        "score_small_test": f"{mean_score(with_a_corner, partial(difference_before_training, test=SMALLEST_TEST)):.0f}",
        "smooth_powers": f"{min(map(measured_power, smooth)):.2f} to {max(map(measured_power, smooth)):.2f}", "corner_powers": f"{min(map(measured_power, with_a_corner)):.2f} to {max(map(measured_power, with_a_corner)):.2f}",
    }


def with_its_error(values: list[float]) -> str:
    """The mean of differences between accuracies in points, with its standard error."""
    return f"{100 * statistics.mean(values):.1f} ± {standard_error(values):.1f}"


def standard_error(values: list[float]) -> float:
    return 100 * statistics.stdev(values) / math.sqrt(len(values))


def verdict(differences: list[float]) -> str:
    """Better or worse only when the mean difference is more than two standard errors away from zero, the rule of Experiment 036."""
    if len(differences) < 3:
        return "too early to say"
    mean, error = 100 * statistics.mean(differences), standard_error(differences)
    return "better" if mean > 2 * error else "worse" if mean < -2 * error else "no clear difference"


def differences_of_the_seeds(before: dict[str, float], now: dict[str, float]) -> list[float]:
    return [now[seed] - before[seed] for seed in now]


def test_accuracies(search: dict[str, dict]) -> tuple[dict[str, float], dict[str, float]]:
    """Of the seeds that are finished in both versions."""
    return tuple({seed: search[version][seed]["test"] for seed in search["now"]} for version in ("before", "now"))


def regression_is_good(regression: dict) -> bool:
    return min(regression["now"].values()) >= min(regression["earlier"]) - ALLOWED_LOSS_OF_THE_REGRESSION


def leads_of_the_generations(search: dict[str, dict], seed: str) -> np.ndarray:
    """How much higher the validation accuracy is now, as the mean of the last epochs of every generation."""
    difference = np.array(search["now"][seed]["validation"]) - np.array(search["before"][seed]["validation"])
    return difference.reshape(-1, EPOCHS_PER_GENERATION)[:, -LAST_EPOCHS:].mean(axis=1)


def sentence_about_the_usual_test(regression: dict) -> str:
    """The test of the whole library on CIFAR-10. Its network never gets new neurons, so it only shows if the change broke something else."""
    if not regression["now"]:
        return "The usual CIFAR-10 test of growingnn, which shows if the change broke something else, is still training."
    result = "is as good as before" if regression_is_good(regression) else "is worse than before"
    return f"The usual CIFAR-10 test of growingnn, which shows if the change broke something else, {result}: {100 * regression['now']['1']:.1f}% instead of {100 * regression['earlier'][0]:.1f}%."


def note_that_it_is_partial(runs: dict) -> str:
    finished = len(runs["search"]["now"])
    if finished == SEEDS:
        return ""
    return (f"> [!NOTE] **Not finished yet:** {finished} of {SEEDS} seeds are done ({runs['updated'].replace('T', ', ')}). On 20 December the same formula was already tested with {SEEDS} seeds. "
            f"It was better with every seed, by {100 * statistics.mean(runs['search_on_20_december']):.1f} points on average.\n\n")


def facts_about_growingnn(runs: dict) -> dict[str, str]:
    before, now = test_accuracies(runs["search"])
    actions = {version: [action for seed in now for action in runs["search"][version][seed]["actions"]] for version in ("before", "now")}
    added = {version: [100 * change for name, change in of_version if name == "AddNeurons"] for version, of_version in actions.items()}
    sizes = {version: statistics.mean(runs["search"][version][seed]["parameters"][-1] for seed in now) / 1000 for version in ("before", "now")}
    same = runs["same_actions"]
    return {
        "partial": note_that_it_is_partial(runs), "seeds_so_far": "" if len(now) == SEEDS else f" ({len(now)} of {SEEDS} seeds so far)",
        "usual_test": sentence_about_the_usual_test(runs["regression"]), "search_difference": with_its_error(differences_of_the_seeds(before, now)),
        "same_size_before": f"{100 * statistics.mean(same['before'].values()):.1f}", "same_size_now": f"{100 * statistics.mean(same['now'].values()):.1f}",
        "search_before": f"{100 * statistics.mean(before.values()):.1f}", "search_now": f"{100 * statistics.mean(now.values()):.1f}",
        "size_before": f"{sizes['before']:.0f}", "size_now": f"{sizes['now']:.0f}",
        "lost_before": f"{-statistics.mean(added['before']):.0f}", "changed_now": f"{max(map(abs, added['now'])):.1f}",
        "chosen_before": f"{len(added['before'])} of {len(actions['before'])}", "chosen_now": f"{len(added['now'])} of {len(actions['now'])}",
        "same_size_loss": f"{-100 * statistics.mean(differences_of_the_seeds(same['before'], same['now'])):.1f}",
    }


def check_claims_about_growingnn(runs: dict) -> None:
    before, now = test_accuracies(runs["search"])
    same = runs["same_actions"]
    assert set(same["before"]) == set(same["now"]) and len(same["now"]) == SEEDS and verdict(differences_of_the_seeds(same["before"], same["now"])) == "worse"
    assert all(difference > 0 for difference in differences_of_the_seeds(before, now))  # better with every seed
    leads = np.array([leads_of_the_generations(runs["search"], seed) for seed in now])
    assert np.abs(leads[:, :3].mean(axis=0)).max() < 0.02 and leads[:, 3:].min() > 0  # the same in three generations, then ahead in every run
    assert all(difference > 0 for difference in runs["search_on_20_december"]) and len(runs["search_on_20_december"]) == SEEDS
    assert len(now) < SEEDS or verdict(differences_of_the_seeds(before, now)) == "better"
    assert not runs["regression"]["now"] or regression_is_good(runs["regression"])


def cost_of_exact_copies(layer: Layer) -> float:
    """How much worse exact copies end than no new neurons, in % of the loss before."""
    return -100 * layer.learning_against_no_new_neurons()[0] / layer.loss_before


def net_gain_against_no_new_neurons(layer: Layer) -> float:
    """At the best difference from the measurements, in % of the loss before."""
    return 100 * layer.net_gain(measured_best(layer)) / layer.loss_before - cost_of_exact_copies(layer)


def smallest_difference_that_learns(learning: np.ndarray, differences: np.ndarray) -> float:
    return float(differences[1:][learning[1:] > 0].min())


def facts_about_no_new_neurons(layers: list[Layer]) -> dict[str, str]:
    """What changes when learning is measured against the network that got no new neurons, and not against exact copies."""
    text, losing = named(layers, "language", 16, 16), [layer for layer in layers if net_gain_against_no_new_neurons(layer) <= 0]
    return {
        "copies_worse": str(sum(cost_of_exact_copies(layer) > 0 for layer in layers)), "copies_cost_most": f"{max(map(cost_of_exact_copies, layers)):.1f}",
        **{f"cost_{task}": f"{abs(cost_of_exact_copies(named(layers, task, 16, 16))):.1f}" for task in TASKS},
        "text_learns_from": f"{smallest_difference_that_learns(text.learning_against_no_new_neurons(), text.differences):g}",
        "text_learned_from": f"{smallest_difference_that_learns(text.learning(), text.differences):g}",
        "still_gain": str(len(layers) - len(losing)), "losing": str(len(losing)), "losing_most": f"{-min(map(net_gain_against_no_new_neurons, losing)):.1f}",
        "losing_neurons": str(min(map(neurons_of, losing))),
    }


def facts(results: Results) -> dict[str, str]:
    layers, others, new = results.layers, results.other_networks, results.new_sizes
    example, fixed = named(layers, *EXAMPLE), best_fixed_number(layers)
    always_best, all_scores = partial(fixed_number, difference=fixed), scores(layers, difference_before_training)
    with_mistakes = {times: mean_score(layers, partial(difference_before_training, constant=LEARNING_CONSTANT / times)) for times in (1 / 10, 1 / 2, 2, 10)}
    small, deeper = scores_of_both_groups(results)
    fixed_in_the_new, both = results.grown[0].layer.differences, np.mean(scores_of_both_groups(results), axis=0)
    best_small, best_deeper = (int(reached[:FIXED_DIFFERENCES].argmax()) for reached in (small, deeper))
    each_layer = np.array([one.scores() for one in results.grown])
    said = {kind: [part for one in results.grown if one.layer.kind == kind for part in one.forgetting_for_the_change] for kind in ("numbers", "classes")}
    allowed = strength_before_training(example) / 4
    return {
        "layer_count": str(len(layers)), "other_count": str(len(others)), "new_count": str(len(new)),
        "ours": f"{mean_score(layers, difference_before_training):.0f}", "number_score": f"{mean_score(layers, always_best):.0f}",
        "ours_other": f"{mean_score(others, difference_before_training):.0f}", "number_other": f"{mean_score(others, always_best):.0f}",
        "best_number_other_score": f"{mean_score(others, partial(fixed_number, difference=best_fixed_number(others))):.0f}",
        "best_number": f"{fixed:g}", "best_number_other": f"{best_fixed_number(others):g}",
        "fixed_tenth": f"{mean_score(layers, fixed_number):.0f}",
        "example_networks": str(example.networks),
        "example_learning_read": number(learning_fit(example).strength),
        "example_best_read": f"{derived_difference(example):.2f}", **example_calculation(example),
        "example_allowed": number(allowed, 2), "example_allowed_change": number(100 * math.sqrt(allowed), 2),
        "main_networks": str(named(layers, "synthetic", 16, 16).networks), "difference_count": str(len(example.differences)), "task_rows": task_rows(layers),
        "long_networks": str(results.long_training["synthetic"]["networks"]), "long_networks_text": str(results.long_training["language"]["networks"]),
        **{f"waits_{task}": f"{waits(case).min():.0f} to {waits(case).max():.0f}" for task, case in results.long_training.items()},
        "shape_rows": shape_rows(layers), "derived_score": f"{mean_score(layers, derived_difference):.0f}", "double": f"{2 ** (1 / 4):.2f}",
        "grown_count": str(len(results.grown)), **facts_about_the_choices(results), **facts_about_the_small_test(layers),
        **facts_about_the_number_of_examples(results.small_test),
        **{name: f"{mean_score([layer for layer in results.hard_to_learn if layer.task == task], difference_before_training):.0f}" for name, task in zip(("noise_score", "chance_score"), HARD_TO_LEARN)},
        **{name.replace("answers", "norm"): f"{score_of_a_matrix(results.grown, name, best_constant(results.grown, name)):.0f}"
           for name in results.grown[0].matrices if name.startswith("answers_") and name != "answers_frobenius"},
        "norm_ours": f"{score_of_a_matrix(results.grown, 'answers_frobenius', best_constant(results.grown, 'answers_frobenius')):.0f}",
        "constant_of_the_answers": f"{best_constant(results.grown, 'answers_frobenius'):.0f}",
        **{name: f"{np.mean([part_of_the_highest_learning(layer, difference_before_training(layer)) for layer in group]):.0f}"
           for name, group in (("reached", layers), ("reached_images", of_task(layers, "images")), ("reached_images_sgd", of_task(layers, "images_sgd")))},
        "reached_best": f"{np.mean([part_of_the_highest_learning(layer, measured_best(layer)) for layer in layers]):.0f}",
        **{name: f"{np.median([real_forgetting(layer) for layer in layers if (layer.activation == CORNER) == corner]):.1f}" for name, corner in (("real_corner", True), ("real_smooth", False))},
        "largest_test_change": f"{max(layer.change_in_percent() for layer in [*others, *(one.layer for one in results.grown_deeper)]):.0f}",
        "big_tests": str(sum(layer.change_in_percent() > 10 for layer in others)),
        "doubled_forgetting": span(layer.strength_of_forgetting() for layer in layers if layer.growth == 1),
        "ours_exact": f"{mean_score(layers, difference_before_training):.1f}",
        **{f"best_{when}{name}": f"{np.mean([measured_best(layer, moment) for layer in group]):.2f}" for name, group in (("", layers), ("_other", others)) for when, moment in (("early", 0), ("late", -1))},
        "moments_other": span(np.round(np.nanmean(scores(others, difference_before_training), axis=0))),
        "above_the_start": str(sum(measured_best(layer) > training_fit(layer).first_start for layer in layers)),
        "score_rows": score_rows(results), "task_scores": listed(f"{mean_score(of_task(layers, task), difference_before_training):.0f}" for task in TASKS),
        "deeper_count": str(len(results.grown_deeper)), "deeper_networks": str(sum(one.layer.networks for one in results.grown_deeper) + 1),
        "dead_loss": f"{results.dead_network['loss_before']:.1f}", "revived_loss": f"{results.dead_network['loss'][-1][-1]:.2f}",
        "grown_number": f"{fixed_in_the_new[best_small]:g}", "grown_ours": f"{small[-1]:.0f}", "grown_best_number": f"{small[best_small]:.0f}",
        "lowest_ours": f"{each_layer[:, -1].min():.0f}", "lowest_fixed": f"{each_layer[:, best_small].min():.0f}",
        "deeper_number": f"{fixed_in_the_new[best_deeper]:g}", "deeper_ours": f"{deeper[-1]:.0f}", "deeper_best_number": f"{deeper[best_deeper]:.0f}",
        "both_best_number": f"{both[:FIXED_DIFFERENCES].max():.0f}", "both_ours": f"{both[-1]:.0f}",
        "two_lowest": " and ".join(f"{one.scores()[-1]:.0f}" for one in two_lowest(results.grown_deeper)),
        "deeper_number_in_small": f"{small[best_deeper]:.0f}", "grown_number_in_deeper": f"{deeper[best_small]:.0f}",
        "gain_two": span(gains_of_a_new_neuron(layers, 2)), "gain_four": span(gains_of_a_new_neuron(layers, 4)),
        "low_score": str(LOW_SCORE), "low_cases": str((all_scores < LOW_SCORE).sum()), "low_cases_early": str((all_scores[:, 0] < LOW_SCORE).sum()), "all_cases": str(all_scores.size),
        "few_score": f"{mean_score(with_few_differences(layers), difference_before_training):.1f}",
        "one_change": " and ".join(f"{mean_score(with_one_random_change(group), difference_before_training):.1f}% instead of {mean_score(group, difference_before_training):.1f}%"
                                   for group in (others, new)),
        "derived_other": f"{mean_score(others, derived_difference):.0f}", "derived_new": f"{mean_score(new, derived_difference):.0f}",
        **{name: f"{with_mistakes[times]:.0f}" for name, times in (("half_wrong", 1 / 2), ("twice_wrong", 2), ("tenth", 1 / 10), ("ten_times", 10))},

        **{f"said_{kind}": " to ".join(dict.fromkeys(f"{limit:.2f}" for limit in (min(parts), max(parts)))) for kind, parts in said.items()},
        "range_best": span(map(difference_before_training, layers)), "range_learning": span(map(strength_before_training, layers)),
        "range_forgetting": span(layer.strength_of_forgetting() for layer in layers), "range_loss": span(layer.loss_before for layer in layers),
        "range_added": f"{min(layer.added for layer in layers)} to {max(layer.added for layer in layers)}", "range_change": span(layer.change_in_percent() for layer in layers),
        "range_size": span(layer.size_of_the_answers for layer in sum(results.sets_for_the_constant, []) if layer.kind == "numbers"),
        **facts_about_growingnn(results.growingnn), **facts_about_no_new_neurons(layers),
        "L": f"\\textcolor{{{LEARNING_COLOR}}}{{L}}", "F": f"\\textcolor{{{FORGETTING_COLOR}}}{{F}}",  # last, because other values contain them
    }


def filled(text: str, values: dict[str, str]) -> str:
    unused = [name for name in values if f"[[{name}]]" not in text]
    assert not unused, f"the text does not use {unused}"
    for name, value in values.items():
        text = text.replace(f"[[{name}]]", value)
    assert "[[" not in text, text[text.index("[["):][:60]
    return text


# ---------------------------------------------------------------- claims that the text makes in words

def check_claims_about_no_new_neurons(layers: list[Layer]) -> None:
    for layer in layers:  # the best measured difference does not depend on what learning is compared with
        assert (layer.learning() - layer.forgetting).argmax() == (layer.learning_against_no_new_neurons() - layer.forgetting).argmax()
    examples = {task: cost_of_exact_copies(named(layers, task, 16, 16)) for task in TASKS}
    assert examples.pop("images_sgd") < 0 < min(examples.values())  # in the figure exact copies are worse, except with images and SGD
    losing = [layer for layer in layers if net_gain_against_no_new_neurons(layer) <= 0]
    assert {layer.task for layer in losing} == {"images", "images_sgd", "language"}  # every layer on made-up data gains
    assert all(net_gain_against_no_new_neurons(layer) > 0 for layer in layers if neurons_of(layer) < min(map(neurons_of, losing)))


def check_claims(results: Results) -> None:
    layers, others, new = results.layers, results.other_networks, results.new_sizes
    check_claims_about_no_new_neurons(layers)
    assert all(len(of_task(layers, task)) == 35 for task in TASKS) and (min(map(neurons_of, layers)), max(map(neurons_of, layers))) == (2, 96)
    assert {min(layer.growth for layer in layers), max(layer.growth for layer in layers)} == {0.25, 4} and max(layers[0].differences) == 2
    assert EXAMPLE == ("language", 16, 16) and (TEST_DIFFERENCE, LEARNING_CONSTANT) == (0.1, 150)  # the text writes these numbers out
    assert f"{600 ** (-1 / 4):.1f}" == "0.2" and f"{4 ** (1 / 4):.1f}" == "1.4" and f"{10 ** (2 / 4):.1f}" == "3.2" and f"{math.exp(1 / 4):.2f}" == "1.28"
    check_claims_about_the_functions(layers)
    check_claims_about_the_number_of_examples(results.small_test)
    check_claims_about_the_strengths(results)
    check_claims_about_the_choices(results)
    check_claims_about_the_new_networks(results)
    check_claims_about_growingnn(results.growingnn)
    assert all(case["differences"][0] == 0 for case in results.long_training.values())
    assert all(waits(results.long_training[task]).max() < 1.15 * waits(results.long_training[task]).min() for task in ("synthetic", "language"))
    for layer in layers + others + new:
        assert math.isclose(difference_in_one_line(layer), difference_before_training(layer))
        assert math.isclose(layer.strength_of_forgetting() * difference_before_training(layer) ** 4, layer.growth * layer.loss_before / 600)  # the answers may change by a fixed part of the loss
    for group in (layers, others, new):  # better than every fixed number, also than the one that is best there
        assert mean_score(group, difference_before_training) > mean_score_of_each(group, partial(fixed_number, difference=FIXED_NUMBERS)).max()
    assert mean_score(layers, difference_before_training) >= mean_score(layers, derived_difference)  # calculating L costs nothing there
    assert {named(layers, task, 16, 16).networks for task in TASKS if task != "language"} == {100}
    assert sum(layer.hidden_layers > 1 for layer in others) > 0.75 * len(others) and max(layer.hidden_layers for layer in others) == 8
    assert all(layer.networks == 1 for layer in others + new)
    assert all(np.allclose([difference for difference in layer.differences if difference >= 0.01], [0.01, 10**-1.5, 0.1, 10**-0.5, 1]) for layer in others)
    assert all(len(layer.differences) == len(FEW_DIFFERENCES) for layer in with_few_differences(layers))
    assert abs(mean_score(with_few_differences(layers), difference_before_training) - mean_score(layers, difference_before_training)) < 4
    assert all(90 < gain < 110 for gain in gains_of_a_new_neuron(layers, 0.5)) and max(gains_of_a_new_neuron(layers, 2)) < 100


def check_claims_about_the_number_of_examples(networks: list[dict]) -> None:
    assert {(network["task"], network["neurons"], network["seed"]) for network in networks} == {
        (task, neurons, seed) for tasks in KINDS_OF_THE_SMALL_TEST.values() for task in tasks for neurons in (4, 8, 16, 32, 64) for seed in (0, 1)}
    for kind in ("numbers", "text"):  # 100 examples are almost as good as 2,000
        assert all(0.85 < ratio < 1.1 for ratio in difference_with_fewer_examples(networks, kind, "first_100"))
    assert max(difference_with_fewer_examples(networks, "pictures", "random_100")) < 0.8  # random pictures: always too small


def check_claims_about_the_strengths(results: Results) -> None:
    layers, others = results.layers, results.other_networks
    for one in results.grown:  # what the formula says about the weights is what their matrices say
        assert abs(one.matrices["weights"] - change_of_the_weights(one.layer)) < 0.02
    assert f"{100 * math.sqrt(1 / 2):.0f}" == "71"
    middle = [read_against_calculated(of_task(layers, task))[1] for task in TASKS]  # the read L is several times bigger or smaller
    assert min(middle) < 0.5 and max(middle) > 2
    early, late = (np.mean([measured_best(layer, moment) for layer in layers]) for moment in (0, -1))
    assert PARTS_OF_THE_LONG_TRAININGS[0] == 0.1 and len(PARTS_OF_THE_LONG_TRAININGS) == 4
    assert abs(late / early - 1) < 0.1 and np.mean([measured_best(layer) for layer in others]) < 0.7 * np.mean([measured_best(layer, 0) for layer in others])  # only a long training changes the best difference


def check_claims_about_the_choices(results: Results) -> None:
    layers, others, new = results.layers, results.other_networks, results.new_sizes
    sets = results.sets_for_the_constant
    powers = powers_of_the_best_difference(sum(sets, []))
    assert all(abs(power - 0.25) < 0.1 for power in powers[1:] * (1, -1, 1, -1))
    ours = mean_score_of_the_sets(sets, difference_before_training)
    assert mean_score_of_the_sets(sets, partial(difference_with_free_powers, powers=powers)) < ours
    assert scores_when_forgetting_counts_as_a_loss(results).max() > score_of_the_longer_formula(results) - 0.5  # both are equally good when both were chosen for this way to count
    assert all(constant > 100 for constant, _ in constants_without_one_set(results)) and max(lost for _, lost in constants_without_one_set(results)) < 3
    assert scores_of_the_constants(results, difference_with_the_real_power).mean(axis=0).max() < ours
    for group in (others, new):  # one random change is enough
        assert abs(mean_score(group, difference_before_training) - mean_score(with_one_random_change(group), difference_before_training)) < 1.5
    assert all(abs(mean_score(layers, partial(difference_before_training, test=test)) - mean_score(layers, difference_before_training)) < 3 for test in OTHER_TESTS)
    wrong = {times: mean_score(layers, partial(difference_before_training, constant=LEARNING_CONSTANT / times)) for times in (1 / 10, 1 / 2, 2, 10)}
    assert max(wrong.values()) < mean_score(layers, difference_before_training) and min(wrong[1 / 2], wrong[2]) > 90 and wrong[10] < wrong[1 / 10] - 5  # a big mistake costs more when L is too big


def check_claims_about_the_new_networks(results: Results) -> None:
    assert {one.layer.task for one in results.grown} == set(TASKS | MORE_TASKS) and len(results.grown) == 30
    assert {(one.layer.neurons, one.layer.added) for one in results.grown} == {(4, 4), (16, 8), (16, 16), (16, 32), (64, 64)}
    assert all(np.allclose(one.layer.differences, [0, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7]) for one in results.grown + results.grown_deeper)
    assert {one.layer.name for one in results.grown_deeper} == {layer.name for layer in results.other_networks}
    dead = results.dead_network  # all differences below 0.3 leave it dead, all others bring it back
    assert [one.layer.name for one in results.grown_deeper if one.layer.networks == 1] == [dead["name"]] and {one.layer.networks for one in results.grown_deeper} == {1, 2}
    assert dead["largest_difference_between_two_answers"] == 0 and dead["differences"][-1] == 1 and [loss < 0.7 for loss in dead["loss"][-1]] == [difference >= 0.3 for difference in dead["differences"]]
    small, deeper = scores_of_both_groups(results)
    fixed = slice(0, FIXED_DIFFERENCES)
    assert all(reached[-1] > reached[fixed].max() for reached in (small, *grown_scores(results.grown).values()))  # better than the best fixed number, also in every task
    assert abs(deeper[-1] - deeper[fixed].max()) < 5 and ((small + deeper) / 2)[-1] - ((small + deeper) / 2)[fixed].max() > 10  # this one only as good, but the same formula for both
    assert small[fixed].argmax() != deeper[fixed].argmax()
    (longer, ours), (longer_as_a_loss, ours_as_a_loss) = (scores_of_two_formulas(results.grown, as_a_loss) for as_a_loss in (False, True))
    assert ours > longer and ours_as_a_loss < longer_as_a_loss  # each is better with the way to count for which it was made
    for one in two_lowest(results.grown_deeper):  # their learning jumps up and down from one difference to the next
        rises = np.diff(one.layer.learning()) > 0
        assert (rises[1:] != rises[:-1]).sum() >= 4
    assert sorted(one.scores()[-1] for one in results.grown_deeper)[2] > 50
    ours = score_of_a_matrix(results.grown, "answers_frobenius", best_constant(results.grown, "answers_frobenius"))
    norms = [name for name in results.grown[0].matrices if name.startswith("answers_")]
    assert max(score_of_a_matrix(results.grown, name, best_constant(results.grown, name)) for name in norms) - ours < 2  # no other norm is clearly better
    lined_up = one_after_another(results.grown_deeper)
    for name, lost in (("weights", 20), ("sent_to_the_next_layer", 5)):  # good in the small networks, bad with the same constant in the deeper ones
        constant = best_constant(results.grown, name)
        assert score_of_a_matrix(results.grown, name, constant) > 80 and score_of_a_matrix(lined_up, "answers_frobenius", best_constant(results.grown, "answers_frobenius")) - score_of_a_matrix(lined_up, name, constant) > lost


def check_claims_about_the_functions(layers: list[Layer]) -> None:
    assert all(layer.learning()[-1] < layer.learning().max() for layer in layers)  # very different copies learn less again
    assert all(layer.forgetting_at(big) < layer.strength_of_forgetting() * big**4 for layer in layers for big in (0.3, 0.5, 1.0))
    with_two_numbers = [mean_score(layers, rule_of_a_shape(shape)) for shape in LEARNING_SHAPES if shape != "root"]
    assert max(with_two_numbers) - min(with_two_numbers) < 2 and mean_score(layers, rule_of_a_shape("root")) < min(with_two_numbers)
    for layer in layers:
        for moment in layer.moments:  # at the highest place the network learns more than it forgets
            assert derived_difference(layer, moment) > math.exp(1 / 4) * learning_fit(layer, moment).second
    for layer in (named(layers, "images", 16, 16), named(layers, "images_sgd", 16, 16)):
        assert 0.25 < layer.learning_at(learning_fit(layer).second) / layer.learning().max() < 0.35
    tried = np.geomspace(0.02, 1, 100_000)  # the formula is the highest place of the two functions
    assert abs(tried[(0.03 * np.log(tried / 0.01) - 1.5 * tried**4).argmax()] - best_difference(0.03, 1.5)) < 1e-4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collect", action="store_true", help="read the result files again and rewrite the snapshot")
    parser.add_argument("--collect-growingnn", action="store_true", help="read only the runs of growingnn again")
    arguments = parser.parse_args()
    if arguments.collect:
        collect()
    elif arguments.collect_growingnn:
        collect_growingnn()
    results = read_results()
    check_claims(results)
    draw_charts(results)
    REPORT.write_text(filled(TEXT.read_text(encoding="utf-8"), facts(results)), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
