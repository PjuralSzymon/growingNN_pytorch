"""Build the Experiment 027 report: two simple functions of the difference d, and the best d derived from them.

Trains nothing. ``--collect`` reads the result files of Experiments 024.1, 024.2, 024.5 and 024.6 and writes the snapshot;
without it the report is built from the snapshot alone. The text is in experiment_027_report.md, where every [[name]] is filled in
from here:

    python documentation/website/scripts/generate_experiment_027_report.py --collect
    python documentation/website/scripts/generate_experiment_027_report.py
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import cache, partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment-027-learn-more-and-forget-less"
REPORT = ROOT / f"documentation/website/content/experiments/{NAME}.md"
SNAPSHOT = ROOT / f"documentation/website/data/experiments/{NAME}.json"
CHARTS = ROOT / "documentation/website/app/public/assets/experiments"
TEXT = Path(__file__).with_name("experiment_027_report.md")
RESULTS = ROOT / "experiments/output"

TASKS = {"synthetic": "Made-up data", "images": "Images, Adam", "images_sgd": "Images, SGD", "language": "Text"}
TASK_DESCRIPTIONS = {  # what the network does, activation, optimizer, steps after adding
    "synthetic": ("learns to give the same numbers as a bigger random network", "tanh", "Adam", 100), "images": ("says which kind of clothes is in a picture", "ReLU", "Adam", 550),
    "images_sgd": ("the same", "ReLU", "SGD", 400), "language": ("guesses the next piece of a text", "GELU", "Adam", 750)}
MORE_TASKS = {"synthetic_relu": "Made-up data, ReLU", "synthetic_gelu": "Made-up data, GELU"}  # of the networks that were grown with the formula
NUMBER_TASKS = ("synthetic", "synthetic_relu", "synthetic_gelu", "numbers_with_noise")  # the network gives numbers; in all others it chooses between classes or words
POWERS = {"tanh": 4, "gelu": 4, "relu": 3}
TEST_DIFFERENCE = 0.1  # where the answers before and after the small test are compared to get F
OTHER_TESTS = (0.01, 0.03, 0.05, 0.2)  # to check that this choice does not matter
SHARES = {"numbers": 0.01, "classes": 0.003}  # L of a doubled layer, as a part of the loss
FIRST_SHARE = 0.02  # for numbers, in the first round of the new networks
TRIED_SHARES = np.geomspace(0.0005, 0.1, 300)
FIXED_NUMBERS = np.round(np.arange(0.01, 0.501, 0.01), 2)
ALL_DIFFERENCES = np.geomspace(0.001, 2, 3000)
LOWEST_FORGETTING = 1e-15  # below it there are only rounding errors
PARTS_OF_THE_LONG_TRAININGS = (0.1, 0.2, 0.5, 1.0)  # when the 36 other networks are judged
LOW_SCORE = 70  # %
FEW_DIFFERENCES = (0, 0.001, 0.01, 0.03, 0.1, 0.3, 1)  # about the ones at which the other networks were measured

EXAMPLE = ("language", 16, 16)
MOMENTS_EXAMPLE = ("synthetic", 16, 16)
SHOWN_SIZES = (4, 16, 64)
SIZES_WITH_MANY_GROWTHS = (4, 8, 16, 32)

LEARNING_COLOR, FORGETTING_COLOR, MEASURED_BEST_COLOR, EXACT_COPIES_COLOR = "#2a78d6", "#eb6834", "#1baf7a", "#d03b3b"
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
SHADES = ("#b9d4f5", "#86b5ee", "#5596e2", "#2a68bb", "#0d366b")  # from the start to the end of a training
LIGHT_FORGETTING_COLOR = "#f8c9b4"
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
    forgetting: np.ndarray  # before this training, for every difference; the mean of several random changes
    forgetting_of_the_trained_change: np.ndarray | None = None  # the same with only the change that was then trained
    hidden_layers: int = 1

    @property
    def power(self) -> int:
        return POWERS[self.activation]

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
        return float(self.forgetting_at(test) / test**self.power)

    def learning(self, moment: int = -1) -> np.ndarray:
        return self.loss[moment][0] - self.loss[moment]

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
    """New networks of one layer. Each was grown with fixed differences and with the one that was calculated for it."""

    layer: Layer  # the means of the networks with the fixed differences
    calculated_differences: np.ndarray  # one for every network
    loss: np.ndarray  # with the calculated differences, at every moment of the training
    forgetting: float
    loss_that_nobody_can_avoid: float | None
    matrices: dict[str, float]  # how much the small test changed the weights, the signal to the next layer and the answers
    forgetting_for_the_change: list[float]  # the lowest and the highest forgetting in the small test, divided by what the Change of the answers says

    def scores(self) -> np.ndarray:
        """The score of every fixed difference and, as the last one, of the calculated difference. Here 100% is the best fixed
        difference. A moment at which nothing was gained does not count."""
        net_gains = np.array([np.append(self.layer.learning(moment) - self.layer.forgetting, self.layer.loss[moment][0] - self.loss[moment] - self.forgetting)
                              for moment in self.layer.moments])
        highest = net_gains[:, :-1].max(axis=1)
        return (100 * np.maximum(net_gains, 0)[highest > 0] / highest[highest > 0, None]).mean(axis=0)


@dataclass(frozen=True)
class Results:
    layers: list[Layer]  # the 140 layers on which everything was found
    other_networks: list[Layer]  # deeper and different networks
    new_sizes: list[Layer]  # layer sizes and mixes of activation and data that had no part in it
    first_round: list[GrownLayer]  # new networks that showed which share fits numbers, also with data that can not be learned completely
    grown: list[GrownLayer]  # other new networks, grown with exactly the final formula
    grown_deeper: list[GrownLayer]  # the same with new networks of the same kinds as the other networks
    long_training: dict


def rounded(value):
    """Numbers with 6 significant digits, to keep the snapshot small."""
    if isinstance(value, dict):
        return {key: rounded(part) for key, part in value.items()}
    if isinstance(value, (list, np.ndarray)):
        return [rounded(part) for part in value]
    return float(f"{value:.6g}") if isinstance(value, (float, np.floating)) else value


def read_networks(folder: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("network*.json"))]


def forgetting_in_the_main_runs(networks: list[dict]) -> dict:
    return {"forgetting": np.mean([network["forgetting"]["answers"] for network in networks], axis=0)}


def forgetting_in_the_new_runs(networks: list[dict]) -> dict:
    return {"forgetting": np.mean([network["answers"] for network in networks], axis=0),
            "forgetting_of_the_trained_change": np.mean([network["answers_of_the_trained_change"] for network in networks], axis=0)}


def collected_layers(runs: Path, forgetting_of: Callable[[list[dict]], dict]) -> list[dict]:
    """The layers of Experiments 024.2 and 024.5: one folder for every task and layer, one file for every network."""
    saved = []
    for folder in sorted(runs.glob("*/*")):
        networks, (neurons, factor) = read_networks(folder), folder.name.split("x")
        saved.append({"name": folder.name, "task": folder.parent.name, "activation": networks[0]["settings"]["activation"], "neurons": int(neurons),
                      "added": round(int(neurons) * float(factor)) - int(neurons), "networks": len(networks), "differences": networks[0]["gaps"],
                      "loss_before": np.mean([network["loss_before"] for network in networks]),
                      "loss": np.mean([network["loss"] for network in networks], axis=0)[1:], **forgetting_of(networks)})
    return saved


def collected_other_networks(folder: Path) -> list[dict]:
    """The deep networks of the older Experiment 024.2: one network for every case, all its layers doubled at once or only one."""
    saved = []
    for name, case in json.loads((folder / "summary.json").read_text(encoding="utf-8"))["cases"].items():
        networks = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((folder / "runs").glob(f"{name}-seed*.json"))]
        changes = np.array([network["forgetting"]["opposite"] for network in networks])  # networks, random changes, differences
        moments = [round(part * (len(networks[0]["loss"]) - 1)) for part in PARTS_OF_THE_LONG_TRAININGS]
        settings = case["settings"]
        every_layer = settings["doubled"] in ("every", "inside") and settings["network"] != "convolution"  # there only the middle layer is doubled
        neurons = settings["width"] * (settings["depth"] if every_layer else 1)
        saved.append({"name": name, "task": settings["task"], "activation": settings["activation"], "neurons": neurons, "added": neurons,
                      "networks": len(networks), "differences": case["differences"], "loss_before": np.mean([network["loss_before"] for network in networks]),
                      "loss": np.mean([network["loss"] for network in networks], axis=0)[moments], "forgetting": changes.mean((0, 1)),
                      "forgetting_of_the_trained_change": changes[:, 0].mean(0), "hidden_layers": settings["depth"]})
    return saved


def grown_layer(networks: list[dict], **about: object) -> dict:
    """One layer of the new networks. In every network the last difference is the calculated one."""
    loss, forgetting = (np.array([network[name] for network in networks]) for name in ("loss", "forgetting"))
    unavoidable = [network.get("loss_that_nobody_can_avoid") for network in networks]
    said = [network["forgetting_in_the_test"] / (network["calculation"]["size"] * network["calculation"]["change"] ** 2) for network in networks]
    matrices = {name: np.mean([network["matrices"][name] for network in networks]) for name in networks[0]["matrices"]}
    return {
        "layer": about | {"activation": networks[0]["settings"]["activation"], "networks": len(networks), "differences": networks[0]["differences"][:-1],
                          "loss_before": np.mean([network["loss_before"] for network in networks]), "loss": loss[:, 1:, :-1].mean(0),
                          "forgetting": forgetting[:, :-1].mean(0)},
        "calculated_differences": [network["differences"][-1] for network in networks], "loss": loss[:, 1:, -1].mean(0), "forgetting": forgetting[:, -1].mean(),
        "loss_that_nobody_can_avoid": None if unavoidable[0] is None else np.mean(unavoidable), "matrices": matrices, "forgetting_for_the_change": [min(said), max(said)]}


def collected_grown_layers(runs: Path) -> list[dict]:
    """The layers of Experiment 024.6."""
    saved = []
    for folder in sorted(runs.glob("*/*")):
        neurons, factor = folder.name.split("x")
        saved.append(grown_layer(read_networks(folder), name=folder.name, task=folder.parent.name, neurons=int(neurons), added=round(int(neurons) * float(factor)) - int(neurons)))
    return saved


def collected_deeper_networks(runs: Path) -> list[dict]:
    """New networks of the same kinds as the 36 other networks, grown like the layers of Experiment 024.6."""
    saved = []
    for folder in sorted(runs.glob("*")):
        networks = read_networks(folder)
        saved.append(grown_layer(networks, name=folder.name, task=networks[0]["settings"]["task"], neurons=networks[0]["neurons"], added=networks[0]["neurons"],
                                 hidden_layers=networks[0]["settings"]["depth"]))
    return saved


def collected_long_training(summary: Path) -> dict:
    """The networks of 4 neurons that were doubled and then trained for a very long time."""
    cases = json.loads(summary.read_text(encoding="utf-8"))["cases"]
    return {task: {"networks": case["opposite"]["seeds"], "steps": case["opposite"]["steps"], "differences": case["opposite"]["differences"],
                   "learning": case["opposite"]["improvement"]}
            for task, case in cases.items()}


def collect() -> None:
    SNAPSHOT.write_text(json.dumps(rounded({
        "layers": collected_layers(RESULTS / "exp024_2_layer_size_and_growth/runs", forgetting_in_the_main_runs),
        "other_networks": collected_other_networks(RESULTS / "exp024_2_neuron_difference_deep"),
        "new_sizes": collected_layers(RESULTS / "exp024_5_formula_on_new_layers/runs", forgetting_in_the_new_runs),
        "first_round": collected_grown_layers(RESULTS / "exp024_6_grown_with_the_formula/first_round/runs"),
        "grown": collected_grown_layers(RESULTS / "exp024_6_grown_with_the_formula/runs"),
        "grown_deeper": collected_deeper_networks(RESULTS / "exp024_6_grown_with_the_formula/deeper_networks/runs"),
        "long_training": collected_long_training(RESULTS / "exp024_1_neuron_difference/summary.json"),
    })), encoding="utf-8")


def layer_from_snapshot(saved: dict) -> Layer:
    return Layer(**{name: np.array(value) if isinstance(value, list) else value for name, value in saved.items()})


def grown_layer_from_snapshot(saved: dict) -> GrownLayer:
    return GrownLayer(**{**saved, "layer": layer_from_snapshot(saved["layer"]), "loss": np.array(saved["loss"])})


def read_results() -> Results:
    saved = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    groups = ([layer_from_snapshot(layer) for layer in saved[group]] for group in ("layers", "other_networks", "new_sizes"))
    grown = ([grown_layer_from_snapshot(one) for one in saved[group]] for group in ("first_round", "grown", "grown_deeper"))
    return Results(*groups, *grown, saved["long_training"])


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
    low, high = 0.01, 0.1 if layer.power == 3 else 10**-1.5
    return float(np.log(layer.forgetting_at(high) / layer.forgetting_at(low)) / np.log(high / low))


# ---------------------------------------------------------------- the strengths before the training

def strength_before_training(layer: Layer, share: float | np.ndarray | None = None) -> float | np.ndarray:
    """L from what is known when the neurons are added."""
    return (SHARES[layer.kind] if share is None else share) * layer.growth * layer.loss_before


def measured_share(layer: Layer) -> float:
    """The L that was read from the trainings as a part of the loss, for a doubled layer."""
    return training_fit(layer).strength / layer.growth / layer.loss_before


def free_powers(layers: list[Layer]) -> np.ndarray:
    """The powers of the loss, of n and of N that describe the measured L best when all three are free, with one factor for numbers and one for classes."""
    known = np.array([[layer.kind == "numbers", layer.kind == "classes", *np.log([layer.loss_before, layer.added, layer.neurons])] for layer in layers], float)
    return np.linalg.lstsq(known, np.log([training_fit(layer).strength for layer in layers]), rcond=None)[0][2:]


def read_against_calculated(layers: list[Layer]) -> list[float]:
    """The L that was read from the trainings, divided by the calculated one: the lowest and the highest of the middle 8 of 10 layers,
    and between them the middle layer."""
    return np.quantile([training_fit(layer).strength / strength_before_training(layer) for layer in layers], [0.1, 0.5, 0.9]).tolist()


def change_of_the_answers(layer: Layer) -> float:
    """The Change of the small test for classes and words, calculated back from the saved Kullback-Leibler divergence (Proof 3)."""
    return math.sqrt(layer.forgetting_at(TEST_DIFFERENCE) / 2)


def change_of_the_weights(layer: Layer) -> float:
    """How much the weights of the layer change when its new neurons are exact copies and were zero before. check_claims compares
    it with real matrices at the difference of the small test."""
    return math.sqrt(layer.added / (layer.neurons + layer.added))


# ---------------------------------------------------------------- the best difference

Rule = Callable[[Layer, int], float]  # a layer and a moment of its training -> the difference


def best_difference(learning: float | np.ndarray, forgetting: float, power: int) -> float | np.ndarray:
    """Where L ln(d / d0) and F d^p are equally steep."""
    return (learning / (power * forgetting)) ** (1 / power)


def derived_difference(layer: Layer, moment: int = -1) -> float:
    """With L from the measured learning of this layer, so after trainings."""
    return best_difference(learning_fit(layer, moment).strength, layer.strength_of_forgetting(), layer.power)


def difference_before_training(layer: Layer, moment: int = -1, share: float | np.ndarray | None = None, test: float = TEST_DIFFERENCE) -> float | np.ndarray:
    """With the calculated L, so the moment does not matter."""
    return best_difference(strength_before_training(layer, share), layer.strength_of_forgetting(test), layer.power)


def difference_in_one_line(layer: Layer) -> float:
    """The same as difference_before_training, as a correction of the difference of the small test."""
    learning = SHARES[layer.kind] * layer.added * layer.loss_before / (layer.power * layer.neurons)
    return TEST_DIFFERENCE * (learning / layer.forgetting_at(TEST_DIFFERENCE)) ** (1 / layer.power)


def difference_with_a_root(layer: Layer, moment: int = -1, share: float | np.ndarray = 0.036) -> float | np.ndarray:
    """A dropped idea: L grows with the root of F, with the same share for numbers and classes."""
    learning = share * math.sqrt(layer.added * layer.loss_before * layer.strength_of_forgetting()) / layer.neurons
    return best_difference(learning, layer.strength_of_forgetting(), layer.power)


def fixed_number(layer: Layer, moment: int = -1, difference: float | np.ndarray = 0.1) -> float | np.ndarray:
    return difference


def derived_with_another_shape(layer: Layer, moment: int = -1, shape: str = "root") -> float:
    """The same derivation with another shape of the learning: the widest place between the two functions, found by trying."""
    fit, function = learning_fit(layer, moment, shape), LEARNING_SHAPES[shape][0]
    net_gain = fit.strength * function(ALL_DIFFERENCES, fit.second) - layer.strength_of_forgetting() * ALL_DIFFERENCES**layer.power
    return float(ALL_DIFFERENCES[net_gain.argmax()])


def meeting_of_the_functions(layer: Layer, moment: int = -1) -> float:
    """The largest difference where the learning function is still above the forgetting function."""
    fit, tried = learning_fit(layer, moment), np.geomspace(1e-4, 20, 4000)
    above = fit.strength * logarithm(tried, fit.second) >= layer.strength_of_forgetting() * tried**layer.power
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


def of_kind(layers: list[Layer], kind: str) -> list[Layer]:
    return [layer for layer in layers if layer.kind == kind]


def best_share(layers: list[Layer], rule: Rule = difference_before_training) -> float:
    """The share of the loss with the best mean score when all these layers have the same one."""
    return float(TRIED_SHARES[mean_score_of_each(layers, partial(rule, share=TRIED_SHARES)).argmax()])


def shares_that_are_almost_as_good(layers: list[Layer]) -> np.ndarray:
    """All shares with a mean score at most one point below the best one."""
    reached = mean_score_of_each(layers, partial(difference_before_training, share=TRIED_SHARES))
    return TRIED_SHARES[reached > reached.max() - 1]


def scores_on_an_unseen_task(layers: list[Layer]) -> list[float]:
    """The share for classes from two of the three tasks, and the score on the third, for each of them."""
    tasks = [task for task in TASKS if task not in NUMBER_TASKS]
    return [mean_score(of_task(layers, task), partial(difference_before_training, share=best_share([layer for layer in of_kind(layers, "classes") if layer.task != task])))
            for task in tasks]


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
    save_chart(figure, "027-copying-a-neuron.png")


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
    plt.setp(axes[:, 0], ylabel="units of the loss")
    return figure, pictures


def chart_measurements(layers: list[Layer]) -> None:
    """Only the dots, which the two functions have to describe."""
    figure, pictures = measured_layers(layers, 6)
    for axis, _ in pictures:
        axis.plot(0, 0, "o", ms=7.5, color=EXACT_COPIES_COLOR, zorder=4, label="exact copies, d = 0")
    legend_above(figure, pictures[0][0], 3)
    save_chart(figure, "027-measurements.png")


def chart_two_functions(layers: list[Layer]) -> None:
    """The same dots with our two functions and their numbers."""
    figure, pictures = measured_layers(layers, 6.4)
    for axis, layer in pictures:
        fit, forgetting = learning_fit(layer), layer.strength_of_forgetting()
        rising, line = np.linspace(fit.second, layer.differences[layer.learning().argmax()], 300), np.linspace(0, 1, 300)
        axis.plot(rising, fit.strength * logarithm(rising, fit.second), color=INK, lw=1.8, label="our two functions")
        axis.plot(line, forgetting * line**layer.power, color=INK, lw=1.8)
        axis.set_title(f"{TASKS[layer.task]}\n$L$ = {number(fit.strength)},  $d_0$ = {number(fit.second)},  $F$ = {number(forgetting)},  $p$ = {layer.power}", fontsize=10)
    legend_above(figure, pictures[0][0], 3)
    save_chart(figure, "027-two-functions.png")


def chart_strengths(layer: Layer) -> None:
    """The two functions of one layer, and the same functions with half and with twice the strength."""
    fit, line = learning_fit(layer), np.linspace(0.001, 0.5, 500)
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for axis, letter, name, curve, color, light in (
            (axes[0], "L", "learning", fit.strength * logarithm(line, fit.second), LEARNING_COLOR, SHADES[0]),
            (axes[1], "F", "forgetting", layer.strength_of_forgetting() * line**layer.power, FORGETTING_COLOR, LIGHT_FORGETTING_COLOR)):
        for times, words in ((2, f"2 times bigger ${letter}$"), (1, f"the ${letter}$ of this layer"), (1 / 2, f"half of this ${letter}$")):
            axis.plot(line, times * curve, lw=2.6, color=color if times == 1 else light)
            axis.text(0.508, times * curve[-1], words, va="center", fontsize=10, color=INK)
        axis.set(title=f"${letter}$ sets how high the {name} is", xlabel="difference d", xlim=(0, 0.5), ylim=(-0.003, 0.15))
    axes[0].set_ylabel("units of the loss")
    figure.tight_layout(w_pad=6)
    save_chart(figure, "027-strengths.png")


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
    save_chart(figure, "027-long-training.png")


def chart_moments(layer: Layer) -> None:
    """The learning of one layer at five moments of the training, with one strength for all of them."""
    figure, axis = plt.subplots(figsize=(8.2, 4))
    fit = training_fit(layer)
    for moment, color in zip(layer.moments, SHADES):
        learning, time = layer.learning(moment), (moment + 1) / len(layer.moments)
        rising = slice(1, int(learning.argmax()) + 1)
        line = np.linspace(fit.start_at(time), layer.differences[learning.argmax()], 300)
        axis.plot(line, fit.strength * logarithm(line, fit.start_at(time)), color=INK, lw=1.3, label="our function, the same L" if moment == 0 else None)
        axis.plot(layer.differences[rising], learning[rising], "o", ms=4.5, color=color)
        axis.text(line[-1] + 0.007, learning.max(), f"after {100 * time:.0f}%", fontsize=9, color=INK, va="center")
    axis.plot([], [], "o", ms=4.5, color=SHADES[3], label="learning, measured")
    axis.set(xlabel="difference d", ylabel="learning, units of the loss", xlim=(0, 0.46), ylim=(0, None))
    legend_above(figure, axis, 2)
    save_chart(figure, "027-one-strength.png")


def chart_derivation(layer: Layer) -> None:
    """The derivation in three pictures below each other: the two functions, their net gain, and their derivatives."""
    fit, forgetting, power, best, meeting = learning_fit(layer), layer.strength_of_forgetting(), layer.power, derived_difference(layer), meeting_of_the_functions(layer)
    line = np.linspace(0.001, 0.56, 1000)
    learned, forgotten = fit.strength * logarithm(line, fit.second), forgetting * line**power
    top, bottom, height_of_meeting, steepness = np.interp(best, line, learned), np.interp(best, line, forgotten), np.interp(meeting, line, learned), fit.strength / best
    figure, (functions, net_gain, derivatives) = plt.subplots(3, 1, figsize=(8.2, 8.4), sharex=True)
    for axis in (functions, net_gain, derivatives):
        axis.axvline(best, color=MUTED, lw=1.3, ls="--", zorder=1)
    words, white = {"color": INK, "fontsize": 10, "va": "center"}, {"facecolor": "white", "edgecolor": "none", "pad": 1.5}

    functions.plot(line, learned, color=LEARNING_COLOR, lw=2.6)
    functions.plot(line, forgotten, color=FORGETTING_COLOR, lw=2.6)
    functions.annotate("", (best, top), (best, bottom), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.6, "shrinkA": 0, "shrinkB": 0})
    functions.text(best - 0.008, (top + bottom) / 2, "the largest\nnet gain", ha="right", **words)
    functions.plot(meeting, height_of_meeting, "o", ms=7, color=INK, zorder=4)
    functions.annotate("here both functions\nare equal: no net gain", (meeting, height_of_meeting), (0.44, 1.38 * height_of_meeting), ha="right", arrowprops={"arrowstyle": "->", "color": INK}, **words)
    functions.text(0.045, 0.058, "learning$(d) = L \\cdot \\ln(d\\, /\\, d_0)$", **words)
    functions.text(0.43, 0.011, "forgetting$(d) = F \\cdot d^{\\,%d}$" % power, **words)
    functions.text(best, 0.112, "best difference", ha="center", bbox=white, **words)
    functions.set(title="1. The two functions", ylabel="units of the loss", ylim=(0, 0.12))

    net_gain.plot(line, learned - forgotten, color=INK, lw=2.6)
    net_gain.plot([best - 0.06, best + 0.06], [top - bottom] * 2, color=MUTED, lw=2.2, zorder=4)
    net_gain.plot([best, meeting], [top - bottom, 0], "o", ms=7, color=INK, clip_on=False, zorder=5)
    net_gain.text(best, 0.6 * (top - bottom), "highest point: the curve is flat,\nits derivative is zero", ha="center", bbox=white, **words)
    net_gain.set(title="2. The net gain: learning$(d)$ minus forgetting$(d)$", ylabel="units of the loss", ylim=(0, 1.2 * (top - bottom)))

    derivatives.plot(line[line > fit.second], fit.strength / line[line > fit.second], color=LEARNING_COLOR, lw=2.6)
    derivatives.plot(line, power * forgetting * line ** (power - 1), color=FORGETTING_COLOR, lw=2.6)
    derivatives.plot(best, steepness, "o", ms=7, color=INK, zorder=4)
    derivatives.annotate("here both derivatives\nare equal", (best, steepness), (best, 2.6 * steepness), ha="center", bbox=white, arrowprops={"arrowstyle": "->", "color": INK}, **words)
    derivatives.text(0.075, 4.3 * steepness, "learning$'(d) = L\\, /\\, d$", **words)
    derivatives.text(0.43, 4.3 * steepness, "forgetting$'(d) = %d \\cdot F \\cdot d^{\\,%d}$" % (power, power - 1), ha="right", **words)
    derivatives.set(title="3. The derivatives: how steep the two functions are", ylabel="rise for one unit of d", xlabel="difference d", xlim=(0, 0.56), ylim=(0, 5 * steepness))
    figure.align_ylabels()
    figure.tight_layout()
    save_chart(figure, "027-derivation.png")


# Figure 6: every letter with its place, what it is, and its color; and what is calculated from what.
LETTERS = {  # place, letter, words, color
    "share": ((0, 4), "share", "a fixed number, 0.01 or 0.003", MUTED), "loss": ((0, 3), "loss", "how wrong the answers are", MUTED),
    "neurons": ((0, 2), "$n$ and $N$", "new and old neurons", MUTED), "change": ((0, 1), "Change and $c$", "from a small test", MUTED),
    "power": ((0, 0), "$p$", "4 or 3, from the activation", MUTED),
    "learning": ((1, 3), "$L$", "strength of learning", LEARNING_COLOR), "forgetting": ((1, 1), "$F$", "strength of forgetting", FORGETTING_COLOR),
    "best": ((2, 2), "$d_{\\mathrm{best}}$", "the best difference", INK)}
CALCULATED_FROM = {"learning": ("share", "loss", "neurons"), "forgetting": ("change", "power"), "best": ("learning", "forgetting", "power")}
LETTER_FILLS = {MUTED: "#f1f0ec", LEARNING_COLOR: "#e3eefb", FORGETTING_COLOR: "#fde9e0", INK: "white"}
HALF_WIDTH, HALF_HEIGHT = 0.35, 0.36  # of a box


def chart_what_comes_from_what() -> None:
    """All letters of the formula with arrows from what is known to what is calculated."""
    figure, axis = plt.subplots(figsize=(9.6, 4.7))
    for (x, y), letter, words, color in LETTERS.values():
        axis.add_patch(matplotlib.patches.FancyBboxPatch((x - HALF_WIDTH, y - HALF_HEIGHT), 2 * HALF_WIDTH, 2 * HALF_HEIGHT, boxstyle="round,pad=0,rounding_size=0.06",
                                                         facecolor=LETTER_FILLS[color], edgecolor=color, lw=1.5, zorder=3))
        axis.text(x, y + 0.11, letter, ha="center", va="center", fontsize=13, color=INK, zorder=4)
        axis.text(x, y - 0.19, words, ha="center", va="center", fontsize=8.5, color=INK, zorder=4)
    for result, sources in CALCULATED_FROM.items():
        (end_x, end_y), _, _, color = LETTERS[result]
        for source in sources:
            (start_x, start_y), *_ = LETTERS[source]
            below = end_x - start_x > 1  # it goes around the box in the middle
            axis.annotate("", (end_x - (0 if below else HALF_WIDTH + 0.01), end_y - (HALF_HEIGHT + 0.02 if below else 0)), (start_x + HALF_WIDTH, start_y), zorder=2,
                          arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.6, "shrinkA": 0, "shrinkB": 0, "connectionstyle": "angle3,angleA=0,angleB=90" if below else "arc3"})
    for x, title in enumerate(("known or measured before", "calculated", "the result")):
        axis.text(x, 4.62, title, ha="center", fontsize=10, color=MUTED)
    axis.set(xlim=(-0.38, 2.38), ylim=(-0.42, 4.85))
    axis.axis("off")
    save_chart(figure, "027-what-comes-from-what.png")


KINDS_OF_DATA = {"Made-up data": ("synthetic", "synthetic_gelu", "synthetic_relu"), "Images": ("images", "images_sgd"), "Text": ("language",)}


def chart_calculated_learning(results: Results) -> None:
    """The measured strength of learning over n / N times the loss, with our formula."""
    figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    for axis, (title, tasks) in zip(axes, KINDS_OF_DATA.items()):
        for group, style in ((results.layers, {"color": LEARNING_COLOR, "alpha": 0.8, "label": f"the {len(results.layers)} layers"}),
                             ([one.layer for one in results.grown], {"color": INK, "markerfacecolor": "none", "label": f"{len(results.grown)} layers of new networks"})):
            shown = [layer for layer in group if layer.task in tasks]
            axis.plot([layer.growth * layer.loss_before for layer in shown], [training_fit(layer).strength for layer in shown], "o", ms=5, **style)
        share, longest = SHARES[shown[0].kind], axis.get_xlim()[1]
        axis.plot([0, longest], [0, share * longest], color=INK, lw=2.2, label="our formula")
        axis.set(title=f"{title}: share {share:g}", xlabel=r"$(n\, /\, N)\, \cdot$ loss", xlim=(0, longest), ylim=(0, None))
    axes[0].set_ylabel("measured $L$")
    legend_above(figure, axes[0], 3)
    save_chart(figure, "027-calculated-learning.png")


def chart_best_place_in_one_layer(layer: Layer) -> None:
    """One measured layer with the best difference from the measurements and from our formula."""
    figure, axis = plt.subplots(figsize=(8.2, 4.2))
    draw_best_places(axis, layer)
    draw_measured(axis, layer, 0.5, 5)
    axis.plot(0, 0, "o", ms=8, color=EXACT_COPIES_COLOR, zorder=4, clip_on=False, label="exact copies, d = 0")
    best = measured_best(layer)
    axis.annotate("", (best, layer.learning_at(best)), (best, layer.forgetting_at(best)), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.5})
    axis.text(best + 0.008, 0.55 * layer.learning_at(best), "the net gain:\nlearning minus forgetting", fontsize=9.5, color=INK, va="center")
    axis.set(xlabel="difference d", ylabel="units of the loss", xlim=(0, 0.515), ylim=(-0.06 * layer.learning().max(), 1.15 * layer.learning().max()))
    legend_above(figure, axis, 3)
    save_chart(figure, "027-best-place-in-one-layer.png")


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
    save_chart(figure, "027-best-place-in-12-layers.png")


def chart_what_changes_the_best_difference(layers: list[Layer]) -> None:
    """The best difference over the size of the layer and over the number of new neurons, measured and calculated."""
    figure, axes = plt.subplots(2, len(TASKS), figsize=(11.5, 5.4), sharey=True)
    for (sizes, growths), (task, title) in zip(axes.T, TASKS.items()):
        same, grown = doubled(layers, task), by_growth(layers, task)
        for axis, places, groups in ((sizes, range(len(same)), [[layer] for layer in same]), (growths, list(grown), list(grown.values()))):
            axis.plot(places, [mean_of(group, measured_best) for group in groups], "o", ms=6.5, color=MEASURED_BEST_COLOR, label="best, from the measurements")
            axis.plot(places, [mean_of(group, difference_before_training) for group in groups], color=INK, lw=1.8, label="our formula")
        sizes.set_xticks(range(len(same)), [layer.neurons for layer in same], fontsize=7.5)
        sizes.set(title=title, xlabel="neurons in the layer", ylim=(0, 0.48))
        growths.set(xlabel="new neurons for every old one", xlim=(0.2, 4.2))
    axes[0, 0].set_ylabel("best difference d")
    axes[1, 0].set_ylabel("best difference d")
    legend_above(figure, axes[0, 0], 2)
    save_chart(figure, "027-what-changes-the-best-difference.png")


def sets_of_networks(results: Results) -> dict[str, list[Layer]]:
    return {f"{len(results.layers)} layers": results.layers, f"{len(results.other_networks)} other networks": results.other_networks,
            f"{len(results.new_sizes)} layers of new sizes": results.new_sizes}


def chart_every_fixed_number(results: Results) -> None:
    """The score of the formula and of every fixed number on the three sets of networks."""
    figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), sharey=True)
    for axis, (title, layers) in zip(axes, sets_of_networks(results).items()):
        numbers, ours = mean_score_of_each(layers, partial(fixed_number, difference=FIXED_NUMBERS)), mean_score(layers, difference_before_training)
        best = int(numbers.argmax())
        axis.plot(FIXED_NUMBERS, numbers, color=MUTED, lw=2, label="the same number for every layer")
        axis.axhline(ours, color=INK, lw=2, label="our formula")
        axis.plot(FIXED_NUMBERS[best], numbers[best], "o", ms=7, color=MUTED)
        axis.plot([FIXED_NUMBERS[best]] * 2, [44, numbers[best]], color=MUTED, lw=1, ls=":")
        axis.text(max(0.085, FIXED_NUMBERS[best]), 42, f"best number:\n{FIXED_NUMBERS[best]:g}", fontsize=9, color=MUTED, ha="center", va="top")
        axis.text(0.5, ours + 1.5, f"{ours:.0f}%", fontsize=10, color=INK, ha="right", va="bottom")
        axis.set(title=title, xlabel="the fixed number", xlim=(0, 0.505), ylim=(0, 106))
    axes[0].set_ylabel("score, %")
    legend_above(figure, axes[0], 2)
    save_chart(figure, "027-every-fixed-number.png")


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
    save_chart(figure, "027-how-many-neurons.png")


def draw_charts(results: Results) -> None:
    layers, example = results.layers, named(results.layers, *EXAMPLE)
    chart_copying_a_neuron()
    chart_measurements(layers)
    chart_two_functions(layers)
    chart_strengths(example)
    chart_long_training(results.long_training)
    chart_what_comes_from_what()
    chart_calculated_learning(results)
    chart_derivation(example)
    chart_moments(named(layers, *MOMENTS_EXAMPLE))
    chart_best_place_in_one_layer(example)
    chart_best_places(layers)
    chart_what_changes_the_best_difference(layers)
    chart_every_fixed_number(results)
    chart_how_many(layers)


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
    share, power = SHARES[layer.kind], layer.power
    loss, change = number(layer.loss_before, 4), number(change_of_the_answers(layer))
    forgetting = number(2 * float(change) ** 2 / TEST_DIFFERENCE**power)
    learning = number(share * layer.growth * float(loss))
    best = {f"{difference:.2f}" for difference in (best_difference(float(learning), float(forgetting), power), difference_before_training(layer),
                                                   TEST_DIFFERENCE * (share * layer.added * float(loss) / (power * layer.neurons * 2 * float(change) ** 2)) ** (1 / power))}
    assert len(best) == 1, "the rounded numbers must lead to the same difference"
    return {"example_loss": loss, "example_change": change, "example_change_percent": number(100 * float(change)), "example_forgetting": forgetting,
            "example_learning": learning, "example_best": best.pop()}


def move_with_another_test(layer: Layer, test: float) -> float:
    """How far our difference moves, in %, when the small test is made with another difference."""
    return 100 * abs(difference_before_training(layer, test=test) / difference_before_training(layer) - 1)


def score_rows(results: Results) -> str:
    """Our formula, simpler rules with the number that is best on the 140 layers, and two rules that need many trainings."""
    layers = results.layers
    fixed, same, root = best_fixed_number(layers), best_share(layers), best_share(layers, difference_with_a_root)
    rules = {"**our formula**": difference_before_training, f"always {fixed:g}, the best fixed number for the {len(layers)} layers": partial(fixed_number, difference=fixed),
             f"our formula with the same share for all tasks, {number(same, 1)}": partial(difference_before_training, share=same),
             f"an $[[L]]$ that also grows with $[[F]]$: ${{[[L]] = {number(root, 2)} \\cdot \\sqrt{{n \\cdot \\text{{loss}} \\cdot [[F]]}} \\,/\\, N}}$ ([see below](#are-our-choices-right))": partial(difference_with_a_root, share=root),
             "our formula with the measured $[[L]]$": derived_difference}
    rows = [(name, *(f"{mean_score(group, rule):.1f}" for group in (layers, results.other_networks, results.new_sizes))) for name, rule in rules.items()]
    rows[0] = (rows[0][0], *(f"**{value}**" for value in rows[0][1:]))
    return table([*rows, ("the place where learning(d) = forgetting(d), with the measured $[[L]]$ and $d_0$", f"{mean_score(layers, meeting_of_the_functions):.1f}", "–", "–")])


def grown_scores(grown: list[GrownLayer]) -> dict[str, np.ndarray]:
    """For every task the mean score of every fixed difference and, as the last one, of the calculated difference."""
    return {task: np.mean([one.scores() for one in grown if one.layer.task == task], axis=0) for task in (TASKS | MORE_TASKS)}


def scores_of_both_groups(results: Results) -> tuple[np.ndarray, np.ndarray]:
    """The same for all tasks of the small networks together, where every task counts the same, and for the deeper networks."""
    return np.mean(list(grown_scores(results.grown).values()), axis=0), np.nanmean([one.scores() for one in results.grown_deeper], axis=0)


def two_lowest(deeper: list[GrownLayer]) -> list[GrownLayer]:
    """The two kinds of deeper networks in which our formula has the lowest scores."""
    return sorted(deeper, key=lambda one: one.scores()[-1])[:2]


def grown_rows(results: Results) -> str:
    """The scores of our formula and of the two fixed numbers that are best for the small networks and for the deeper ones."""
    by_task, (small, deeper) = grown_scores(results.grown), scores_of_both_groups(results)
    places = [-1, *(int(reached[:-1].argmax()) for reached in (small, deeper))]
    groups = [(title, [one for one in results.grown if one.layer.task == task], by_task[task]) for task, title in (TASKS | MORE_TASKS).items()]
    groups += [(f"**all {len(results.grown)} layers of small networks**", results.grown, small), (f"**{len(results.grown_deeper)} deeper and other networks**", results.grown_deeper, deeper)]
    rows = []
    for title, grown, reached in groups:
        calculated, networks, mark = [difference for one in grown for difference in one.calculated_differences], {one.layer.networks for one in grown}, "**" * title.startswith("**")
        rows.append((title, networks.pop() if len(networks) == 1 else "", f"{min(calculated):.2f} to {max(calculated):.2f}", *(f"{mark}{reached[place]:.0f}{mark}" for place in places)))
    return table(rows)


def lost_by_a_wrong_difference(times: float, power: int) -> float:
    """The lost net gain as a part of L, when the difference is this many times the best one (Proof 4)."""
    return (times**power - 1) / power - math.log(times)


def with_a_wrong_strength(layer: Layer, moment: int, times: float) -> float:
    """The derived difference when the measured L is taken this many times too big."""
    return best_difference(times * learning_fit(layer, moment).strength, layer.strength_of_forgetting(), layer.power)


def mistake_rows() -> str:
    rows = [(name, *(f"{lost_by_a_wrong_difference(times, power):.2f} L" for power in (4, 3))) for name, times in (("d is half of the best one", 1 / 2), ("d is twice the best one", 2))]
    rows += [(f"L is taken {abs(times)} times too {'small' if times < 0 else 'big'}",
              *(f"{lost_by_a_wrong_difference((times if times > 0 else -1 / times) ** (1 / power), power):.2f} L" for power in (4, 3))) for times in (-2, 2, -10, 10)]
    return table(rows)


def layer_rows(layers: list[Layer]) -> str:
    shown = [named(layers, task, neurons, neurons) for task in TASKS for neurons in SHOWN_SIZES]
    return table([(TASKS[layer.task], layer.neurons, layer.added, number(layer.loss_before), number(layer.forgetting_at(TEST_DIFFERENCE)),
                   number(layer.strength_of_forgetting()), number(strength_before_training(layer)), f"{difference_before_training(layer):.2f}",
                   f"{measured_best(layer):.2f}", f"{score(layer, difference_before_training(layer), -1):.0f}") for layer in shown])


SHARE_DATA = {"synthetic": ("numbers", "tanh"), "synthetic_gelu": ("numbers", "GELU"), "synthetic_relu": ("numbers", "ReLU"), "numbers_with_noise": ("numbers with noise", "tanh"),
              "certain_classes": ("classes", "tanh"), "classes_by_chance": ("classes, drawn by chance", "tanh")}


def shares_of_what_can_be_learned(first_round: list[GrownLayer]) -> dict[str, tuple[float, float, float]]:
    """For 16 neurons that get 16 more: the part of the loss that can be learned, and L in % of the loss and of this part."""
    found = {}
    for task in SHARE_DATA:
        one = next(one for one in first_round if (one.layer.task, one.layer.neurons, one.layer.added) == (task, 16, 16))
        part, share = 1 - one.loss_that_nobody_can_avoid / one.layer.loss_before, 100 * measured_share(one.layer)
        found[task] = part, share, share / part
    return found


def share_rows(first_round: list[GrownLayer]) -> str:
    return table([(*SHARE_DATA[task], f"{number(100 * part, 2)}%", f"{number(share, 2)}%", f"{number(of_this_part, 2)}%")
                  for task, (part, share, of_this_part) in shares_of_what_can_be_learned(first_round).items()])


def scores_of_a_matrix(grown: list[GrownLayer], name: str, factors: np.ndarray) -> np.ndarray:
    """The score when F comes from how much this matrix changes: one row for every layer, one column for every factor that turns the change into
    the unit of the loss."""
    reached = []
    for one in grown:
        forgetting = factors * one.matrices[name] ** 2 / TEST_DIFFERENCE**one.layer.power
        difference = best_difference(strength_before_training(one.layer), forgetting, one.layer.power)
        reached.append(np.nanmean([score(one.layer, difference, moment) for moment in one.layer.moments], axis=0))
    return np.array(reached)


def best_factors(grown: list[GrownLayer], name: str) -> dict[str, float]:
    """The factors with which this matrix gives the best mean score, one for numbers and one for classes and words."""
    tried = np.geomspace(1e-6, 1e4, 500)
    return {kind: float(tried[np.nanmean(scores_of_a_matrix([one for one in grown if one.layer.kind == kind], name, tried), axis=0).argmax()]) for kind in SHARES}


def score_of_a_matrix(grown: list[GrownLayer], name: str, factors: dict[str, float]) -> float:
    return float(np.nanmean([scores_of_a_matrix([one], name, np.array([factors[one.layer.kind]])) for one in grown]))


def one_after_another(deeper: list[GrownLayer]) -> list[GrownLayer]:
    """The deeper networks in which every layer sends its signal only to the next one."""
    return [one for one in deeper if "sent_to_the_next_layer" in one.matrices]


def matrix_rows(small: list[GrownLayer], deeper: list[GrownLayer]) -> str:
    """F from three matrices: how much each one changes in the small test when a small network is doubled, and the scores. Only for the answers the factor
    is known. For the others it is the best one of the small networks."""
    rows = []
    for title, name in (("the weights of the layer", "weights"), ("what the layer sends to the next one", "sent_to_the_next_layer"), ("**the answers of the network**", "answers_frobenius")):
        changes, mark = [100 * one.matrices[name] for one in small if one.layer.growth == 1], "**" * title.startswith("**")
        always = f"{min(changes):.0f}" == f"{max(changes):.0f}"
        factors = None if mark else best_factors(small, name)
        scores_of_it = [mean_score([one.layer for one in group], difference_before_training) if mark else score_of_a_matrix(group, name, factors) for group in (small, deeper)]
        rows.append((title, f"always {max(changes):.0f}%" if always else f"{span(changes)}%", *(f"{mark}{reached:.0f}%{mark}" for reached in scores_of_it)))
    return table(rows)


def gains_of_a_new_neuron(layers: list[Layer], growth: float) -> list[float]:
    """One mean for every task."""
    return [mean_of(by_growth(layers, task)[growth], partial(gain_of_a_new_neuron, layers)) for task in TASKS]


def facts(results: Results) -> dict[str, str]:
    layers, others, new = results.layers, results.other_networks, results.new_sizes
    example, fixed = named(layers, *EXAMPLE), best_fixed_number(layers)
    always_best, all_scores = partial(fixed_number, difference=fixed), scores(layers, difference_before_training)
    powers = free_powers(layers)
    powers_of_the_forgetting = {power: [measured_power(layer) for layer in layers if layer.power == power] for power in (4, 3)}
    net_gains = [layer.net_gain(measured_best(layer)) / learning_fit(layer).strength for layer in layers]
    with_mistakes = {times: mean_score(layers, partial(with_a_wrong_strength, times=times)) for times in (1 / 10, 1 / 2, 2, 10)}
    (small, deeper), lined_up = scores_of_both_groups(results), one_after_another(results.grown_deeper)
    fixed_in_the_new = results.grown[0].layer.differences
    learnable = shares_of_what_can_be_learned(results.first_round)
    each_layer = np.array([one.scores() for one in results.grown])
    curved = [[one.layer for one in results.first_round if one.layer.task == task] for task in ("synthetic_gelu", "synthetic_relu")]
    near = shares_that_are_almost_as_good(of_kind(layers, "classes"))
    said = {kind: [part for one in results.grown if one.layer.kind == kind for part in one.forgetting_for_the_change] for kind in SHARES}
    return {
        "layer_count": str(len(layers)), "other_count": str(len(others)), "new_count": str(len(new)), "share_numbers": f"{SHARES['numbers']:g}", "share_classes": f"{SHARES['classes']:g}",
        "ours": f"{mean_score(layers, difference_before_training):.0f}", "number_score": f"{mean_score(layers, always_best):.0f}",
        "ours_other": f"{mean_score(others, difference_before_training):.0f}", "number_other": f"{mean_score(others, always_best):.0f}",
        "best_number_other_score": f"{mean_score(others, partial(fixed_number, difference=best_fixed_number(others))):.0f}",
        "best_number": f"{fixed:g}", "best_number_other": f"{best_fixed_number(others):g}",
        "fixed_tenth": f"{mean_score(layers, fixed_number):.0f}",
        "example_networks": str(example.networks), "example_trainings": f"{example.networks * len(example.differences):,}",
        "example_score": f"{score(example, difference_before_training(example), -1):.0f}", "example_learning_read": number(learning_fit(example).strength),
        "example_best_read": f"{derived_difference(example):.2f}", **example_calculation(example),
        "main_networks": str(named(layers, "synthetic", 16, 16).networks), "test_moves": f"{max(move_with_another_test(layer, test) for layer in layers for test in OTHER_TESTS):.0f}",
        "moved_count": str(sum(move_with_another_test(layer, min(OTHER_TESTS)) > 10 for layer in others)), "score_small_test": f"{mean_score(others, partial(difference_before_training, test=min(OTHER_TESTS))):.1f}",
        "difference_count": str(len(example.differences)), "task_rows": task_rows(layers),
        "long_networks": str(results.long_training["synthetic"]["networks"]), "long_networks_text": str(results.long_training["language"]["networks"]),
        **{f"waits_{task}": f"{waits(case).min():.0f} to {waits(case).max():.0f}" for task, case in results.long_training.items()},
        "shape_rows": shape_rows(layers), "smooth_powers": f"{min(powers_of_the_forgetting[4]):.2f} to {max(powers_of_the_forgetting[4]):.2f}",
        "corner_powers": f"{min(powers_of_the_forgetting[3]):.2f} to {max(powers_of_the_forgetting[3]):.2f}",
        "derived_score": f"{mean_score(layers, derived_difference):.0f}", "smooth_double": f"{2 ** (1 / 4):.2f}", "corner_double": f"{2 ** (1 / 3):.2f}",
        "grown_count": str(len(results.grown)), "share_rows": share_rows(results.first_round), "share_networks": str(results.first_round[0].layer.networks),
        "share_spread": f"{max(share for _, share, _ in learnable.values()) / min(share for _, share, _ in learnable.values()):.0f}", "learnable_span": span(part for *_, part in learnable.values()),
        "best_numbers": f"{best_share(of_kind(layers, 'numbers')):.2f}", "classes_low": number(near.min(), 2), "classes_high": number(near.max(), 2),
        "first_big": " and ".join(f"{mean_score(group, partial(difference_before_training, share=FIRST_SHARE)):.0f}" for group in curved),
        "first_small": " and ".join(f"{mean_score(group, difference_before_training):.0f}" for group in curved),
        "unseen_scores": listed(f"{reached:.0f}" for reached in scores_on_an_unseen_task(layers)),
        **{name: f"{mean_score([one.layer for one in results.first_round if one.layer.task == task], difference_before_training):.0f}"
           for name, task in (("noise_score", "numbers_with_noise"), ("chance_score", "classes_by_chance"))},
        **{name.replace("answers", "norm"): f"{score_of_a_matrix(results.grown, name, best_factors(results.grown, name)):.0f}" for name in results.grown[0].matrices if name.startswith("answers_")},
        "norm_ours": f"{mean_score([one.layer for one in results.grown], difference_before_training):.0f}",
        "doubled_forgetting": span(layer.strength_of_forgetting() for layer in layers if layer.growth == 1), "matrix_rows": matrix_rows(results.grown, lined_up),
        "lined_up_count": str(len(lined_up)), "lined_up_forgetting": f"{number(min(one.layer.strength_of_forgetting() for one in lined_up), 1)} to {max(one.layer.strength_of_forgetting() for one in lined_up):,.0f}",
        "power_loss": f"{powers[0]:.2f}", "power_added": f"{powers[1]:.2f}", "power_neurons": f"{-powers[2]:.2f}",
        "root_share": number(best_share(layers, difference_with_a_root), 2), "ours_exact": f"{mean_score(layers, difference_before_training):.1f}",
        **{name: f"{times:.1f}" for name, times in zip(("read_lowest", "read_middle", "read_highest"), read_against_calculated(layers))},
        **{f"best_{when}{name}": f"{np.mean([measured_best(layer, moment) for layer in group]):.2f}" for name, group in (("", layers), ("_other", others)) for when, moment in (("early", 0), ("late", -1))},
        "moments_other": span(np.round(np.nanmean(scores(others, difference_before_training), axis=0))),
        "above_the_start": str(sum(measured_best(layer) > training_fit(layer).first_start for layer in layers)),
        "score_rows": score_rows(results), "task_scores": listed(f"{mean_score(of_task(layers, task), difference_before_training):.0f}" for task in TASKS),
        "grown_rows": grown_rows(results), "deeper_count": str(len(results.grown_deeper)),
        "grown_number": f"{fixed_in_the_new[small[:-1].argmax()]:g}", "grown_ours": f"{small[-1]:.0f}", "grown_best_number": f"{small[:-1].max():.0f}",
        "lowest_ours": f"{each_layer[:, -1].min():.0f}", "lowest_fixed": f"{each_layer[:, small[:-1].argmax()].min():.0f}",
        "deeper_number": f"{fixed_in_the_new[deeper[:-1].argmax()]:g}", "deeper_ours": f"{deeper[-1]:.0f}", "deeper_best_number": f"{deeper[:-1].max():.0f}",
        "both_best_number": f"{((small + deeper) / 2)[:-1].max():.0f}", "both_ours": f"{((small + deeper) / 2)[-1]:.0f}",
        "two_lowest": " and ".join(f"{one.scores()[-1]:.0f}" for one in two_lowest(results.grown_deeper)),
        "deeper_number_in_small": f"{small[deeper[:-1].argmax()]:.0f}", "grown_number_in_deeper": f"{deeper[small[:-1].argmax()]:.0f}",
        "gain_two": span(gains_of_a_new_neuron(layers, 2)), "gain_four": span(gains_of_a_new_neuron(layers, 4)),
        "low_score": str(LOW_SCORE), "low_cases": str((all_scores < LOW_SCORE).sum()), "low_cases_early": str((all_scores[:, 0] < LOW_SCORE).sum()), "all_cases": str(all_scores.size),
        "few_score": f"{mean_score(with_few_differences(layers), difference_before_training):.1f}",
        "one_change": " and ".join(f"{mean_score(with_one_random_change(group), difference_before_training):.1f}% instead of {mean_score(group, difference_before_training):.1f}%"
                                   for group in (others, new)),
        "derived_other": f"{mean_score(others, derived_difference):.0f}", "derived_new": f"{mean_score(new, derived_difference):.0f}",
        "twice_wrong": f"{min(with_mistakes[1 / 2], with_mistakes[2]):.0f}", "tenth": f"{with_mistakes[1 / 10]:.0f}", "ten_times": f"{with_mistakes[10]:.0f}",
        "mistake_rows": mistake_rows(), "typical_gain": f"{np.median(net_gains):.1f}", "layer_rows": layer_rows(layers),
        **{f"said_{kind}": " to ".join(dict.fromkeys(f"{limit:.2f}" for limit in (min(parts), max(parts)))) for kind, parts in said.items()},
        "range_best": span(map(difference_before_training, layers)), "range_learning": span(map(strength_before_training, layers)),
        "range_forgetting": span(layer.strength_of_forgetting() for layer in layers), "range_loss": span(layer.loss_before for layer in layers),
        "range_added": f"{min(layer.added for layer in layers)} to {max(layer.added for layer in layers)}", "range_change": span(100 * change_of_the_answers(layer) for layer in of_kind(layers, "classes")),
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

def check_claims(results: Results) -> None:
    layers, others, new = results.layers, results.other_networks, results.new_sizes
    assert all(len(of_task(layers, task)) == 35 for task in TASKS) and (min(map(neurons_of, layers)), max(map(neurons_of, layers))) == (2, 96)
    assert {min(layer.growth for layer in layers), max(layer.growth for layer in layers)} == {0.25, 4} and max(layers[0].differences) == 2
    check_claims_about_the_functions(layers)
    check_claims_about_the_strengths(results)
    check_claims_about_the_new_networks(results)
    assert all(case["differences"][0] == 0 for case in results.long_training.values())
    assert all(waits(results.long_training[task]).max() < 1.15 * waits(results.long_training[task]).min() for task in ("synthetic", "language"))
    for layer in layers + others + new:
        assert math.isclose(difference_in_one_line(layer), difference_before_training(layer))
    for group in (layers, others, new):  # better than every fixed number, also than the one that is best there
        assert mean_score(group, difference_before_training) > mean_score_of_each(group, partial(fixed_number, difference=FIXED_NUMBERS)).max()
    assert EXAMPLE == ("language", 16, 16) and named(layers, *EXAMPLE).power == 4 and TEST_DIFFERENCE == 0.1  # the text writes these numbers out
    assert {named(layers, task, 16, 16).networks for task in TASKS if task != "language"} == {100}
    assert sum(layer.hidden_layers > 1 for layer in others) > 0.75 * len(others) and max(layer.hidden_layers for layer in others) == 8
    assert all(layer.networks == 1 for layer in others + new)
    assert all(np.allclose([difference for difference in layer.differences if difference >= 0.01], [0.01, 10**-1.5, 0.1, 10**-0.5, 1]) for layer in others)
    assert all(len(layer.differences) == len(FEW_DIFFERENCES) for layer in with_few_differences(layers))
    assert abs(mean_score(with_few_differences(layers), difference_before_training) - mean_score(layers, difference_before_training)) < 1.5
    assert all(layer.hidden_layers > 1 for layer in others if move_with_another_test(layer, min(OTHER_TESTS)) > 10)
    assert abs(mean_score(others, partial(difference_before_training, test=min(OTHER_TESTS))) - mean_score(others, difference_before_training)) < 0.5
    for group in (others, new):  # one random change is enough
        assert abs(mean_score(group, difference_before_training) - mean_score(with_one_random_change(group), difference_before_training)) < 1
    wrong = [mean_score(layers, partial(with_a_wrong_strength, times=times)) for times in (1 / 2, 2)]
    assert round(wrong[0]) == round(wrong[1])
    for task in TASKS:
        for rule in (measured_best, difference_before_training):  # bigger layers need a smaller difference, more new neurons a bigger one
            assert rule(named(layers, task, 96, 96)) < rule(named(layers, task, 8, 8)) and mean_of(by_growth(layers, task)[1], rule) < mean_of(by_growth(layers, task)[4], rule)
    measured, ours = ({layer.neurons: rule(layer) for layer in doubled(layers, "language")} for rule in (measured_best, difference_before_training))
    assert measured[2] < measured[4] < measured[12] > measured[32] > measured[96]  # with text the best difference first rises with the size of the layer
    assert ours[2] < ours[4] < ours[12] > ours[32] > ours[96] and ours[12] / ours[2] < measured[12] / measured[2]  # and our formula too, but less
    meeting = {task: mean_score(of_task(layers, task), meeting_of_the_functions) for task in TASKS}
    assert max(meeting["images"], meeting["images_sgd"]) < 10 and min(meeting["synthetic"], meeting["language"]) > 30  # ReLU against tanh and GELU
    assert all(90 < gain < 110 for gain in gains_of_a_new_neuron(layers, 0.5)) and max(gains_of_a_new_neuron(layers, 2)) < 100


def check_claims_about_the_strengths(results: Results) -> None:
    layers, others = results.layers, results.other_networks
    for one in results.first_round + results.grown:  # what the formula says about the weights is what their matrices say
        assert abs(one.matrices["weights"] - change_of_the_weights(one.layer)) < 0.02
    assert f"{100 * math.sqrt(1 / 2):.0f}" == "71"
    ours, with_a_root = (mean_score(others, rule) for rule in (difference_before_training, partial(difference_with_a_root, share=best_share(layers, difference_with_a_root))))
    assert ours - with_a_root > 10 and abs(mean_score(layers, partial(difference_with_a_root, share=best_share(layers, difference_with_a_root))) - mean_score(layers, difference_before_training)) < 2
    above_the_line = [training_fit(layer).strength > strength_before_training(layer) for layer in layers]
    assert sum(above_the_line) > 0.6 * len(layers)
    with_numbers = [one.layer for one in results.grown if one.layer.kind == "numbers"]
    assert {layer.task for layer in with_numbers if training_fit(layer).strength < strength_before_training(layer)} == {"synthetic_relu", "synthetic_gelu"}  # the open circles below the line
    follows = {task: np.corrcoef(*np.log([[layer.growth * layer.loss_before, training_fit(layer).strength] for layer in of_task(layers, task)]).T)[0, 1] for task in TASKS}
    assert min(follows["synthetic"], follows["language"]) > 0.85 and max(follows["images"], follows["images_sgd"]) < 0.8  # L follows the formula with made-up data and text
    early, late = (np.mean([[measured_best(layer, moment) for layer in group] for group in (layers,)]) for moment in (0, -1))
    assert PARTS_OF_THE_LONG_TRAININGS[0] == 0.1 and len(PARTS_OF_THE_LONG_TRAININGS) == 4 and abs(late / early - 1) < 0.1 and np.mean([measured_best(layer) for layer in others]) < 0.7 * np.mean([measured_best(layer, 0) for layer in others])  # only a long training changes the best difference


def check_claims_about_the_new_networks(results: Results) -> None:
    assert {one.layer.task for one in results.grown} == set(TASKS | MORE_TASKS) and len(results.grown) == 30
    assert {(one.layer.neurons, one.layer.added) for one in results.grown} == {(4, 4), (16, 8), (16, 16), (16, 32), (64, 64)}
    assert all(np.allclose(one.layer.differences, [0, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7]) for one in results.grown + results.grown_deeper)
    assert {one.layer.name for one in results.grown_deeper} == {layer.name for layer in results.other_networks} and len({one.layer.networks for one in results.grown_deeper}) == 1
    assert len({one.layer.networks for one in results.first_round if one.layer.task in SHARE_DATA}) == 1  # the caption of Table 3 gives one number for all rows
    small, deeper = scores_of_both_groups(results)
    assert all(reached[-1] > reached[:-1].max() for reached in (small, *grown_scores(results.grown).values()))  # better than the best fixed number, also in every task
    assert abs(deeper[-1] - deeper[:-1].max()) < 5 and ((small + deeper) / 2)[-1] - ((small + deeper) / 2)[:-1].max() > 10  # this one only as good, but the same formula for both
    too_noisy, no_gain = two_lowest(results.grown_deeper)
    assert (too_noisy.layer.name, no_gain.layer.name) == ("noisy_0.1_images", "residual_inside") and sorted(one.scores()[-1] for one in results.grown_deeper)[2] > 50
    assert too_noisy.layer.loss[:, 0].max() > 2 * too_noisy.layer.loss_before and abs(no_gain.layer.loss[-1][0] - no_gain.layer.loss[-1][1:8].min()) < 0.01 * no_gain.layer.loss_before
    assert small[:-1].argmax() != deeper[:-1].argmax()
    matrices = {name: score_of_a_matrix(results.grown, name, best_factors(results.grown, name)) for name in results.grown[0].matrices}
    assert max(reached for name, reached in matrices.items() if name.startswith("answers_")) - matrices["answers_frobenius"] < 1  # no other norm is clearly better
    lined_up = one_after_another(results.grown_deeper)
    of_the_answers = mean_score([one.layer for one in lined_up], difference_before_training)
    for name, lost in (("weights", 20), ("sent_to_the_next_layer", 5)):  # good in the small networks, bad with the same factor in the deeper ones
        assert matrices[name] > 80 and of_the_answers - score_of_a_matrix(lined_up, name, best_factors(results.grown, name)) > lost


def check_claims_about_the_functions(layers: list[Layer]) -> None:
    assert all(layer.learning()[-1] < layer.learning().max() for layer in layers)  # very different copies learn less again
    assert all(layer.forgetting_at(big) < layer.strength_of_forgetting() * big**4 for layer in layers if layer.power == 4 for big in (0.3, 0.5, 1.0))
    with_two_numbers = [mean_score(layers, rule_of_a_shape(shape)) for shape in LEARNING_SHAPES if shape != "root"]
    assert max(with_two_numbers) - min(with_two_numbers) < 0.5 and mean_score(layers, rule_of_a_shape("root")) < min(with_two_numbers) - 3
    for layer in layers:
        for moment in layer.moments:  # at the highest place the network learns more than it forgets
            assert derived_difference(layer, moment) > math.exp(1 / layer.power) * learning_fit(layer, moment).second
    assert (f"{math.exp(1 / 4):.2f}", f"{math.exp(1 / 3):.2f}") == ("1.28", "1.40")  # the text writes these numbers out
    for layer in (named(layers, "images", 16, 16), named(layers, "images_sgd", 16, 16)):
        assert 0.25 < layer.learning_at(learning_fit(layer).second) / layer.learning().max() < 0.35
    for power in (4, 3):  # the formula is the highest place of the two functions
        tried = np.geomspace(0.02, 1, 100_000)
        assert abs(tried[(0.03 * np.log(tried / 0.01) - 1.5 * tried**power).argmax()] - best_difference(0.03, 1.5, power)) < 1e-4


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collect", action="store_true", help="read the result files again and rewrite the snapshot")
    if parser.parse_args().collect:
        collect()
    results = read_results()
    check_claims(results)
    draw_charts(results)
    REPORT.write_text(filled(TEXT.read_text(encoding="utf-8"), facts(results)), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
