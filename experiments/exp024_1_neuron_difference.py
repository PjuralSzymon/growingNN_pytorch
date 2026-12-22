"""Experiment 024.1: how different must the two copies of a doubled neuron be?

Doubling a layer turns every neuron into two copies. Equal copies get equal corrections, so they stay
equal and the network learns nothing new. This experiment makes the copies differ by a chosen amount
and measures three things, each as a function of that difference:

    thesis 1  learning:   how much lower the loss gets than with equal copies, after some training
    thesis 2  forgetting: how far the network moves from what it knew right after the doubling, before
              any training: the distance of its answers from the old answers, and the rise of the loss
    thesis 3  relation:   the formula that links the two

The difference d of a neuron with incoming weights w is the size of the change of each copy divided by
the size of w; the direction v of the change is random and as long as w. The outgoing weights are
halved, so with d = 0 the network computes exactly what it did. There are two ways to make the change:

    opposite    the copies become w + d v and w - d v
    one_sided   the copies become w + 2 d v and w: the same distance apart, but their mean moves

What theory says, written down before the run:

    forgetting  Swapping the two copies changes nothing, so with opposite changes d and -d give the same
                network. Its outputs then change by an even function of d, which starts as d^2, and the
                distance between the answers, which is quadratic in the outputs, starts as d^4. When only
                one copy changes, the outputs start as d and the distance as d^2. So forgetting = C d^p.
    learning    Near equal copies the distance between them grows like exp(rate * step). The time until
                the copies are useful is then  waiting = log(D / d) / rate.
    relation    Taking d out of the two:  waiting = log(F / forgetting) / (p rate), with F = C D^p.

The loss rise was the first measure of forgetting. A one-seed pilot showed that it can be below zero for
small differences (the doubled network can be slightly better at once), so the distance of the answers,
which cannot, was added before the run and is the one used in the formulas. Both are reported.

A small network with one hidden layer (4 neurons) is trained first, then doubled to 8 with every
difference, and every result is trained on with the same batches. So within one seed the networks
differ only in d. The four cases differ in data, activation and optimizer (CASES). Everything is
computed in float64, because in float32 rounding alone makes copies differ by about 1e-7.

This script stands alone: it does not use growingnn. Every finished seed is one JSON file in OUTPUT,
and ``summary.json``, ``progress.json`` and the charts are rewritten after each one. A seed that is
already there is not run again.

    python experiments/exp024_1_neuron_difference.py
    python experiments/exp024_1_neuron_difference.py --only-analyse
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import least_squares
from scipy.special import expit

DATA = Path(__file__).parent / "data"
OUTPUT = Path(__file__).parent / "output" / "exp024_1_neuron_difference"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

SMALL_DIFFERENCES = [10.0**power for power in range(-10, -2)]
LARGE_DIFFERENCES = [10.0 ** (power / 4) for power in range(-8, 3)]  # 0.01 to 3.2, four for each factor of 10
DIFFERENCES = [0.0, *SMALL_DIFFERENCES, *LARGE_DIFFERENCES]
WAYS = ("opposite", "one_sided")
NEURONS = 4  # before the doubling
VOCABULARY = 1024
EVALUATIONS = 120  # of the validation loss, spread evenly over the training after the doubling

Weights = list[torch.Tensor]  # incoming weights, hidden bias, outgoing weights, output bias; one network per row


# ---------------------------------------------------------------- data

@dataclass(frozen=True)
class Data:
    inputs: torch.Tensor
    targets: torch.Tensor
    validation_inputs: torch.Tensor
    validation_targets: torch.Tensor


def standard_normal(generator: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=generator, device=DEVICE, dtype=torch.float64)


def synthetic_data(seed: int) -> Data:
    """The outputs of a random network with 12 neurons, which 4 or 8 neurons can only approximate."""
    generator = torch.Generator(DEVICE).manual_seed(seed)
    incoming, outgoing = standard_normal(generator, 12, 8), standard_normal(generator, 4, 12)
    inputs, validation_inputs = standard_normal(generator, 60_000, 8), standard_normal(generator, 8_000, 8)
    return Data(inputs, torch.tanh(inputs @ incoming.T) @ outgoing.T,
                validation_inputs, torch.tanh(validation_inputs @ incoming.T) @ outgoing.T)


def image_data(seed: int) -> Data:
    """Fashion-MNIST: which of 10 kinds of clothes is in the picture."""
    from torchvision.datasets import FashionMNIST

    parts = []
    for train in (True, False):
        dataset = FashionMNIST(DATA / "fashionm", train=train)
        pixels = dataset.data.flatten(1).to(DEVICE, torch.float64) / 255
        parts += [(pixels - 0.286) / 0.353, dataset.targets.to(DEVICE)]
    return Data(*parts)


def language_data(seed: int) -> Data:
    """TinyStories: which token comes after the previous two."""
    parts = []
    for split, tokens in (("train", 2_000_000), ("validation", 8_002)):
        stream = torch.load(DATA / "tinystories" / f"{split}_tokens.pt", mmap=True)["stream"][:tokens]
        stream = stream.long().to(DEVICE)
        parts += [torch.stack((stream[:-2], stream[1:-1] + VOCABULARY), 1), stream[2:]]
    return Data(*parts)


@dataclass(frozen=True)
class Case:
    title: str
    data: Callable[[int], Data]
    input_size: int
    output_size: int
    activation: str
    optimizer: str
    learning_rate: float
    steps: int  # before the doubling, and again after it
    seeds: int


CASES = {
    "synthetic": Case("Synthetic, tanh, Adam", synthetic_data, 8, 4, "tanh", "adam", 0.01, 3_000, 10),
    "images": Case("Images, ReLU, Adam", image_data, 784, 10, "relu", "adam", 0.001, 9_000, 10),
    "images_sgd": Case("Images, ReLU, SGD", image_data, 784, 10, "relu", "sgd", 0.01, 6_000, 10),
    "language": Case("Language, GELU, Adam", language_data, 2 * VOCABULARY, VOCABULARY, "gelu", "adam", 0.01, 6_000, 8),
}
ACTIVATIONS = {"tanh": torch.tanh, "relu": torch.relu, "gelu": F.gelu}
BATCH = 256


# ---------------------------------------------------------------- many networks at once

def new_network(case: Case, seed: int) -> Weights:
    generator = torch.Generator(DEVICE).manual_seed(seed)
    incoming = standard_normal(generator, 1, NEURONS, case.input_size) / math.sqrt(case.input_size)
    outgoing = standard_normal(generator, 1, case.output_size, NEURONS) / math.sqrt(NEURONS)
    return [incoming, torch.zeros_like(incoming[:, :, :1]), outgoing, torch.zeros_like(outgoing[:, :, :1])]


def network_outputs(weights: Weights, inputs: torch.Tensor, activation: str) -> torch.Tensor:
    """The outputs of every network: (networks, examples, output size). Tokens are read as one-hot rows."""
    incoming, hidden_bias, outgoing, output_bias = weights
    if not inputs.is_floating_point():
        one_hot = torch.zeros(len(inputs), incoming.shape[2], device=inputs.device, dtype=incoming.dtype)
        inputs = one_hot.scatter_(1, inputs, 1.0)
    hidden = ACTIVATIONS[activation](incoming @ inputs.T + hidden_bias)
    return (outgoing @ hidden + output_bias).transpose(1, 2)


def losses(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """The mean loss of every network: squared error for numbers, cross-entropy for classes."""
    if targets.is_floating_point():
        return ((outputs - targets) ** 2).mean((1, 2))
    networks = len(outputs)
    return F.cross_entropy(outputs.flatten(0, 1), targets.repeat(networks), reduction="none").view(networks, -1).mean(1)


def distances_from_old_answers(outputs: torch.Tensor, old_outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """How far the answers of every network are from the old ones, in the units of the loss: the squared
    difference for numbers, the Kullback-Leibler divergence of the probabilities for classes."""
    if targets.is_floating_point():
        return ((outputs - old_outputs) ** 2).mean((1, 2))
    old, new = old_outputs.log_softmax(2), outputs.log_softmax(2)
    return (old.exp() * (old - new)).sum(2).mean(1)


@torch.no_grad()
def validation_losses(weights: Weights, data: Data, activation: str) -> torch.Tensor:
    total = 0.0
    for inputs, targets in zip(data.validation_inputs.split(1_000), data.validation_targets.split(1_000)):
        total = total + losses(network_outputs(weights, inputs, activation), targets) * len(inputs)
    return total / len(data.validation_inputs)


def random_direction(incoming: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """A random change for every neuron, as long as the neuron's own incoming weights."""
    direction = torch.randn(incoming.shape, generator=generator, device=incoming.device, dtype=incoming.dtype)
    return direction / direction.norm(dim=2, keepdim=True) * incoming.norm(dim=2, keepdim=True)


def doubled(weights: Weights, direction: torch.Tensor, differences: list[float], way: str) -> Weights:
    """One network with twice the neurons for every difference; neuron i and neuron i + NEURONS are the copies."""
    incoming, hidden_bias, outgoing, output_bias = weights
    networks = len(differences)
    change = torch.tensor(differences, device=incoming.device, dtype=incoming.dtype).view(-1, 1, 1) * direction
    if way == "opposite":
        first, second = incoming + change, incoming - change
    else:
        first, second = incoming + 2 * change, incoming.expand(networks, -1, -1)
    return [torch.cat((first, second), 1), hidden_bias.repeat(networks, 2, 1),
            (outgoing / 2).repeat(networks, 1, 2), output_bias.repeat(networks, 1, 1)]


def distance_between_copies(incoming: torch.Tensor) -> torch.Tensor:
    """For every network the mean over its pairs of |first - second| / |first + second|: d when just doubled."""
    first, second = incoming.chunk(2, dim=1)
    return ((first - second).norm(dim=2) / (first + second).norm(dim=2)).mean(1)


def train(weights: Weights, data: Data, case: Case, batch_seed: int, evaluations: int = 0) -> tuple[Weights, dict]:
    """Train every network on the same batches. The networks do not affect each other: the loss is their
    sum, and the optimizers treat every weight alone."""
    weights = [weight.detach().clone().requires_grad_() for weight in weights]
    if case.optimizer == "adam":
        optimizer = torch.optim.Adam(weights, lr=case.learning_rate)
    else:
        optimizer = torch.optim.SGD(weights, lr=case.learning_rate, momentum=0.9)
    generator = torch.Generator(data.inputs.device).manual_seed(batch_seed)
    history = {"steps": [], "loss": [], "distance": []}
    for step in range(case.steps + 1):
        if evaluations and step % max(1, case.steps // evaluations) == 0:
            history["steps"].append(step)
            history["loss"].append(validation_losses(weights, data, case.activation).tolist())
            history["distance"].append(distance_between_copies(weights[0].detach()).tolist())
        if step == case.steps:
            break
        chosen = torch.randint(len(data.inputs), (BATCH,), generator=generator, device=data.inputs.device)
        optimizer.zero_grad()
        losses(network_outputs(weights, data.inputs[chosen], case.activation), data.targets[chosen]).sum().backward()
        optimizer.step()
    return [weight.detach() for weight in weights], history


# ---------------------------------------------------------------- one seed of one case

@torch.no_grad()
def forgetting(network: Weights, doubled_networks: Weights, data: Data, activation: str) -> dict[str, list[float]]:
    """What every doubled network lost before any training, against the network it was made from."""
    distance = 0.0
    for inputs, targets in zip(data.validation_inputs.split(1_000), data.validation_targets.split(1_000)):
        distance = distance + len(inputs) * distances_from_old_answers(
            network_outputs(doubled_networks, inputs, activation), network_outputs(network, inputs, activation), targets)
    loss_rise = validation_losses(doubled_networks, data, activation) - validation_losses(network, data, activation)
    return {"answer_distance": (distance / len(data.validation_inputs)).tolist(), "loss_rise": loss_rise.tolist()}


def run_seed(case: Case, seed: int, differences: list[float], direction_count: int = 16,
             evaluations: int = EVALUATIONS) -> dict:
    data = case.data(seed)
    network, _ = train(new_network(case, seed), data, case, batch_seed=seed)
    generator = torch.Generator(DEVICE).manual_seed(1_000 + seed)
    directions = [random_direction(network[0], generator) for _ in range(direction_count)]
    result = {"seed": seed, "differences": differences,
              "loss_before": validation_losses(network, data, case.activation).item(), "ways": {}}
    for way in WAYS:
        measured = [forgetting(network, doubled(network, direction, differences, way), data, case.activation)
                    for direction in directions]
        # the training after the doubling uses the first direction
        _, history = train(doubled(network, directions[0], differences, way), data, case, 2_000 + seed, evaluations)
        result["ways"][way] = {name: [row[name] for row in measured] for name in measured[0]} | history
    return result


# ---------------------------------------------------------------- formulas and how well they fit

@dataclass(frozen=True)
class Formula:
    """A candidate shape y(d), with all its parameters above zero."""
    text: str
    function: Callable[..., np.ndarray]
    parameters: int


def linear(d, a):
    return a * d


def square(d, a):
    return a * d**2


def fourth_power(d, a):
    return a * d**4


def power(d, a, p):
    return a * d**p


def exponential(d, a, b):
    return a * np.expm1(np.minimum(d / b, 500))  # 500: above it the value no longer fits a float64


def logarithm(d, a, b):
    return a * np.log1p(d / b)


def saturating_exponential(d, a, b):
    return -a * np.expm1(-d / b)


def s_curve(d, a, b, p):
    return a * expit(p * np.log(d / b))


FORGETTING_FORMULAS = {
    "linear": Formula("a d", linear, 1),
    "square": Formula("a d^2", square, 1),
    "fourth_power": Formula("a d^4", fourth_power, 1),
    "power": Formula("a d^p", power, 2),
    "exponential": Formula("a (exp(d/b) - 1)", exponential, 2),
}
LEARNING_FORMULAS = {
    "linear": Formula("a d", linear, 1),
    "power": Formula("a d^p", power, 2),
    "logarithm": Formula("a log(1 + d/b)", logarithm, 2),
    "saturating_exponential": Formula("a (1 - exp(-d/b))", saturating_exponential, 2),
    "s_curve": Formula("a / (1 + (b/d)^p)", s_curve, 3),
}


def fitting_errors(log_parameters: np.ndarray, formula: Formula, x: np.ndarray, y: np.ndarray, relative: bool) -> np.ndarray:
    """*relative* compares the logarithms of y, so every factor of 10 of y counts the same."""
    predicted = formula.function(x, *np.exp(log_parameters))
    if relative:
        return np.log(np.maximum(predicted, 1e-300)) - np.log(y)
    return (predicted - y) / np.abs(y).max()


def fitted_parameters(formula: Formula, x: np.ndarray, y: np.ndarray, relative: bool,
                      start: np.ndarray | None = None) -> np.ndarray:
    """Least squares over the logarithms of the parameters, from *start* or from several starts."""
    if start is not None:
        starts = [np.clip(np.log(start), -59, 59)]
    else:
        size = math.log(np.abs(y).max())
        starts = [np.array([size, second, 0.0][:formula.parameters]) for second in np.log([1e-6, 1e-4, 1e-2, 0.1, 1.0])]
    fits = [least_squares(fitting_errors, one, bounds=(-60, 60), args=(formula, x, y, relative)) for one in starts]
    best = min(fits, key=lambda fit: fit.cost)
    return np.exp(best.x)


def error_on_left_out_points(formula: Formula, x: np.ndarray, y: np.ndarray, relative: bool) -> float:
    """Fit without one point, predict it, and repeat for every point. Returns the typical error: as a factor
    minus 1 when *relative*, otherwise as a share of the largest y."""
    errors = []
    fitted_to_all = fitted_parameters(formula, x, y, relative)
    for left_out in range(len(x)):
        kept = np.arange(len(x)) != left_out
        parameters = fitted_parameters(formula, x[kept], y[kept], relative, start=fitted_to_all)
        predicted = float(formula.function(x[left_out:left_out + 1], *parameters)[0])
        errors.append(math.log(max(predicted, 1e-300) / y[left_out]) if relative
                      else (predicted - y[left_out]) / np.abs(y).max())
    typical = math.sqrt(np.mean(np.square(errors)))
    return math.expm1(min(typical, 50.0)) if relative else typical


def compare_formulas(formulas: dict[str, Formula], x: np.ndarray, y: np.ndarray, relative: bool) -> dict:
    return {name: {"formula": formula.text, "parameters": fitted_parameters(formula, x, y, relative).tolist(),
                   "error_on_left_out_points": error_on_left_out_points(formula, x, y, relative)}
            for name, formula in formulas.items()}


def straight_line(x: np.ndarray, y: np.ndarray) -> dict:
    slope, intercept = np.polyfit(x, y, 1)
    rest = y - (slope * x + intercept)
    return {"slope": float(slope), "intercept": float(intercept),
            "r_squared": float(1 - (rest**2).sum() / ((y - y.mean()) ** 2).sum())}


# ---------------------------------------------------------------- analysis of one case

def first_step_above(steps: np.ndarray, values: np.ndarray, level: float) -> float:
    """The step at which *values* first reaches *level*, between two evaluations by a straight line; nan if never."""
    above = np.flatnonzero(values >= level)
    if len(above) == 0:
        return math.nan
    after = above[0]
    if after == 0:
        return float(steps[0])
    share = (level - values[after - 1]) / (values[after] - values[after - 1])
    return float(steps[after - 1] + share * (steps[after] - steps[after - 1]))


def growth_rate_of_distance(steps: np.ndarray, distance: np.ndarray, differences: np.ndarray) -> float:
    """The rate of exp(rate * step), from the runs whose copies start almost equal: the median over runs of
    the slope of log(distance) while it is above 10 times its start and below 0.01."""
    rates = []
    for column, difference in enumerate(differences):
        growing = (distance[:, column] > 10 * difference) & (distance[:, column] < 0.01)
        if 0 < difference <= 1e-5 and growing.sum() >= 3:
            rates.append(np.polyfit(steps[growing], np.log(distance[growing, column]), 1)[0])
    return float(np.median(rates)) if rates else math.nan


def errors_of_shifted_learning_curve(steps: np.ndarray, gain: np.ndarray, differences: np.ndarray, slope: float) -> dict:
    """Is the gain with a smaller difference the same curve over time, only later? Takes the curve of d = 0.01,
    moves it by the waiting law, and compares it with the measured curves of the smaller differences."""
    reference = int(np.abs(differences - 0.01).argmin())
    smaller = np.flatnonzero((differences > 0) & (differences < 0.009))
    shifted = np.stack([np.interp(steps - slope * np.log(differences[column] / differences[reference]),
                                  steps, gain[:, reference]) for column in smaller], 1)
    errors = (shifted - gain[:, smaller]) / gain[-1].max()
    return {"reference_difference": float(differences[reference]),
            "typical_error_as_share_of_full_gain": float(np.sqrt(np.mean(errors**2)))}


def analyse_way(runs: list[dict], way: str) -> dict:
    """The three theses for one case and one way of making the copies differ; means are over seeds."""
    differences = np.array(runs[0]["differences"])
    results = [run["ways"][way] for run in runs]
    steps = np.array(results[0]["steps"], dtype=float)
    loss = np.array([result["loss"] for result in results])  # seed, evaluation, difference
    distance = np.array([result["distance"] for result in results])
    answer_distance = np.array([result["answer_distance"] for result in results])  # seed, direction, difference
    loss_rise = np.array([result["loss_rise"] for result in results])
    equal = int(np.flatnonzero(differences == 0)[0])
    gain = loss[:, :, [equal]] - loss  # how much lower than with equal copies

    forgetting = answer_distance.mean((0, 1))
    summary = {"seeds": len(runs), "differences": differences.tolist(), "steps": steps.tolist(),
               "forgetting": forgetting.tolist(),
               "forgetting_per_seed": answer_distance.mean(1).tolist(),
               "loss_rise": loss_rise.mean((0, 1)).tolist(),
               "loss_rise_per_seed": loss_rise.mean(1).tolist(),
               "gain": gain.mean(0).tolist(),
               "gain_standard_error": (gain.std(0, ddof=1) / math.sqrt(len(runs))).tolist() if len(runs) > 1 else None,
               "distance_of_equal_copies_at_the_end": float(distance[:, -1, equal].max())}

    # thesis 2: up to d = 1, where a copy is changed by as much as the whole neuron
    measured = (differences >= 0.0009) & (differences <= 1.001)
    summary["forgetting_formulas"] = compare_formulas(
        FORGETTING_FORMULAS, differences[measured], forgetting[measured], relative=True)

    # thesis 1: the rising part, at several amounts of training
    rising = (differences > 0) & (differences < 0.4)
    summary["learning_formulas"] = {}
    for share in (1 / 8, 1 / 4, 1 / 2, 1):
        evaluation = round(share * (len(steps) - 1))
        learned = gain.mean(0)[evaluation]
        if learned[rising].max() > 0:
            summary["learning_formulas"][str(int(steps[evaluation]))] = {
                "best_difference": float(differences[learned.argmax()]),
                "formulas": compare_formulas(LEARNING_FORMULAS, differences[rising], learned[rising], relative=False)}

    # the waiting time: until half of the largest final gain of the seed is reached
    full_gain = gain[:, -1].max(1)
    waiting = np.array([[first_step_above(steps, gain[seed, :, column], full_gain[seed] / 2)
                         for column in range(len(differences))] for seed in range(len(runs))])
    reached = ~np.isnan(waiting).any(0)
    waiting_mean = np.where(reached, np.nan_to_num(waiting).mean(0), np.nan)
    summary["waiting"] = [None if math.isnan(value) else float(value) for value in waiting_mean]
    summary["seeds_that_reached_half"] = (~np.isnan(waiting)).sum(0).tolist()

    small = reached & (differences > 0) & (differences < 0.04)
    if small.sum() >= 4:
        line = straight_line(np.log(differences[small]), waiting_mean[small])
        summary["waiting_law"] = {
            **line, "points": int(small.sum()),
            "rate_from_waiting_per_seed": [-1 / straight_line(np.log(differences[small]), waiting[seed, small])["slope"]
                                           for seed in range(len(runs))],
            "rate_from_distance_per_seed": [growth_rate_of_distance(steps, distance[seed], differences)
                                            for seed in range(len(runs))]}
        summary["shifted_learning_curve"] = errors_of_shifted_learning_curve(
            steps, gain.mean(0), differences, line["slope"])

    # thesis 3: forgetting = C d^p put into the waiting law, with nothing fitted again
    if "waiting_law" in summary:
        line, (scale, power) = summary["waiting_law"], summary["forgetting_formulas"]["power"]["parameters"]
        both = reached & (differences >= 0.0009) & (differences < 0.4)
        predicted = line["intercept"] + line["slope"] / power * np.log(forgetting[both] / scale)
        summary["relation"] = {
            "formula": "waiting = intercept + slope / p * log(forgetting / C)", "C": scale, "p": power,
            "typical_error_in_steps": float(np.sqrt(np.mean((predicted - waiting_mean[both]) ** 2))),
            "points": int(both.sum())}
    return summary


# ---------------------------------------------------------------- charts

def panels_for_cases(plt, names: list[str], rows: int, row_height: float):
    """One column of panels for every case, with its title on top."""
    figure, axes = plt.subplots(rows, len(names), figsize=(3.6 * len(names), row_height * rows), squeeze=False)
    for column, name in enumerate(names):
        axes[0, column].set_title(CASES[name].title, fontsize=10)
    return figure, axes


def save_chart(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=160, facecolor="white")


def draw_charts(summary: dict, folder: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"opposite": "#2a78d6", "one_sided": "#eb6834"}
    labels = {"opposite": "opposite changes", "one_sided": "only one copy changed"}
    names = [name for name in CASES if name in summary["cases"]]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False})

    # forgetting: on plain axes as the rise of the loss, on logarithmic axes as the distance of the answers
    figure, axes = panels_for_cases(plt, names, 2, 2.9)
    for column, name in enumerate(names):
        for way in WAYS:
            result = summary["cases"][name][way]
            x = np.array(result["differences"])
            plain, positive = x <= 1.001, x >= 0.0009
            axes[0, column].plot(x[plain], np.array(result["loss_rise"])[plain], "o-", ms=4, lw=1.5, color=colors[way],
                                 label=labels[way])
            axes[1, column].loglog(x[positive], np.array(result["forgetting"])[positive], "o", ms=4, color=colors[way],
                                   label=labels[way])
            scale, power = result["forgetting_formulas"]["power"]["parameters"]
            line = np.geomspace(1e-3, 1, 50)
            axes[1, column].loglog(line, scale * line**power, "--", lw=1, color=colors[way], label=f"C d^{power:.1f}")
        axes[1, column].set_xlabel("difference d")
        axes[1, column].legend(fontsize=7)
    axes[0, 0].set_ylabel("rise of the loss")
    axes[1, 0].set_ylabel("distance from the old answers")
    axes[0, 0].legend(fontsize=7)
    save_chart(figure, folder / "forgetting.png")

    # learning: one line for each amount of training
    figure, axes = panels_for_cases(plt, names, 1, 3.4)
    blues = ["#b7d3f6", "#6da7ec", "#2a78d6", "#0d366b"]
    for column, name in enumerate(names):
        result = summary["cases"][name]["opposite"]
        x, steps, gain = np.array(result["differences"]), result["steps"], np.array(result["gain"])
        for color, share in zip(blues, (1 / 8, 1 / 4, 1 / 2, 1)):
            evaluation = round(share * (len(steps) - 1))
            axes[0, column].semilogx(x[1:], gain[evaluation, 1:], "o-", ms=3, lw=1.5, color=color,
                                     label=f"after {int(steps[evaluation]):,} steps")
        axes[0, column].axhline(0, lw=0.8, color="#555555")
        low = min(0.0, float(gain[-1].min()))
        axes[0, column].set_ylim(low - 0.15 * gain.max(), 1.1 * gain.max())
        axes[0, column].set_xlabel("difference d")
        axes[0, column].legend(fontsize=7, loc="upper left")
    axes[0, 0].set_ylabel("learning (loss below equal copies)")
    save_chart(figure, folder / "learning.png")

    # the waiting time against the difference, and against the forgetting
    figure, axes = panels_for_cases(plt, names, 2, 2.9)
    for column, name in enumerate(names):
        for way in WAYS:
            result = summary["cases"][name][way]
            x, forgetting = np.array(result["differences"]), np.array(result["forgetting"])
            waiting = np.array([math.nan if value is None else value for value in result["waiting"]])
            axes[0, column].semilogx(x[1:], waiting[1:], "o", ms=4, color=colors[way], label=labels[way])
            paid = x >= 0.0009
            axes[1, column].semilogx(forgetting[paid], waiting[paid], "o", ms=4, color=colors[way], label=labels[way])
            if "waiting_law" in result:
                law, relation = result["waiting_law"], result["relation"]
                line = np.geomspace(1e-10, 1, 50)
                axes[0, column].plot(line, law["intercept"] + law["slope"] * np.log(line), "--", lw=1, color=colors[way],
                                     label="log(D/d) / rate")
                line = np.geomspace(1e-3, 1, 50)
                axes[1, column].plot(relation["C"] * line ** relation["p"], law["intercept"] + law["slope"] * np.log(line),
                                     "--", lw=1, color=colors[way], label="log(F/forgetting) / (p rate)")
        for axis in axes[:, column]:
            axis.set_ylim(bottom=0)
        axes[0, column].set_xlabel("difference d")
        axes[1, column].set_xlabel("forgetting (distance from the old answers)")
    for axis in axes[:, 0]:
        axis.set_ylabel("waiting (steps to half the gain)")
    for axis in axes[:, -1]:
        axis.legend(fontsize=7)
    save_chart(figure, folder / "relation.png")
    plt.close("all")


# ---------------------------------------------------------------- running and saving

def write_json(path: Path, value: object) -> None:
    """Through a temporary file, so a reader never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    os.replace(temporary, path)


def case_settings(case: Case) -> dict:
    settings = asdict(case)
    settings["data"] = case.data.__name__
    return settings


def analyse(output: Path, names: list[str], status: str) -> dict:
    """Summary and charts from every seed file written so far."""
    summary = {"status": status, "updated_at": datetime.now().isoformat(timespec="seconds"), "cases": {}}
    for name in names:
        runs = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((output / "runs").glob(f"{name}-seed*.json"))]
        if runs:
            summary["cases"][name] = {"settings": runs[0]["settings"], **{way: analyse_way(runs, way) for way in WAYS}}
    write_json(output / "summary.json", summary)
    if summary["cases"]:
        draw_charts(summary, output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--seeds", type=int, help="seeds of every case, instead of the number in CASES")
    parser.add_argument("--only-analyse", action="store_true", help="rebuild summary and charts from the saved seeds")
    arguments = parser.parse_args()
    started_at, started = datetime.now().isoformat(timespec="seconds"), time.time()
    units = [(name, seed) for name in arguments.cases for seed in range(arguments.seeds or CASES[name].seeds)]
    if arguments.only_analyse:
        units = []
    for done, (name, seed) in enumerate(units):
        write_json(arguments.output / "progress.json", {
            "status": "running", "done": done, "total": len(units), "now": f"{name} seed {seed}", "started_at": started_at,
            "updated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_seconds": round(time.time() - started)})
        path = arguments.output / "runs" / f"{name}-seed{seed:02d}.json"
        settings = case_settings(CASES[name])
        if path.is_file() and json.loads(path.read_text(encoding="utf-8"))["settings"] == settings:
            print(f"SKIP {name} seed {seed}: already there", flush=True)
            continue
        unit_started = time.time()
        result = run_seed(CASES[name], seed, DIFFERENCES)
        write_json(path, {"settings": settings, **result})
        final = result["ways"]["opposite"]["loss"][-1]
        print(f"DONE {name} seed {seed} in {time.time() - unit_started:.0f}s: loss before {result['loss_before']:.4f}, "
              f"at the end {final[0]:.4f} with equal copies, {min(final):.4f} with the best difference", flush=True)
        analyse(arguments.output, arguments.cases, "running")
    analyse(arguments.output, arguments.cases, "complete")
    if units:
        write_json(arguments.output / "progress.json", {
            "status": "complete", "done": len(units), "total": len(units), "started_at": started_at,
            "updated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_seconds": round(time.time() - started)})


if __name__ == "__main__":
    main()
