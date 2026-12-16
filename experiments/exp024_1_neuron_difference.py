"""Experiment 024.1: how different must the two copies of a doubled neuron be?

Doubling a layer turns every neuron into two copies. Equal copies get equal corrections, so they stay
equal and the network learns nothing new. This experiment makes the copies differ by a chosen amount
and measures three things, each as a function of that difference:

    thesis 1  learning:   how much the loss improves after the doubling: the loss right before it minus the
              loss after some more training. Equal copies show what the doubling brings when nothing new
              can be learned
    thesis 2  forgetting: how far the network moves from what it knew right after the doubling, before
              any training: the distance of its answers from the old answers, and the rise of the loss
    thesis 3  relation:   the formula that links the two

The difference d of a neuron with incoming weights w is the size of the change of each copy divided by
the size of w; the direction v of the change is random and as long as w. The outgoing weights are
halved, so with d = 0 the network computes exactly what it did. There are three ways to make the change:

    opposite    the copies become w + d v and w - d v
    one_sided   the copies become w + 2 d v and w: the same distance apart, but their mean moves
    outgoing    both copies stay w, and their halved outgoing weights o / 2 become (o + d u) / 2 and
                (o - d u) / 2, with u random and as long as o. The sum stays o, so nothing is forgotten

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

Learning was first measured against equal copies, not against the loss before the doubling. It was changed
after the run, because growingnn also judges an action by how much the loss improves after it. Equal copies
hardly improve, so the two measures are close.

What the run of 16 December 2026 showed: the waiting law and the relation hold up to about d = 0.3; above
it the forgetting makes learning slower again. p was 4 for small d with tanh and GELU and 2 when one copy
changes, as predicted, but 3 and not 4 for opposite changes with ReLU, which the prediction did not cover:
it assumes a smooth activation, and ReLU has a corner.

What was already known (papers read after that run), and what it changed here:

    equal copies stay equal in any training with SGD: Chen, Kunin, Yamamura, Ganguli 2023, "Stochastic
        Collapse", proposition 3.2
    opposite changes are the best small way to split a neuron: Liu, Wu, Wang 2019, "Splitting Steepest
        Descent", theorem 2.3
    the waiting law: Biehl, Riegler, Woehler 1996 found that hidden neurons that start almost alike leave
        that state after  rate^-1 (constant - log(size of the start weights)), as quoted in equation 12 of
        Worschech and Rosenow 2024 (arXiv 2410.09005)
    copies can be told apart without forgetting, through unequal outgoing weights: Wang et al. 2023,
        "LEMON". This is why ``outgoing`` was added as the third way. Expected before its run: the same
        waiting law, with no forgetting, so the relation holds only when the incoming weights are changed

There are two stages. The first one (``long``) trains for a long time after the doubling, with 20 differences.
It showed that the difference decides how early the improvement starts, and hardly how large it gets in the
end, so a relation between the difference and the learning exists only for a fixed amount of training.

The second stage (``fixed``) therefore trains every task for one fixed number of steps (FIXED_STEPS) and
measures the improvement for 69 differences, most of them close to 0 where it rises. The rule for the steps,
chosen from the first stage before the second one ran: the moment at which the best difference has brought a
third of the improvement it brings in the end, rounded to 50. It gives 50, 564, 410 and 741 steps. The small
networks are new ones, so they did not take part in that choice. There are 20 for each task, and 40 for the
images, because their networks differed most from each other in the first stage. Questions of this stage:

    learning    which formula describes the rise of the improvement, from d = 0 up to the best difference?
                The candidates are LEARNING_FORMULAS, compared by how well they predict left-out differences.
                The first stage, with few points in the rise, suggests an S-curve for the synthetic and the
                language task, and a much wider rise for the images, where every neuron rises on its own
    forgetting  the same as above, for the same differences
    relation    the improvement calculated from the forgetting: forgetting = C d^p gives d, and d is put into
                the best learning formula, with nothing fitted again

What the fixed stage of 16 December 2026 showed: the improvement rises, is best around d = 0.3 and falls again
on every task. The rise is an S-curve for the synthetic and the language task (0.3% and 0.6% error on left-out
differences). The images rise at once and over a wide range; there the S-curve and the logarithm are 1% to 4%
off. The improvement calculated from the forgetting with the S-curve is 1% to 3% off. Changed outgoing weights
forget nothing and improve more on the images and the language task, not clearly on the synthetic one.

A small network with one hidden layer (4 neurons) is trained first, then doubled to 8 with every
difference, and every result is trained on with the same batches. So within one seed the networks
differ only in d. The four cases differ in data, activation and optimizer (CASES). Everything is
computed in float64, because in float32 rounding alone makes copies differ by about 1e-7.

The long stage ran on the GPU, the fixed stage on the CPU. The two draw different random numbers from the same
seed, so a long seed that is run again on the CPU gives another network of the same kind.

This script stands alone: it does not use growingnn. Every finished seed is one JSON file in OUTPUT,
and ``summary.json``, ``progress.json`` and the charts are rewritten after each one. A seed that is
already there is not run again, and a seed that lacks one of the ways gets only that way. The fixed stage has
its own ``summary_fixed_steps.json``.

    python experiments/exp024_1_neuron_difference.py
    python experiments/exp024_1_neuron_difference.py --only-analyse
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import least_squares
from scipy.special import expit

DATA = Path(__file__).parent / "data"
OUTPUT = Path(__file__).parent / "output" / "exp024_1_neuron_difference"
DEVICE = "cpu"  # these networks are so small that the CPU is faster, and it trains several seeds at once
WORKERS, THREADS_OF_A_WORKER = 10, 2  # 20 cores

SMALL_DIFFERENCES = [10.0**power for power in range(-10, -2)]
LARGE_DIFFERENCES = [10.0 ** (power / 4) for power in range(-8, 3)]  # 0.01 to 3.2, four for each factor of 10
DIFFERENCES = [0.0, *SMALL_DIFFERENCES, *LARGE_DIFFERENCES]
WAYS_THAT_FORGET = ("opposite", "one_sided")
WAYS = (*WAYS_THAT_FORGET, "outgoing")
FIXED_STAGE_DIFFERENCES = [
    0.0, 1e-6, *(float(f"{digit}e{power}") for power in (-5, -4, -3, -2) for digit in range(1, 10)),
    *(hundredths / 100 for hundredths in range(10, 50, 2)), 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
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


@dataclass(frozen=True)
class Stage:
    """One set of trainings after the doubling."""
    folder: str  # of the seed files
    differences: list[float]
    steps: dict[str, int]  # after the doubling, for every case
    seeds: dict[str, range]
    evaluations: int


FIXED_STEPS = {"synthetic": 50, "images": 550, "images_sgd": 400, "language": 750}
STAGES = {
    "long": Stage("runs", DIFFERENCES, {name: case.steps for name, case in CASES.items()},
                  {name: range(case.seeds) for name, case in CASES.items()}, EVALUATIONS),
    "fixed": Stage("runs_fixed_steps", FIXED_STAGE_DIFFERENCES, FIXED_STEPS,
                   {"synthetic": range(100, 120), "images": range(100, 140), "images_sgd": range(100, 140),
                    "language": range(100, 120)}, 10),
}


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
    for inputs, targets in zip(data.validation_inputs.split(200), data.validation_targets.split(200)):
        total = total + losses(network_outputs(weights, inputs, activation), targets) * len(inputs)
    return total / len(data.validation_inputs)


def random_direction(weight: torch.Tensor, generator: torch.Generator, dimension: int = 2) -> torch.Tensor:
    """A random change for every neuron, as long as the neuron's own weights, which lie along *dimension*:
    2 for the incoming and 1 for the outgoing weights."""
    direction = torch.randn(weight.shape, generator=generator, device=weight.device, dtype=weight.dtype)
    return direction / direction.norm(dim=dimension, keepdim=True) * weight.norm(dim=dimension, keepdim=True)


def doubled(weights: Weights, direction: torch.Tensor, differences: list[float], way: str) -> Weights:
    """One network with twice the neurons for every difference; neuron i and neuron i + NEURONS are the copies.
    *direction* is a change of the outgoing weights for the way ``outgoing``, otherwise of the incoming ones."""
    networks = len(differences)
    incoming, hidden_bias, outgoing, output_bias = (weight.expand(networks, -1, -1) for weight in weights)
    change = torch.tensor(differences, device=incoming.device, dtype=incoming.dtype).view(-1, 1, 1) * direction
    first = second = incoming
    first_outgoing = second_outgoing = outgoing / 2
    if way == "opposite":
        first, second = incoming + change, incoming - change
    elif way == "one_sided":
        first = incoming + 2 * change
    else:
        first_outgoing, second_outgoing = (outgoing + change) / 2, (outgoing - change) / 2
    return [torch.cat((first, second), 1), hidden_bias.repeat(1, 2, 1),
            torch.cat((first_outgoing, second_outgoing), 2), output_bias.clone()]


def distance_between_copies(incoming: torch.Tensor) -> torch.Tensor:
    """For every network the mean over its pairs of |first - second| / |first + second|: d when just doubled
    by a change of the incoming weights."""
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
    for inputs, targets in zip(data.validation_inputs.split(200), data.validation_targets.split(200)):
        distance = distance + len(inputs) * distances_from_old_answers(
            network_outputs(doubled_networks, inputs, activation), network_outputs(network, inputs, activation), targets)
    loss_rise = validation_losses(doubled_networks, data, activation) - validation_losses(network, data, activation)
    return {"answer_distance": (distance / len(data.validation_inputs)).tolist(), "loss_rise": loss_rise.tolist()}


def run_seed(case: Case, seed: int, differences: list[float], direction_count: int = 16,
             evaluations: int = EVALUATIONS, ways: Sequence[str] = WAYS, steps_after: int | None = None) -> dict:
    """*steps_after* is the training after the doubling, as long as the one before it when not given."""
    data = case.data(seed)
    network, _ = train(new_network(case, seed), data, case, batch_seed=seed)
    generator = torch.Generator(DEVICE).manual_seed(1_000 + seed)
    incoming_directions = [random_direction(network[0], generator) for _ in range(direction_count)]
    generator = torch.Generator(DEVICE).manual_seed(3_000 + seed)
    outgoing_directions = [random_direction(network[2], generator, dimension=1) for _ in range(direction_count)]
    result = {"seed": seed, "differences": differences,
              "loss_before": validation_losses(network, data, case.activation).item(), "ways": {}}
    case_after = replace(case, steps=steps_after or case.steps)
    for way in ways:
        directions = outgoing_directions if way == "outgoing" else incoming_directions
        measured = [forgetting(network, doubled(network, direction, differences, way), data, case.activation)
                    for direction in directions]
        # the training after the doubling uses the first direction
        _, history = train(doubled(network, directions[0], differences, way), data, case_after, 2_000 + seed, evaluations)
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


def errors_of_shifted_learning_curve(steps: np.ndarray, improvement: np.ndarray, differences: np.ndarray, slope: float) -> dict:
    """Is the improvement with a smaller difference the same curve over time, only later? Takes the curve of d = 0.01,
    moves it by the waiting law, and compares it with the measured curves of the smaller differences."""
    reference = int(np.abs(differences - 0.01).argmin())
    smaller = np.flatnonzero((differences > 0) & (differences < 0.009))
    shifted = np.stack([np.interp(steps - slope * np.log(differences[column] / differences[reference]),
                                  steps, improvement[:, reference]) for column in smaller], 1)
    errors = (shifted - improvement[:, smaller]) / improvement[-1].max()
    return {"reference_difference": float(differences[reference]),
            "typical_error_as_share_of_full_improvement": float(np.sqrt(np.mean(errors**2)))}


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
    loss_before = np.array([run["loss_before"] for run in runs])
    improvement = loss_before[:, None, None] - loss  # since the doubling

    forgetting = answer_distance.mean((0, 1))
    summary = {"seeds": len(runs), "differences": differences.tolist(), "steps": steps.tolist(),
               "loss_before": float(loss_before.mean()),
               "forgetting": forgetting.tolist(),
               "forgetting_per_seed": answer_distance.mean(1).tolist(),
               "loss_rise": loss_rise.mean((0, 1)).tolist(),
               "loss_rise_per_seed": loss_rise.mean(1).tolist(),
               "improvement": improvement.mean(0).tolist(),
               "improvement_standard_error": (improvement.std(0, ddof=1) / math.sqrt(len(runs))).tolist() if len(runs) > 1 else None,
               "distance_of_equal_copies_at_the_end": float(distance[:, -1, equal].max())}

    # thesis 2: up to d = 1, where a copy is changed by as much as the whole neuron
    if way in WAYS_THAT_FORGET:
        measured = (differences >= 0.0009) & (differences <= 1.001)
        summary["forgetting_formulas"] = compare_formulas(
            FORGETTING_FORMULAS, differences[measured], forgetting[measured], relative=True)

    # thesis 1: the rising part, at several amounts of training
    rising = (differences > 0) & (differences < 0.4)
    summary["learning_formulas"] = {}
    for share in (1 / 8, 1 / 4, 1 / 2, 1):
        evaluation = round(share * (len(steps) - 1))
        learned = improvement.mean(0)[evaluation]
        if learned[rising].max() > 0:
            summary["learning_formulas"][str(int(steps[evaluation]))] = {
                "best_difference": float(differences[learned.argmax()]),
                "formulas": compare_formulas(LEARNING_FORMULAS, differences[rising], learned[rising], relative=False)}

    # the waiting time: until half of the largest final improvement of the seed is reached
    largest = improvement[:, -1].max(1)
    waiting = np.array([[first_step_above(steps, improvement[seed, :, column], largest[seed] / 2)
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
            steps, improvement.mean(0), differences, line["slope"])

    # thesis 3: forgetting = C d^p put into the waiting law, with nothing fitted again
    if "waiting_law" in summary and way in WAYS_THAT_FORGET:
        line, (scale, power) = summary["waiting_law"], summary["forgetting_formulas"]["power"]["parameters"]
        both = reached & (differences >= 0.0009) & (differences < 0.4)
        predicted = line["intercept"] + line["slope"] / power * np.log(forgetting[both] / scale)
        summary["relation"] = {
            "formula": "waiting = intercept + slope / p * log(forgetting / C)", "C": scale, "p": power,
            "typical_error_in_steps": float(np.sqrt(np.mean((predicted - waiting_mean[both]) ** 2))),
            "points": int(both.sum())}
    return summary


def analyse_way_after_fixed_steps(runs: list[dict], way: str) -> dict:
    """The improvement and the forgetting for every difference, and the formulas for both; means are over seeds."""
    differences = np.array(runs[0]["differences"])
    results = [run["ways"][way] for run in runs]
    loss = np.array([result["loss"] for result in results])  # seed, evaluation, difference
    improvement = np.array([run["loss_before"] for run in runs])[:, None, None] - loss
    equal = int(np.flatnonzero(differences == 0)[0])
    extra = improvement - improvement[:, :, [equal]]  # thanks to the difference
    learned, per_seed = extra[:, -1].mean(0), extra[:, -1]
    best = int(learned.argmax())
    rising = np.arange(1, best + 1)
    forgetting_per_seed = np.array([result["answer_distance"] for result in results]).mean(1)
    forgetting = forgetting_per_seed.mean(0)
    seeds = math.sqrt(len(runs))
    summary = {"seeds": len(runs), "differences": differences.tolist(), "steps": results[0]["steps"],
               "improvement": improvement[:, -1].mean(0).tolist(),
               "improvement_per_seed": improvement[:, -1].tolist(),
               "extra_improvement": learned.tolist(),
               "extra_improvement_standard_error": (per_seed.std(0, ddof=1) / seeds).tolist() if len(runs) > 1 else None,
               "extra_improvement_during_training": extra.mean(0).tolist(),
               "forgetting": forgetting.tolist(),
               "forgetting_per_seed": forgetting_per_seed.tolist(),
               "best_difference": float(differences[best]),
               "difference_for_a_share_of_the_best": {
                   share: first_step_above(differences[:best + 1], learned[:best + 1], float(share) * learned[best])
                   for share in ("0.1", "0.5", "0.9")},
               "difference_for_half_per_seed": [
                   first_step_above(differences, one, one.max() / 2) for one in per_seed]}
    if learned[best] <= 0 or len(rising) < 4:
        return summary
    formulas = compare_formulas(LEARNING_FORMULAS, differences[rising], learned[rising], relative=False)
    best_formula = min(formulas, key=lambda name: formulas[name]["error_on_left_out_points"])
    summary |= {"learning_formulas": formulas, "best_learning_formula": best_formula}
    if way in WAYS_THAT_FORGET:
        measured = (differences >= 0.001) & (differences <= 1)
        summary["forgetting_formulas"] = compare_formulas(
            FORGETTING_FORMULAS, differences[measured], forgetting[measured], relative=True)
        scale, power = summary["forgetting_formulas"]["power"]["parameters"]
        both = rising[differences[rising] >= 0.001]
        calculated = LEARNING_FORMULAS[best_formula].function(
            (forgetting[both] / scale) ** (1 / power), *formulas[best_formula]["parameters"])
        summary["relation"] = {
            "C": scale, "p": power, "differences": differences[both].tolist(), "calculated": calculated.tolist(),
            "typical_error_as_share_of_the_best": float(np.sqrt(np.mean((calculated - learned[both]) ** 2)) / learned[best])}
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

    colors = {"opposite": "#2a78d6", "one_sided": "#eb6834", "outgoing": "#1baf7a"}
    labels = {"opposite": "opposite changes", "one_sided": "only one copy changed", "outgoing": "outgoing weights changed"}
    names = [name for name in CASES if name in summary["cases"]]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "axes.axisbelow": True, "legend.frameon": False})

    # forgetting: on plain axes as the rise of the loss, on logarithmic axes as the distance of the answers
    figure, axes = panels_for_cases(plt, names, 2, 2.9)
    for column, name in enumerate(names):
        for way in WAYS_THAT_FORGET:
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
        x, steps, improvement = np.array(result["differences"]), result["steps"], np.array(result["improvement"])
        for color, share in zip(blues, (1 / 8, 1 / 4, 1 / 2, 1)):
            evaluation = round(share * (len(steps) - 1))
            axes[0, column].semilogx(x[1:], improvement[evaluation, 1:], "o-", ms=3, lw=1.5, color=color,
                                     label=f"after {int(steps[evaluation]):,} steps")
        axes[0, column].axhline(0, lw=0.8, color="#555555")
        low = min(0.0, float(improvement[-1].min()))
        axes[0, column].set_ylim(low - 0.15 * improvement.max(), 1.35 * improvement.max())  # room for the legend above the lines
        axes[0, column].set_xlabel("difference d")
        axes[0, column].legend(fontsize=7, loc="upper left", ncols=2)
    axes[0, 0].set_ylabel("learning (improvement of the loss)")
    save_chart(figure, folder / "learning.png")

    # the waiting time against the difference, and against the forgetting
    figure, axes = panels_for_cases(plt, names, 2, 2.9)
    for column, name in enumerate(names):
        for way in (way for way in WAYS if way in summary["cases"][name]):
            result = summary["cases"][name][way]
            x, forgetting = np.array(result["differences"]), np.array(result["forgetting"])
            waiting = np.array([math.nan if value is None else value for value in result["waiting"]])
            axes[0, column].semilogx(x[1:], waiting[1:], "o", ms=4, color=colors[way], label=labels[way])
            if "waiting_law" in result:
                law = result["waiting_law"]
                line = np.geomspace(1e-10, 1, 50)
                axes[0, column].plot(line, law["intercept"] + law["slope"] * np.log(line), "--", lw=1, color=colors[way],
                                     label="log(D/d) / rate")
            if way in WAYS_THAT_FORGET:
                paid = x >= 0.0009
                axes[1, column].semilogx(forgetting[paid], waiting[paid], "o", ms=4, color=colors[way], label=labels[way])
            if "relation" in result:
                relation = result["relation"]
                line = np.geomspace(1e-3, 1, 50)
                axes[1, column].plot(relation["C"] * line ** relation["p"], law["intercept"] + law["slope"] * np.log(line),
                                     "--", lw=1, color=colors[way], label="log(F/forgetting) / (p rate)")
        for axis in axes[:, column]:
            axis.set_ylim(bottom=0)
        axes[0, column].set_xlabel("difference d")
        axes[1, column].set_xlabel("forgetting (distance from the old answers)")
    for axis in axes[:, 0]:
        axis.set_ylabel("waiting (steps to half the improvement)")
    for axis in axes[:, -1]:
        axis.legend(fontsize=7)
    save_chart(figure, folder / "relation.png")
    plt.close("all")


def draw_fixed_steps_chart(summary: dict, folder: Path) -> None:
    """The extra improvement after the fixed steps: for every difference, and only where it rises."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [name for name in CASES if name in summary["cases"]]
    figure, axes = panels_for_cases(plt, names, 2, 2.9)
    for column, name in enumerate(names):
        for way in WAYS:
            result = summary["cases"][name][way]
            x, learned = np.array(result["differences"]), np.array(result["extra_improvement"])
            for axis, shown in zip(axes[:, column], (x <= 3, x <= summary["cases"][name]["opposite"]["best_difference"])):
                axis.plot(x[shown], learned[shown], "o-", ms=3, lw=1, label=way)
                axis.set_xlabel("difference d")
        axes[0, column].set_ylim(bottom=-0.5 * np.max(summary["cases"][name]["opposite"]["extra_improvement"]))
    axes[0, 0].set_ylabel("extra improvement")
    axes[1, 0].set_ylabel("extra improvement, rising part")
    axes[0, 0].legend(fontsize=7)
    save_chart(figure, folder / "fixed_steps.png")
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


def read_runs(folder: Path, name: str) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob(f"{name}-seed*.json"))]


def analyse(output: Path, names: list[str], status: str) -> dict:
    """Summary and charts of the long stage from every seed file written so far."""
    summary = {"status": status, "updated_at": datetime.now().isoformat(timespec="seconds"), "cases": {}}
    for name in names:
        runs = read_runs(output / STAGES["long"].folder, name)
        if runs:
            summary["cases"][name] = {"settings": runs[0]["settings"]}
            for way in WAYS:
                finished = [run for run in runs if way in run["ways"]]
                if finished:
                    summary["cases"][name][way] = analyse_way(finished, way)
    write_json(output / "summary.json", summary)
    if summary["cases"]:
        draw_charts(summary, output)
    return summary


def analyse_fixed_steps(output: Path, names: list[str], status: str) -> dict:
    """Summary and chart of the fixed stage from every seed file written so far."""
    summary = {"status": status, "updated_at": datetime.now().isoformat(timespec="seconds"), "cases": {}}
    for name in names:
        runs = read_runs(output / STAGES["fixed"].folder, name)
        if runs:
            summary["cases"][name] = {"settings": runs[0]["settings"],
                                      **{way: analyse_way_after_fixed_steps(runs, way) for way in WAYS}}
    write_json(output / "summary_fixed_steps.json", summary)
    if summary["cases"]:
        draw_fixed_steps_chart(summary, output)
    return summary


ANALYSES = {"long": analyse, "fixed": analyse_fixed_steps}


def run_unit(output: Path, stage_name: str, name: str, seed: int) -> tuple[str, bool]:
    """Train one seed and save it. Returns its stage, and False when its file already had everything."""
    stage = STAGES[stage_name]
    path = output / stage.folder / f"{name}-seed{seed:02d}.json"
    settings = case_settings(CASES[name])
    if stage.steps[name] != CASES[name].steps:
        settings["steps_after"] = stage.steps[name]
    earlier = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    usable = earlier and earlier["settings"] == settings and earlier["differences"] == stage.differences
    earlier_ways = earlier["ways"] if usable else {}
    missing = [way for way in WAYS if way not in earlier_ways]
    if not missing:
        print(f"SKIP {stage.folder} {name} seed {seed}: already there", flush=True)
        return stage_name, False
    started = time.time()
    result = run_seed(CASES[name], seed, stage.differences, evaluations=stage.evaluations, ways=missing,
                      steps_after=stage.steps[name])
    if earlier_ways and not math.isclose(result["loss_before"], earlier["loss_before"], rel_tol=1e-6):
        raise RuntimeError(f"{name} seed {seed}: the small network is not the one the earlier ways started from")
    result["ways"] = {**earlier_ways, **result["ways"]}
    write_json(path, {"settings": settings, "device": DEVICE, **result})
    final = result["ways"][missing[-1]]["loss"][-1]
    print(f"DONE {stage.folder} {name} seed {seed} in {time.time() - started:.0f}s: loss before {result['loss_before']:.4f}, "
          f"at the end {final[0]:.4f} with equal copies, {min(final):.4f} with the best difference ({missing[-1]})", flush=True)
    return stage_name, True


def run_units(output: Path, units: list[tuple[str, str, int]], workers: int) -> Iterator[list[tuple[str, bool]]]:
    """Run every (stage, case, seed), *workers* of them at once. Yields what run_unit returned for the ones
    that have just finished."""
    if workers == 1:
        for unit in units:
            yield [run_unit(output, *unit)]
        return
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(THREADS_OF_A_WORKER,)) as pool:
        running = {pool.submit(run_unit, output, *unit) for unit in units}
        while running:
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            yield [future.result() for future in finished]


def write_progress(output: Path, status: str, done: int, total: int, started: float) -> None:
    write_json(output / "progress.json", {
        "status": status, "done": done, "total": total,
        "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_seconds": round(time.time() - started)})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--seeds", type=int, help="at most this many seeds of every case")
    parser.add_argument("--workers", type=int, default=WORKERS, help="seeds trained at the same time")
    parser.add_argument("--only-analyse", action="store_true", help="rebuild summary and charts from the saved seeds")
    arguments = parser.parse_args()
    started, done = time.time(), 0
    # the first seed of every case comes first, so all cases have results early
    units = [(stage, name, STAGES[stage].seeds[name][index]) for stage in arguments.stages
             for index in range(max(len(STAGES[stage].seeds[name]) for name in arguments.cases))
             for name in arguments.cases if index < min(arguments.seeds or math.inf, len(STAGES[stage].seeds[name]))]
    if arguments.only_analyse:
        units = []
    if units:
        write_progress(arguments.output, "running", done, len(units), started)
    for finished in run_units(arguments.output, units, arguments.workers):
        done += len(finished)
        for stage in {stage for stage, trained in finished if trained}:
            ANALYSES[stage](arguments.output, arguments.cases, "running")
        write_progress(arguments.output, "running", done, len(units), started)
    for stage in arguments.stages:
        ANALYSES[stage](arguments.output, arguments.cases, "complete")
    if units:
        write_progress(arguments.output, "complete", done, len(units), started)


if __name__ == "__main__":
    main()
