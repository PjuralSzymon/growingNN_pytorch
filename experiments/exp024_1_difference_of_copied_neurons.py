"""Experiment 024.1: how different should the copies be when a layer gets new neurons?

This is the experiment behind report 021. A new neuron is a copy of an old one. The copies of a neuron with the weights w get
the weights w + d v. The changes v are random, as long as w, and those of one neuron add up to zero. The next layer reads every
copy with an equal part of the old weight, so with a difference of d = 0 the network computes exactly what it did.

Every network goes through the same steps:

    1. train a small network with one hidden layer
    2. grow this layer with many differences d, each in its own copy of the network
    3. forgetting: how much the answers have changed right after the growth, before any training (the Change)
    4. learning: how much the loss falls while the grown networks train on, compared with exact copies

The report describes both with two functions, and the best difference follows from them. N neurons get n new ones, and the
Change is the one of a small test at TEST_DIFFERENCE, in %:

    learning(d) = L ln(d / d0)        L = n loss / (LEARNING_CONSTANT N)
    forgetting(d) = F d^4             F = Change^2
    d_best = (L / (4 F))^(1/4) = (n loss / (4 LEARNING_CONSTANT N Change^2))^(1/4)

The networks come in parts (PARTS):

    layers      140 layers with 2 to 96 neurons and many differences. The two functions were found here
    new_sizes   other layer sizes, and made-up data with other activations
    more        more networks, with a few fixed differences
    hard        the same with two more tasks, of which nobody can learn everything
    formula     the test: new networks that also grow with the calculated differences, after the formula was fixed. The longer
                formula is an earlier one that the report compares with ours
    long        4 neurons that get 4 more and then train for a very long time, to see why the learning is a logarithm

A part, or some networks of it:

    python -u -m experiments.exp024_1_difference_of_copied_neurons --part formula
    python -u -m experiments.exp024_1_difference_of_copied_neurons --part layers --tasks synthetic --networks 5

Every finished layer is one JSON file and is not trained again. ``summary.json`` and ``progress.json`` are rewritten while it
runs.

The results in the report are older. Four scripts made them, Experiments 024.1, 024.2, 024.5 and 024.6, and this file replaces
them (they are in the commit c88ebf4). It gives the same numbers for the same networks. Only the part long and the text in the
part layers come out a little different, because in the report they ran on the GPU, which draws other random numbers. The report
also has deeper networks. Another script measured them, and it is not in the repository any more.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import psutil
import torch
import torch.nn.functional as F

import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

DATA = Path(__file__).parent / "data"
OUTPUT = Path(__file__).parent / "output" / "exp024_1_difference_of_copied_neurons"
DEVICE = "cpu"  # fast enough for these small networks, and another training may need the GPU
WORKERS, THREADS_OF_A_WORKER = 3, 2
FREE_MEMORY_NEEDED = 12  # GB: no new network starts below it, so that other programs keep their memory
SECONDS_BETWEEN_MEMORY_CHECKS = 30
SECONDS_BETWEEN_SUMMARIES = 20

BATCH = 256
VOCABULARY = 1024
EXAMPLES = 2_000  # whose answers are compared
EXAMPLES_AT_ONCE = 250
TEST_DIFFERENCE = 0.1
LEARNING_CONSTANT = 150
POWERS_OF_THE_LONGER_FORMULA = {"tanh": 4, "gelu": 4, "relu": 3}
SHARES_OF_THE_LONGER_FORMULA = {"numbers": 0.01, "classes": 0.003}  # of the loss

ACTIVATIONS = {"tanh": torch.tanh, "relu": torch.relu, "gelu": F.gelu}
NORMS = {
    "frobenius": functools.partial(torch.linalg.vector_norm, ord=2),  # the root of the sum of all squared entries
    "largest_entry": functools.partial(torch.linalg.vector_norm, ord=math.inf),
    "sum_of_entries": functools.partial(torch.linalg.vector_norm, ord=1),
    "largest_singular_value": functools.partial(torch.linalg.matrix_norm, ord=2),
    "sum_of_singular_values": functools.partial(torch.linalg.matrix_norm, ord="nuc"),
}

Weights = list[torch.Tensor]  # weights and bias of the layer, weights and bias of the next layer; one network per row


# ---------------------------------------------------------------- data

@dataclass(frozen=True)
class Data:
    inputs: torch.Tensor
    targets: torch.Tensor
    validation_inputs: torch.Tensor
    validation_targets: torch.Tensor

    @property
    def gives_numbers(self) -> bool:
        """Otherwise the network chooses between classes or words."""
        return self.validation_targets.is_floating_point()


def data_from_a_random_network(seed: int, neurons: int = 128) -> Data:
    """The outputs of a random network that is bigger than the ones here, so they can only approximate it."""
    generator = torch.Generator().manual_seed(seed)
    layer, next_layer, inputs, validation_inputs = (
        torch.randn(*shape, generator=generator, dtype=torch.float64) for shape in ((neurons, 8), (4, neurons), (60_000, 8), (8_000, 8)))
    next_layer = next_layer * math.sqrt(12 / neurons)  # so that the outputs have the same size for any number of neurons
    return Data(inputs, torch.tanh(inputs @ layer.T) @ next_layer.T, validation_inputs, torch.tanh(validation_inputs @ layer.T) @ next_layer.T)


def data_from_a_smaller_random_network(seed: int) -> Data:
    return data_from_a_random_network(seed, neurons=12)


def numbers_with_noise(seed: int) -> Data:
    """The noise adds 5 to the loss, and nobody can learn it."""
    data, generator = data_from_a_random_network(seed), torch.Generator().manual_seed(10_000 + seed)
    noise = [math.sqrt(5.0) * torch.randn(targets.shape, generator=generator, dtype=targets.dtype) for targets in (data.targets, data.validation_targets)]
    return replace(data, targets=data.targets + noise[0], validation_targets=data.validation_targets + noise[1])


def classes_by_chance(seed: int) -> Data:
    """The random network gives the chances of 4 classes, and one of them is drawn."""
    data, generator = data_from_a_random_network(seed), torch.Generator().manual_seed(20_000 + seed)
    drawn = [torch.multinomial((outputs / 3).softmax(1), 1, generator=generator)[:, 0] for outputs in (data.targets, data.validation_targets)]
    return replace(data, targets=drawn[0], validation_targets=drawn[1])


def pictures_of_clothes(seed: int) -> Data:
    """Fashion-MNIST: which of 10 kinds of clothes is in the picture."""
    from torchvision.datasets import FashionMNIST

    parts = []
    for train in (True, False):
        dataset = FashionMNIST(DATA / "fashionm", train=train)
        parts += [(dataset.data.flatten(1).to(torch.float64) / 255 - 0.286) / 0.353, dataset.targets]
    return Data(*parts)


def stories(seed: int) -> Data:
    """TinyStories: which token comes after the previous two."""
    parts = []
    for split, tokens in (("train", 2_000_000), ("validation", 8_002)):
        stream = torch.load(DATA / "tinystories" / f"{split}_tokens.pt", mmap=True)["stream"][:tokens].long()
        parts += [torch.stack((stream[:-2], stream[1:-1] + VOCABULARY), 1), stream[2:]]
    return Data(*parts)


@functools.lru_cache(maxsize=2)
def data_on_device(data: Callable[[int], Data], seed: int) -> Data:
    made = data(seed)
    return Data(*(tensor.to(DEVICE) for tensor in (made.inputs, made.targets, made.validation_inputs, made.validation_targets)))


# ---------------------------------------------------------------- tasks, layers and parts

@dataclass(frozen=True)
class Task:
    data: Callable[[int], Data]
    inputs: int
    outputs: int
    activation: str
    optimizer: str
    learning_rate: float
    steps: int  # before the growth
    steps_after: int


MADE_UP = Task(data_from_a_random_network, 8, 4, "tanh", "adam", 0.01, 3_000, 100)
FOUR_TASKS = {
    "synthetic": MADE_UP,
    "images": Task(pictures_of_clothes, 784, 10, "relu", "adam", 0.001, 9_000, 550),
    "images_sgd": Task(pictures_of_clothes, 784, 10, "relu", "sgd", 0.01, 6_000, 400),
    "language": Task(stories, 2 * VOCABULARY, VOCABULARY, "gelu", "adam", 0.01, 6_000, 750),
}
SIX_TASKS = FOUR_TASKS | {"synthetic_relu": replace(MADE_UP, activation="relu"), "synthetic_gelu": replace(MADE_UP, activation="gelu")}
HARD_TO_LEARN = {"numbers_with_noise": replace(MADE_UP, data=numbers_with_noise), "classes_by_chance": replace(MADE_UP, data=classes_by_chance)}
TASKS_WITH_THE_SAME_DATA = ("images", "images_sgd", "language")  # for every network; the made-up data is another one for each


@dataclass(frozen=True)
class Growth:
    """One layer and how much it grows."""
    neurons: int
    factor: float

    def __str__(self) -> str:
        return f"{self.neurons}x{self.factor:g}"


@dataclass(frozen=True)
class Part:
    """Networks that are trained, grown and trained on in the same way."""
    tasks: dict[str, Task]
    growths: list[Growth]
    differences: list[float]  # the first one is 0: exact copies
    first_network: int  # the number of a network is the seed of everything that is random in it
    networks: tuple[int, int, int]  # for every layer: made-up data, images, text
    moments: int = 5  # of the training after the growth, at which the loss is measured
    random_changes: int = 1  # over which the forgetting is averaged; the first one is trained
    with_the_formulas: bool = False  # grow also with the differences that the longer formula and ours calculate

    def networks_of(self, task: str) -> int:
        made_up, images, text = self.networks
        return text if task == "language" else images if task.startswith("images") else made_up


MANY_DIFFERENCES = [0.0, *(float(f"{digit}e{power}") for power in (-6, -5, -4) for digit in (1, 2, 5)), 0.001, 0.002, 0.003, 0.005, 0.007,
                    *(hundredths / 100 for hundredths in (*range(1, 11), 12, 14, 16, 18, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100, 150, 200))]
FEW_DIFFERENCES = [0.0, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7]
VERY_SMALL_DIFFERENCES = [0.0, *(10.0**power for power in range(-10, -2)), *(10.0 ** (power / 4) for power in range(-8, 3))]
LAYERS = [
    *(Growth(neurons, 2.0) for neurons in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96)),
    *(Growth(8, factor) for factor in (1.25, 1.5, 1.75, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)),
    *(Growth(neurons, factor) for neurons in (4, 16, 32) for factor in (1.5, 3.0, 4.0, 5.0)), Growth(64, 1.5), Growth(64, 3.0)]
NEW_SIZES = [Growth(5, 2.0), Growth(10, 2.0), Growth(20, 2.0), Growth(40, 2.0), Growth(80, 2.0), Growth(10, 3.0), Growth(20, 1.5)]
FIVE_LAYERS = [Growth(4, 2.0), Growth(16, 1.5), Growth(16, 2.0), Growth(16, 3.0), Growth(64, 2.0)]

PARTS = {
    "layers": Part(FOUR_TASKS, LAYERS, MANY_DIFFERENCES, 0, (100, 100, 30), random_changes=8),
    "new_sizes": Part({name: replace(task, steps_after=2 * task.steps_after) for name, task in SIX_TASKS.items()}, NEW_SIZES,
                      [difference for difference in MANY_DIFFERENCES if difference == 0 or difference >= 0.001], 500, (1, 1, 1), moments=4, random_changes=8),
    "more": Part(SIX_TASKS, FIVE_LAYERS, FEW_DIFFERENCES, 800, (40, 10, 6)),
    "hard": Part(SIX_TASKS | HARD_TO_LEARN, FIVE_LAYERS, FEW_DIFFERENCES, 700, (20, 10, 6)),
    "formula": Part(SIX_TASKS, FIVE_LAYERS, FEW_DIFFERENCES, 900, (40, 10, 6), with_the_formulas=True),
    "long": Part({name: replace(task, steps_after=task.steps) for name, task in (FOUR_TASKS | {
        "synthetic": replace(MADE_UP, data=data_from_a_smaller_random_network)}).items()}, [Growth(4, 2.0)], VERY_SMALL_DIFFERENCES, 0, (10, 10, 8), moments=120),
}


# ---------------------------------------------------------------- many small networks at once

def new_network(task: Task, neurons: int, seed: int) -> Weights:
    generator = torch.Generator(DEVICE).manual_seed(seed)
    layer = torch.randn(1, neurons, task.inputs, generator=generator, device=DEVICE, dtype=torch.float64)
    next_layer = torch.randn(1, task.outputs, neurons, generator=generator, device=DEVICE, dtype=torch.float64)
    return [layer / math.sqrt(task.inputs), torch.zeros_like(layer[:, :, :1]), next_layer / math.sqrt(neurons), torch.zeros_like(next_layer[:, :, :1])]


def signal_to_next_layer(weights: Weights, inputs: torch.Tensor, activation: str) -> torch.Tensor:
    """What the next layer receives from the layer, without its own bias: (networks, outputs, examples)."""
    layer, layer_bias, next_layer, _ = weights
    if inputs.is_floating_point():
        received = layer @ inputs.T
    else:  # tokens: every one picks one column of the layer
        received = layer.index_select(2, inputs.flatten()).view(*layer.shape[:2], *inputs.shape).sum(3)
    return next_layer @ ACTIVATIONS[activation](received + layer_bias)


def network_outputs(weights: Weights, inputs: torch.Tensor, activation: str) -> torch.Tensor:
    """The outputs of every network: (networks, examples, outputs)."""
    return (signal_to_next_layer(weights, inputs, activation) + weights[3]).transpose(1, 2)


def losses(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """The mean loss of every network: squared error for numbers, cross-entropy for classes."""
    if targets.is_floating_point():
        return ((outputs - targets) ** 2).mean((1, 2))
    networks = len(outputs)
    return F.cross_entropy(outputs.flatten(0, 1), targets.repeat(networks), reduction="none").view(networks, -1).mean(1)


@torch.no_grad()
def validation_losses(weights: Weights, data: Data, activation: str) -> list[float]:
    total = 0.0
    for inputs, targets in zip(data.validation_inputs.split(EXAMPLES_AT_ONCE), data.validation_targets.split(EXAMPLES_AT_ONCE)):
        total = total + losses(network_outputs(weights, inputs, activation), targets) * len(inputs)
    return (total / len(data.validation_inputs)).tolist()


def train(weights: Weights, data: Data, task: Task, steps: int, batch_seed: int, moments: int = 0) -> tuple[Weights, dict]:
    """Train every network on the same batches. The networks do not affect each other: the loss is their sum, and the
    optimizers treat every weight alone. The validation loss is measured at the start and at *moments* later moments."""
    weights = [weight.detach().clone().requires_grad_() for weight in weights]
    if task.optimizer == "adam":
        optimizer = torch.optim.Adam(weights, lr=task.learning_rate)
    else:
        optimizer = torch.optim.SGD(weights, lr=task.learning_rate, momentum=0.9)
    generator = torch.Generator(DEVICE).manual_seed(batch_seed)
    history = {"steps": [], "loss": []}
    for step in range(steps + 1):
        if moments and step % (steps // moments) == 0:
            history["steps"].append(step)
            history["loss"].append(validation_losses(weights, data, task.activation))
        if step == steps:
            break
        chosen = torch.randint(len(data.inputs), (BATCH,), generator=generator, device=DEVICE)
        optimizer.zero_grad()
        losses(network_outputs(weights, data.inputs[chosen], task.activation), data.targets[chosen]).sum().backward()
        optimizer.step()
    return [weight.detach() for weight in weights], history


# ---------------------------------------------------------------- how a layer grows

def copies_of_every_neuron(growth: Growth) -> list[int]:
    """How many copies every neuron becomes; the first neurons get one more when the factor is not a whole number."""
    copies, neurons_with_one_more = divmod(round(growth.neurons * growth.factor), growth.neurons)
    return [copies + 1] * neurons_with_one_more + [copies] * (growth.neurons - neurons_with_one_more)


def changes_that_cancel_out(layer: torch.Tensor, copies: list[int], generator: torch.Generator) -> torch.Tensor:
    """A random change for every copy, as long as the weights of its neuron: (all copies, weights of a neuron).
    The changes of the copies of one neuron are equally far from each other and their sum is zero. A neuron with
    one copy does not change."""
    changes = []
    for neuron, count in enumerate(copies):
        if count == 1:
            changes.append(torch.zeros_like(layer[neuron:neuron + 1]))
            continue
        random = torch.randn(layer.shape[1], count, generator=generator, device=layer.device, dtype=layer.dtype)
        directions = torch.linalg.qr(random).Q.T  # at right angles to each other
        centered = (directions - directions.mean(0)) * math.sqrt(count / (count - 1))
        changes.append(centered * layer[neuron].norm())
    return torch.cat(changes)


def grown_networks(weights: Weights, changes: torch.Tensor, differences: list[float], copies: list[int]) -> Weights:
    """One grown network for every difference. The copies of a neuron stand next to each other."""
    layer, layer_bias, next_layer, next_layer_bias = weights
    device, networks = layer.device, len(differences)
    neuron_of_copy = torch.repeat_interleave(torch.arange(len(copies), device=device), torch.tensor(copies, device=device))
    part_of_old_weight = 1 / torch.tensor(copies, device=device, dtype=layer.dtype)[neuron_of_copy]
    difference = torch.tensor(differences, device=device, dtype=layer.dtype).view(-1, 1, 1)
    return [layer[:, neuron_of_copy] + difference * changes, layer_bias[:, neuron_of_copy].repeat(networks, 1, 1),
            (next_layer[:, :, neuron_of_copy] * part_of_old_weight).repeat(networks, 1, 1), next_layer_bias.repeat(networks, 1, 1)]


# ---------------------------------------------------------------- forgetting

def change_of_a_matrix(old: torch.Tensor, new: torch.Tensor, norm: str = "frobenius") -> float:
    """How much a matrix changed, as a part of its own size: 0 when nothing changed. Both must have the same shape."""
    return float(NORMS[norm](new - old) / torch.maximum(NORMS[norm](old), NORMS[norm](new)))


def matrix_of_answers(weights: Weights, data: Data, activation: str) -> torch.Tensor:
    """One row for every example. The classes are the square roots of their probabilities, so every row has the length 1."""
    outputs = network_outputs(weights, data.validation_inputs[:EXAMPLES], activation)[0]
    return outputs if data.gives_numbers else outputs.softmax(1).sqrt()


def rise_of_the_loss(old_answers: torch.Tensor, new_answers: torch.Tensor, data: Data) -> float:
    """What the loss would rise if the old answers were the right ones: the squared difference for numbers, the
    Kullback-Leibler divergence of the probabilities for classes."""
    if data.gives_numbers:
        return float((new_answers - old_answers).square().mean())
    return float((2 * old_answers.square() * (old_answers.log() - new_answers.log())).nansum(1).mean())


@torch.no_grad()
def forgetting(network: Weights, changes: torch.Tensor, copies: list[int], differences: list[float], data: Data, activation: str) -> tuple[list[float], list[float]]:
    """For every difference, right after the growth: the Change of the answers, as a part, and the rise of the loss."""
    old = matrix_of_answers(network, data, activation)
    change, rise = [], []
    for difference in differences:
        new = matrix_of_answers(grown_networks(network, changes, [difference], copies), data, activation)
        change.append(change_of_a_matrix(old, new))
        rise.append(rise_of_the_loss(old, new, data))
    return change, rise


def with_zeros_for_the_new_neurons(layer: torch.Tensor, copies: list[int]) -> torch.Tensor:
    """The old weights in a matrix of the new shape. The first copy of a neuron is the old one, the rows of the others are zero."""
    expanded = torch.zeros(sum(copies), layer.shape[1], device=layer.device, dtype=layer.dtype)
    expanded[[0, *itertools.accumulate(copies[:-1])]] = layer
    return expanded


@torch.no_grad()
def changes_of_other_matrices(network: Weights, changes: torch.Tensor, copies: list[int], data: Data, activation: str) -> dict[str, float]:
    """How much the small test changes the weights of the layer, what it sends to the next layer, and the answers in every norm."""
    grown = grown_networks(network, changes, [TEST_DIFFERENCE], copies)
    sent = [signal_to_next_layer(weights, data.validation_inputs[:EXAMPLES], activation)[0] for weights in (network, grown)]
    answers = [matrix_of_answers(weights, data, activation) for weights in (network, grown)]
    return {"weights": change_of_a_matrix(with_zeros_for_the_new_neurons(network[0][0], copies), grown[0][0]),
            "sent_to_the_next_layer": change_of_a_matrix(*sent)} | {f"answers_{norm}": change_of_a_matrix(*answers, norm) for norm in NORMS}


# ---------------------------------------------------------------- the formulas

def our_formula(growth: float, loss: float, change: float) -> float:
    """The best difference with *growth* new neurons for every old one, when the small test changes the answers by this part."""
    return (growth * loss / (4 * LEARNING_CONSTANT * (100 * change) ** 2)) ** (1 / 4)


def longer_formula(growth: float, loss: float, change: float, size: float, activation: str, kind: str) -> float:
    """With another power for ReLU, one share of the loss for numbers and one for classes, and the *size* of the answers, which
    turns the squared Change into the rise of the loss."""
    power = POWERS_OF_THE_LONGER_FORMULA[activation]
    strength_of_forgetting = size * change**2 / TEST_DIFFERENCE**power
    return (SHARES_OF_THE_LONGER_FORMULA[kind] * growth * loss / (power * strength_of_forgetting)) ** (1 / power)


def size_of_the_answers(network: Weights, data: Data, activation: str) -> float:
    return float(matrix_of_answers(network, data, activation).square().mean()) if data.gives_numbers else 2.0


# ---------------------------------------------------------------- one network

def measure_growth(part: Part, task: Task, growth: Growth, seed: int, network: Weights, data: Data) -> dict:
    """Grow the trained network with every difference, measure what it forgot, and train on."""
    copies, activation = copies_of_every_neuron(growth), task.activation
    generator = torch.Generator(DEVICE).manual_seed(1_000 + seed)
    changes = [changes_that_cancel_out(network[0][0], copies, generator) for _ in range(part.random_changes)]
    loss, size = validation_losses(network, data, activation)[0], size_of_the_answers(network, data, activation)
    (change,), (rise,) = forgetting(network, changes[0], copies, [TEST_DIFFERENCE], data, activation)
    new_for_every_old, kind = sum(copies) / len(copies) - 1, "numbers" if data.gives_numbers else "classes"
    calculated = [longer_formula(new_for_every_old, loss, change, size, activation, kind), our_formula(new_for_every_old, loss, change)]
    differences = part.differences + (calculated if part.with_the_formulas else [])
    all_changes, all_rises = zip(*(forgetting(network, one, copies, differences, data, activation) for one in changes))
    _, history = train(grown_networks(network, changes[0], differences, copies), data, task, task.steps_after, 2_000 + seed, part.moments)
    result = {"seed": seed, "loss_before": loss, "calculation": {"change": change, "size": size}, "forgetting_in_the_test": rise, "differences": differences,
              "changes": np.sqrt(np.square(all_changes).mean(0)).tolist(), "changes_of_the_trained_copies": all_changes[0],
              "forgetting": np.mean(all_rises, 0).tolist(), **history}
    return result | ({"matrices": changes_of_other_matrices(network, changes[0], copies, data, activation)} if part.with_the_formulas else {})


# ---------------------------------------------------------------- files and the summary

def write_json(path: Path, value: object) -> None:
    """Through a temporary file, so a reader never sees half of it. Windows does not replace a file that another
    program is reading, so this waits for the reader, up to 30 seconds."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value), encoding="utf-8")
    for _ in range(300):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            time.sleep(0.1)
    os.replace(temporary, path)


def unit_path(output: Path, task: str, growth: Growth, seed: int) -> Path:
    return output / "runs" / task / str(growth) / f"network{seed:03d}.json"


def unit_settings(part: Part, task: Task) -> dict:
    """What a saved network must have been made with to be used again."""
    return asdict(task) | {"data": task.data.__name__, "fixed_differences": part.differences, "moments": part.moments, "random_changes": part.random_changes,
                           "learning_constant": LEARNING_CONSTANT if part.with_the_formulas else None}


def is_finished(path: Path, settings: dict) -> bool:
    return path.is_file() and json.loads(path.read_text(encoding="utf-8"))["settings"] == settings


def mean_scores(networks: list[dict], fixed: int) -> list[float]:
    """The score of every difference in one layer: learning minus forgetting, in % of the highest value of the *fixed* differences,
    which come first. It is the mean over the moments of the training; a moment at which no difference was better than exact copies
    does not count. Below 0 counts as 0."""
    loss = np.mean([network["loss"] for network in networks], 0)
    net_gains = loss[1:, :1] - loss[1:] - np.mean([np.square(network["changes"]) for network in networks], 0)
    highest = net_gains[:, :fixed].max(1)
    if not (highest > 0).any():
        return [0.0] * loss.shape[1]
    return (100 * np.maximum(net_gains, 0)[highest > 0] / highest[highest > 0, None]).mean(0).tolist()


def write_summary(output: Path, part: Part, status: str, done: int, total: int) -> None:
    names = [*map(str, part.differences), *(("longer formula", "our formula") if part.with_the_formulas else ())]
    layers = {}
    for folder in sorted((output / "runs").glob("*/*")):
        networks = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("network*.json"))]
        layers[f"{folder.parent.name}/{folder.name}"] = {"networks": len(networks), "scores": dict(zip(names, mean_scores(networks, len(part.differences))))}
    write_json(output / "summary.json", {
        "status": status, "done": done, "total": total, "updated_at": datetime.now().isoformat(timespec="seconds"),
        "mean_scores": {name: float(np.mean([layer["scores"][name] for layer in layers.values()])) for name in names if layers}, "layers": layers})


def write_progress(output: Path, status: str, done: int, total: int, started: float) -> None:
    write_json(output / "progress.json", {
        "status": status, "done": done, "total": total, "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_seconds": round(time.time() - started)})


# ---------------------------------------------------------------- running

def wait_for_free_memory() -> None:
    while psutil.virtual_memory().available < FREE_MEMORY_NEEDED * 1024**3:
        print(f"WAIT {psutil.virtual_memory().available / 1024**3:.0f} GB of memory are free, {FREE_MEMORY_NEEDED} are needed", flush=True)
        time.sleep(SECONDS_BETWEEN_MEMORY_CHECKS)


def run_unit(output: Path, part_name: str, task_name: str, neurons: int, seed: int) -> None:
    """Train one small network, then grow it by every factor and save each result, when its file is not there already."""
    part = PARTS[part_name]
    task = part.tasks[task_name]
    settings = unit_settings(part, task)
    missing = [growth for growth in part.growths if growth.neurons == neurons and not is_finished(unit_path(output, task_name, growth, seed), settings)]
    if not missing:
        return
    wait_for_free_memory()
    started, data = time.time(), data_on_device(task.data, 0 if task_name in TASKS_WITH_THE_SAME_DATA else seed)
    network, _ = train(new_network(task, neurons, seed), data, task, task.steps, batch_seed=seed)
    for growth in missing:
        result = measure_growth(part, task, growth, seed, network, data)
        write_json(unit_path(output, task_name, growth, seed), {"settings": settings, **result})
        learning = result["loss"][-1][0] - np.array(result["loss"][-1])
        print(f"DONE {task_name} {growth} network {seed} after {time.time() - started:.0f}s: loss before {result['loss_before']:.4f}, "
              f"most learning {learning.max():.4f} at difference {result['differences'][learning.argmax()]:.3g}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=PARTS, required=True)
    parser.add_argument("--tasks", nargs="+", help="only these tasks of the part")
    parser.add_argument("--networks", type=int, help="at most this many for every layer")
    parser.add_argument("--workers", type=int, default=WORKERS, help="networks trained at the same time")
    parser.add_argument("--output", type=Path, help="another folder than that of the part")
    parser.add_argument("--only-summary", action="store_true", help="rewrite the summary from the saved networks")
    arguments = parser.parse_args()
    part, output = PARTS[arguments.part], arguments.output or OUTPUT / arguments.part
    # one network of every layer first, so that a run that is still going has seen all layers equally often
    units = [(task, neurons, part.first_network + number) for number in range(min(arguments.networks or math.inf, max(part.networks)))
             for task in arguments.tasks or part.tasks if number < part.networks_of(task) for neurons in dict.fromkeys(growth.neurons for growth in part.growths)]
    if arguments.only_summary:
        write_summary(output, part, "from the saved networks", 0, len(units))
        return
    started, written = time.time(), 0.0
    write_progress(output, "running", 0, len(units), started)
    with ProcessPoolExecutor(arguments.workers, initializer=torch.set_num_threads, initargs=(THREADS_OF_A_WORKER,)) as pool:
        for done, finished in enumerate(as_completed([pool.submit(run_unit, output, arguments.part, *unit) for unit in units]), 1):
            finished.result()
            if time.time() - written > SECONDS_BETWEEN_SUMMARIES or done == len(units):
                status = "complete" if done == len(units) else "running"
                write_summary(output, part, status, done, len(units))
                write_progress(output, status, done, len(units), started)
                written = time.time()


if __name__ == "__main__":
    main()
