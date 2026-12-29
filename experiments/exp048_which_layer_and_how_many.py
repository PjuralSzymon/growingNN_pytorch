"""Experiment 048: which layer should get new neurons, and how many? Checked inside growingnn, against published ways.

Experiment 047 looked for formulas on small fully connected networks that are not growingnn models. This experiment asks the
same two questions with growingnn itself: its training (``gnn.train_generations``), its captured models and its own width actions
(``AddNeurons`` for dense layers, ``WidenConv`` for convolutions), on networks with convolutions, normalization and dense
layers, on four image datasets. Only the public API is used. An approach gives every candidate (a layer and a number of new
neurons) a score, and the candidate with the highest score is executed.

Parts:

    gains    The measured gain of every candidate. A network trains one generation; then every hidden layer is tried with every
             ratio of RATIOS_OF_THE_GAINS, each in its own copy that trains one more generation, next to the unchanged network.
             Everything that a formula may use is saved for every layer. This is the data for grading the approaches (which
             candidate is best) and for searching new formulas, as round 7 of Experiment 047 did. The network then grows by a
             random candidate and the same is done again, MOMENTS times, so that the layers have many mixes of sizes.
    layers   Which layer? Networks grow GROWTHS times. Every growth widens one layer by RATIO_OF_A_GROWTH, and the approach names
             the layer. Compared: the validation loss at the end, as in Experiment 046.
    budget   Which layer and how many? Every growth may add BUDGET of the parameters that the network has. It is spent in small
             steps (one layer by STEP_WITH_A_BUDGET), and before every step the approach names the layer with the highest score
             for every added parameter. So all approaches end with the same number of parameters, and how many neurons a layer
             gets is what the approach decides.

Approaches (APPROACHES): our formulas of Experiment 047; simple rules; scores in the style of published methods, each from a
well-known paper (GradMax, ICLR 2022; Firefly, NeurIPS 2020; RigL, ICML 2020; SNIP, ICLR 2019; NORTH, AutoML-Conf 2022; the
same factor for every layer as in EfficientNet, ICML 2019, and MorphNet, CVPR 2018); a short trial of every candidate, which is
what growingnn's search does; a formula together with that simulation (the formula names two candidates, a short trial chooses);
and growingnn's own search with all its actions, as a reference. The styles are our short versions
of the ideas as a score for a candidate, not the code of their authors.

Rules, fixed before the first run: the validation loss of the last generation counts (the mean of its last LAST_EPOCHS epochs,
because single epochs jump), the mean of the seeds for every dataset, then the mean of the datasets in % of the loss of the
network that never grows. The validation error (1 - accuracy) is compared the same way next to it: growingnn's own search scores
accuracy, and a wider network can gain accuracy while its loss rises. No approach is tuned on these runs.

Every finished unit is one file under ``<part>/runs``; ``progress.json`` and ``summary.json`` are rewritten after every unit,
and finished units are not trained again. Several jobs can share a part (--shard): each takes its own units and has its own progress
file, and all rewrite the same summary from the saved runs. Run from the repository root, every job on its own GPU:

    python experiments/exp048_which_layer_and_how_many.py --download-only                # once, before many jobs start together
    python experiments/exp048_which_layer_and_how_many.py --part gains
    python experiments/exp048_which_layer_and_how_many.py --part layers --shard 0/8     # one of 8 jobs that share the units
    python experiments/exp048_which_layer_and_how_many.py --part budget --only-summary
    python experiments/exp048_which_layer_and_how_many.py --part layers --tiny           # minutes on a processor, to try it
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`
logging.getLogger("growingnn").setLevel(logging.WARNING)  # a line for every unit is enough: thousands of short trainings run here

OUTPUT = ROOT / "experiments/output/exp048_which_layer_and_how_many"
DATA = ROOT / "experiments/data"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATASETS = {"mnist": datasets.MNIST, "fashion_mnist": datasets.FashionMNIST, "cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}
AUGMENTED = ("cifar10", "cifar100")  # random crops and flips of the training images
SEEDS = (1, 2, 3, 4, 5, 6, 7, 8)
CROP_PADDING = 4
RATIOS_OF_THE_GAINS = (1.25, 1.5, 2.0)
RATIO_OF_A_GROWTH = 1.5
STEP_WITH_A_BUDGET = 1.25
ONE_MORE_NEURON = 1.0  # as a ratio: when no step of STEP_WITH_A_BUDGET fits into what is left of the budget, single neurons are tried
BUDGET = 0.3
MOST_STEPS_OF_A_GROWTH = 60
RATES_OF_A_GENERATION = (1.0, 0.3, 0.1)  # of the learning rate: a generation trains in equal parts, each with a lower constant rate,
# so that the loss at its end is settled.
LOWEST_RATE_OF_GROWINGNN = 0.001  # growingnn raises every learning rate below this to it, silently; no rate here may be lower
LAST_EPOCHS = 3  # the loss of a generation is the mean validation loss of its last epochs: single epochs jump by several percent
EXAMPLES_OF_THE_QUANTITIES = 512  # training examples whose outputs and gradients the scores read
ROWS_OF_THE_OUTPUTS = 2048  # outputs of a layer (one row for every example and position) that the rank of the outputs is taken from
STEPS_OF_FIREFLY = 20
FIRST_LAYER_IN_THE_FORMULA = 2.7  # P of Experiment 047 for the first hidden layer
WIDTHS_OF_THE_GAINS = {"convolutions": (4, 8, 16), "dense": (8, 16, 32)}  # every layer of a network of the part gains gets one of them
SMALLEST = 1e-300
NO_EXTRAS = gnn.Actions(shrink=False, dropout=False)
NO_SEARCH = gnn.MonteCarlo(seconds=1.0, scoring_epochs=1)  # never used: a run of one generation has no action at its end
CHEAP_SIMULATION_SET = gnn.SimulationSet(method="stratified_random", size=64)


@dataclass(frozen=True)
class Settings:
    """How long and how much everything trains. *tiny* is for trying the script on a processor."""

    epochs: int = 15
    growths: int = 7
    moments: int = 4
    repeats: int = 2  # part gains: every candidate and the unchanged network train so often, with other batches each time
    batch_size: int = 128
    learning_rate: float = 0.05  # of SGD, in the first part of every generation; see RATES_OF_A_GENERATION
    momentum: float = 0.9
    weight_decay: float = 5e-4
    validation_examples: int = 5000
    training_examples: int | None = None  # all
    trial_epochs: int = 2
    trial_part: float = 0.1  # of the training examples, for the short trial of a candidate
    search_seconds: float = 300.0  # of growingnn's own search, for every action
    convolutions: tuple[int, ...] = (8, 8, 8)
    dense: tuple[int, ...] = (16, 16)


TINY = Settings(epochs=2, growths=2, moments=2, repeats=2, training_examples=3000, validation_examples=1000, trial_epochs=1, search_seconds=20.0)
SMALL = Settings(epochs=5, growths=4, moments=3, repeats=1, training_examples=12000, validation_examples=2000, trial_epochs=1, search_seconds=60.0)  # the quick rounds before the cluster


# ---------------------------------------------------------------- data

class ImagesOnTheDevice(Dataset):
    """Images that stay on the device. A DataLoader reads (and augments) a whole batch at once."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, augment: bool = False) -> None:
        self.images, self.labels, self.augment = images, labels, augment
        self.targets = labels.cpu()  # growingnn balances the classes of its simulation set with them

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.__getitems__([index])[0]

    def __getitems__(self, indices: list[int]) -> list[tuple[torch.Tensor, torch.Tensor]]:
        chosen = torch.as_tensor(indices, device=self.images.device)
        images = self.images[chosen]
        return list(zip(random_crop_and_flip(images) if self.augment else images, self.labels[chosen]))


def random_crop_and_flip(images: torch.Tensor) -> torch.Tensor:
    count, _, height, width = images.shape
    padded = F.pad(images, (CROP_PADDING,) * 4)
    top, left = torch.randint(0, 2 * CROP_PADDING + 1, (2, count, 1), device=images.device)
    rows, columns = top + torch.arange(height, device=images.device), left + torch.arange(width, device=images.device)
    flipped = torch.rand(count, 1, device=images.device) < 0.5
    columns = torch.where(flipped, columns.flip(1), columns)
    examples = torch.arange(count, device=images.device)[:, None, None]
    return padded[examples, :, rows[:, :, None], columns[:, None, :]].permute(0, 3, 1, 2)


def pixels_and_labels(dataset: str, train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """(examples, channels, height, width) in 0..1, and the labels."""
    data = DATASETS[dataset](DATA / dataset, train=train, download=True)
    pixels = torch.as_tensor(np.asarray(data.data)).float() / 255
    pixels = pixels[:, None] if pixels.dim() == 3 else pixels.permute(0, 3, 1, 2)
    return pixels, torch.as_tensor(np.asarray(data.targets)).long()


@dataclass
class Data:
    training: ImagesOnTheDevice
    plain_training: ImagesOnTheDevice  # without augmentation: for the scores and the short trials
    validation: ImagesOnTheDevice
    test: ImagesOnTheDevice
    classes: int
    shape: tuple[int, ...]  # of one batch of one image


def data_of(dataset: str, settings: Settings) -> Data:
    """The training images are split once, by a fixed order, into training and validation; the test images are never used to choose."""
    pixels, labels = pixels_and_labels(dataset, train=True)
    mean, spread = pixels.mean((0, 2, 3), keepdim=True), pixels.std((0, 2, 3), keepdim=True)
    order = torch.randperm(len(pixels), generator=torch.Generator().manual_seed(0))
    held, kept = order[:settings.validation_examples], order[settings.validation_examples:][:settings.training_examples]
    test_pixels, test_labels = pixels_and_labels(dataset, train=False)
    images, test_images = ((pixels - mean) / spread).to(DEVICE), ((test_pixels - mean) / spread).to(DEVICE)
    labels, test_labels = labels.to(DEVICE), test_labels.to(DEVICE)
    return Data(ImagesOnTheDevice(images[kept], labels[kept], augment=dataset in AUGMENTED), ImagesOnTheDevice(images[kept], labels[kept]),
                ImagesOnTheDevice(images[held], labels[held]), ImagesOnTheDevice(test_images, test_labels), int(labels.max()) + 1, (1, *images.shape[1:]))


def loader(images: ImagesOnTheDevice, settings: Settings, seed: int | None) -> DataLoader:
    """*seed*: the order of the batches; None for no shuffling."""
    if seed is None:
        return DataLoader(images, batch_size=4 * settings.batch_size)
    return DataLoader(images, batch_size=settings.batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))


def examples_of(images: ImagesOnTheDevice, count: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    chosen = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed))[:count].to(images.images.device)
    return images.images[chosen], images.labels[chosen]


# ---------------------------------------------------------------- the network

class StartNetwork(nn.Module):
    """Three convolutions with normalization, each followed by a pooling that halves the image, the mean over the image, and
    two dense layers. Small on purpose: growingnn grows it."""

    def __init__(self, channels: int, classes: int, convolutions: tuple[int, ...], dense: tuple[int, ...]) -> None:
        super().__init__()
        first, second, third = convolutions
        self.conv1, self.norm1 = nn.Conv2d(channels, first, 3, padding=1), nn.BatchNorm2d(first)
        self.conv2, self.norm2 = nn.Conv2d(first, second, 3, padding=1), nn.BatchNorm2d(second)
        self.conv3, self.norm3 = nn.Conv2d(second, third, 3, padding=1), nn.BatchNorm2d(third)
        self.pool, self.mean = nn.MaxPool2d(2), nn.AdaptiveAvgPool2d(1)
        self.dense1, self.dense2, self.out = nn.Linear(third, dense[0]), nn.Linear(dense[0], dense[1]), nn.Linear(dense[1], classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        signal = self.pool(torch.relu(self.norm1(self.conv1(images))))
        signal = self.pool(torch.relu(self.norm2(self.conv2(signal))))
        signal = self.pool(torch.relu(self.norm3(self.conv3(signal))))
        signal = self.mean(signal).flatten(1)
        return self.out(torch.relu(self.dense2(torch.relu(self.dense1(signal)))))


def layers_of(network: nn.Module) -> list[tuple[str, nn.Module]]:
    """The convolutions and dense layers in the order in which the network calls them. The last one gives the outputs."""
    modules = dict(network.named_modules())
    return [(str(node.target), modules[str(node.target)]) for node in network.graph.nodes
            if node.op == "call_module" and isinstance(modules.get(str(node.target)), (nn.Conv2d, nn.Linear))]


def sizes_of(network: nn.Module) -> dict[str, int]:
    return {name: len(module.weight) for name, module in layers_of(network)[:-1]}


def structure_of(network: nn.Module) -> dict[str, dict]:
    """The sizes of every hidden layer as the network is now: its neurons, the inputs of one neuron, and its readers."""
    layers = layers_of(network)
    return {name: {"neurons": len(module.weight), "inputs": module.weight[0].numel(), "readers": len(layers[place + 1][1].weight)}
            for place, (name, module) in enumerate(layers[:-1])}


def parameters_of(network: nn.Module) -> int:
    return sum(parameter.numel() for parameter in network.parameters())


def weights_at_the_start(network: nn.Module) -> dict[str, torch.Tensor]:
    """The weights of every hidden layer before a generation trains: the history of the training is how far they move."""
    return {name: module.weight.detach().clone() for name, module in layers_of(network)[:-1]}


def optimizer_for(network: nn.Module, settings: Settings) -> torch.optim.Optimizer:
    """SGD with momentum, as growingnn trains with SGD by default. growingnn sets its learning rate."""
    return torch.optim.SGD(network.parameters(), lr=settings.learning_rate, momentum=settings.momentum, weight_decay=settings.weight_decay, nesterov=True)


def train_one_generation(network: nn.Module, data: Data, settings: Settings, seed: int, epochs: int | None = None,
                         images: ImagesOnTheDevice | None = None) -> tuple[nn.Module, dict]:
    """growingnn's own training for one generation, in parts with a falling learning rate (RATES_OF_A_GENERATION). Every part is a
    run of one generation, which ends without an action, so the network keeps its structure and this script chooses what happens
    next. *images*: other training images than all of them. The history has every epoch of all parts."""
    assert settings.learning_rate * min(RATES_OF_A_GENERATION) >= LOWEST_RATE_OF_GROWINGNN, "growingnn would raise the lowest learning rate of a generation"
    history = {"val_loss": [], "val_acc": [], "train_loss": []}
    for part, epochs_of_the_part in enumerate(np.array_split(np.arange(epochs or settings.epochs), len(RATES_OF_A_GENERATION))):
        if len(epochs_of_the_part) == 0:
            continue
        gnn.seed_all(seed + 10_007 * part)
        network, of_the_part = gnn.train_generations(
            network, loader(images or data.training, settings, seed + 10_007 * part), loader(data.validation, settings, None), generations=1, epochs=len(epochs_of_the_part),
            optimizer=optimizer_for(network, settings), learning_rate=settings.learning_rate * RATES_OF_A_GENERATION[part],
            search=NO_SEARCH, simulation_set=CHEAP_SIMULATION_SET, actions=NO_EXTRAS, device=DEVICE, quiet=True)
        for name, values in history.items():
            values.extend(of_the_part[name])
    return network, history


def loss_of(losses: list[float]) -> float:
    """The loss of a generation: the mean of its last LAST_EPOCHS epochs."""
    return float(np.mean(losses[-LAST_EPOCHS:]))


def loss_and_accuracy(network: nn.Module, images: ImagesOnTheDevice, settings: Settings) -> tuple[float, float]:
    losses, right = 0.0, 0
    with torch.no_grad():
        for inputs, targets in loader(images, settings, None):
            outputs = network(inputs)
            losses += float(F.cross_entropy(outputs, targets, reduction="sum"))
            right += int((outputs.argmax(1) == targets).sum())
    return losses / len(images), right / len(images)


# ---------------------------------------------------------------- candidates: growingnn's own width actions

def templates_of(captured) -> dict[str, object]:
    """For every layer that growingnn offers to widen: one of its actions, whose class makes actions of other sizes."""
    templates = {}
    for action in gnn.list_candidate_actions(captured, NO_EXTRAS):
        kind = type(action).__name__
        if kind == "AddNeurons" or (kind == "WidenConv" and action.params[1] == "channels"):
            templates.setdefault(action.params[0], action)
    return templates


def action_for(template, neurons: int, new_size: int, seed: int):
    """The action that widens the layer of *template* to *new_size* neurons."""
    if type(template).__name__ == "AddNeurons":  # it takes a ratio and rounds the new size down: half a neuron more makes the size exact
        return type(template)([template.params[0], (new_size + 0.5) / neurons, template.params[2], seed])
    return type(template)([template.params[0], "channels", new_size, seed])


def size_after(neurons: int, ratio: float) -> int:
    return max(neurons + 1, round(neurons * ratio))


def grown_copy(captured, template, neurons: int, new_size: int, seed: int):
    """A copy of the captured network with the layer widened. The captured network itself stays as it is."""
    grown = copy.deepcopy(captured)
    action_for(template, neurons, new_size, seed).execute(grown)
    return grown


# ---------------------------------------------------------------- what a score may use

class KeepsTheOutput:
    """A forward hook that keeps what a layer gives."""

    def __init__(self, kept: dict[str, torch.Tensor], name: str) -> None:
        self.kept, self.name = kept, name

    def __call__(self, module: nn.Module, inputs: tuple, output: torch.Tensor) -> None:
        self.kept[self.name] = output.detach()


def effective_rank(matrix: torch.Tensor) -> float:
    """How many directions a matrix really uses: e to the entropy of its singular values, as parts of their sum."""
    sizes = torch.linalg.svdvals(matrix)
    parts = sizes / sizes.sum().clamp_min(SMALLEST)
    parts = parts[parts > 0]
    return float(torch.exp(-(parts * parts.log()).sum()))


def quantities_of_the_layers(network: nn.Module, at_the_start: dict[str, torch.Tensor], inputs: torch.Tensor, targets: torch.Tensor, loss: float) -> dict[str, dict]:
    """For every hidden layer, before anything is added: the structure, the weights, the history of the training (how far the
    weights moved in the last generation) and, from one run forward and backward of training examples through a copy of the
    network, its outputs and gradients. Nothing is trained."""
    network = copy.deepcopy(network)
    layers, outputs = layers_of(network), {}
    hooks = [module.register_forward_hook(KeepsTheOutput(outputs, name)) for name, module in layers[:-1]]
    network.zero_grad()
    F.cross_entropy(network(inputs), targets).backward()
    for hook in hooks:
        hook.remove()
    last_weights = float(layers[-1][1].weight.detach().double().square().sum()) / len(layers[-1][1].weight)
    found = {}
    for place, (name, module) in enumerate(layers[:-1]):
        weight, reader = module.weight.detach().double().flatten(1), layers[place + 1][1].weight.detach().double()
        with_bias = weight if module.bias is None else torch.cat([weight, module.bias.detach().double()[:, None]], 1)
        lengths, directions, gradient = with_bias.norm(dim=1), torch.linalg.svdvals(weight), module.weight.grad.double()
        given = outputs[name].double()
        given = given.permute(0, 2, 3, 1).reshape(-1, given.shape[1]) if given.dim() == 4 else given
        given = given[torch.randperm(len(given), generator=torch.Generator().manual_seed(0))[:ROWS_OF_THE_OUTPUTS].to(given.device)]
        start = at_the_start[name].double().flatten(1)
        found[name] = {
            "kind": type(module).__name__, "place": place + 1, "layers": len(layers) - 1, "first_layer": FIRST_LAYER_IN_THE_FORMULA if place == 0 else 1.0,
            "neurons": len(weight), "inputs": weight.shape[1], "readers": len(reader), "loss": loss, "last_weights": last_weights,
            "rank_used": effective_rank(with_bias) / len(weight), "spread_of_neurons": float(lengths.std(unbiased=False) / lengths.mean().clamp_min(SMALLEST)),
            "q_kappa": float(1 - directions[-1] / directions[0].clamp_min(SMALLEST)), "size_of_incoming": float(weight.square().mean()),
            "size_of_outgoing": float(reader.square().mean()),
            "moved_since_start_in": float((weight - start).norm() / start.norm().clamp_min(SMALLEST)) if start.shape == weight.shape else float("nan"),
            "gradient_of_a_weight": float(gradient.abs().mean()), "sensitivity_of_a_weight": float((gradient * module.weight.detach().double()).abs().mean()),
            "gradient_of_the_weights": float(gradient.square().sum()), "rank_of_the_outputs": effective_rank(given - given.mean(0)) / len(weight),
        }
    return found


def squared_gradient(network: nn.Module, inputs: torch.Tensor, targets: torch.Tensor) -> float:
    """The squared length of the gradient of all parameters, on a copy of the network."""
    network = copy.deepcopy(network)
    network.zero_grad()
    F.cross_entropy(network(inputs), targets).backward()
    return float(sum(parameter.grad.double().square().sum() for parameter in network.parameters() if parameter.grad is not None))


def loss_after_a_few_steps(network: nn.Module, inputs: torch.Tensor, targets: torch.Tensor, settings: Settings) -> float:
    """The training loss on the examples after STEPS_OF_FIREFLY steps on them, on a copy of the network."""
    network = copy.deepcopy(network)
    optimizer = optimizer_for(network, settings)
    batches = list(zip(inputs.split(settings.batch_size), targets.split(settings.batch_size)))
    for step in range(STEPS_OF_FIREFLY):
        optimizer.zero_grad()
        F.cross_entropy(network(batches[step % len(batches)][0]), batches[step % len(batches)][1]).backward()
        optimizer.step()
    with torch.no_grad():
        return float(F.cross_entropy(network(inputs), targets))


@dataclass
class Unchanged:
    """What the network gives before a growth, on the examples of the scores: the references of the scores that try a candidate."""

    squared_gradient: float
    loss_after_a_few_steps: float
    parameters: int


def unchanged_of(network: nn.Module, inputs: torch.Tensor, targets: torch.Tensor, settings: Settings) -> Unchanged:
    return Unchanged(squared_gradient(network, inputs, targets), loss_after_a_few_steps(network, inputs, targets, settings), parameters_of(network))


def quantities_of_a_candidate(grown: nn.Module, unchanged: Unchanged, inputs: torch.Tensor, targets: torch.Tensor, settings: Settings, needs: tuple[str, ...]) -> dict:
    """What only a copy with the new neurons can say, without any training of it beyond STEPS_OF_FIREFLY steps:

        added_parameters   the parameters that the candidate adds
        gradient_gain      the squared gradient of the grown network less that of the unchanged one: how much faster the loss can
                           fall with the new neurons (the aim of GradMax)
        fall_after_steps   how much lower the training loss is after a few steps with the new neurons than without them (Firefly
                           trains its candidates for a few steps and keeps those that lower the loss most)"""
    found = {"added_parameters": parameters_of(grown) - unchanged.parameters}
    if "gradient_gain" in needs:
        found["gradient_gain"] = squared_gradient(grown, inputs, targets) - unchanged.squared_gradient
    if "fall_after_steps" in needs:
        found["fall_after_steps"] = unchanged.loss_after_a_few_steps - loss_after_a_few_steps(grown, inputs, targets, settings)
    return found


# ---------------------------------------------------------------- the approaches: a score for every candidate

def size_part(layer: dict, new: int, power: float = 0.5) -> float:
    return layer["neurons"] ** -power - (layer["neurons"] + new) ** -power


def size_and_place(layer: dict, candidate: dict) -> float:
    """Experiment 047, rounds 1 to 5: P (1 / sqrt(N) - 1 / sqrt(N + n))."""
    return layer["first_layer"] * size_part(layer, candidate["new"])


def size_and_inputs(layer: dict, candidate: dict) -> float:
    """Experiment 047, round 6: the place of the layer replaced by its inputs for every neuron."""
    return (layer["inputs"] / layer["neurons"]) ** 0.5 * size_part(layer, candidate["new"])


def found_from_the_weights(layer: dict, candidate: dict) -> float:
    """Experiment 047, the found formula for question 1: the size part for the place, the rank used and the spread of the neurons."""
    return size_part(layer, candidate["new"]) / (layer["place"] * layer["rank_used"] * (1 + layer["spread_of_neurons"]))


def found_from_the_history(layer: dict, candidate: dict) -> float:
    """Experiment 047, the found formula for question 2: how far the weights of the layer moved, for the size of its readers."""
    return (size_part(layer, candidate["new"]) * layer["moved_since_start_in"] * layer["first_layer"] ** 0.25
            / ((1 + layer["q_kappa"]) * layer["size_of_outgoing"] ** 0.5))


def found_for_the_size_of_the_gain(layer: dict, candidate: dict) -> float:
    """Experiment 047, the found formula for question 3."""
    return (size_part(layer, candidate["new"], 1.0) * layer["moved_since_start_in"] ** 0.5 * layer["last_weights"]
            / (layer["place"] * layer["size_of_outgoing"] ** 0.5 * layer["loss"]))


def weights_and_inputs(layer: dict, candidate: dict) -> float:
    """The found formula from the weights, with the inputs for every neuron in place of the place of the layer. In the quick rounds
    before the cluster the formulas with the place named the first convolution, which gained least; size_and_inputs did not."""
    return size_and_inputs(layer, candidate) / (layer["rank_used"] * (1 + layer["spread_of_neurons"]))


def history_and_inputs(layer: dict, candidate: dict) -> float:
    """The found formula from the history, with the inputs for every neuron in place of the place of the layer."""
    return size_and_inputs(layer, candidate) * layer["moved_since_start_in"] / ((1 + layer["q_kappa"]) * layer["size_of_outgoing"] ** 0.5)


def our_formulas_together(layer: dict, candidate: dict) -> float:
    """The geometric mean of three of our formulas: a candidate is good when the sizes, the weights and the history agree on it."""
    return (size_and_inputs(layer, candidate) * weights_and_inputs(layer, candidate) * history_and_inputs(layer, candidate)) ** (1 / 3)


def narrowest(layer: dict, candidate: dict) -> float:
    return 1 / layer["neurons"] - 1e-9 * layer["place"]  # of equal layers the first one


def round_robin(layer: dict, candidate: dict) -> float:
    """One layer after the other, the growth schedule of GradMax and of the same factor for every layer. The layer whose turn it
    is has the highest score, then the one after it, so that a layer that cannot grow passes its turn on."""
    return -float((layer["place"] - 1 - candidate["turn"]) % layer["layers"])


def by_chance(layer: dict, candidate: dict) -> float:
    return candidate["chance"]


def style_of_gradmax(layer: dict, candidate: dict) -> float:
    return candidate["gradient_gain"]


def style_of_firefly(layer: dict, candidate: dict) -> float:
    return candidate["fall_after_steps"]


def style_of_rigl(layer: dict, candidate: dict) -> float:
    """RigL grows the connections with the largest gradient: here the layer whose weights have the largest mean gradient."""
    return layer["gradient_of_a_weight"]


def style_of_snip(layer: dict, candidate: dict) -> float:
    """SNIP's connection sensitivity, |weight x gradient|: here the layer whose weights are the most sensitive on average."""
    return layer["sensitivity_of_a_weight"]


def style_of_north(layer: dict, candidate: dict) -> float:
    """NORTH adds neurons where the outputs of a layer still use as many directions as it has neurons."""
    return layer["rank_of_the_outputs"]


def short_trial(layer: dict, candidate: dict) -> float:
    return -candidate["loss_of_the_trial"]


@dataclass(frozen=True)
class Approach:
    score: object  # (layer, candidate) -> float; None for the approaches that are not a score
    source: str
    needs: tuple[str, ...] = ()  # what has to be measured on a copy with the candidate
    for_every_parameter: bool = True  # in the part budget: the score is divided by the parameters that the candidate adds
    trials: int = 0  # so many candidates with the highest scores get a short trial, and the one with the lowest loss wins


NO_GROWTH, LIBRARY_SEARCH = "no_growth", "library_search"
ANOTHER_TRAINING = "another_training"  # in the summary of the gains: what a second training of the same candidates knows
APPROACHES = {
    NO_GROWTH: Approach(None, "the same network, trained as long, never grown"),
    "size_and_place": Approach(size_and_place, "Experiment 047, rounds 1 to 5"),
    "size_and_inputs": Approach(size_and_inputs, "Experiment 047, round 6"),
    "found_from_the_weights": Approach(found_from_the_weights, "Experiment 047, round 7, question 1"),
    "found_from_the_history": Approach(found_from_the_history, "Experiment 047, round 7, question 2"),
    "found_for_the_size_of_the_gain": Approach(found_for_the_size_of_the_gain, "Experiment 047, round 7, question 3"),
    "weights_and_inputs": Approach(weights_and_inputs, "the found formula from the weights, with the inputs for every neuron for the place (quick rounds of Experiment 048)"),
    "history_and_inputs": Approach(history_and_inputs, "the found formula from the history, with the inputs for every neuron for the place (quick rounds of Experiment 048)"),
    "our_formulas_together": Approach(our_formulas_together, "the geometric mean of size_and_inputs, weights_and_inputs and history_and_inputs"),
    "inputs_then_trial": Approach(size_and_inputs, "a formula with growingnn's simulation: the two best candidates of size_and_inputs get a short trial", trials=2),
    "history_then_trial": Approach(history_and_inputs, "a formula with growingnn's simulation: the two best candidates of history_and_inputs get a short trial", trials=2),
    "narrowest": Approach(narrowest, "simple rule: 1 / N", for_every_parameter=False),
    "by_chance": Approach(by_chance, "simple rule: a random layer", for_every_parameter=False),
    "round_robin": Approach(round_robin, "one layer after the other: the schedule of GradMax (ICLR 2022); in the part budget the same factor for every layer, "
                                         "as in EfficientNet (ICML 2019) and MorphNet (CVPR 2018)", for_every_parameter=False),
    "style_of_gradmax": Approach(style_of_gradmax, "Evci et al., GradMax, ICLR 2022", needs=("gradient_gain",)),
    "style_of_firefly": Approach(style_of_firefly, "Wu et al., Firefly, NeurIPS 2020", needs=("fall_after_steps",)),
    "style_of_rigl": Approach(style_of_rigl, "Evci et al., Rigging the Lottery, ICML 2020"),
    "style_of_snip": Approach(style_of_snip, "Lee et al., SNIP, ICLR 2019"),
    "style_of_north": Approach(style_of_north, "Maile et al., NORTH, AutoML-Conf 2022"),
    "short_trial": Approach(short_trial, "a short training of every candidate, which is what growingnn's search does", needs=("loss_of_the_trial",), for_every_parameter=False),
    LIBRARY_SEARCH: Approach(None, "growingnn's own search with all its actions, as a reference (part layers only)"),
}
SCORES_OF_THE_GAINS = [name for name, approach in APPROACHES.items() if approach.score is not None and name != "short_trial" and not approach.trials]
WITH_TRIALS = [name for name, approach in APPROACHES.items() if approach.trials or "loss_of_the_trial" in approach.needs]


def loss_of_a_trial(grown: nn.Module, data: Data, settings: Settings, seed: int) -> float:
    """The validation loss of a candidate after a short training on a part of the training images, with growingnn's training."""
    count = max(settings.batch_size, round(settings.trial_part * len(data.plain_training)))
    inputs, targets = examples_of(data.plain_training, count, seed)
    _, history = train_one_generation(copy.deepcopy(grown), data, settings, seed, epochs=settings.trial_epochs, images=ImagesOnTheDevice(inputs, targets))
    return loss_of(history["val_loss"])


@dataclass
class Moment:
    """A trained network right before a growth, with everything the approaches may use."""

    captured: object
    layers: dict[str, dict]
    templates: dict[str, object]
    unchanged: Unchanged
    inputs: torch.Tensor
    targets: torch.Tensor


def moment_of(network: nn.Module, at_the_start: dict[str, torch.Tensor], loss: float, data: Data, settings: Settings, seed: int) -> Moment:
    gnn.seed_all(seed)
    captured = gnn.capture_model(network, data.shape)
    inputs, targets = examples_of(data.plain_training, EXAMPLES_OF_THE_QUANTITIES, seed)
    return Moment(captured, quantities_of_the_layers(captured.gm, at_the_start, inputs, targets, loss), templates_of(captured),
                  unchanged_of(captured.gm, inputs, targets, settings), inputs, targets)


def candidate_of(moment: Moment, name: str, new_size: int, needs: tuple[str, ...], data: Data, settings: Settings, seed: int, turn: int) -> tuple[dict, object]:
    """One candidate (the layer *name* widened to *new_size*) with what the approach needs of it, and the copy that has it."""
    neurons = sizes_of(moment.captured.gm)[name]  # as the network is now: in a growth with a budget the layer may have grown since it trained
    grown = grown_copy(moment.captured, moment.templates[name], neurons, new_size, seed)
    new = sizes_of(grown.gm)[name] - neurons
    candidate = {"layer": name, "new": new, "turn": turn, "chance": random.Random(f"{seed} {name} {new_size}").random()}
    candidate |= quantities_of_a_candidate(grown.gm, moment.unchanged, moment.inputs, moment.targets, settings, needs)
    if "loss_of_the_trial" in needs:
        candidate["loss_of_the_trial"] = loss_of_a_trial(grown.gm, data, settings, seed)
    return candidate, grown


def score_of_a_pair(pair: tuple[dict, object]) -> float:
    score = pair[0]["score"]
    return score if score == score else float("-inf")  # a score that is not a number loses


def trial_loss_of_a_pair(pair: tuple[dict, object]) -> float:
    return pair[0]["loss_of_the_trial"]


def best_candidate(approach: str, moment: Moment, ratio: float, data: Data, settings: Settings, seed: int, turn: int, for_every_parameter: bool,
                   most_parameters: float = float("inf")) -> tuple[dict, object] | None:
    """The candidate that the approach chooses among all layers widened by *ratio*, with the copy that has it; None when no layer
    can grow. A candidate whose network would have more than *most_parameters* is left out. The highest score wins; an approach
    with trials gives its best candidates a short trial, and of them the lowest validation loss wins."""
    chooser, scored, structure = APPROACHES[approach], [], structure_of(moment.captured.gm)  # the sizes follow the steps of a growth with a budget
    for name in moment.templates:
        layer = moment.layers[name] | structure[name]
        candidate, grown = candidate_of(moment, name, size_after(layer["neurons"], ratio), chooser.needs, data, settings, seed, turn)
        if parameters_of(grown.gm) > most_parameters:
            continue
        score = chooser.score(layer, candidate)
        candidate["score"] = float(score / candidate["added_parameters"] if for_every_parameter and chooser.for_every_parameter else score)
        scored.append((candidate, grown))
    if not scored:
        return None
    scored = sorted(scored, key=score_of_a_pair, reverse=True)  # of equal scores the earlier layer stays first
    if not chooser.trials:
        return scored[0]
    for candidate, grown in scored[:chooser.trials]:
        candidate["loss_of_the_trial"] = loss_of_a_trial(grown.gm, data, settings, seed)
    return min(scored[:chooser.trials], key=trial_loss_of_a_pair)


# ---------------------------------------------------------------- files

def write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(content), encoding="utf-8")
    os.replace(temporary, path)


def is_finished(path: Path, settings: Settings) -> bool:
    return path.exists() and json.loads(path.read_text(encoding="utf-8")).get("settings") == asdict_for_json(settings)


def asdict_for_json(settings: Settings) -> dict:
    return json.loads(json.dumps(asdict(settings)))


def record_of(history: dict, network: nn.Module) -> dict:
    return {"validation_loss": history["val_loss"], "validation_accuracy": history["val_acc"], "training_loss": history["train_loss"], "parameters": parameters_of(network),
            "neurons": sizes_of(network)}


# ---------------------------------------------------------------- parts "layers" and "budget": networks that grow

def captured_network(data: Data, convolutions: tuple[int, ...], dense: tuple[int, ...], seed: int) -> nn.Module:
    """A new start network, read by growingnn as it reads every model: the network it holds is what trains and grows."""
    gnn.seed_all(seed)
    return gnn.capture_model(StartNetwork(data.shape[1], data.classes, convolutions, dense).to(DEVICE), data.shape).gm


def start_network(data: Data, settings: Settings, seed: int) -> nn.Module:
    return captured_network(data, settings.convolutions, settings.dense, seed)


def grow_one_layer(approach: str, moment: Moment, data: Data, settings: Settings, seed: int, turn: int) -> tuple[nn.Module, list[dict]]:
    """Part layers: one layer, named by the approach, is widened by RATIO_OF_A_GROWTH. *turn*: the number of growths before."""
    chosen = best_candidate(approach, moment, RATIO_OF_A_GROWTH, data, settings, seed, turn, for_every_parameter=False)
    if chosen is None:
        return moment.captured.gm, []
    return chosen[1].gm, [chosen[0]]


def grow_with_a_budget(approach: str, moment: Moment, data: Data, settings: Settings, seed: int, turn: int) -> tuple[nn.Module, list[dict]]:
    """Part budget: small steps, each for the layer with the highest score of the approach among the steps that still fit, until no
    step fits into BUDGET of the parameters. The quantities of the layers are those of the trained network; the sizes, the costs
    and what is measured on copies follow the steps. *turn*: the number of steps of the growths before."""
    limit, steps = (1 + BUDGET) * moment.unchanged.parameters, []
    for step in range(MOST_STEPS_OF_A_GROWTH):
        chosen = (best_candidate(approach, moment, STEP_WITH_A_BUDGET, data, settings, seed + 1000 * step, turn + step, for_every_parameter=True, most_parameters=limit)
                  or best_candidate(approach, moment, ONE_MORE_NEURON, data, settings, seed + 1000 * step, turn + step, for_every_parameter=True, most_parameters=limit))
        if chosen is None:
            break
        steps.append(chosen[0])
        moment = Moment(chosen[1], moment.layers, templates_of(chosen[1]), moment.unchanged if not APPROACHES[approach].needs else
                        unchanged_of(chosen[1].gm, moment.inputs, moment.targets, settings), moment.inputs, moment.targets)
        moment.unchanged.parameters = parameters_of(chosen[1].gm)
    return moment.captured.gm, steps


GROWS = {"layers": grow_one_layer, "budget": grow_with_a_budget}


def file_of_a_run(output: Path, part: str, dataset: str, seed: int, approach: str) -> Path:
    return output / part / "runs" / dataset / f"seed{seed}" / f"{approach}.json"


def run_with_the_library_search(path: Path, dataset: str, seed: int, data: Data, settings: Settings) -> str:
    """growingnn as it is: its search chooses among all its growth actions after every generation."""
    started, network = time.time(), start_network(data, settings, seed)
    gnn.seed_all(seed)
    network, history = gnn.train_generations(
        network, loader(data.training, settings, seed), loader(data.validation, settings, None), generations=settings.growths + 1, epochs=settings.epochs,
        optimizer=optimizer_for(network, settings),
        learning_rate=gnn.Cosine(settings.learning_rate, settings.learning_rate * RATES_OF_A_GENERATION[-1]),  # one run cannot be split into parts: a cosine over all of it
        search=gnn.MonteCarlo(seconds=settings.search_seconds, scoring_epochs=settings.trial_epochs), simulation_set=gnn.SimulationSet(fraction=settings.trial_part, source=loader(data.plain_training, settings, seed)),
        actions=NO_EXTRAS, device=DEVICE, quiet=True)
    epochs = settings.epochs
    generations = [{"validation_loss": history["val_loss"][start:start + epochs], "validation_accuracy": history["val_acc"][start:start + epochs],
                    "parameters": history["param_count"][min(start, len(history["param_count"]) - 1)]} for start in range(0, len(history["val_loss"]), epochs)]
    test_loss, test_accuracy = loss_and_accuracy(network, data.test, settings)
    write_json(path, {"settings": asdict_for_json(settings), "dataset": dataset, "seed": seed, "approach": LIBRARY_SEARCH, "generations": generations,
                      "growths": [{"action": name, "layer": layer} for name, layer in zip(history["action_name"], history["action_from"])],
                      "parameters_at_the_end": parameters_of(network), "test_loss": test_loss, "test_accuracy": test_accuracy, "seconds": time.time() - started})
    return f"DONE layers {dataset} seed {seed} {LIBRARY_SEARCH} after {time.time() - started:.0f}s: validation loss {loss_of(generations[-1]['validation_loss']):.4f}"


def run_growing(output: Path, part: str, dataset: str, seed: int, approach: str, data: Data, settings: Settings) -> str:
    """One network that grows *settings.growths* times by one approach."""
    path = file_of_a_run(output, part, dataset, seed, approach)
    if is_finished(path, settings):
        return f"SKIP {part} {dataset} seed {seed} {approach}"
    if approach == LIBRARY_SEARCH:
        return run_with_the_library_search(path, dataset, seed, data, settings)
    started, network = time.time(), start_network(data, settings, seed)
    generations, growths = [], []
    for generation in range(settings.growths + 1):
        at_the_start = weights_at_the_start(network)
        network, history = train_one_generation(network, data, settings, 1000 * seed + generation)
        generations.append(record_of(history, network))
        if approach == NO_GROWTH or generation == settings.growths:
            continue
        moment = moment_of(network, at_the_start, loss_of(history["val_loss"]), data, settings, 1000 * seed + generation)
        network, steps = GROWS[part](approach, moment, data, settings, 1000 * seed + generation, sum(len(growth) for growth in growths))
        growths.append(steps)
    test_loss, test_accuracy = loss_and_accuracy(network, data.test, settings)
    write_json(path, {"settings": asdict_for_json(settings), "dataset": dataset, "seed": seed, "approach": approach, "generations": generations, "growths": growths,
                      "parameters_at_the_end": parameters_of(network), "test_loss": test_loss, "test_accuracy": test_accuracy, "seconds": time.time() - started})
    return f"DONE {part} {dataset} seed {seed} {approach} after {time.time() - started:.0f}s: validation loss {loss_of(generations[-1]['validation_loss']):.4f}, {parameters_of(network)} parameters"


# ---------------------------------------------------------------- part "gains": the measured gain of every candidate

def file_of_the_gains(output: Path, dataset: str, seed: int) -> Path:
    return output / "gains" / "runs" / dataset / f"seed{seed}.json"


def network_of_the_gains(data: Data, seed: int) -> nn.Module:
    """A start network whose layers have a mix of sizes, drawn by the seed, so that no rule about sizes is right by the design."""
    chooser = random.Random(f"widths {seed}")
    convolutions = tuple(chooser.choice(WIDTHS_OF_THE_GAINS["convolutions"]) for _ in range(3))
    dense = tuple(chooser.choice(WIDTHS_OF_THE_GAINS["dense"]) for _ in range(2))
    return captured_network(data, convolutions, dense, seed)


def run_gains(output: Path, dataset: str, seed: int, data: Data, settings: Settings) -> str:
    """*settings.moments* times: train a generation, measure the gain of every candidate with one more generation in a copy, and
    grow the network itself by a random candidate."""
    path = file_of_the_gains(output, dataset, seed)
    if is_finished(path, settings):
        return f"SKIP gains {dataset} seed {seed}"
    started, network, moments = time.time(), network_of_the_gains(data, seed), []
    needs = ("gradient_gain", "fall_after_steps")
    for number in range(settings.moments):
        at_the_start = weights_at_the_start(network)
        network, history = train_one_generation(network, data, settings, 1000 * seed + number)
        loss, after = loss_of(history["val_loss"]), 500_000 + 1000 * seed + number
        moment = moment_of(network, at_the_start, loss, data, settings, 1000 * seed + number)
        without = [loss_of(train_one_generation(copy.deepcopy(moment.captured.gm), data, settings, after + repeat)[1]["val_loss"]) for repeat in range(settings.repeats)]
        candidates = []
        for name in moment.templates:
            for ratio in RATIOS_OF_THE_GAINS:
                candidate, grown = candidate_of(moment, name, size_after(moment.layers[name]["neurons"], ratio), needs, data, settings, 1000 * seed + number, number)
                reached = [loss_of(train_one_generation(copy.deepcopy(grown.gm), data, settings, after + repeat)[1]["val_loss"]) for repeat in range(settings.repeats)]
                gains = [100 * (unchanged - grown_loss) / loss for unchanged, grown_loss in zip(without, reached)]
                candidate |= {"ratio": ratio, "losses_with_the_new_neurons": reached, "gains": gains, "gain": float(np.mean(gains)),
                              "scores": {approach: float(APPROACHES[approach].score(moment.layers[name], candidate)) for approach in SCORES_OF_THE_GAINS}}
                candidates.append(candidate)
        moments.append({"moment": number, "loss_before": loss, "losses_without_new_neurons": without, "parameters": parameters_of(network),
                        "layers": moment.layers, "candidates": candidates})
        chooser = random.Random(f"growth {seed} {number}")
        name = chooser.choice(sorted(moment.templates))
        network = grown_copy(moment.captured, moment.templates[name], moment.layers[name]["neurons"],
                             size_after(moment.layers[name]["neurons"], chooser.choice(RATIOS_OF_THE_GAINS)), 1000 * seed + number).gm
        write_json(path.with_suffix(".partial.json"), {"dataset": dataset, "seed": seed, "moments": moments})
    write_json(path, {"settings": asdict_for_json(settings), "dataset": dataset, "seed": seed, "moments": moments, "seconds": time.time() - started})
    return f"DONE gains {dataset} seed {seed} after {time.time() - started:.0f}s: {sum(len(moment['candidates']) for moment in moments)} candidates"


# ---------------------------------------------------------------- summaries

def rank_correlation(first: list[float], second: list[float]) -> float:
    first, second = np.argsort(np.argsort(first)).astype(float), np.argsort(np.argsort(second)).astype(float)
    if first.std() == 0 or second.std() == 0:
        return float("nan")
    return float(np.corrcoef(first, second)[0, 1])


def summary_of_the_gains(output: Path) -> dict:
    """For every score: how well it orders the candidates of a moment (the rank correlation with the measured gains, the mean of
    the moments), and the gain of the candidate it names next to the gain of the best one, for every dataset and their mean."""
    by_dataset = {}
    for path in sorted((output / "gains" / "runs").glob("*/seed*.json")):
        if path.name.endswith(".partial.json"):
            continue
        saved = json.loads(path.read_text(encoding="utf-8"))
        for moment in saved["moments"]:
            gains = [candidate["gain"] for candidate in moment["candidates"]]
            every_gain = [candidate.get("gains", [candidate["gain"]]) for candidate in moment["candidates"]]
            if len(every_gain[0]) > 1:  # what a second training knows: the gains of one repeat as the score for the gains of another
                grades = by_dataset.setdefault(saved["dataset"], {}).setdefault(ANOTHER_TRAINING, {"order": [], "gain_of_the_named": [], "gain_of_the_best": []})
                first, second = [one[0] for one in every_gain], [one[1] for one in every_gain]
                grades["order"].append(rank_correlation(second, first))
                grades["gain_of_the_named"].append(first[int(np.argmax(second))])
                grades["gain_of_the_best"].append(max(first))
            for approach in SCORES_OF_THE_GAINS:
                scores = [candidate["scores"][approach] for candidate in moment["candidates"]]
                grades = by_dataset.setdefault(saved["dataset"], {}).setdefault(approach, {"order": [], "gain_of_the_named": [], "gain_of_the_best": []})
                grades["order"].append(rank_correlation(scores, gains))
                grades["gain_of_the_named"].append(gains[int(np.nanargmax(scores))] if not all(np.isnan(scores)) else float("nan"))
                grades["gain_of_the_best"].append(max(gains))
    means = {dataset: {approach: {name: float(np.nanmean(values)) for name, values in grades.items()} | {"moments": len(grades["order"])} for approach, grades in approaches.items()}
             for dataset, approaches in by_dataset.items()}
    everywhere = [approach for approach in (*SCORES_OF_THE_GAINS, ANOTHER_TRAINING) if means and all(approach in of_dataset for of_dataset in means.values())]
    over = {approach: {name: float(np.mean([means[dataset][approach][name] for dataset in means])) for name in ("order", "gain_of_the_named", "gain_of_the_best")}
            for approach in everywhere}
    return {"by_dataset": means, "mean_of_the_datasets": over}


def summary_of_growing(output: Path, part: str) -> dict:
    """For every approach: the validation loss after the last generation, the mean of the seeds for every dataset, and the mean of
    the datasets in % of the loss of the network that never grows (only over the seeds that both have)."""
    runs = {}
    for path in sorted((output / part / "runs").glob("*/seed*/*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        runs[saved["dataset"], saved["seed"], saved["approach"]] = saved
    rows = [{"dataset": dataset, "seed": seed, "approach": approach, "validation_loss": loss_of(saved["generations"][-1]["validation_loss"]),
             "validation_accuracy": loss_of(saved["generations"][-1]["validation_accuracy"]), "test_accuracy": saved["test_accuracy"], "parameters": saved["parameters_at_the_end"],
             "layers": [step["layer"] for growth in saved["growths"] for step in (growth if isinstance(growth, list) else [growth])]}
            for (dataset, seed, approach), saved in runs.items()]
    by_dataset = {}
    for dataset in sorted({row["dataset"] for row in rows}):
        for approach in sorted({row["approach"] for row in rows if row["dataset"] == dataset}):
            own = [row for row in rows if row["dataset"] == dataset and row["approach"] == approach and (dataset, row["seed"], NO_GROWTH) in runs]
            if own:
                never = np.mean([loss_of(runs[dataset, row["seed"], NO_GROWTH]["generations"][-1]["validation_loss"]) for row in own])
                error_of_never = 1 - np.mean([loss_of(runs[dataset, row["seed"], NO_GROWTH]["generations"][-1]["validation_accuracy"]) for row in own])
                by_dataset.setdefault(dataset, {})[approach] = {"seeds": len(own), "validation_loss": float(np.mean([row["validation_loss"] for row in own])),
                                                                "in_percent_of_never_growing": float(100 * np.mean([row["validation_loss"] for row in own]) / never),
                                                                "validation_accuracy": float(np.mean([row["validation_accuracy"] for row in own])),
                                                                "error_in_percent_of_never_growing": float(100 * (1 - np.mean([row["validation_accuracy"] for row in own])) / error_of_never),
                                                                "test_accuracy": float(np.mean([row["test_accuracy"] for row in own])), "parameters": float(np.mean([row["parameters"] for row in own]))}
    everywhere = [approach for approach in APPROACHES if by_dataset and all(approach in of_dataset for of_dataset in by_dataset.values())]
    over = {approach: float(np.mean([of_dataset[approach]["in_percent_of_never_growing"] for of_dataset in by_dataset.values()])) for approach in everywhere}
    errors = {approach: float(np.mean([of_dataset[approach]["error_in_percent_of_never_growing"] for of_dataset in by_dataset.values()])) for approach in everywhere}
    return {"rows": rows, "by_dataset": by_dataset, "mean_of_the_datasets_in_percent_of_never_growing": dict(sorted(over.items(), key=lambda pair: pair[1])),
            "mean_of_the_datasets_error_in_percent_of_never_growing": dict(sorted(errors.items(), key=lambda pair: pair[1]))}


def write_summary(output: Path, part: str, status: str, done: int, total: int, started: float, shard: str = "0/1", failed: tuple[str, ...] = ()) -> None:
    """The progress of this job (every job of a shared run has its own file), and the summary of all runs that are saved.
    *failed*: the units of this job that ended with an error; they have no file and run again when the job is started again."""
    now = datetime.now().isoformat(timespec="seconds")
    name = "progress.json" if shard == "0/1" else f"progress_of_job_{shard.replace('/', '_of_')}.json"
    write_json(output / part / name, {"status": status, "done": done, "total": total, "failed": list(failed), "updated_at": now, "elapsed_seconds": round(time.time() - started)})
    summary = summary_of_the_gains(output) if part == "gains" else summary_of_growing(output, part)
    write_json(output / part / "summary.json", {"status": status, "done": done, "total": total, "updated_at": now, "approaches": {name: approach.source for name, approach in APPROACHES.items()}} | summary)


# ---------------------------------------------------------------- the run

def units_of(part: str, datasets_chosen: list[str], seeds: list[int], approaches: list[str]) -> list[tuple]:
    if part == "gains":
        return [(dataset, seed) for dataset in datasets_chosen for seed in seeds]
    allowed = [approach for approach in approaches if not (part == "budget" and approach in (LIBRARY_SEARCH, *WITH_TRIALS))]  # a trial for every small step costs too much
    return [(dataset, seed, approach) for dataset in datasets_chosen for seed in seeds for approach in allowed]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=["gains", "layers", "budget"], default="gains")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--approaches", nargs="+", choices=list(APPROACHES), default=list(APPROACHES))
    parser.add_argument("--shard", default="0/1", help="i/n: this job takes every n-th unit, starting at the i-th, so that n jobs share the work")
    parser.add_argument("--tiny", action="store_true", help="a few minutes on a processor, in its own folder, to try the script")
    parser.add_argument("--small", action="store_true", help="the quick rounds on a processor before the cluster, in their own folder")
    parser.add_argument("--only-summary", action="store_true")
    parser.add_argument("--download-only", action="store_true", help="fetch the datasets and stop: jobs that start together must not download the same files at once")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    if arguments.download_only:
        for dataset in arguments.datasets:
            print(dataset, [tuple(pixels_and_labels(dataset, train)[0].shape) for train in (True, False)], flush=True)
        return
    settings, output = (TINY, arguments.output / "tiny") if arguments.tiny else (SMALL, arguments.output / "small") if arguments.small else (Settings(), arguments.output)
    units, started = units_of(arguments.part, arguments.datasets, arguments.seeds, arguments.approaches), time.time()
    if arguments.only_summary:
        write_summary(output, arguments.part, "from the saved runs", 0, len(units), started)
        return
    index, shards = (int(number) for number in arguments.shard.split("/"))
    units = units[index::shards]
    loaded: dict[str, Data] = {}
    failed: list[str] = []
    for done, unit in enumerate(units, 1):
        dataset = unit[0]
        if dataset not in loaded:
            loaded = {dataset: data_of(dataset, settings)}  # one dataset on the device at a time
        try:  # one unit with an error must not end a job of many hours: it is named in the progress file, and the job goes on
            if arguments.part == "gains":
                print(run_gains(output, dataset, unit[1], loaded[dataset], settings), flush=True)
            else:
                print(run_growing(output, arguments.part, dataset, unit[1], unit[2], loaded[dataset], settings), flush=True)
        except Exception:
            failed.append(" ".join(str(part) for part in unit))
            print(f"FAILED {arguments.part} {failed[-1]}\n{traceback.format_exc()}", flush=True)
        status = "running" if done < len(units) else "complete" if not failed else "ended with failed units"
        write_summary(output, arguments.part, status, done, len(units), started, arguments.shard, tuple(failed))
    if failed:
        sys.exit(f"{len(failed)} units failed: {failed}")


if __name__ == "__main__":
    main()
