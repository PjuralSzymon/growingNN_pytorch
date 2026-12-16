"""Experiment 024.2: do the formulas of Experiment 024.1 hold in deeper and different networks?

Experiment 024.1 doubled the only hidden layer of small networks and found, for a difference d between
the two copies of every neuron:

    waiting    = log(D / d) / rate                    until d is about 0.3
    forgetting = C d^p                                p = 2 when one copy changes; with opposite changes
                                                      p = 4 for tanh and GELU and p = 3 for ReLU
    waiting    = log(F / forgetting) / (p rate)       the two together

This experiment asks the same in many more networks (CASES). The basic case has 4 hidden layers of 4
neurons, and every layer is doubled at once. The other cases change one thing at a time: the depth, the
activation, the width, the optimizer, doubling only one layer, and the kind of network (residual,
convolutional, transformer). A layer that is doubled alone is narrower than the others, so that doubling it
can help.

Checks written down before the run. A formula holds in a case when

    forgetting  p is within 0.25 of the value above, for both ways. The formula is about how forgetting
                starts, so p is measured between d = 0.001 and 0.01. For ReLU it is measured between 0.01
                and 0.1, because it comes from the few examples in which the two copies fall on different
                sides of zero, and below 0.01 there are too few of them
    waiting     the line through log(d) has an R^2 of at least 0.95
    relation    its typical error is at most 20% of the mean waiting time
    copies      exact copies are still exact copies after the training
    outgoing    the third way of Experiment 024.1 leaves the incoming weights of both copies alone and changes
                their outgoing ones. It holds when it forgets nothing but rounding (below 1e-14) and its
                gain at d = 0.1 is at least 80% of the gain of opposite changes. One exception is expected,
                the attention: a query is read only by its key and has no outgoing weights to change, so
                only the copies of the value can become different

A case in which doubling does not clearly help (the gain at d = 0.1 is below two standard errors) has no
learning to wait for. It is reported as such, and only forgetting and copies are judged.

One group of cases is there to break the waiting law. Chen, Kunin, Yamamura and Ganguli ("Stochastic
Collapse", 2023) show that very noisy training, with a high learning rate and small batches, can pull a
network towards identical neurons. The copies would then come together and never be useful. The ``noisy``
cases train after the doubling with SGD and batches of 8 at two learning rates.

Two one-seed pilots changed the design before the run: at first only the middle layer was doubled, which
did not help in most networks, and p was measured in one range for all activations. Networks with 8 layers
learned so slowly that most differences had no time to show their gain, so they are trained twice as long.
Doubling the inside of a single residual or transformer block hardly helped, so it is done in every block.

Everything else is as in Experiment 024.1: float64, the same batches for every difference, plain PyTorch
without growingnn. Every finished seed is one JSON file in OUTPUT, and ``summary.json`` and
``progress.json`` are rewritten after each one. A seed that is already there is not run again.

    python -m experiments.exp024_2_neuron_difference_deep
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import vmap

from experiments.exp024_1_neuron_difference import (
    ACTIVATIONS,
    DATA,
    VOCABULARY,
    Data,
    first_step_above,
    growth_rate_of_distance,
    straight_line,
    write_json,
)

OUTPUT = Path(__file__).parent / "output" / "exp024_2_neuron_difference_deep"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DIFFERENCES = [0.0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 10**-1.5, 0.1, 10**-0.5, 1.0]
WAYS_THAT_FORGET = ("opposite", "one_sided")
WAYS = (*WAYS_THAT_FORGET, "outgoing")  # opposite and outgoing are also trained
OUTGOING_DIFFERENCES = [1e-4, 1e-2, 0.1]  # the ones trained with changed outgoing weights
DIRECTIONS = 8  # random changes over which forgetting is averaged; the first one is also trained
EVALUATIONS = 100
WINDOW = 32  # tokens a transformer reads

Weights = dict[str, torch.Tensor]


# ---------------------------------------------------------------- data

def normal(generator: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=generator, device=DEVICE, dtype=torch.float64)


def synthetic_data(seed: int) -> Data:
    """The outputs of a random network with two hidden layers of 12 neurons."""
    generator = torch.Generator(DEVICE).manual_seed(seed)
    first, second, last = normal(generator, 12, 8), normal(generator, 12, 12) / 2, normal(generator, 4, 12) / 2
    inputs = normal(generator, 65_000, 8)
    targets = torch.tanh(torch.tanh(inputs @ first.T) @ second.T) @ last.T
    return Data(inputs[:60_000], targets[:60_000], inputs[60_000:], targets[60_000:])


def image_data(seed: int) -> Data:
    """Fashion-MNIST, 28 x 28 pixels."""
    from torchvision.datasets import FashionMNIST

    parts = []
    for train, count in ((True, 60_000), (False, 5_000)):
        dataset = FashionMNIST(DATA / "fashionm", train=train)
        pixels = dataset.data[:count].flatten(1).to(DEVICE, torch.float64) / 255
        parts += [(pixels - 0.286) / 0.353, dataset.targets[:count].to(DEVICE)]
    return Data(*parts)


def token_stream(split: str, tokens: int) -> torch.Tensor:
    return torch.load(DATA / "tinystories" / f"{split}_tokens.pt", mmap=True)["stream"][:tokens].long().to(DEVICE)


def text_data(seed: int) -> Data:
    """TinyStories: the token after the previous two."""
    parts = []
    for split, tokens in (("train", 2_000_000), ("validation", 5_002)):
        stream = token_stream(split, tokens)
        parts += [torch.stack((stream[:-2], stream[1:-1] + VOCABULARY), 1), stream[2:]]
    return Data(*parts)


def text_window_data(seed: int) -> Data:
    """TinyStories in windows: the next token at each of WINDOW places."""
    parts = []
    for split, windows in (("train", 100_000), ("validation", 200)):
        stream = token_stream(split, windows * WINDOW + 1)
        parts += [stream[:-1].view(windows, WINDOW), stream[1:].view(windows, WINDOW)]
    return Data(*parts)


@dataclass(frozen=True)
class Task:
    data: object
    inputs: int
    outputs: int
    batch: int
    learning_rate: float
    steps: int  # before the doubling, and again after it


TASKS = {
    "synthetic": Task(synthetic_data, 8, 4, 256, 0.005, 4_000),
    "images": Task(image_data, 784, 10, 256, 0.002, 6_000),
    "text": Task(text_data, 2 * VOCABULARY, VOCABULARY, 256, 0.01, 6_000),
    "text_windows": Task(text_window_data, VOCABULARY, VOCABULARY, 16, 0.01, 6_000),
}


# ---------------------------------------------------------------- cases

@dataclass(frozen=True)
class Case:
    """One network and task. *depth* counts hidden layers, or blocks for a residual network and a transformer.
    *doubled* names what is doubled: see ``widths`` of the network classes."""
    task: str
    activation: str
    network: str = "layers"
    depth: int = 4
    doubled: str = "every"
    width: int = 4  # of what is doubled, before the doubling
    other_width: int = 16
    optimizer: str = "adam"
    noisy_learning_rate: float = 0.0  # above 0: SGD with this rate and batches of 8 after the doubling
    longer: int = 1  # how many times the training steps of the task


ACTIVATION_OF_TASK = {"synthetic": "tanh", "images": "relu", "text": "gelu"}
CASES = {
    **{f"depth_{depth}_{task}": Case(task, activation, depth=depth, longer=2 if depth == 8 else 1)
       for task, activation in ACTIVATION_OF_TASK.items() for depth in (1, 2, 4, 8)},
    **{f"activation_{activation}_{task}": Case(task, activation)
       for task, activations in (("synthetic", ("relu", "gelu")), ("images", ("tanh", "gelu"))) for activation in activations},
    **{f"width_{width}_{task}": Case(task, ACTIVATION_OF_TASK[task], width=width)
       for task in ("images", "text") for width in (8, 16)},
    **{f"sgd_{task}": Case(task, ACTIVATION_OF_TASK[task], optimizer="sgd") for task in ("synthetic", "images")},
    **{f"only_{layer}_{task}": Case(task, ACTIVATION_OF_TASK[task], doubled=layer, width=2)
       for task in ("synthetic", "text") for layer in ("first", "middle", "last")},
    **{f"noisy_{rate}_{task}": Case(task, ACTIVATION_OF_TASK[task], depth=1, noisy_learning_rate=rate)
       for task in ("synthetic", "images") for rate in (0.01, 0.1)},
    "residual_inside": Case("images", "relu", network="residual", doubled="inside"),
    "residual_stream": Case("images", "relu", network="residual", doubled="stream"),
    "convolution": Case("images", "relu", network="convolution", depth=3, other_width=8),
    "transformer_token_vector": Case("text_windows", "gelu", network="transformer", depth=2, doubled="stream"),
    "transformer_attention": Case("text_windows", "gelu", network="transformer", depth=2, doubled="attention"),
    "transformer_feed_forward": Case("text_windows", "gelu", network="transformer", depth=2, doubled="feed_forward"),
}
SEEDS = 5


# ---------------------------------------------------------------- networks

@dataclass
class Width:
    """A set of neurons and the weights they touch, each with the axis that counts the neurons."""
    makers: dict[str, int] = field(default_factory=dict)  # their incoming weights: here the copies are made to differ
    copied: dict[str, int] = field(default_factory=dict)  # one value for each neuron: both copies get it
    readers: dict[str, int] = field(default_factory=dict)  # their outgoing weights: halved, so the sum stays


def rms_normalized(values: torch.Tensor) -> torch.Tensor:
    """Divided by the root mean square, which stays the same when every value is there twice."""
    return values / (values.square().mean(-1, keepdim=True) + 1e-6).sqrt()


class LayeredNetwork:
    """Hidden layers one after another. Doubled: the first, middle or last layer, or every one."""

    def __init__(self, case: Case) -> None:
        self.activation = ACTIVATIONS[case.activation]
        self.task, self.depth = TASKS[case.task], case.depth
        self.layers = {"first": [0], "middle": [case.depth // 2], "last": [case.depth - 1],
                       "every": list(range(case.depth))}[case.doubled]
        self.sizes = [case.width if layer in self.layers else case.other_width for layer in range(case.depth)]

    def new_weights(self, generator: torch.Generator) -> Weights:
        sizes = [self.task.inputs, *self.sizes, self.task.outputs]
        weights = {}
        for layer, (inputs, outputs) in enumerate(zip(sizes[:-1], sizes[1:])):
            scale = math.sqrt(inputs if layer or self.task.data is not text_data else 2)  # text: two tokens are read
            weights[f"weight{layer}"] = normal(generator, outputs, inputs) / scale
            weights[f"bias{layer}"] = torch.zeros(outputs, device=DEVICE, dtype=torch.float64)
        return weights

    def widths(self) -> list[Width]:
        return [Width({f"weight{layer}": 0}, {f"bias{layer}": 0}, {f"weight{layer + 1}": 1}) for layer in self.layers]

    def forward(self, weights: Weights, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.is_floating_point():
            values = inputs @ weights["weight0"].T
        else:
            values = weights["weight0"].T[inputs].sum(1)
        values = values + weights["bias0"]
        for layer in range(1, self.depth + 1):
            values = self.activation(values) @ weights[f"weight{layer}"].T + weights[f"bias{layer}"]
        return values


class ResidualNetwork:
    """Blocks that add to a stream of values. Doubled: the inside of every block, or the stream itself."""

    def __init__(self, case: Case) -> None:
        self.activation = ACTIVATIONS[case.activation]
        self.task, self.depth, self.doubled = TASKS[case.task], case.depth, case.doubled
        self.stream = case.width if case.doubled == "stream" else case.other_width
        self.inside = case.width if case.doubled == "inside" else case.other_width

    def new_weights(self, generator: torch.Generator) -> Weights:
        weights = {"enter": normal(generator, self.stream, self.task.inputs) / math.sqrt(self.task.inputs),
                   "leave": normal(generator, self.task.outputs, self.stream) / math.sqrt(self.stream)}
        for block in range(self.depth):
            weights[f"in{block}"] = normal(generator, self.inside, self.stream) / math.sqrt(self.stream)
            weights[f"bias{block}"] = torch.zeros(self.inside, device=DEVICE, dtype=torch.float64)
            weights[f"out{block}"] = normal(generator, self.stream, self.inside) / math.sqrt(self.inside * self.depth)
        return weights

    def widths(self) -> list[Width]:
        blocks = range(self.depth)
        if self.doubled == "inside":
            return [Width({f"in{block}": 0}, {f"bias{block}": 0}, {f"out{block}": 1}) for block in blocks]
        return [Width({"enter": 0, **{f"out{block}": 0 for block in blocks}}, {},
                      {"leave": 1, **{f"in{block}": 1 for block in blocks}})]

    def forward(self, weights: Weights, inputs: torch.Tensor) -> torch.Tensor:
        stream = inputs @ weights["enter"].T
        for block in range(self.depth):
            inside = self.activation(rms_normalized(stream) @ weights[f"in{block}"].T + weights[f"bias{block}"])
            stream = stream + inside @ weights[f"out{block}"].T
        return rms_normalized(stream) @ weights["leave"].T


class ConvolutionNetwork:
    """Convolutions that halve the picture, then the mean over the picture. Doubled: the channels of the middle one."""

    def __init__(self, case: Case) -> None:
        self.activation = ACTIVATIONS[case.activation]
        self.task, self.depth = TASKS[case.task], case.depth
        self.channels = [case.width if layer == case.depth // 2 else case.other_width for layer in range(case.depth)]

    def new_weights(self, generator: torch.Generator) -> Weights:
        weights, inputs = {}, 1
        for layer, outputs in enumerate(self.channels):
            weights[f"weight{layer}"] = normal(generator, outputs, inputs, 3, 3) / math.sqrt(9 * inputs / 2)
            weights[f"bias{layer}"] = torch.zeros(outputs, device=DEVICE, dtype=torch.float64)
            inputs = outputs
        weights["leave"] = normal(generator, self.task.outputs, inputs) / math.sqrt(inputs)
        return weights

    def widths(self) -> list[Width]:
        layer = self.depth // 2
        return [Width({f"weight{layer}": 0}, {f"bias{layer}": 0}, {f"weight{layer + 1}": 1})]

    def forward(self, weights: Weights, inputs: torch.Tensor) -> torch.Tensor:
        pictures = inputs.view(-1, 1, 28, 28)
        for layer in range(self.depth):
            pictures = self.activation(F.conv2d(pictures, weights[f"weight{layer}"], weights[f"bias{layer}"], stride=2, padding=1))
        return pictures.mean((2, 3)) @ weights["leave"].T


class Transformer:
    """Blocks of causal attention (one head) and a feed-forward step. Doubled: the token vector (the stream),
    or the inside of the attention or of the feed-forward step, in every block."""

    def __init__(self, case: Case) -> None:
        self.activation = ACTIVATIONS[case.activation]
        self.task, self.depth, self.doubled = TASKS[case.task], case.depth, case.doubled
        self.stream = case.width if case.doubled == "stream" else case.other_width
        self.attention = case.width if case.doubled == "attention" else case.other_width
        self.feed_forward = case.width if case.doubled == "feed_forward" else case.other_width

    def new_weights(self, generator: torch.Generator) -> Weights:
        into, out_of = math.sqrt(self.stream), math.sqrt(2 * self.depth)
        weights = {"tokens": normal(generator, self.task.inputs, self.stream),
                   "places": normal(generator, WINDOW, self.stream),
                   "leave": normal(generator, self.task.outputs, self.stream) / into}
        for block in range(self.depth):
            attention, feed_forward = self.attention, self.feed_forward
            for name in ("query", "key", "value"):
                weights[f"{name}{block}"] = normal(generator, attention, self.stream) / into
            weights[f"attention_out{block}"] = normal(generator, self.stream, attention) / math.sqrt(attention) / out_of
            weights[f"in{block}"] = normal(generator, feed_forward, self.stream) / into
            weights[f"bias{block}"] = torch.zeros(feed_forward, device=DEVICE, dtype=torch.float64)
            weights[f"out{block}"] = normal(generator, self.stream, feed_forward) / math.sqrt(feed_forward) / out_of
        return weights

    def widths(self) -> list[Width]:
        blocks = range(self.depth)
        if self.doubled == "attention":
            return [Width({f"{name}{block}": 0 for name in ("query", "key", "value")}, {}, {f"attention_out{block}": 1})
                    for block in blocks]
        if self.doubled == "feed_forward":
            return [Width({f"in{block}": 0}, {f"bias{block}": 0}, {f"out{block}": 1}) for block in blocks]
        writers = {f"{name}{block}": 0 for block in blocks for name in ("attention_out", "out")}
        readers = {f"{name}{block}": 1 for block in blocks for name in ("query", "key", "value", "in")}
        return [Width({"tokens": 1, "places": 1, **writers}, {}, {"leave": 1, **readers})]

    def forward(self, weights: Weights, inputs: torch.Tensor) -> torch.Tensor:
        length = inputs.shape[1]
        later = torch.ones(length, length, device=inputs.device, dtype=torch.bool).triu(1)
        stream = weights["tokens"][inputs] + weights["places"][:length]
        for block in range(self.depth):
            read = rms_normalized(stream)
            query, key, value = (read @ weights[f"{name}{block}"].T for name in ("query", "key", "value"))
            # the mean over the inside, not the sum, so that doubling the inside keeps the scores
            scores = query @ key.transpose(1, 2) / query.shape[-1] * math.sqrt(self.attention)
            attended = scores.masked_fill(later, -math.inf).softmax(-1) @ value
            stream = stream + attended @ weights[f"attention_out{block}"].T
            inside = self.activation(rms_normalized(stream) @ weights[f"in{block}"].T + weights[f"bias{block}"])
            stream = stream + inside @ weights[f"out{block}"].T
        return rms_normalized(stream) @ weights["leave"].T


NETWORKS = {"layers": LayeredNetwork, "residual": ResidualNetwork, "convolution": ConvolutionNetwork,
            "transformer": Transformer}


# ---------------------------------------------------------------- doubling

def neurons_first(weight: torch.Tensor, axis: int) -> torch.Tensor:
    """One row of numbers for every neuron."""
    return weight.movedim(axis, 0).flatten(1)


def random_directions(weights: Weights, sides: list[dict[str, int]], generator: torch.Generator) -> Weights:
    """A random change of every weight in *sides*, which holds for every width its makers or its readers. For
    each neuron it is as long as all its weights of that side together."""
    directions = {}
    for side in sides:
        random = {name: torch.randn(weights[name].shape, generator=generator, device=DEVICE, dtype=torch.float64)
                  for name in side}
        neuron_size = torch.cat([neurons_first(weights[name], axis) for name, axis in side.items()], 1).norm(dim=1)
        random_size = torch.cat([neurons_first(random[name], axis) for name, axis in side.items()], 1).norm(dim=1)
        for name, axis in side.items():
            shape = [1] * random[name].dim()
            shape[axis] = -1
            directions[name] = random[name] * (neuron_size / random_size).view(shape)
    return directions


def doubled(weights: Weights, widths: list[Width], directions: Weights, differences: list[float], way: str) -> Weights:
    """The weights of one network for every difference, stacked along a new first dimension. Along every
    doubled axis the first half are the first copies and the second half the second copies. *directions* are
    changes of the readers for the way ``outgoing``, otherwise of the makers."""
    networks = len(differences)
    result = {name: weight.expand(networks, *weight.shape) for name, weight in weights.items()}
    changes = {name: torch.tensor(differences, device=DEVICE, dtype=torch.float64).view(-1, *[1] * direction.dim()) * direction
               for name, direction in directions.items()}
    if way == "outgoing":
        for width in widths:
            for name, axis in width.readers.items():
                result[name] = torch.cat(((result[name] + changes[name]) / 2, (result[name] - changes[name]) / 2), axis + 1)
        for width in widths:
            for name, axis in width.makers.items():
                result[name] = torch.cat((result[name], result[name]), axis + 1)
    else:
        for width in widths:
            for name, axis in width.makers.items():
                first = result[name] + (changes[name] if way == "opposite" else 2 * changes[name])
                second = result[name] - changes[name] if way == "opposite" else result[name]
                result[name] = torch.cat((first, second), axis + 1)
        for width in widths:
            for name, axis in width.readers.items():
                result[name] = torch.cat((result[name] / 2, result[name] / 2), axis + 1)
    for width in widths:
        for name, axis in width.copied.items():
            result[name] = torch.cat((result[name], result[name]), axis + 1)
    return {name: weight.contiguous() for name, weight in result.items()}


def distance_between_copies(weights: Weights, widths: list[Width]) -> torch.Tensor:
    """For every network the mean over its pairs of |first - second| / |first + second|: d when just doubled
    by a change of the incoming weights."""
    distances = []
    for width in widths:
        halves = [weights[name].movedim(axis + 1, 1).flatten(2).chunk(2, 1) for name, axis in width.makers.items()]
        first, second = (torch.cat([pair[half] for pair in halves], 2) for half in (0, 1))
        distances.append((first - second).norm(dim=2) / (first + second).norm(dim=2))
    return torch.cat(distances, 1).mean(1)


# ---------------------------------------------------------------- losses and training

def losses(outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """The mean loss of every network: squared error for numbers, cross-entropy for classes and tokens."""
    if targets.is_floating_point():
        return (outputs - targets).square().flatten(1).mean(1)
    chosen = targets.expand(len(outputs), *targets.shape).unsqueeze(-1)
    return -outputs.log_softmax(-1).gather(-1, chosen).flatten(1).mean(1)


def distances_from_old_answers(outputs: torch.Tensor, old_outputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """As in Experiment 024.1: the squared difference for numbers, the Kullback-Leibler divergence for classes."""
    if targets.is_floating_point():
        return (outputs - old_outputs).square().flatten(1).mean(1)
    old, new = old_outputs.log_softmax(-1), outputs.log_softmax(-1)
    return (old.exp() * (old - new)).sum(-1).flatten(1).mean(1)


@torch.no_grad()
def validate(network, weights: Weights, data: Data, old_weights: Weights | None = None) -> torch.Tensor:
    """For every network the validation loss, or its distance from the answers of the network *old_weights*."""
    total, batch = 0.0, 50 if data.validation_inputs.shape[1:] == (WINDOW,) else 1_000
    for inputs, targets in zip(data.validation_inputs.split(batch), data.validation_targets.split(batch)):
        outputs = vmap(network.forward, (0, None))(weights, inputs)
        if old_weights is None:
            measured = losses(outputs, targets)
        else:
            measured = distances_from_old_answers(outputs, network.forward(old_weights, inputs), targets)
        total = total + measured * len(inputs)
    return total / len(data.validation_inputs)


def train(network, weights: Weights, data: Data, case: Case, batch_seed: int, steps: int, noisy: bool = False,
          evaluations: int = 0, widths: list[Width] | None = None) -> tuple[Weights, dict]:
    """Train every network on the same batches. They do not affect each other: the loss is their sum, and
    the optimizers treat every weight alone."""
    task = TASKS[case.task]
    weights = {name: weight.detach().clone().requires_grad_() for name, weight in weights.items()}
    batch = 8 if noisy else task.batch
    if noisy:
        optimizer = torch.optim.SGD(weights.values(), lr=case.noisy_learning_rate)
    elif case.optimizer == "adam":
        optimizer = torch.optim.Adam(weights.values(), lr=task.learning_rate)
    else:
        optimizer = torch.optim.SGD(weights.values(), lr=10 * task.learning_rate, momentum=0.9)
    generator = torch.Generator(DEVICE).manual_seed(batch_seed)
    history = {"steps": [], "loss": [], "distance": []}
    for step in range(steps + 1):
        if evaluations and step % max(1, steps // evaluations) == 0:
            current = {name: weight.detach() for name, weight in weights.items()}
            history["steps"].append(step)
            history["loss"].append(validate(network, current, data).tolist())
            history["distance"].append(distance_between_copies(current, widths).tolist())
        if step == steps:
            break
        chosen = torch.randint(len(data.inputs), (batch,), generator=generator, device=DEVICE)
        optimizer.zero_grad()
        losses(vmap(network.forward, (0, None))(weights, data.inputs[chosen]), data.targets[chosen]).sum().backward()
        optimizer.step()
    return {name: weight.detach() for name, weight in weights.items()}, history


def run_seed(case: Case, seed: int, steps: int | None = None, evaluations: int = EVALUATIONS) -> dict:
    task = TASKS[case.task]
    steps = steps or task.steps * case.longer
    data, network = task.data(seed), NETWORKS[case.network](case)
    generator = torch.Generator(DEVICE).manual_seed(seed)
    start = {name: weight.unsqueeze(0) for name, weight in network.new_weights(generator).items()}
    trained, _ = train(network, start, data, case, seed, steps)
    weights = {name: weight[0] for name, weight in trained.items()}
    widths = network.widths()
    incoming_directions = [random_directions(weights, [width.makers for width in widths], generator) for _ in range(DIRECTIONS)]
    outgoing_directions = [random_directions(weights, [width.readers for width in widths], generator) for _ in range(DIRECTIONS)]
    result = {"seed": seed, "loss_before": validate(network, trained, data).item(), "forgetting": {}, "loss_rise": {}}
    for way in WAYS:
        directions = outgoing_directions if way == "outgoing" else incoming_directions
        candidates = [doubled(weights, widths, direction, DIFFERENCES, way) for direction in directions]
        result["forgetting"][way] = [validate(network, candidate, data, weights).tolist() for candidate in candidates]
        result["loss_rise"][way] = [(validate(network, candidate, data) - result["loss_before"]).tolist()
                                    for candidate in candidates]
    opposite = doubled(weights, widths, incoming_directions[0], DIFFERENCES, "opposite")
    outgoing = doubled(weights, widths, outgoing_directions[0], OUTGOING_DIFFERENCES, "outgoing")
    together = {name: torch.cat((opposite[name], outgoing[name])) for name in opposite}
    _, history = train(network, together, data, case, 2_000 + seed, steps, case.noisy_learning_rate > 0, evaluations, widths)
    first_outgoing = len(DIFFERENCES)
    return result | {"steps": history["steps"]} | {
        name: [row[:first_outgoing] for row in history[name]] for name in ("loss", "distance")} | {
        f"outgoing_{name}": [row[first_outgoing:] for row in history[name]] for name in ("loss", "distance")}


# ---------------------------------------------------------------- analysis

def expected_power(case: Case, way: str) -> int:
    """With opposite changes 3 where ReLU sees the two copies one by one. It does not in a doubled stream:
    there every reader adds the copies up first, and only the normalization, which is smooth, sees them."""
    if way == "one_sided":
        return 2
    return 3 if case.activation == "relu" and case.doubled != "stream" else 4


def measured_power(forgetting: np.ndarray, smaller: float, larger: float) -> float:
    """p of forgetting = C d^p between two of the differences."""
    growth = forgetting[DIFFERENCES.index(larger)] / forgetting[DIFFERENCES.index(smaller)]
    return math.log(growth) / math.log(larger / smaller)


def steps_to_half(steps: np.ndarray, gain: np.ndarray, half: np.ndarray) -> np.ndarray:
    """For every seed and difference the step at which the gain reaches *half* of that seed; nan if never."""
    seeds, _, differences = gain.shape
    return np.array([[first_step_above(steps, gain[seed, :, column], half[seed]) for column in range(differences)]
                     for seed in range(seeds)])


def mean_over_seeds(waiting: np.ndarray) -> list[float | None]:
    """None where a seed never got there."""
    return [None if np.isnan(column).any() else float(column.mean()) for column in waiting.T]


def waiting_law(waiting: np.ndarray) -> dict | None:
    """The line through log(d) for the differences up to 0.04 that every seed reached, or None with fewer than 4."""
    differences = np.array(DIFFERENCES)
    used = (differences > 0) & (differences < 0.04) & ~np.isnan(waiting).any(0)
    if used.sum() < 4:
        return None
    return straight_line(np.log(differences[used]), waiting[:, used].mean(0)) | {"points": int(used.sum())}


def analyse_case(case: Case, runs: list[dict]) -> dict:
    differences = np.array(DIFFERENCES)
    steps = np.array(runs[0]["steps"], dtype=float)
    loss, distance, outgoing_loss = (np.array([run[name] for run in runs])  # seed, evaluation, difference
                                     for name in ("loss", "distance", "outgoing_loss"))
    gain, outgoing_gain = loss[:, :, :1] - loss, loss[:, :, :1] - outgoing_loss
    forgetting = {way: np.array([run["forgetting"][way] for run in runs]).mean((0, 1)) for way in WAYS}
    powers_of_small = {way: measured_power(forgetting[way], 1e-3, 1e-2) for way in WAYS_THAT_FORGET}
    powers_up_to_tenth = {way: measured_power(forgetting[way], 1e-2, 0.1) for way in WAYS_THAT_FORGET}
    judged = powers_up_to_tenth if case.activation == "relu" else powers_of_small
    gain_at_tenth = gain[:, -1, DIFFERENCES.index(0.1)]
    standard_error = float(gain_at_tenth.std(ddof=1) / math.sqrt(len(runs))) if len(runs) > 1 else math.inf
    summary = {
        "settings": asdict(case), "seeds": len(runs), "differences": DIFFERENCES, "steps": steps.tolist(),
        "loss_before": float(np.mean([run["loss_before"] for run in runs])),
        "loss_of_exact_copies": float(loss[:, -1, 0].mean()),
        "forgetting": {way: values.tolist() for way, values in forgetting.items()},
        "loss_rise": {way: np.array([run["loss_rise"][way] for run in runs]).mean((0, 1)).tolist() for way in WAYS},
        "gain": gain.mean(0).tolist(),
        "gain_at_tenth": float(gain_at_tenth.mean()), "gain_standard_error": standard_error,
        "power_of_small_differences": powers_of_small, "power_up_to_a_tenth": powers_up_to_tenth, "power": judged,
        "expected_power": {way: expected_power(case, way) for way in WAYS_THAT_FORGET},
        "outgoing_differences": OUTGOING_DIFFERENCES, "outgoing_gain": outgoing_gain.mean(0).tolist(),
        "distance_at_the_end": distance[:, -1].mean(0).tolist(),
        "distance_of_exact_copies": float(distance[:, -1, 0].max()),
        "rate_from_distance": [growth_rate_of_distance(steps, distance[seed], differences) for seed in range(len(runs))],
    }
    holds = {"forgetting": all(abs(judged[way] - expected_power(case, way)) <= 0.25 for way in WAYS_THAT_FORGET),
             "copies": summary["distance_of_exact_copies"] < 1e-6}
    summary["doubling_helps"] = bool(gain_at_tenth.mean() > 2 * standard_error)
    if summary["doubling_helps"]:
        half = gain[:, -1].max(1) / 2
        waiting, outgoing_waiting = steps_to_half(steps, gain, half), steps_to_half(steps, outgoing_gain, half)
        law = waiting_law(waiting)
        summary["waiting"], summary["outgoing_waiting"] = mean_over_seeds(waiting), mean_over_seeds(outgoing_waiting)
        share = outgoing_gain[:, -1, OUTGOING_DIFFERENCES.index(0.1)].mean() / gain_at_tenth.mean()
        summary["outgoing_share_of_gain"] = float(share)
        holds["outgoing"] = np.abs(forgetting["outgoing"]).max() < 1e-14 and share >= 0.8
        summary["waiting_law"] = law
        holds["waiting"] = law is not None and law["r_squared"] >= 0.95
        holds["relation"] = False
        if law is not None:
            used = (differences >= 0.0009) & (differences < 0.4) & ~np.isnan(waiting).any(0)
            power = powers_up_to_tenth["opposite"]
            scale = forgetting["opposite"][DIFFERENCES.index(1e-2)] / 1e-2**power
            predicted = law["intercept"] + law["slope"] / power * np.log(forgetting["opposite"][used] / scale)
            measured = waiting[:, used].mean(0)
            summary["relation_error"] = float(np.sqrt(np.mean((predicted - measured) ** 2)) / measured.mean())
            holds["relation"] = summary["relation_error"] <= 0.2
    summary["holds"] = {name: bool(value) for name, value in holds.items()}
    return summary


def analyse(output: Path, status: str, done: int, total: int) -> dict:
    """The summary of every case with at least one finished seed."""
    summary = {"status": status, "done": done, "total": total,
               "updated_at": datetime.now().isoformat(timespec="seconds"), "cases": {}}
    for name, case in CASES.items():
        runs = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((output / "runs").glob(f"{name}-seed*.json"))]
        if runs:
            summary["cases"][name] = analyse_case(case, runs)
    write_json(output / "summary.json", summary)
    return summary


# ---------------------------------------------------------------- running

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--seeds", type=int, default=SEEDS)
    parser.add_argument("--steps", type=int, help="training steps of every case, instead of the number in TASKS")
    arguments = parser.parse_args()
    started_at, started = datetime.now().isoformat(timespec="seconds"), time.time()
    # every case gets its first seed before any gets its second, so a partial run already covers all cases
    units = [(name, seed) for seed in range(arguments.seeds) for name in arguments.cases]
    for done, (name, seed) in enumerate(units):
        write_json(arguments.output / "progress.json", {
            "status": "running", "done": done, "total": len(units), "now": f"{name} seed {seed}", "started_at": started_at,
            "updated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_seconds": round(time.time() - started)})
        path = arguments.output / "runs" / f"{name}-seed{seed}.json"
        if path.is_file():
            print(f"SKIP {name} seed {seed}: already there", flush=True)
            continue
        unit_started = time.time()
        result = run_seed(CASES[name], seed, arguments.steps)
        write_json(path, result)
        final = result["loss"][-1]
        print(f"DONE {name} seed {seed} in {time.time() - unit_started:.0f}s: loss before {result['loss_before']:.4f}, at the end "
              f"{final[0]:.4f} with exact copies, {final[DIFFERENCES.index(0.1)]:.4f} with d = 0.1", flush=True)
        analyse(arguments.output, "running", done + 1, len(units))
    analyse(arguments.output, "complete", len(units), len(units))
    write_json(arguments.output / "progress.json", {
        "status": "complete", "done": len(units), "total": len(units), "started_at": started_at,
        "updated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_seconds": round(time.time() - started)})


if __name__ == "__main__":
    main()
