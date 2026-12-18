"""Experiment 024.2: do the formulas of one doubled layer hold for other layer sizes and other growth factors?

Experiment 024.1 doubled a layer of 4 neurons. It found how the copy gap d, the size of the change of each copy
as a part of the neuron's own size, decides what the network learns and what it forgets:

    learning   = E + G log10(1 + d / s)
    forgetting = C d^p

This experiment changes the layer and asks which of the letters E, G, s, C and p change with it. It has three steps:

    step 1  layer size      layers of 2 to 96 neurons (SIZES), all doubled
    step 2  growth factor   a layer of 8 neurons, grown 1.25 to 5 times (FACTORS)
    step 3  both together   pairs of a size and a factor that steps 1 and 2 did not contain (PAIRS). Their letters are
                            predicted from steps 1 and 2 and written to ``predictions_<task>.json`` before the first
                            pair is trained

How a layer grows: with factor 3 every neuron becomes three copies, with factor 1.5 every second neuron becomes two
and the others stay alone. Every copy of a neuron with weights w becomes w + d v. The changes v of the copies of one
neuron are random, as long as w, equally far from each other, and their sum is zero. With two copies these are the
opposite changes of Experiment 024.1. The next layer reads every copy with an equal part of its old weight, so with
d = 0 the network computes exactly what it did.

Everything is looked at from the layer that grows:

    forgetting  the change of the signal that the next layer receives from this layer, right after the growth: its
                squared size as a part of how much the signal varies between examples. The distance between the
                answers, the measure of Experiment 024.1, is saved too
    learning    the loss right before the growth minus the loss after the training that follows. The networks have one
                hidden layer, so what trains is only the grown layer and the layer that reads it

A pilot with one network of every kind, before the run, decided two things. Freezing the next layer, to leave all
learning to the grown layer, hid most of it: 0.007 instead of 0.147 on text, because the copies become useful only when
the next layer can read them differently. So everything trains. And on images a layer of 64 neurons has almost nothing
left to learn, so made-up data was added on which every size can still learn.

The tasks, the training before the growth and the number of steps after it are those of Experiment 024.1, the same for
every size and factor. Only the made-up data is new: it comes from a random network of 128 neurons instead of 12, and
its steps after the growth follow the same rule (the moment when the best copy gap has brought a third of what it brings
after a long training, here for 8 neurons doubled).

The letters are fitted from the smallest copy gap to the best one, as in report 021. A layer gets letters only when its
learning really rises: at the best copy gap it must be above exact copies by more than 3 standard errors.

The rule of the prediction, written down before the run: size and factor act on their own, so

    letter(size, factor) = letter(size, 2) * letter(8, factor) / letter(8, 2)      for G, s, C and the best copy gap
    letter(size, factor) = letter(size, 2) + letter(8, factor) - letter(8, 2)      for E and p

It is compared with the simplest guess, that every layer has the letters of 8 neurons doubled.

Text trains on the GPU and the other tasks on the CPU, where each is fastest, so the two can run at the same time:

    python -m experiments.exp024_2_layer_size_and_growth --tasks language
    python -m experiments.exp024_2_layer_size_and_growth --tasks synthetic images images_sgd
    python -m experiments.exp024_2_layer_size_and_growth --only-analyse

Every finished network is one JSON file in OUTPUT, and is not run again. The networks come in rounds, one of every
layer of steps 1 and 2 in each round and then one of every pair, so a run that is stopped early has seen the layers of
a step equally often. After ``--hours`` no new network starts. ``summary_<task>.json``, ``progress_<device>.json`` and
the charts are rewritten during the run.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import time
from collections.abc import Callable, Iterator
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from experiments.exp024_1_neuron_difference import (
    ACTIVATIONS,
    BATCH,
    CASES,
    FIXED_STEPS,
    FORGETTING_FORMULAS,
    LEARNING_FORMULAS,
    Case,
    Data,
    Weights,
    case_settings,
    distances_from_old_answers,
    error_on_left_out_points,
    fitted_parameters,
    losses,
    write_json,
)

OUTPUT = Path(__file__).parent / "output" / "exp024_2_layer_size_and_growth"
DEVICES = {"synthetic": "cpu", "images": "cpu", "images_sgd": "cpu", "language": "cuda"}  # where each trains fastest
WORKERS, THREADS_OF_A_WORKER = {"cpu": 9, "cuda": 2}, 2
NETWORKS = {"synthetic": 100, "images": 100, "images_sgd": 100, "language": 30}  # for every layer

GAPS = [0.0, 1e-6, 2e-6, 5e-6, 1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 3e-3, 5e-3, 7e-3,
        *(hundredths / 100 for hundredths in (
            *range(1, 11), 12, 14, 16, 18, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 100, 150, 200))]
EXAMPLE_GAP = 0.1
RANDOM_CHANGES = 8  # over which the forgetting is averaged; the first one is also trained
FORGETTING_EXAMPLES = 2_000
TRAINING_EXAMPLES = 8_000  # on which the training loss is measured
EVALUATIONS = 5  # of the validation loss after the growth
EXAMPLES_AT_ONCE = 250
RESAMPLES = 200  # of the networks, for the range of every letter
CLEAR_RISE = 3  # standard errors

LETTERS = ("E", "G", "s", "C", "p", "best_gap")
ADDED_LETTERS = ("E", "p")  # predicted by a sum; the others by a product


@dataclass(frozen=True)
class Growth:
    """One layer and how much it grows."""
    neurons: int
    factor: float

    def __str__(self) -> str:
        return f"{self.neurons}x{self.factor:g}"


SIZES = (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96)
FACTORS = (1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
CENTER = Growth(8, 2.0)  # in both steps
GROWTHS_OF_A_STEP = {
    "size": [Growth(neurons, CENTER.factor) for neurons in SIZES],
    "factor": [Growth(CENTER.neurons, factor) for factor in FACTORS],
    "pair": [*(Growth(neurons, factor) for neurons in (4, 16, 32) for factor in (1.5, 3.0, 4.0, 5.0)),
             Growth(64, 1.5), Growth(64, 3.0)],  # 64 neurons grown more would take too long
}
AXES = list(dict.fromkeys(GROWTHS_OF_A_STEP["size"] + GROWTHS_OF_A_STEP["factor"]))
PAIRS = GROWTHS_OF_A_STEP["pair"]


# ---------------------------------------------------------------- small networks and how they grow

def data_from_a_big_network(seed: int) -> Data:
    """The outputs of a random network with 128 neurons, which the networks here can only approximate. They are
    as large as those of the 12 neurons in Experiment 024.1."""
    generator = torch.Generator().manual_seed(seed)
    layer, next_layer, inputs, validation_inputs = (
        torch.randn(*shape, generator=generator, dtype=torch.float64)
        for shape in ((128, 8), (4, 128), (60_000, 8), (8_000, 8)))
    next_layer = next_layer * math.sqrt(12 / 128)
    return Data(inputs, torch.tanh(inputs @ layer.T) @ next_layer.T,
                validation_inputs, torch.tanh(validation_inputs @ layer.T) @ next_layer.T)


TASKS = {name: CASES[name] for name in ("images", "images_sgd", "language")} | {
    "synthetic": replace(CASES["synthetic"], data=data_from_a_big_network)}
STEPS_AFTER = {**FIXED_STEPS, "synthetic": 100}  # the rule gave 82 steps, rounded to 50


@functools.lru_cache(maxsize=2)
def data_on_device(data: Callable[[int], Data], seed: int, device: str) -> Data:
    made = data(seed)
    return Data(*(tensor.to(device) for tensor in (
        made.inputs, made.targets, made.validation_inputs, made.validation_targets)))


def data_of(task: str, seed: int, device: str) -> Data:
    """The data of a task, kept by every worker. Only the made-up data is another one for every seed."""
    return data_on_device(TASKS[task].data, seed if task == "synthetic" else 0, device)


def new_network(case: Case, neurons: int, seed: int, device: str) -> Weights:
    generator = torch.Generator(device).manual_seed(seed)
    layer = torch.randn(1, neurons, case.input_size, generator=generator, device=device, dtype=torch.float64)
    next_layer = torch.randn(1, case.output_size, neurons, generator=generator, device=device, dtype=torch.float64)
    return [layer / math.sqrt(case.input_size), torch.zeros_like(layer[:, :, :1]),
            next_layer / math.sqrt(neurons), torch.zeros_like(next_layer[:, :, :1])]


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


def grown_networks(weights: Weights, changes: torch.Tensor, gaps: list[float], copies: list[int]) -> Weights:
    """One grown network for every copy gap. The copies of a neuron stand next to each other."""
    layer, layer_bias, next_layer, next_layer_bias = weights
    device = layer.device
    neuron_of_copy = torch.repeat_interleave(torch.arange(len(copies), device=device), torch.tensor(copies, device=device))
    part_of_old_weight = 1 / torch.tensor(copies, device=device, dtype=layer.dtype)[neuron_of_copy]
    gap = torch.tensor(gaps, device=device, dtype=layer.dtype).view(-1, 1, 1)
    return [layer[:, neuron_of_copy] + gap * changes, layer_bias[:, neuron_of_copy].repeat(len(gaps), 1, 1),
            (next_layer[:, :, neuron_of_copy] * part_of_old_weight).repeat(len(gaps), 1, 1),
            next_layer_bias.repeat(len(gaps), 1, 1)]


def largest_distance_between_copies(layer: torch.Tensor, copies: list[int]) -> float:
    """The largest difference between a weight of a copy and the same weight of the first copy of its neuron."""
    largest, first = 0.0, 0
    for count in copies:
        largest = max(largest, (layer[first:first + count] - layer[first]).abs().max().item())
        first += count
    return largest


# ---------------------------------------------------------------- training and measuring

@torch.no_grad()
def mean_losses(weights: Weights, inputs: torch.Tensor, targets: torch.Tensor, activation: str) -> list[float]:
    total = 0.0
    for some_inputs, some_targets in zip(inputs.split(EXAMPLES_AT_ONCE), targets.split(EXAMPLES_AT_ONCE)):
        total = total + losses(network_outputs(weights, some_inputs, activation), some_targets) * len(some_inputs)
    return (total / len(inputs)).tolist()


def train(weights: Weights, data: Data, case: Case, steps: int, batch_seed: int, evaluations: int = 0) -> tuple[Weights, dict]:
    """Train every network on the same batches. The networks do not affect each other: the loss is their sum, and the
    optimizers treat every weight alone."""
    weights = [weight.detach().clone().requires_grad_() for weight in weights]
    if case.optimizer == "adam":
        optimizer = torch.optim.Adam(weights, lr=case.learning_rate)
    else:
        optimizer = torch.optim.SGD(weights, lr=case.learning_rate, momentum=0.9)
    generator = torch.Generator(data.inputs.device).manual_seed(batch_seed)
    history = {"steps": [], "loss": []}
    for step in range(steps + 1):
        if evaluations and step % (steps // evaluations) == 0:
            history["steps"].append(step)
            history["loss"].append(mean_losses(weights, data.validation_inputs, data.validation_targets, case.activation))
        if step == steps:
            break
        chosen = torch.randint(len(data.inputs), (BATCH,), generator=generator, device=data.inputs.device)
        optimizer.zero_grad()
        losses(network_outputs(weights, data.inputs[chosen], case.activation), data.targets[chosen]).sum().backward()
        optimizer.step()
    return [weight.detach() for weight in weights], history


@torch.no_grad()
def forgetting(network: Weights, grown: Weights, data: Data, activation: str) -> dict[str, list[float]]:
    """What every grown network lost before any training, against the network it was made from."""
    changed, answer_distance, old_signals = 0.0, 0.0, []
    inputs, targets = data.validation_inputs[:FORGETTING_EXAMPLES], data.validation_targets[:FORGETTING_EXAMPLES]
    for some_inputs, some_targets in zip(inputs.split(EXAMPLES_AT_ONCE), targets.split(EXAMPLES_AT_ONCE)):
        old, new = (signal_to_next_layer(weights, some_inputs, activation) for weights in (network, grown))
        old_signals.append(old)
        changed = changed + ((new - old) ** 2).sum((1, 2))
        answer_distance = answer_distance + len(some_inputs) * distances_from_old_answers(
            (new + grown[3]).transpose(1, 2), (old + network[3]).transpose(1, 2), some_targets)
    old = torch.cat(old_signals, 2)
    variation = ((old - old.mean(2, keepdim=True)) ** 2).sum()
    return {"layer": (changed / variation).tolist(), "answers": (answer_distance / len(inputs)).tolist()}


@functools.lru_cache(maxsize=2)
def trained_small_network(task: str, neurons: int, seed: int, device: str) -> Weights:
    """The network before the growth, kept for the next growth factor of the same layer."""
    case = TASKS[task]
    network, _ = train(new_network(case, neurons, seed, device), data_of(task, seed, device), case, case.steps, batch_seed=seed)
    return network


def measure_network(task: str, growth: Growth, seed: int, device: str) -> dict:
    """Train one small network, grow its layer with every copy gap, and measure the forgetting and the learning."""
    case, data, copies = TASKS[task], data_of(task, seed, device), copies_of_every_neuron(growth)
    validation = (data.validation_inputs, data.validation_targets, case.activation)
    training = (data.inputs[:TRAINING_EXAMPLES], data.targets[:TRAINING_EXAMPLES], case.activation)
    network = trained_small_network(task, growth.neurons, seed, device)
    generator = torch.Generator(device).manual_seed(1_000 + seed)
    changes = [changes_that_cancel_out(network[0][0], copies, generator) for _ in range(RANDOM_CHANGES)]
    measured = [forgetting(network, grown_networks(network, change, GAPS, copies), data, case.activation)
                for change in changes]
    trained, history = train(grown_networks(network, changes[0], GAPS, copies), data, case, STEPS_AFTER[task],
                             2_000 + seed, EVALUATIONS)
    not_grown, _ = train(network, data, case, STEPS_AFTER[task], 2_000 + seed)
    return {"seed": seed, "gaps": GAPS, "loss_before": mean_losses(network, *validation)[0],
            "training_loss_before": mean_losses(network, *training)[0],
            "forgetting": {name: np.mean([row[name] for row in measured], 0).tolist() for name in measured[0]},
            **history, "training_loss": mean_losses(trained, *training),
            "loss_without_growth": mean_losses(not_grown, *validation)[0],
            "distance_of_exact_copies": largest_distance_between_copies(trained[0][0], copies)}


# ---------------------------------------------------------------- the letters of one layer

def learning_formula(letters: dict, gaps: np.ndarray) -> np.ndarray:
    return letters["E"] + letters["G"] * np.log10(1 + gaps / letters["s"])


def forgetting_formula(letters: dict, gaps: np.ndarray) -> np.ndarray:
    return letters["C"] * gaps ** letters["p"]


def fitted_letters(gaps: np.ndarray, learning: np.ndarray, forgetting: np.ndarray, start: dict | None = None) -> dict | None:
    """The letters of both formulas, fitted up to the best copy gap; None when the learning does not rise.
    *start* are letters found earlier, to fit from there only, which is faster."""
    extra, best = learning - learning[0], int(learning.argmax())
    rising, forgotten = np.arange(1, best + 1), np.flatnonzero((gaps >= 0.001) & (gaps <= gaps[best]))
    if len(rising) < 4 or len(forgotten) < 4:
        return None
    start_size, start_power = None, None
    if start:
        start_size = np.array([start["G"] / math.log(10), start["s"]])
        start_power = np.array([start["C"], start["p"]])
    size, first = fitted_parameters(LEARNING_FORMULAS["logarithm"], gaps[rising], extra[rising], False, start_size)
    scale, power = fitted_parameters(FORGETTING_FORMULAS["power"], gaps[forgotten], forgetting[forgotten], True, start_power)
    return {"E": float(learning[0]), "G": float(size * math.log(10)), "s": float(first), "C": float(scale),
            "p": float(power), "best_gap": float(gaps[best])}


def range_of_letters(gaps: np.ndarray, learning: np.ndarray, forgetting: np.ndarray, letters: dict) -> dict:
    """The range that holds 95% of the letters when the networks are drawn again, with every network allowed more than once."""
    random, found = np.random.default_rng(0), []
    for _ in range(RESAMPLES):
        drawn = random.integers(len(learning), size=len(learning))
        again = fitted_letters(gaps, learning[drawn].mean(0), forgetting[drawn].mean(0), start=letters)
        if again:
            found.append([again[name] for name in LETTERS])
    if not found:
        return {}
    low, high = np.percentile(found, [2.5, 97.5], axis=0)
    return {name: [float(low[place]), float(high[place])] for place, name in enumerate(LETTERS)}


def errors_of_formulas(gaps: np.ndarray, learning: np.ndarray, forgetting: np.ndarray, best_gap: float) -> dict:
    """How well every candidate formula predicts copy gaps it has not seen."""
    rising = (gaps > 0) & (gaps <= best_gap)
    forgotten = (gaps >= 0.001) & (gaps <= best_gap)
    return {"learning": {name: error_on_left_out_points(formula, gaps[rising], learning[rising] - learning[0], False)
                         for name, formula in LEARNING_FORMULAS.items()},
            "forgetting": {name: error_on_left_out_points(formula, gaps[forgotten], forgetting[forgotten], True)
                           for name, formula in FORGETTING_FORMULAS.items()}}


def share_at_example_gap(gaps: np.ndarray, values: np.ndarray, best_gap: float) -> float:
    """The value at the example gap as a part of the value at the best copy gap; exact copies are 0."""
    example, best = np.flatnonzero(gaps == EXAMPLE_GAP)[0], np.flatnonzero(gaps == best_gap)[0]
    return float((values[example] - values[0]) / (values[best] - values[0]))


def rises_clearly(learning: np.ndarray) -> bool:
    """Whether the learning at the best copy gap is above that of exact copies by more than CLEAR_RISE standard
    errors. Two networks are too few to tell."""
    extra = learning[:, learning.mean(0).argmax()] - learning[:, 0]
    return len(extra) < 3 or bool(extra.mean() > CLEAR_RISE * extra.std(ddof=1) / math.sqrt(len(extra)))


def analyse_layer(runs: list[dict], thorough: bool) -> dict:
    """The mean learning and forgetting of one layer for every copy gap, and its letters. *thorough* adds the ranges of
    the letters and the errors of all formulas, which take too long to repeat during a run."""
    gaps = np.array(runs[0]["gaps"])
    before = np.array([run["loss_before"] for run in runs])
    during = before[:, None, None] - np.array([run["loss"] for run in runs])  # network, evaluation, gap
    learning = during[:, -1]
    on_training_data = np.array([run["training_loss_before"] - np.array(run["training_loss"]) for run in runs])
    forgetting_of_layer = np.array([run["forgetting"]["layer"] for run in runs])
    summary = {"networks": len(runs), "gaps": gaps.tolist(), "steps": runs[0]["steps"],
               "loss_before": float(before.mean()),
               "learning": learning.mean(0).tolist(),
               "learning_during_training": during.mean(0).tolist(),
               "learning_standard_error": (learning.std(0, ddof=1) / math.sqrt(len(runs))).tolist() if len(runs) > 1 else None,
               "learning_on_training_data": on_training_data.mean(0).tolist(),
               "learning_without_growth": float((before - [run["loss_without_growth"] for run in runs]).mean()),
               "forgetting": forgetting_of_layer.mean(0).tolist(),
               "forgetting_of_answers": np.mean([run["forgetting"]["answers"] for run in runs], 0).tolist(),
               "distance_of_exact_copies": max(run["distance_of_exact_copies"] for run in runs),
               "rises_clearly": rises_clearly(learning), "letters": None}
    if summary["rises_clearly"]:
        summary["letters"] = fitted_letters(gaps, learning.mean(0), forgetting_of_layer.mean(0))
    if summary["letters"]:
        best = summary["letters"]["best_gap"]
        summary["learning_at_example_gap"] = share_at_example_gap(gaps, learning.mean(0), best)
        summary["forgetting_at_example_gap"] = share_at_example_gap(gaps, forgetting_of_layer.mean(0), best)
        if thorough:
            summary["range_of_letters"] = range_of_letters(gaps, learning, forgetting_of_layer, summary["letters"])
            summary["errors"] = errors_of_formulas(gaps, learning.mean(0), forgetting_of_layer.mean(0), best)
    return summary


# ---------------------------------------------------------------- step 3: the letters of a pair from steps 1 and 2

def predicted_letters(letters_of: dict[str, dict], pair: Growth) -> dict | None:
    """The rule of the module docstring; None when one of the three layers has no letters."""
    sources = [letters_of.get(str(growth)) for growth in (
        Growth(pair.neurons, CENTER.factor), Growth(CENTER.neurons, pair.factor), CENTER)]
    if None in sources:
        return None
    of_size, of_factor, of_center = sources
    return {name: of_size[name] + of_factor[name] - of_center[name] if name in ADDED_LETTERS
            else of_size[name] * of_factor[name] / of_center[name] for name in LETTERS}


def predictions_for_pairs(layers: dict[str, dict]) -> dict:
    """The letters of every pair and the simplest guess, from the layers of steps 1 and 2."""
    letters_of = {str(growth): layers[str(growth)]["letters"] for growth in AXES if str(growth) in layers}
    return {"simplest_guess": letters_of.get(str(CENTER)),
            "pairs": {str(pair): predicted_letters(letters_of, pair) for pair in PAIRS}}


def errors_of_letters(layer: dict, letters: dict) -> dict:
    """How far the curves drawn from *letters* are from the measured means, up to the measured best copy gap: for the
    learning as a part of the best learning, for the forgetting as a factor minus 1."""
    gaps, learning, forgotten = (np.array(layer[name]) for name in ("gaps", "learning", "forgetting"))
    rising = (gaps > 0) & (gaps <= layer["letters"]["best_gap"])
    measured = rising & (gaps >= 0.001)
    missed = learning_formula(letters, gaps[rising]) - learning[rising]
    factors = np.log(forgetting_formula(letters, gaps[measured]) / forgotten[measured])
    return {"learning": float(np.sqrt(np.mean(missed**2)) / (learning.max() - learning[0])),
            "forgetting": float(math.expm1(np.sqrt(np.mean(factors**2))))}


def compare_predictions(layers: dict[str, dict], predictions: dict) -> dict:
    """For every finished pair, the errors of the predicted letters, of the simplest guess, and of its own fit."""
    compared = {}
    for pair, predicted in predictions["pairs"].items():
        layer = layers.get(pair)
        if predicted and layer and layer["letters"]:
            compared[pair] = {"predicted": errors_of_letters(layer, predicted),
                              "simplest_guess": errors_of_letters(layer, predictions["simplest_guess"]),
                              "own_fit": errors_of_letters(layer, layer["letters"])}
    return compared


# ---------------------------------------------------------------- files, summaries and a chart

def unit_path(output: Path, task: str, growth: Growth, seed: int) -> Path:
    return output / "runs" / task / str(growth) / f"network{seed:03d}.json"


def unit_settings(task: str) -> dict:
    """What a saved network must have been made with to be used again."""
    return case_settings(TASKS[task]) | {
        "steps_after": STEPS_AFTER[task], "random_changes": RANDOM_CHANGES, "forgetting_examples": FORGETTING_EXAMPLES}


def read_finished(output: Path, task: str, growth: Growth) -> list[dict]:
    folder = unit_path(output, task, growth, 0).parent
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("network*.json"))]


def write_summary(output: Path, task: str, layers: dict[str, dict], status: str) -> dict:
    summary = {"status": status, "updated_at": datetime.now().isoformat(timespec="seconds"),
               "settings": unit_settings(task), "center": str(CENTER),
               "steps": {step: [str(growth) for growth in growths] for step, growths in GROWTHS_OF_A_STEP.items()},
               "networks": sum(layer["networks"] for layer in layers.values()),
               "networks_planned": NETWORKS[task] * len(AXES + PAIRS), "layers": layers}
    predictions = output / f"predictions_{task}.json"
    if predictions.is_file():
        summary["predictions"] = json.loads(predictions.read_text(encoding="utf-8"))
        summary["errors_of_predictions"] = compare_predictions(layers, summary["predictions"])
    write_json(output / f"summary_{task}.json", summary)
    return summary


def analyse_task(output: Path, task: str, status: str, thorough: bool) -> dict:
    """The summary of a task from every network saved so far."""
    layers = {}
    for growth in AXES + PAIRS:
        runs = read_finished(output, task, growth)
        if runs:
            layers[str(growth)] = analyse_layer(runs, thorough)
    return write_summary(output, task, layers, status)


def draw_letters(output: Path, tasks: list[str]) -> None:
    """Every letter against the layer size and against the growth factor."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for task in tasks:
        layers = json.loads((output / f"summary_{task}.json").read_text(encoding="utf-8"))["layers"]
        figure, axes = plt.subplots(2, len(LETTERS), figsize=(3 * len(LETTERS), 5.6), squeeze=False)
        for row, step in enumerate(("size", "factor")):
            shown = [growth for growth in GROWTHS_OF_A_STEP[step] if str(growth) in layers and layers[str(growth)]["letters"]]
            for axis, letter in zip(axes[row], LETTERS):
                axis.plot([growth.neurons if step == "size" else growth.factor for growth in shown],
                          [layers[str(growth)]["letters"][letter] for growth in shown], "o-", ms=4, lw=1)
                axis.set_title(letter, fontsize=9)
                axis.set_xlabel("neurons before" if step == "size" else "growth factor", fontsize=8)
        figure.tight_layout()
        figure.savefig(output / f"letters_{task}.png", dpi=130, facecolor="white")
        plt.close(figure)


# ---------------------------------------------------------------- running

def run_unit(output: Path, task: str, growth: Growth, seed: int) -> tuple[str, Growth, bool]:
    """Train one network and save it. Returns False when its file was already there."""
    path, settings = unit_path(output, task, growth, seed), unit_settings(task)
    if path.is_file():
        earlier = json.loads(path.read_text(encoding="utf-8"))
        if earlier["settings"] == settings and earlier["gaps"] == GAPS:
            return task, growth, False
    started = time.time()
    device = DEVICES[task]
    result = measure_network(task, growth, seed, device)
    write_json(path, {"settings": settings, "device": device, "seconds": round(time.time() - started, 1), **result})
    learning = result["loss_before"] - np.array(result["loss"][-1])
    print(f"DONE {task} {growth} network {seed} in {time.time() - started:.0f}s: loss before {result['loss_before']:.4f}, "
          f"learning {learning[0]:.4f} with exact copies, best {learning.max():.4f} at copy gap {GAPS[learning.argmax()]:g}",
          flush=True)
    return task, growth, True


def run_units(output: Path, units: list[tuple[str, Growth, int]], workers: int, deadline: float) -> Iterator[list[tuple]]:
    """Run the units in order, *workers* at once, and start none after *deadline*. Yields what run_unit returned for
    the ones that have just finished."""
    if workers == 1:
        for unit in units:
            if time.time() > deadline:
                return
            yield [run_unit(output, *unit)]
        return
    waiting = iter(units)
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(THREADS_OF_A_WORKER,)) as pool:
        running = {pool.submit(run_unit, output, *unit) for _, unit in zip(range(workers), waiting)}
        while running:
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for _ in finished:
                unit = next(waiting, None) if time.time() < deadline else None
                if unit:
                    running.add(pool.submit(run_unit, output, *unit))
            yield [future.result() for future in finished]


def in_rounds(tasks: list[str], growths: list[Growth], networks: int | None) -> list[tuple[str, Growth, int]]:
    """One network of every layer, then the second one of every layer, and so on."""
    return [(task, growth, seed) for seed in range(max(NETWORKS[task] for task in tasks))
            for growth in growths for task in tasks if seed < min(networks or math.inf, NETWORKS[task])]


def write_progress(output: Path, device: str, status: str, done: int, total: int, started: float) -> None:
    write_json(output / f"progress_{device}.json", {
        "status": status, "done": done, "total": total,
        "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_seconds": round(time.time() - started)})


def run_tasks(output: Path, device: str, tasks: list[str], workers: int, networks: int | None, hours: float) -> None:
    """Steps 1 and 2 of these tasks, the predictions from them, and then step 3."""
    started, done = time.time(), 0
    axes, pairs = in_rounds(tasks, AXES, networks), in_rounds(tasks, PAIRS, networks)
    total, drawn = len(axes) + len(pairs), 0.0
    layers = {task: analyse_task(output, task, "running", thorough=False)["layers"] for task in tasks}
    write_progress(output, device, "running", done, total, started)
    for units in (axes, pairs):
        for finished in run_units(output, units, workers, started + 3600 * hours):
            done += len(finished)
            for task, growth, trained in finished:
                if trained:
                    runs = read_finished(output, task, growth)
                    layers[task][str(growth)] = analyse_layer(runs, thorough=False)
                    write_summary(output, task, layers[task], "running")
            if time.time() - drawn > 600:
                draw_letters(output, tasks)
                drawn = time.time()
            write_progress(output, device, "running", done, total, started)
        for task in tasks:
            path = output / f"predictions_{task}.json"
            if units is axes and not path.is_file():
                used = sum(layers[task][str(growth)]["networks"] for growth in AXES if str(growth) in layers[task])
                write_json(path, {"written_at": datetime.now().isoformat(timespec="seconds"), "networks_used": used,
                                  **predictions_for_pairs(layers[task])})
    status = "complete" if done == total else "stopped at the time limit"
    for task in tasks:
        analyse_task(output, task, status, thorough=True)
    draw_letters(output, tasks)
    write_progress(output, device, status, done, total, started)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--tasks", nargs="+", choices=DEVICES, default=list(DEVICES))
    parser.add_argument("--networks", type=int, help="at most this many networks for every layer")
    parser.add_argument("--workers", type=int, help="networks measured at the same time, instead of WORKERS")
    parser.add_argument("--hours", type=float, default=12.0, help="start no new network after this time")
    parser.add_argument("--only-analyse", action="store_true", help="rebuild the summaries and charts from the saved networks")
    arguments = parser.parse_args()
    if arguments.only_analyse:
        for task in arguments.tasks:
            summary = analyse_task(arguments.output, task, "partial", thorough=True)
            if summary["networks"] == summary["networks_planned"]:
                write_json(arguments.output / f"summary_{task}.json", summary | {"status": "complete"})
        draw_letters(arguments.output, arguments.tasks)
        return
    for device in dict.fromkeys(DEVICES[task] for task in arguments.tasks):
        tasks = [task for task in arguments.tasks if DEVICES[task] == device]
        run_tasks(arguments.output, device, tasks, arguments.workers or WORKERS[device], arguments.networks, arguments.hours)


if __name__ == "__main__":
    main()
