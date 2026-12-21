"""Experiment 024.6: new networks that grow with the calculated difference itself

Report 021 calculates the best difference d of copied neurons from the network as it is before it grows:

    Change = 100 |A - B| / max(|A|, |B|)       how much the answers change in a small test, in %: A are the answers of the
                                               network, B its answers with the new neurons at TEST_DIFFERENCE, |.| is the
                                               Frobenius norm
    learning(d)   = L ln(d / d0)               L = n loss / (LEARNING_CONSTANT N), N neurons get n new ones
    forgetting(d) = Change^2 d^4
    d_best = (n loss / (4 LEARNING_CONSTANT N Change^2))^(1/4)

A and B have one row for every example. For numbers they hold the outputs, for classes and words the square roots of the
probabilities.

This short formula replaced a longer one, which the first two rounds judged. It has a power p of 4 for tanh and GELU and 3 for
ReLU, one share for numbers and one for classes and words, and the size of the answers: the mean of all squared outputs for
numbers, and 2 for classes and words. With the Change as a part, not in %:

    F = size * Change^2 / TEST_DIFFERENCE^p    L = share * n / N * loss    d_best = (L / (p F))^(1/p)

So far the formula was judged by trainings with other, fixed differences. This experiment uses it as a growing network would:
train a small network, measure its loss, make the small test with one random change, calculate d_best, and grow with exactly
this difference and this change. The same network also grows with exact copies and with every difference in FIXED. It answers
three questions:

    the formula     How good is the calculated difference? (TASKS_OF_THE_TEST)
    the matrix      Which matrix shows how much a layer forgets: its weights, what it sends to the next layer, or the answers?
                    And with which norm (NORMS)? The weights before the growth get a row of zeros for every new neuron.
    the share       Is L a share of the part of the loss that can still be learned? Here this part is known: made-up numbers
                    with NOISE that nobody can learn, made-up classes that are drawn by chance, and the same classes without
                    chance.

It has three rounds (ROUNDS), each with its own new networks:

    first           The shares come from the 140 layers of Experiment 024.2. There the share of numbers is 0.02, but all networks
                    with numbers have tanh neurons. This round showed that 0.02 is too much for ReLU and GELU neurons, so the
                    share became 0.01. It also answers the question about the share.
    final           Judges the long formula with the final shares, and compares the matrices and the norms.
    short           Judges the short formula. LEARNING_CONSTANT was chosen on the networks of all earlier experiments. The same
                    networks also grow with the long formula, to see what the short one loses. Forgetting is measured as the
                    squared Change of the answers at every difference.

Rules for the final and the short round, fixed before their first networks were trained:

- No number of the formula may change because of the round.
- The score of a difference is its learning minus its forgetting, in % of the highest value that a fixed difference reaches in
  this layer, the mean of EVALUATIONS moments of the training. Below 0 counts as 0.
- The formula holds when its mean score over the layers of TASKS_OF_THE_TEST is higher than that of every fixed difference.

Everything runs on the CPU, and no new network starts while little memory is free:

    python -u -m experiments.exp024_6_grown_with_the_formula --round first
    python -u -m experiments.exp024_6_grown_with_the_formula --round final
    python -u -m experiments.exp024_6_grown_with_the_formula --round short
    python -u -m experiments.exp024_6_grown_with_the_formula --only-summary

Every finished layer is one JSON file in the folder of its round and is not trained again. ``summary.json`` and
``progress.json`` are rewritten while it runs.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # the CPU only: another training may need the GPU

import numpy as np
import torch

import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

from experiments import exp024_5_formula_on_new_layers as new_layers
from experiments.exp024_1_neuron_difference import Case, Data, Weights, case_settings, write_json
from experiments.exp024_2_layer_size_and_growth import (
    EVALUATIONS,
    FORGETTING_EXAMPLES,
    Growth,
    changes_that_cancel_out,
    copies_of_every_neuron,
    data_from_a_big_network,
    data_on_device,
    forgetting,
    grown_networks,
    mean_losses,
    network_outputs,
    new_network,
    signal_to_next_layer,
    train,
)
from experiments.exp024_5_formula_on_new_layers import POWERS, SHARES, TEST_DIFFERENCE

OUTPUT = Path(__file__).parent / "output" / "exp024_6_grown_with_the_formula"
NORMS = {
    "frobenius": functools.partial(torch.linalg.vector_norm, ord=2),  # the root of the sum of all squared entries
    "largest_entry": functools.partial(torch.linalg.vector_norm, ord=math.inf),
    "sum_of_entries": functools.partial(torch.linalg.vector_norm, ord=1),
    "largest_singular_value": functools.partial(torch.linalg.matrix_norm, ord=2),
    "sum_of_singular_values": functools.partial(torch.linalg.matrix_norm, ord="nuc"),
}

LEARNING_CONSTANT = 150
FIXED = [0.0, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7]
GROWTHS = {4: (2.0,), 16: (1.5, 2.0, 3.0), 64: (2.0,)}  # the growth factors of every small network
WORKERS, THREADS_OF_A_WORKER = 3, 2
SECONDS_BETWEEN_SUMMARIES = 20
DEVICE = "cpu"


# ---------------------------------------------------------------- made-up data of which a known part can not be learned

NOISE = 5.0  # added to the loss
LESS_CERTAIN = 3.0  # the outputs of the big network are divided by it before they become chances


def numbers_with_noise(seed: int) -> Data:
    data, generator = data_from_a_big_network(seed), torch.Generator().manual_seed(10_000 + seed)
    noise = [math.sqrt(NOISE) * torch.randn(targets.shape, generator=generator, dtype=targets.dtype) for targets in (data.targets, data.validation_targets)]
    return replace(data, targets=data.targets + noise[0], validation_targets=data.validation_targets + noise[1])


def chances_of_the_classes(outputs: torch.Tensor) -> torch.Tensor:
    return (outputs / LESS_CERTAIN).softmax(1)


def classes_by_chance(seed: int) -> Data:
    """The big network gives the chances of 4 classes, and one of them is drawn."""
    data, generator = data_from_a_big_network(seed), torch.Generator().manual_seed(20_000 + seed)
    drawn = [torch.multinomial(chances_of_the_classes(targets), 1, generator=generator)[:, 0] for targets in (data.targets, data.validation_targets)]
    return replace(data, targets=drawn[0], validation_targets=drawn[1])


def certain_classes(seed: int) -> Data:
    """The class is always the largest output of the big network."""
    data = data_from_a_big_network(seed)
    return replace(data, targets=data.targets.argmax(1), validation_targets=data.validation_targets.argmax(1))


def loss_that_nobody_can_avoid(task: str, seed: int) -> float | None:
    """The loss of a perfect network, where it is known."""
    if task == "numbers_with_noise":
        return NOISE
    if task == "classes_by_chance":
        chances = chances_of_the_classes(data_from_a_big_network(seed).validation_targets)
        return float(-(chances * chances.log()).sum(1).mean())
    return 0.0 if task in MADE_UP else None


TASKS_OF_THE_TEST = ("synthetic", "synthetic_relu", "synthetic_gelu", "images", "images_sgd", "language")
TASKS = {name: new_layers.TASKS[name] for name in TASKS_OF_THE_TEST} | {
    data.__name__: replace(new_layers.TASKS["synthetic"], data=data) for data in (numbers_with_noise, classes_by_chance, certain_classes)}
MADE_UP = [name for name in TASKS if name not in ("images", "images_sgd", "language")]
STEPS_AFTER = {task: new_layers.STEPS_AFTER["synthetic" if task in MADE_UP else task] for task in TASKS}
NETWORKS = {task: 40 if task in MADE_UP else 6 if task == "language" else 10 for task in TASKS}  # for every layer, at most


@dataclass(frozen=True)
class Round:
    """Its networks grow with every fixed difference and with the one that each of the formulas calculates."""
    formulas: tuple[str, ...]
    first_network: int
    networks: int  # for every layer, also at most
    shares: dict[str, float]  # of the loss
    tasks: tuple[str, ...]
    output: Path


ROUNDS = {"first": Round(("long",), 700, 20, {"numbers": 0.02, "classes": 0.003}, tuple(TASKS), OUTPUT / "first_round"),
          "final": Round(("long",), 800, 40, SHARES, TASKS_OF_THE_TEST, OUTPUT),
          "short": Round(("long", "short"), 900, 40, SHARES, TASKS_OF_THE_TEST, OUTPUT / "short_formula")}


# ---------------------------------------------------------------- the formula

def change_of_a_matrix(old: torch.Tensor, new: torch.Tensor, norm: str = "frobenius") -> float:
    """How much a matrix changed, as a part of its own size: 0 when nothing changed. Both must have the same shape."""
    return float(NORMS[norm](new - old) / torch.maximum(NORMS[norm](old), NORMS[norm](new)))


def answers_as_a_matrix(weights: Weights, data: Data, activation: str) -> torch.Tensor:
    """One row for every example. The classes are the square roots of their probabilities, so every row has the length 1."""
    outputs = network_outputs(weights, data.validation_inputs[:FORGETTING_EXAMPLES], activation)[0]
    return outputs if data.validation_targets.is_floating_point() else outputs.softmax(1).sqrt()


def size_of_the_answers(answers: torch.Tensor, data: Data) -> float:
    """It turns the squared change of the answers into the unit of the loss."""
    return float(answers.square().mean()) if data.validation_targets.is_floating_point() else 2.0


def change_of_the_answers(network: Weights, changes: torch.Tensor, copies: list[int], data: Data, activation: str, difference: float) -> float:
    """How much the answers change when the network grows with this difference, as a part of their size."""
    return change_of_a_matrix(*(answers_as_a_matrix(weights, data, activation) for weights in (network, grown_networks(network, changes, [difference], copies))))


def short_formula(growth: float, loss: float, change: float) -> float:
    """The best difference with *growth* new neurons for every old one, when the answers change by this part in the small test."""
    return (growth * loss / (4 * LEARNING_CONSTANT * (100 * change) ** 2)) ** (1 / 4)


def long_formula(network: Weights, changes: torch.Tensor, copies: list[int], data: Data, activation: str, loss: float,
                 shares: dict[str, float]) -> dict[str, float]:
    """The small test and the formula, with everything that goes into it. Nothing here is known only after a training."""
    change = change_of_the_answers(network, changes, copies, data, activation, TEST_DIFFERENCE)
    power, size = POWERS[activation], size_of_the_answers(answers_as_a_matrix(network, data, activation), data)
    strength_of_forgetting = size * change**2 / TEST_DIFFERENCE**power
    share = shares["numbers" if data.validation_targets.is_floating_point() else "classes"]
    strength_of_learning = share * (sum(copies) - len(copies)) / len(copies) * loss
    return {"change": change, "size": size, "strength_of_forgetting": strength_of_forgetting, "strength_of_learning": strength_of_learning,
            "best_difference": (strength_of_learning / (power * strength_of_forgetting)) ** (1 / power)}


# ---------------------------------------------------------------- other matrices and norms

def with_zeros_for_the_new_neurons(layer: torch.Tensor, copies: list[int]) -> torch.Tensor:
    """The old weights in a matrix of the new shape. The first copy of a neuron is the old one, the rows of the others are zero."""
    expanded = torch.zeros(sum(copies), layer.shape[1], dtype=layer.dtype)
    expanded[[0, *itertools.accumulate(copies[:-1])]] = layer
    return expanded


def changes_of_the_matrices(network: Weights, changes: torch.Tensor, copies: list[int], data: Data, activation: str) -> dict[str, float]:
    """How much the small test changes the weights of the layer, what it sends to the next layer, and the answers."""
    grown = grown_networks(network, changes, [TEST_DIFFERENCE], copies)
    inputs = data.validation_inputs[:FORGETTING_EXAMPLES]
    sent = [signal_to_next_layer(weights, inputs, activation)[0] for weights in (network, grown)]
    answers = [answers_as_a_matrix(weights, data, activation) for weights in (network, grown)]
    return {"weights": change_of_a_matrix(with_zeros_for_the_new_neurons(network[0][0], copies), grown[0][0]),
            "sent_to_the_next_layer": change_of_a_matrix(*sent)} | {f"answers_{norm}": change_of_a_matrix(*answers, norm) for norm in NORMS}


# ---------------------------------------------------------------- one network

def data_of(task: str, seed: int) -> Data:
    return data_on_device(TASKS[task].data, seed if task in MADE_UP else 0, DEVICE)


def trained_small_network(case: Case, data: Data, neurons: int, seed: int) -> Weights:
    return train(new_network(case, neurons, seed, DEVICE), data, case, case.steps, batch_seed=seed)[0]


def measure_growth(task: str, growth: Growth, seed: int, network: Weights, formulas: tuple[str, ...], shares: dict[str, float]) -> dict:
    """Grow the trained network with every fixed difference and then with the calculated ones, and train them all."""
    case, data, copies = TASKS[task], data_of(task, seed), copies_of_every_neuron(growth)
    changes = changes_that_cancel_out(network[0][0], copies, torch.Generator(DEVICE).manual_seed(1_000 + seed))
    loss = mean_losses(network, data.validation_inputs, data.validation_targets, case.activation)[0]
    calculation = long_formula(network, changes, copies, data, case.activation, loss, shares)
    calculated = {"long": calculation["best_difference"], "short": short_formula(sum(copies) / len(copies) - 1, loss, calculation["change"])}
    differences = [*FIXED, *(calculated[formula] for formula in formulas)]
    grown = grown_networks(network, changes, differences, copies)
    test = forgetting(network, grown_networks(network, changes, [TEST_DIFFERENCE], copies), data, case.activation)["answers"][0]
    _, history = train(grown, data, case, STEPS_AFTER[task], 2_000 + seed, EVALUATIONS)
    return {"seed": seed, "loss_before": loss, "loss_that_nobody_can_avoid": loss_that_nobody_can_avoid(task, seed), "calculation": calculation,
            "matrices": changes_of_the_matrices(network, changes, copies, data, case.activation), "forgetting_in_the_test": test,
            "differences": differences, "forgetting": forgetting(network, grown, data, case.activation)["answers"],
            "changes": [change_of_the_answers(network, changes, copies, data, case.activation, difference) for difference in differences], **history}


# ---------------------------------------------------------------- files and the summary

def unit_path(output: Path, task: str, growth: Growth, seed: int) -> Path:
    return output / "runs" / task / str(growth) / f"network{seed:03d}.json"


def unit_settings(task: str, formulas: tuple[str, ...], shares: dict[str, float]) -> dict:
    """What a saved network must have been made with to be used again."""
    settings = case_settings(TASKS[task]) | {"steps_after": STEPS_AFTER[task], "fixed": FIXED, "test_difference": TEST_DIFFERENCE, "shares": shares}
    return settings | {"learning_constant": LEARNING_CONSTANT} if "short" in formulas else settings


def is_finished(path: Path, settings: dict) -> bool:
    return path.is_file() and json.loads(path.read_text(encoding="utf-8"))["settings"] == settings


def mean_scores(runs: list[dict]) -> list[float]:
    """The score of every fixed difference and then of the calculated ones, in one layer. A moment of the training at which no
    difference was better than exact copies does not count. Forgetting is the squared Change of the answers. The first two rounds
    saved only the mean squared distance or the Kullback-Leibler divergence."""
    loss = np.mean([run["loss"] for run in runs], 0)
    forgotten = np.mean([np.square(run["changes"]) if "changes" in run else run["forgetting"] for run in runs], 0)
    net_gains = loss[1:, :1] - loss[1:] - forgotten
    highest = net_gains[:, :len(FIXED)].max(1)
    return (100 * np.maximum(net_gains, 0)[highest > 0] / highest[highest > 0, None]).mean(0).tolist()


def write_summary(output: Path, formulas: tuple[str, ...], status: str, done: int, total: int) -> None:
    layers = {}
    for folder in sorted((output / "runs").glob("*/*")):
        runs = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("network*.json"))]
        layers[f"{folder.parent.name}/{folder.name}"] = {"networks": len(runs), "scores": mean_scores(runs)}
    tested = [layer["scores"] for name, layer in layers.items() if name.split("/")[0] in TASKS_OF_THE_TEST]
    write_json(output / "summary.json", {
        "status": status, "done": done, "total": total, "updated_at": datetime.now().isoformat(timespec="seconds"), "tasks_of_the_test": TASKS_OF_THE_TEST,
        "mean_scores": dict(zip([*map(str, FIXED), *(f"{formula} formula" for formula in formulas)], np.mean(tested, 0).tolist())) if tested else {}, "layers": layers})


# ---------------------------------------------------------------- running

def run_unit(output: Path, formulas: tuple[str, ...], shares: dict[str, float], task: str, neurons: int, seed: int) -> None:
    """Train one small network, then grow it by every factor and save each result, when its file is not there already."""
    settings = unit_settings(task, formulas, shares)
    missing = [growth for growth in (Growth(neurons, factor) for factor in GROWTHS[neurons]) if not is_finished(unit_path(output, task, growth, seed), settings)]
    if not missing:
        return
    new_layers.wait_for_free_memory()
    started = time.time()
    network = trained_small_network(TASKS[task], data_of(task, seed), neurons, seed)
    for growth in missing:
        result = measure_growth(task, growth, seed, network, formulas, shares)
        write_json(unit_path(output, task, growth, seed), {"settings": settings, **result})
        print(f"DONE {task} {growth} network {seed} after {time.time() - started:.0f}s: calculated {', '.join(f'{difference:.3f}' for difference in result['differences'][len(FIXED):])}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--round", choices=list(ROUNDS), default="short")
    parser.add_argument("--output", type=Path, help="another folder than that of the round")
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), help="only these tasks of the round")
    parser.add_argument("--networks", type=int, help="at most this many for every layer, instead of those of the round")
    parser.add_argument("--workers", type=int, default=WORKERS, help="networks trained at the same time")
    parser.add_argument("--only-summary", action="store_true", help="rewrite the summary from the saved networks")
    arguments = parser.parse_args()
    this_round = ROUNDS[arguments.round]
    output = arguments.output or this_round.output
    # one network of every layer first, so that a run that is still going has seen all layers equally often
    units = [(task, neurons, this_round.first_network + number) for number in range(arguments.networks or this_round.networks)
             for task in arguments.tasks or this_round.tasks if number < NETWORKS[task] for neurons in GROWTHS]
    if arguments.only_summary:
        write_summary(output, this_round.formulas, "from the saved networks", 0, len(units))
        return
    started, written = time.time(), 0.0
    with ProcessPoolExecutor(arguments.workers, initializer=torch.set_num_threads, initargs=(THREADS_OF_A_WORKER,)) as pool:
        for done, finished in enumerate(as_completed([pool.submit(run_unit, output, this_round.formulas, this_round.shares, *unit) for unit in units]), 1):
            finished.result()
            if time.time() - written > SECONDS_BETWEEN_SUMMARIES or done == len(units):
                status = "complete" if done == len(units) else "running"
                write_summary(output, this_round.formulas, status, done, len(units))
                new_layers.write_progress(output, status, done, len(units), started)
                written = time.time()


if __name__ == "__main__":
    main()
