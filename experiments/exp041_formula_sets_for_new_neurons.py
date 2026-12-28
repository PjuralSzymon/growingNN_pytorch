"""Experiment 041: which formula set finds the best difference for new neurons?

A new neuron is a copy of an old one, changed by the difference d (report 022). The file
``neuron_learning_forgetting_100_formula_sets_exp026.csv`` has 100 formula sets: 10 formulas for the strength of learning L times
10 for the strength of forgetting F. A set gives two curves and a best difference, calculated only from the weights and the last
recorded loss, without data and without running the network (``exp041_formulas_from_the_weights.py``):

    learning(d) = L ln(d / d0)        forgetting(d) = F d^4        d_best = (L / (4 F))^(1/4)

This experiment measures how good every set is. Neurons are always added; the question is only with which difference.

    dataset          the network                                   outputs K   activation   steps before + after
    made_up          gives the numbers of a bigger random network  4           tanh         3,000 + 100
    mnist            which digit is in a picture                   10          ReLU         9,000 + 550
    fashion_mnist    which kind of clothes is in a picture         10          ReLU         9,000 + 550
    cifar10          which of 10 things is in a colour picture     10          ReLU         9,000 + 550
    text             the next token of a story (TinyStories)       1,024       GELU         6,000 + 750

Every dataset gets dense networks with DEPTHS hidden layers of WIDTHS neurons, each with SEEDS seeds. For every network:

    1. train it, and keep it after 30% of the training and at its end (MOMENTS_OF_ADDING)
    2. at each moment, for every hidden layer and for n = N/2, N and 2N new neurons (a case):
       a. calculate L, F and the best difference of every formula set
       b. grow the layer in separate copies of the network, all with the same random change: exact copies (d = 0), the
          FIXED_DIFFERENCES, and the best difference of every formula set (at most 1, as in growingnn). Sets whose differences
          are closer than 3% share one copy (STEP_BETWEEN_TRAINED_DIFFERENCES), since they could not be told apart anyway
       c. forgetting: the Change of the answers right after the growth, for every copy
       d. train every copy on with the same batches, and so the network without new neurons
    3. saved for every copy: validation loss and accuracy before the growth, right after it, and at MOMENTS moments of the
       training after it. Learning is the loss of the network without new neurons minus the loss of the copy

The networks are trained in 32 bits, which is twice as fast on a CPU; what a network forgets right after the growth is measured
in 64 bits, because for small differences it is a very small number. From the repository root:

    $env:PYTHONPATH = "."; python experiments\\exp041_formula_sets_for_new_neurons.py --datasets made_up mnist fashion_mnist text
    $env:PYTHONPATH = "."; python experiments\\exp041_formula_sets_for_new_neurons.py --datasets cifar10
    $env:PYTHONPATH = "."; python experiments\\exp041_formula_sets_for_new_neurons.py --only-summary

One JSON file for every case; a finished case is not trained again, and a trained network is kept for its other cases.
``progress.json`` and ``summary.json`` (the grades so far, ``exp041_grades_of_the_formula_sets.py``) are rewritten while it runs.
"""

from __future__ import annotations

import argparse
import faulthandler
import functools
import hashlib
import itertools
import math
import multiprocessing
import os
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import experiments.exp024_1_difference_of_copied_neurons as report_022
import experiments.exp041_formulas_from_the_weights as formulas
import experiments.exp041_grades_of_the_formula_sets as grades
import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: these networks are not growingnn models

DATA = ROOT / "experiments/data"
OUTPUT = ROOT / "experiments/output/exp041_formula_sets_for_new_neurons"
WORKERS, THREADS_OF_A_WORKER = 6, 2
SECONDS_BETWEEN_SUMMARIES = 120

DEPTHS = (1, 2, 4)  # hidden layers
WIDTHS = (8, 32)  # neurons of every hidden layer
SEEDS = 5
MOMENTS_OF_ADDING = (0.3, 1.0)  # of the training before
GROWTHS = (0.5, 1.0, 2.0)  # new neurons for every old one
FIXED_DIFFERENCES = [0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4, 0.55, 0.7, 0.85, 1.0, 1.25, 1.6, 2.0]
MOMENTS = 5  # of the training after the growth, at which loss and accuracy are measured
RECORDS_BEFORE = 10  # of the training before: the last one is the loss that the formulas get
SEED_OF_THE_TRAINING_AFTER = 2_000  # plus the seed: the same batches for all copies of a network
EXAMPLES = report_022.EXAMPLES  # whose answers are compared for the forgetting
EXAMPLES_AT_ONCE = report_022.EXAMPLES_AT_ONCE
TRAINING_PRECISION = torch.float32  # twice as fast as 64 bits; the growth and the forgetting stay in 64 bits
STEP_BETWEEN_TRAINED_DIFFERENCES = 1.03  # the differences of the formula sets are moved to steps of 3%, so that close ones share a copy


# ---------------------------------------------------------------- data

def pictures(dataset, middle: list[float], spread: list[float]) -> tuple[torch.Tensor, torch.Tensor]:
    """Every picture as one row with mean 0 and spread 1 over the dataset. Kept in 32 bits: 50,000 colour pictures are large."""
    values = torch.as_tensor(dataset.data).float().div(255)
    values = values.view(len(values), -1, len(middle))  # the colours are the last axis; a grey picture has one
    return ((values - torch.tensor(middle)) / torch.tensor(spread)).flatten(1), torch.as_tensor(dataset.targets)


def handwritten_digits(seed: int) -> report_022.Data:
    """MNIST: which of 10 digits is in the picture."""
    from torchvision.datasets import MNIST

    return report_022.Data(*itertools.chain.from_iterable(pictures(MNIST(DATA / "mnist", train=train, download=True), [0.1307], [0.3081]) for train in (True, False)))


def pictures_of_clothes(seed: int) -> report_022.Data:
    """Fashion-MNIST, as in report 022."""
    from torchvision.datasets import FashionMNIST

    return report_022.Data(*itertools.chain.from_iterable(pictures(FashionMNIST(DATA / "fashionm", train=train, download=True), [0.286], [0.353]) for train in (True, False)))


def small_colour_pictures(seed: int) -> report_022.Data:
    """CIFAR-10: which of 10 things is in the picture."""
    from torchvision.datasets import CIFAR10

    return report_022.Data(*itertools.chain.from_iterable(
        pictures(CIFAR10(DATA / "cifar10", train=train, download=True), [0.4914, 0.4822, 0.4465], [0.247, 0.243, 0.261]) for train in (True, False)))


IMAGES = report_022.FOUR_TASKS["images"]
TASKS = {
    "made_up": report_022.FOUR_TASKS["synthetic"],
    "mnist": replace(IMAGES, data=handwritten_digits),
    "fashion_mnist": replace(IMAGES, data=pictures_of_clothes),
    "cifar10": replace(IMAGES, data=small_colour_pictures, inputs=3072),
    "text": report_022.FOUR_TASKS["language"],
}
OTHER_DATA_FOR_EVERY_SEED = ("made_up",)


@functools.lru_cache(maxsize=1)
def data_of(task_name: str, seed: int) -> report_022.Data:
    return TASKS[task_name].data(seed)


# ---------------------------------------------------------------- many networks at once

Weights = list[torch.Tensor]  # weights and bias of every layer, the output layer last; one network per row


def new_network(task: report_022.Task, depth: int, width: int, seed: int) -> Weights:
    generator, weights = torch.Generator().manual_seed(seed), []
    for comes_in, neurons in itertools.pairwise([task.inputs, *[width] * depth, task.outputs]):
        weights += [torch.randn(1, neurons, comes_in, generator=generator, dtype=torch.float64) / comes_in**0.5, torch.zeros(1, neurons, 1, dtype=torch.float64)]
    return weights


def outputs_of_networks(weights: Weights, inputs: torch.Tensor, activation: str) -> torch.Tensor:
    """The outputs of every network: (networks, examples, outputs). All networks read the same inputs."""
    first, bias = weights[0], weights[1]
    if inputs.is_floating_point():
        signal = (first.flatten(0, 1) @ inputs.to(first.dtype).T).view(*first.shape[:2], -1)
    else:  # tokens: every one picks one column of the first layer
        signal = first.index_select(2, inputs.flatten()).view(*first.shape[:2], *inputs.shape).sum(3)
    for weight, next_bias in zip(weights[2::2], weights[3::2]):
        signal, bias = weight @ report_022.ACTIVATIONS[activation](signal + bias), next_bias
    return (signal + bias).transpose(1, 2)


@torch.no_grad()
def validation(weights: Weights, data: report_022.Data, activation: str) -> tuple[list[float], list[float] | None]:
    """Loss and accuracy of every network on the validation data. Numbers have no accuracy."""
    loss, right = 0.0, 0.0
    for inputs, targets in zip(data.validation_inputs.split(EXAMPLES_AT_ONCE), data.validation_targets.split(EXAMPLES_AT_ONCE)):
        outputs = outputs_of_networks(weights, inputs, activation)
        loss = loss + report_022.losses(outputs, targets) * len(inputs)
        if not data.gives_numbers:
            right = right + (outputs.argmax(2) == targets).sum(1)
    examples = len(data.validation_inputs)
    return (loss / examples).tolist(), None if data.gives_numbers else (right / examples).tolist()


def train(weights: Weights, data: report_022.Data, task: report_022.Task, steps: int, batch_seed: int, moments: int, keep_at: tuple[int, ...] = ()) -> tuple[dict, dict[int, Weights]]:
    """Train every network on the same batches, as in report 022: the loss is the sum over the networks, so they do not affect
    each other. Loss and accuracy are measured at the start and at *moments* later moments; the weights are kept at the steps
    *keep_at*. The training is in TRAINING_PRECISION; the kept weights come back in 64 bits."""
    weights = [weight.detach().to(TRAINING_PRECISION, copy=True).requires_grad_() for weight in weights]
    if task.optimizer == "adam":
        optimizer = torch.optim.Adam(weights, lr=task.learning_rate)
    else:
        optimizer = torch.optim.SGD(weights, lr=task.learning_rate, momentum=0.9)
    generator = torch.Generator().manual_seed(batch_seed)
    history, kept = {"steps": [], "loss": [], "accuracy": []}, {}
    for step in range(steps + 1):
        if step % (steps // moments) == 0:
            loss, accuracy = validation(weights, data, task.activation)
            history["steps"].append(step)
            history["loss"].append(loss)
            history["accuracy"].append(accuracy)
        if step in keep_at:
            kept[step] = [weight.detach().double() for weight in weights]
        if step == steps:
            break
        chosen = torch.randint(len(data.inputs), (report_022.BATCH,), generator=generator)
        optimizer.zero_grad()
        report_022.losses(outputs_of_networks(weights, data.inputs[chosen], task.activation), data.targets[chosen]).sum().backward()
        optimizer.step()
    return history, kept


# ---------------------------------------------------------------- growth and forgetting

def grown_networks(weights: Weights, place: int, changes: torch.Tensor, differences: list[float], copies: list[int]) -> Weights:
    """One grown network for every difference, as in report 022, for the hidden layer *place* of a deeper network: the copies of a
    neuron get its weights plus the difference times their change, and the next layer reads each with an equal part of the old
    weight."""
    networks = len(differences)
    neuron_of_copy = torch.repeat_interleave(torch.arange(len(copies)), torch.tensor(copies))
    part_of_old_weight = 1 / torch.tensor(copies, dtype=torch.float64)[neuron_of_copy]
    difference = torch.tensor(differences, dtype=torch.float64).view(-1, 1, 1)
    grown = [weight.repeat(networks, 1, 1) for weight in weights]
    grown[2 * place] = weights[2 * place][:, neuron_of_copy] + difference * changes
    grown[2 * place + 1] = weights[2 * place + 1][:, neuron_of_copy].repeat(networks, 1, 1)
    grown[2 * place + 2] = (weights[2 * place + 2][:, :, neuron_of_copy] * part_of_old_weight).repeat(networks, 1, 1)
    return grown


def answers(weights: Weights, inputs: torch.Tensor, activation: str, numbers: bool) -> torch.Tensor:
    """As in report 022: classes are the square roots of their probabilities."""
    outputs = outputs_of_networks(weights, inputs, activation)
    return outputs if numbers else outputs.softmax(2).sqrt()


@torch.no_grad()
def changes_of_the_answers(network: Weights, grown: Weights, data: report_022.Data, activation: str) -> list[float]:
    """The Change of report 022 for every grown network: how much its answers to EXAMPLES validation examples differ from those
    of the network before, as a part of the size of the answers."""
    difference, old_size, new_size = 0.0, 0.0, 0.0
    for inputs in data.validation_inputs[:EXAMPLES].split(EXAMPLES_AT_ONCE):
        old, new = (answers(weights, inputs, activation, data.gives_numbers) for weights in (network, grown))
        difference = difference + (new - old).square().sum((1, 2))
        old_size, new_size = old_size + old.square().sum((1, 2)), new_size + new.square().sum((1, 2))
    return (difference.sqrt() / torch.maximum(old_size.sqrt(), new_size.sqrt())).tolist()


# ---------------------------------------------------------------- one case, one network

@dataclass(frozen=True)
class Case:
    """One growth of one trained network."""

    moment: float  # of the training before, from MOMENTS_OF_ADDING
    layer: int  # the hidden layer that grows, 1 for the first one
    growth: float  # new neurons for every old one

    def file_name(self, width: int) -> str:
        return f"moment{round(100 * self.moment)}_layer{self.layer}_n{round(self.growth * width)}.json"


def trained_difference(difference: float) -> float:
    """The difference that a formula set is trained with: its own, moved to the nearest step of 3%."""
    if difference <= 0:
        return 0.0
    steps = round(math.log(difference) / math.log(STEP_BETWEEN_TRAINED_DIFFERENCES))
    return min(formulas.LARGEST_DIFFERENCE, STEP_BETWEEN_TRAINED_DIFFERENCES**steps)


def cases_of_a_network(depth: int) -> list[Case]:
    return [Case(moment, layer, growth) for moment in MOMENTS_OF_ADDING for layer in range(1, depth + 1) for growth in GROWTHS]


def settings_of(task: report_022.Task) -> dict:
    """What a saved case must have been made with to be used again."""
    return asdict(task) | {"data": task.data.__name__, "fixed_differences": FIXED_DIFFERENCES, "moments": MOMENTS, "largest_difference": formulas.LARGEST_DIFFERENCE,
                           "training_precision": str(TRAINING_PRECISION), "step_between_trained_differences": STEP_BETWEEN_TRAINED_DIFFERENCES,
                           "formula_file": hashlib.sha1(formulas.FORMULA_FILE.read_bytes()).hexdigest()}


def network_folder(output: Path, task_name: str, depth: int, width: int, seed: int) -> Path:
    return output / "runs" / task_name / f"{depth}x{width}" / f"seed{seed}"


def trained_network(path: Path, task: report_022.Task, depth: int, width: int, seed: int, data: report_022.Data, settings: dict) -> dict:
    """The network at every moment of adding, each with the history of its training without new neurons. Trained once and kept."""
    if path.is_file():
        saved = torch.load(path, weights_only=False)
        if saved["settings"] == settings:
            return saved
    steps = [round(moment * task.steps) for moment in MOMENTS_OF_ADDING]
    history, kept = train(new_network(task, depth, width, seed), data, task, task.steps, seed, RECORDS_BEFORE, tuple(steps))
    moments = {}
    for moment, step in zip(MOMENTS_OF_ADDING, steps):
        unchanged, _ = train(kept[step], data, task, task.steps_after, SEED_OF_THE_TRAINING_AFTER + seed, MOMENTS)
        moments[moment] = {"weights": kept[step], "unchanged": unchanged}
    saved = {"settings": settings, "history": history, "moments": moments}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)
    return saved


def measure_case(task: report_022.Task, data: report_022.Data, network: Weights, unchanged: dict, case: Case, seed: int, sets: list[formulas.FormulaSet]) -> dict:
    """Calculate every formula set for this growth, grow the network with every difference, measure what it forgot, and train on."""
    place, neurons = case.layer - 1, network[2 * (case.layer - 1)].shape[1]
    new = round(case.growth * neurons)
    layers = [(weight[0], bias[0, :, 0]) for weight, bias in zip(network[::2], network[1::2])]
    letters = formulas.letters_of_a_layer(layers, place, task.activation, new, tokens=not data.inputs.is_floating_point())
    values = {"n": new, "N": neurons, "K": task.outputs, "loss": unchanged["loss"][0][0], "eps": formulas.SMALL_NUMBER, **letters}
    rows = formulas.differences_of_the_formula_sets(sets, values)
    for row in rows:
        row["d_trained"] = None if row["d_used"] is None else trained_difference(row["d_used"])
    differences = [0.0, *FIXED_DIFFERENCES]
    differences += sorted({row["d_trained"] for row in rows if row["d_trained"] is not None} - set(differences))
    for row in rows:
        row["copy"] = None if row["d_trained"] is None else differences.index(row["d_trained"])
    copies = report_022.copies_of_every_neuron(report_022.Growth(neurons, 1 + case.growth))
    generator = torch.Generator().manual_seed(1_000_000 * seed + 10_000 * round(100 * case.moment) + 1_000 * case.layer + new)
    changes = report_022.changes_that_cancel_out(network[2 * place][0], copies, generator)
    grown = grown_networks(network, place, changes, differences, copies)
    change = changes_of_the_answers(network, grown, data, task.activation)
    history, _ = train(grown, data, task, task.steps_after, SEED_OF_THE_TRAINING_AFTER + seed, MOMENTS)
    return {"moment": case.moment, "layer": case.layer, "N": neurons, "n": new, "K": task.outputs, "values": {name: formulas.number_or_none(value) for name, value in values.items()},
            "formula_sets": rows, "differences": differences, "fixed": 1 + len(FIXED_DIFFERENCES), "change": change, **history, "unchanged": unchanged}


def run_network(output: Path, task_name: str, depth: int, width: int, seed: int) -> str:
    """Train one network and measure every case of it whose file is not there already."""
    task, folder = TASKS[task_name], network_folder(output, task_name, depth, width, seed)
    settings, name = settings_of(task), f"{task_name} {depth}x{width} seed {seed}"
    missing = [case for case in cases_of_a_network(depth) if not report_022.is_finished(folder / case.file_name(width), settings)]
    if not missing:
        return f"SKIP {name}"
    report_022.wait_for_free_memory()
    print(f"START {name}: {len(missing)} cases", flush=True)
    started, data = time.time(), data_of(task_name, seed if task_name in OTHER_DATA_FOR_EVERY_SEED else 0)
    saved, sets = trained_network(folder / "network.pt", task, depth, width, seed, data, settings), formulas.formula_sets()
    for case in missing:
        moment = saved["moments"][case.moment]
        result = measure_case(task, data, moment["weights"], moment["unchanged"], case, seed, sets)
        report_022.write_json(folder / case.file_name(width), {"settings": settings, "dataset": task_name, "depth": depth, "width": width, "seed": seed, **result})
    end = saved["moments"][MOMENTS_OF_ADDING[-1]]["unchanged"]
    accuracy = "" if end["accuracy"][0] is None else f", accuracy {100 * end['accuracy'][0][0]:.1f}%"
    return f"DONE {name} after {time.time() - started:.0f}s: loss at the end of its training {end['loss'][0][0]:.4f}{accuracy}"


# ---------------------------------------------------------------- running

def write_code_version(output: Path) -> None:
    """The commit, the changes that are not committed, and the files that git does not know yet with what git would call their
    content, so that the results can be traced to their code."""
    output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    changes = subprocess.run(["git", "diff", "HEAD"], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
    new_files = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True).stdout.split("\n")
    new_files = [name for name in new_files if name]
    contents = subprocess.run(["git", "hash-object", *new_files], cwd=ROOT, capture_output=True, text=True).stdout.split() if new_files else []
    not_in_git = "".join(f"{content} {name}\n" for content, name in zip(contents, new_files))
    (output / "code_version.txt").write_text(
        f"commit {commit}\nstarted {datetime.now().isoformat(timespec='seconds')}\n\nfiles that are not in git yet:\n{not_in_git}\n{changes}", encoding="utf-8")


def prepare_worker(threads: int) -> None:
    """Runs once in every new worker: sets its number of threads, and on Linux makes ``kill -USR1 <pid of the worker>`` print
    where every thread of the worker is, so a worker that stands still can be asked what it waits for."""
    torch.set_num_threads(threads)
    if hasattr(signal, "SIGUSR1"):  # Windows has no such signal
        faulthandler.register(signal.SIGUSR1, all_threads=True)


def pool_of_workers(workers: int, threads: int) -> ProcessPoolExecutor:
    """Worker processes that each start as a new Python ("spawn") on every system. Linux would by default copy this process
    instead ("fork"), with its locks as they are at that moment and without the threads that release them: on Eden every such
    copy stood still at its first calculation with several threads (Experiments 041 and 042, December 2026). A new Python
    imports everything itself, as the workers on Windows always did."""
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=prepare_worker, initargs=(threads,))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--depths", nargs="+", type=int, default=DEPTHS, help="hidden layers")
    parser.add_argument("--widths", nargs="+", type=int, default=WIDTHS, help="neurons of every hidden layer")
    parser.add_argument("--seeds", type=int, default=SEEDS, help="networks for every dataset and structure")
    parser.add_argument("--workers", type=int, default=WORKERS, help="networks trained at the same time")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--only-summary", action="store_true", help="rewrite the summary and the table of all rows from the saved cases")
    arguments = parser.parse_args()
    output = arguments.output
    # one seed of every structure first, so that a run that is still going has seen all structures equally often
    units = [(dataset, depth, width, seed) for seed in range(arguments.seeds) for dataset in arguments.datasets for width in arguments.widths for depth in arguments.depths]
    if arguments.only_summary:
        grades.write_summary(output, "from the saved cases", 0, len(units))
        grades.write_table_of_all_rows(output)
        return
    write_code_version(output)
    started, written = time.time(), time.time()
    report_022.write_progress(output, "running", 0, len(units), started)
    with pool_of_workers(arguments.workers, THREADS_OF_A_WORKER) as pool:
        for done, finished in enumerate(as_completed([pool.submit(run_network, output, *unit) for unit in units]), 1):
            print(finished.result(), flush=True)
            status = "complete" if done == len(units) else "running"
            report_022.write_progress(output, status, done, len(units), started)
            if time.time() - written > SECONDS_BETWEEN_SUMMARIES or done == len(units):
                grades.write_summary(output, status, done, len(units))
                written = time.time()
    grades.write_table_of_all_rows(output)


if __name__ == "__main__":
    main()
