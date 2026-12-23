"""Experiment 042: how many neurons should a layer get?

A layer of N neurons gets n new ones. 50 methods say which n is best, each from one model for the learning and one for the
forgetting, calculated only from the weights and the last recorded loss, without data and without running the network
(``exp042_methods_for_the_number_of_neurons.py``). This experiment measures how good every method is.

The new neurons are copies, as in report 022. Their difference d also comes from the weights alone: the formula of report 026,
which is the first formula set of Experiment 041 (d = (n ln K / (150 N D))^(1/4), at most 1).

The five datasets, their networks and their training (in 32 bits) are the ones of Experiment 041. Every dataset gets dense
networks with 1, 2 and 4 hidden layers of 4 to 128 neurons, each with 5 seeds. For every network:

    1. train it until the moment of adding (the end of its training; 30% of it in the part early)
    2. for every hidden layer (a case), in separate copies of the network:
       a. calculate the number of new neurons of every method
       b. grow the layer by every number of the grid (1, 2, 4, 8, N/4, N/2, N, 2N, 4N, 8N) and by the number of every method, each
          with its calculated difference; the numbers of the grid also with exact copies (d = 0), which shows what copies cost
       c. forgetting: the Change of the answers right after the growth
       d. train every copy on as long as the network trained before, with the same batches, and so the network without new neurons
    3. saved for every copy: validation loss and accuracy before the growth, right after it, and at MOMENTS moments of the
       training after it. Learning is the loss of the network without new neurons minus the loss of the copy

The parts (PARTS):

    main          the five datasets, as described above
    sgd           MNIST and Fashion-MNIST trained with SGD, as the images with SGD of report 022
    activations   made-up data with ReLU and GELU, Fashion-MNIST with tanh and GELU
    early         made-up data, Fashion-MNIST and text, with the neurons added after 30% of the training

The numbers of the models (a, k, p, ...) are fixed before any network of this experiment trains. The part numbers fits them once
to the saved networks of Experiment 040 (report 025) and writes them to ``exp042_numbers_fixed_before_the_run.json``; for the
letters of the forgetting models it trains those networks again, exactly as Experiment 040 did. Experiment 040 trained on for 3 to
12% of the training before, and took its d from the small test of report 022.

From the repository root; all but CIFAR-10 are small enough for a CPU:

    $env:PYTHONPATH = "."; python experiments\\exp042_how_many_neurons_to_add.py --part numbers
    $env:PYTHONPATH = "."; python experiments\\exp042_how_many_neurons_to_add.py --datasets made_up mnist fashion_mnist text
    $env:PYTHONPATH = "."; python experiments\\exp042_how_many_neurons_to_add.py --datasets cifar10
    $env:PYTHONPATH = "."; python experiments\\exp042_how_many_neurons_to_add.py --part sgd
    $env:PYTHONPATH = "."; python experiments\\exp042_how_many_neurons_to_add.py --only-summary

One JSON file for every case; a finished case is not trained again, and a trained network is kept for its other cases.
``progress.json`` and ``summary.json`` (the grades so far, ``exp042_grades_of_the_methods.py``) are rewritten while it runs.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn.functional as F

import experiments.exp024_1_difference_of_copied_neurons as report_022
import experiments.exp041_formula_sets_for_new_neurons as exp041
import experiments.exp042_grades_of_the_methods as grades
import experiments.exp042_methods_for_the_number_of_neurons as methods
import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: these networks are not growingnn models

OUTPUT = ROOT / "experiments/output/exp042_how_many_neurons_to_add"
EXPERIMENT_040 = ROOT / "experiments/output/exp040_learning_and_forgetting_by_number_of_neurons/runs"
WORKERS, THREADS_OF_A_WORKER = 4, 2
SECONDS_BETWEEN_SUMMARIES = 120

TRAINING_AFTER = 1.0  # of the training before
MOMENTS = 10  # of the training after the growth, at which loss and accuracy are measured
RECORDS_BEFORE = 10  # of the training before
SEED_OF_THE_TRAINING_AFTER = 2_000  # plus the seed: the same batches for all copies of a network
ANOTHER_DATA_FOR_EVERY_SEED = (report_022.data_from_a_random_network,)
SAME_NETWORK_AGAIN = 1e-6  # a network of Experiment 040 trained the same again when its loss differs by less than this part


@dataclass(frozen=True)
class Part:
    """Networks that are trained, grown and trained on in the same way."""

    tasks: dict[str, report_022.Task]
    depths: tuple[int, ...]  # hidden layers
    widths: tuple[int, ...]  # neurons of every hidden layer
    seeds: int
    moment_of_adding: float = 1.0  # of the training before


MADE_UP, FASHION = exp041.TASKS["made_up"], exp041.TASKS["fashion_mnist"]
WITH_SGD = {"optimizer": "sgd", "learning_rate": 0.01, "steps": 6_000}  # as the images with SGD of report 022
FEWER = {"depths": (1, 4), "widths": (8, 32, 128), "seeds": 3}
PARTS = {
    "main": Part(exp041.TASKS, (1, 2, 4), (4, 8, 16, 32, 64, 128), 5),
    "sgd": Part({"mnist": replace(exp041.TASKS["mnist"], **WITH_SGD), "fashion_mnist": replace(FASHION, **WITH_SGD)}, **FEWER),
    "activations": Part({"made_up_relu": replace(MADE_UP, activation="relu"), "made_up_gelu": replace(MADE_UP, activation="gelu"),
                         "fashion_mnist_tanh": replace(FASHION, activation="tanh"), "fashion_mnist_gelu": replace(FASHION, activation="gelu")}, **FEWER),
    "early": Part({"made_up": MADE_UP, "fashion_mnist": FASHION, "text": exp041.TASKS["text"]}, **FEWER, moment_of_adding=0.3),
}


@functools.lru_cache(maxsize=1)
def data_made_by(maker, seed: int) -> report_022.Data:
    return maker(seed)


def data_of(task: report_022.Task, seed: int) -> report_022.Data:
    return data_made_by(task.data, seed if task.data in ANOTHER_DATA_FOR_EVERY_SEED else 0)


# ---------------------------------------------------------------- networks of several widths at once

def grid_counts(neurons: int) -> list[int]:
    """The numbers of new neurons that every layer is grown by, whatever the methods say."""
    most = methods.MOST_NEW_NEURONS * neurons
    return sorted({count for count in (1, 2, 4, 8, neurons // 4, neurons // 2, neurons, 2 * neurons, 4 * neurons, most) if 1 <= count <= most})


def groups_of_similar_width(counts: list[int], neurons: int) -> list[list[int]]:
    """Numbers of new neurons whose grown layers differ less than two times in width. Their networks train together."""
    groups = defaultdict(list)
    for count in sorted(counts):
        groups[int(math.log2((neurons + count) / neurons))].append(count)
    return [groups[doublings] for doublings in sorted(groups)]


def changes_of_the_copies(layer: torch.Tensor, copies: list[int], generator: torch.Generator) -> torch.Tensor:
    """A random change for every copy, as in report 022: as long as the weights of its neuron, and the changes of the copies of
    one neuron cancel out. There they are also equally far from each other, which needs at least as many weights as copies. A
    neuron with more copies has them split into groups of about the same size, and every group is made as in report 022."""
    neurons, sizes = [], []
    for neuron, count in enumerate(copies):
        groups = math.ceil(count / layer.shape[1])
        size, with_one_more = divmod(count, groups)
        neurons += [neuron] * groups
        sizes += [size + 1] * with_one_more + [size] * (groups - with_one_more)
    return report_022.changes_that_cancel_out(layer[neurons], sizes, generator)


def with_neurons_that_do_nothing(weights: exp041.Weights, place: int, width: int) -> exp041.Weights:
    """The hidden layer *place* made *width* wide with neurons whose weights are zero on both sides, so that networks of different
    widths fit into the same tensors. Such a neuron gives 0 for every input (tanh, ReLU and GELU are 0 at 0) and nobody reads it,
    so all its corrections are exactly 0: the network computes and trains as the one without it, but for the rounding of the last
    digits."""
    missing, padded = width - weights[2 * place].shape[1], list(weights)
    padded[2 * place] = F.pad(weights[2 * place], (0, 0, 0, missing))
    padded[2 * place + 1] = F.pad(weights[2 * place + 1], (0, 0, 0, missing))
    padded[2 * place + 2] = F.pad(weights[2 * place + 2], (0, missing))
    return padded


def number_of_weights(network: exp041.Weights, place: int, new: int) -> int:
    """Of the network after the hidden layer *place* got *new* neurons: each has its incoming weights, a bias and its readers."""
    return sum(weight[0].numel() for weight in network) + new * (network[2 * place].shape[2] + 1 + network[2 * place + 2].shape[1])


# ---------------------------------------------------------------- one case, one network

def steps_after(task: report_022.Task) -> int:
    return round(TRAINING_AFTER * task.steps)


def settings_of(task: report_022.Task, part: Part) -> dict:
    """What a saved case must have been made with to be used again."""
    return asdict(task) | {"data": task.data.__name__, "moment_of_adding": part.moment_of_adding, "steps_after": steps_after(task), "moments": MOMENTS,
                           "most_new_neurons": methods.MOST_NEW_NEURONS, "training_precision": str(exp041.TRAINING_PRECISION),
                           "numbers": hashlib.sha1(methods.NUMBERS_FILE.read_bytes()).hexdigest()}


def network_folder(output: Path, task_name: str, depth: int, width: int, seed: int) -> Path:
    return output / "runs" / task_name / f"{depth}x{width}" / f"seed{seed}"


def trained_network(path: Path, task: report_022.Task, part: Part, depth: int, width: int, seed: int, data: report_022.Data, settings: dict) -> dict:
    """The network at the moment of adding, with the history of its training before and of its training after without new neurons.
    Trained once and kept."""
    if path.is_file():
        saved = torch.load(path, weights_only=False)
        if saved["settings"] == settings:
            return saved
    steps = round(part.moment_of_adding * task.steps)
    history, kept = exp041.train(exp041.new_network(task, depth, width, seed), data, task, steps, seed, RECORDS_BEFORE, (steps,))
    unchanged, _ = exp041.train(kept[steps], data, task, steps_after(task), SEED_OF_THE_TRAINING_AFTER + seed, MOMENTS)
    saved = {"settings": settings, "history": history, "weights": kept[steps], "unchanged": unchanged}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(saved, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)
    return saved


def of_one_network(history: dict, index: int) -> dict:
    """Loss and accuracy at every moment, for one of the networks that trained together. Numbers have no accuracy."""
    accuracy = None if history["accuracy"][0] is None else [moment[index] for moment in history["accuracy"]]
    return {"loss": [moment[index] for moment in history["loss"]], "accuracy": accuracy}


def measure_layer(task: report_022.Task, data: report_022.Data, network: exp041.Weights, unchanged: dict, place: int, seed: int, numbers: dict) -> dict:
    """Ask every method how many neurons the hidden layer *place* should get, grow it by these numbers and by the grid, measure
    what every grown network forgot, and train them all on."""
    started, neurons = time.time(), network[2 * place].shape[1]
    layers = [(weight[0], bias[0, :, 0]) for weight, bias in zip(network[::2], network[1::2])]
    before = methods.layer_before_growth(layers, place, task.activation, tokens=not data.inputs.is_floating_point())
    chosen, grid = methods.counts_of_the_methods(numbers, before), grid_counts(neurons)
    counts = sorted((set(grid) | {method["n"] for method in chosen}) - {0})
    differences = dict(zip(counts, before.differences(np.array(counts)).tolist()))
    perturbations = dict(zip(counts, before.perturbations(np.array(counts)).tolist()))
    rows = []
    for group in groups_of_similar_width(counts, neurons):
        grown, kinds = [], []
        for new in group:
            copies = report_022.copies_of_every_neuron(report_022.Growth(neurons, (neurons + new) / neurons))
            generator = torch.Generator().manual_seed(1_000_000 * seed + 10_000 * (place + 1) + new)
            changes = changes_of_the_copies(network[2 * place][0], copies, generator)
            exact_copies = [False, True] if new in grid else [False]
            tried = [0.0 if exact else differences[new] for exact in exact_copies]
            grown.append(with_neurons_that_do_nothing(exp041.grown_networks(network, place, changes, tried, copies), place, neurons + group[-1]))
            kinds += [(new, exact) for exact in exact_copies]
        together = [torch.cat(tensors) for tensors in zip(*grown)]
        change = exp041.changes_of_the_answers(network, together, data, task.activation)
        history, _ = exp041.train(together, data, task, steps_after(task), SEED_OF_THE_TRAINING_AFTER + seed, MOMENTS)
        for index, (new, exact) in enumerate(kinds):
            rows.append({"n": new, "exact_copies": exact, "d": 0.0 if exact else differences[new], "d_r": 0.0 if exact else perturbations[new], "change": change[index],
                         "weights": number_of_weights(network, place, new), **of_one_network(history, index)})
    return {"layer": place + 1, "N": neurons, "K": task.outputs, "grid": grid, "layer_before": asdict(before), "methods": chosen, "counts": rows,
            "weights_before": number_of_weights(network, place, 0), "unchanged": of_one_network(unchanged, 0), "seconds": round(time.time() - started, 1)}


def run_network(output: Path, part_name: str, task_name: str, depth: int, width: int, seed: int) -> str:
    """Train one network and measure every hidden layer of it whose file is not there already."""
    part = PARTS[part_name]
    task, folder = part.tasks[task_name], network_folder(output, task_name, depth, width, seed)
    settings, name = settings_of(task, part), f"{task_name} {depth}x{width} seed {seed}"
    missing = [place for place in range(depth) if not report_022.is_finished(folder / f"layer{place + 1}.json", settings)]
    if not missing:
        return f"SKIP {name}"
    report_022.wait_for_free_memory()
    print(f"START {name}: {len(missing)} layers", flush=True)
    started, data = time.time(), data_of(task, seed)
    saved, numbers = trained_network(folder / "network.pt", task, part, depth, width, seed, data, settings), methods.fixed_numbers()
    for place in missing:
        result = measure_layer(task, data, saved["weights"], saved["unchanged"], place, seed, numbers)
        report_022.write_json(folder / f"layer{place + 1}.json", {"settings": settings, "dataset": task_name, "depth": depth, "width": width, "seed": seed,
                                                                  "before": saved["history"], **result})
    end = saved["unchanged"]
    accuracy = "" if end["accuracy"][0] is None else f", accuracy {100 * end['accuracy'][0][0]:.1f}%"
    return f"DONE {name} after {time.time() - started:.0f}s: loss at the moment of adding {end['loss'][0][0]:.4f}{accuracy}"


# ---------------------------------------------------------------- the numbers, fixed before the run

def letters_of_a_network_of_experiment_040(path: Path) -> dict:
    """Train the network of one saved result of Experiment 040 again, exactly as there, and read the letters from its weights."""
    torch.set_num_threads(1)
    saved = json.loads(path.read_text(encoding="utf-8"))
    task = report_022.FOUR_TASKS[saved["task"]]
    data = report_022.data_on_device(task.data, 0 if saved["task"] in report_022.TASKS_WITH_THE_SAME_DATA else saved["seed"])
    network, _ = report_022.train(report_022.new_network(task, saved["N"], saved["seed"]), data, task, task.steps, batch_seed=saved["seed"])
    weight, reader = network[0][0], network[2][0]
    return {"file": path.name, "loss_before_again": report_022.validation_losses(network, data, task.activation)[0], "q_r": methods.rank_deficit(weight),
            "q_kappa": methods.lost_direction(weight), "C": methods.concentration_of_the_readers(reader), "squared_lengths": weight.square().sum(1).tolist()}


def points_of_experiment_040(letters: dict[str, dict]) -> dict:
    """One point for every number of new neurons in every saved network: x = n / N, learning and forgetting at the end of its
    training as parts of the loss before, the letters of its layer, and a weight with which every layer counts the same."""
    points, layers = defaultdict(list), defaultdict(int)
    for path in sorted(EXPERIMENT_040.glob("*.json")):
        saved, layer = json.loads(path.read_text(encoding="utf-8")), letters[path.name]
        for row in saved["rows"]:
            changed = float(methods.part_of_the_weights_that_gets_a_change(layer["squared_lengths"], np.array(row["n"])))
            for name, value in (("layer", (saved["task"], saved["N"])), ("x", row["n"] / saved["N"]), ("learning", (saved["unchanged"][-1] - row["loss"][-1]) / saved["loss_before"]),
                                ("forgetting", row["change"] ** 2 / saved["loss_before"]), ("q_r", layer["q_r"]), ("q_kappa", layer["q_kappa"]), ("C", layer["C"]),
                                ("d_r", row["d"] ** 2 * changed)):
                points[name].append(value)
            layers[saved["task"], saved["N"]] += 1
    weights = np.array([1 / layers[layer] for layer in points.pop("layer")])
    return {name: np.array(values) for name, values in points.items()} | {"weights": weights / weights.sum(), "layers": len(layers)}


def write_the_numbers(output: Path, workers: int) -> None:
    """Fit every model to the saved networks of Experiment 040 and write its numbers, with how close it comes to those networks."""
    paths = sorted(EXPERIMENT_040.glob("*.json"))
    kept = output / "letters_of_experiment_040.json"
    letters = json.loads(kept.read_text(encoding="utf-8")) if kept.is_file() else {}
    with ProcessPoolExecutor(workers) as pool:
        for done, found in enumerate(pool.map(letters_of_a_network_of_experiment_040, [path for path in paths if path.name not in letters]), 1):
            letters[found["file"]] = found
            print(f"DONE {found['file']} ({done} more networks trained again)", flush=True)
            report_022.write_json(kept, letters)
    same = sum(abs(letters[path.name]["loss_before_again"] / json.loads(path.read_text(encoding="utf-8"))["loss_before"] - 1) < SAME_NETWORK_AGAIN for path in paths)
    points = points_of_experiment_040(letters)
    x, weights = points["x"], points["weights"]
    numbers = methods.fitted_numbers(x, points["learning"], points["forgetting"], points, weights)
    saved = {"made_from": f"the {len(paths)} saved networks of Experiment 040 (learning and forgetting against the number of new neurons)",
             "points": len(x), "layers": points["layers"], "networks_that_trained_the_same_again": int(same),
             "learning": {}, "forgetting": {}}
    for name, model in methods.LEARNING_MODELS.items():
        missed = np.abs(model.value(x, numbers["learning"][name]) - points["learning"])
        saved["learning"][name] = {"formula": model.formula, "numbers": numbers["learning"][name], "mean_error_in_percent_of_the_loss": float(100 * missed @ weights)}
    for name, model in methods.FORGETTING_MODELS.items():
        calculated = model.value(x, points, numbers["forgetting"][name])
        saved["forgetting"][name] = {"formula": model.formula, "numbers": numbers["forgetting"][name], "times_away": grades.times_away(calculated, points["forgetting"]),
                                     "part_without_forgetting": grades.part_without_forgetting(calculated)}
    methods.NUMBERS_FILE.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {methods.NUMBERS_FILE.name}: {len(x)} points of {points['layers']} layers; {same} of {len(paths)} networks trained the same again", flush=True)


# ---------------------------------------------------------------- running

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=[*PARTS, "numbers"], default="main")
    parser.add_argument("--datasets", nargs="+", help="only these datasets of the part")
    parser.add_argument("--depths", nargs="+", type=int, help="hidden layers")
    parser.add_argument("--widths", nargs="+", type=int, help="neurons of every hidden layer")
    parser.add_argument("--seeds", type=int, help="networks for every dataset and structure")
    parser.add_argument("--workers", type=int, default=WORKERS, help="networks trained at the same time")
    parser.add_argument("--output", type=Path, help="another folder than that of the part")
    parser.add_argument("--only-summary", action="store_true", help="rewrite the summary and the tables from the saved cases")
    arguments = parser.parse_args()
    if arguments.part == "numbers":
        write_the_numbers(arguments.output or OUTPUT, arguments.workers)
        return
    part, output = PARTS[arguments.part], arguments.output or OUTPUT / arguments.part
    if set(arguments.datasets or ()) - set(part.tasks):
        parser.error(f"the part {arguments.part} has only the datasets {', '.join(part.tasks)}")
    # one seed of every structure first, so that a run that is still going has seen all structures equally often
    units = [(dataset, depth, width, seed) for seed in range(arguments.seeds or part.seeds) for dataset in arguments.datasets or part.tasks
             for width in arguments.widths or part.widths for depth in arguments.depths or part.depths]
    if arguments.only_summary:
        grades.write_summary(output, "from the saved cases", 0, len(units))
        grades.write_tables(output)
        return
    exp041.write_code_version(output)
    started, written = time.time(), time.time()
    report_022.write_progress(output, "running", 0, len(units), started)
    with ProcessPoolExecutor(arguments.workers, initializer=torch.set_num_threads, initargs=(THREADS_OF_A_WORKER,)) as pool:
        for done, finished in enumerate(as_completed([pool.submit(run_network, output, arguments.part, *unit) for unit in units]), 1):
            print(finished.result(), flush=True)
            status = "complete" if done == len(units) else "running"
            report_022.write_progress(output, status, done, len(units), started)
            if time.time() - written > SECONDS_BETWEEN_SUMMARIES or done == len(units):
                grades.write_summary(output, status, done, len(units))
                written = time.time()
    grades.write_tables(output)


if __name__ == "__main__":
    main()
