"""Experiment 024.5: does the formula for the best difference hold on layers that had no part in finding it?

Report 027 describes what a layer learns and forgets with two functions of the difference d, and derives the difference
where learning minus forgetting is largest:

    learning(d) = L ln(d / d0)        forgetting(d) = F d^p        d_best = (L / (p F))^(1/p)

p is 4 for tanh and GELU and 3 for ReLU. The other two numbers are known before the training:

    F = forgetting at TEST_DIFFERENCE / TEST_DIFFERENCE^p       one test without training: how much the answers change
    L = share * n / N * loss                                    N neurons get n new ones; the loss is the one before it

There is one share for networks that give numbers and one for classes and words (SHARES). They come from 140 layers, where
every activation was seen with one kind of data only: tanh with made-up data, GELU with text, ReLU with images. For numbers a
few networks of Experiment 024.6 with the two other activations had a part in it too. So the shares could belong to the data
and not to the layer.

This experiment trains layers that are new in every way that matters:

    sizes        5, 10, 20, 40 and 80 neurons, and other growth factors (GROWTHS): none of them was used before
    networks     new random networks (from FIRST_NETWORK on)
    activations  made-up data with ReLU and GELU, images with tanh and GELU, next to the four old tasks
    lengths      the loss is measured after 0.5, 1, 1.5 and 2 times the usual training (LENGTHS)

Rules, fixed before the first of these networks was trained (RULES, written to ``rules.json`` when the run starts):

- A rule gives one difference for a layer before its training, so it is the same for all four lengths.
- It is judged by its score, as in report 027: the measured learning minus the measured forgetting at its difference, in
  % of the highest value of the layer. The mean of all layers and lengths, below 0 counts as 0.
- The formula holds when its score is higher than that of every fixed number in FIXED_NUMBERS.
- Nothing is chosen from these layers: no number of the formula may change because of them. Every finished layer counts.

Network 500 of 38 layers was trained before these rules were written, and report 027 shows it. The run starts with the
networks after it and does not count it.

How a network is trained, grown and measured is that of Experiment 024.2. Everything runs on the CPU, and no new network
starts while less than FREE_MEMORY_NEEDED is free, so that the run does not disturb other programs:

    python -u -m experiments.exp024_5_formula_on_new_layers
    python -u -m experiments.exp024_5_formula_on_new_layers --only-summary

Every finished network is one JSON file in OUTPUT and is not trained again. ``summary.json`` and ``progress.json`` are
rewritten while it runs, from the networks finished so far.
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # the CPU only: another training may need the GPU

import numpy as np
import psutil
import torch

import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

from experiments import exp024_2_layer_size_and_growth as layer_experiment
from experiments.exp024_1_neuron_difference import Data, Weights, case_settings, write_json
from experiments.exp024_2_layer_size_and_growth import (
    RANDOM_CHANGES,
    Growth,
    changes_that_cancel_out,
    copies_of_every_neuron,
    data_on_device,
    forgetting,
    grown_networks,
    mean_losses,
    new_network,
    train,
)

OUTPUT = Path(__file__).parent / "output" / "exp024_5_formula_on_new_layers"
OLD_TASKS = layer_experiment.TASKS
TASKS = {
    **OLD_TASKS,
    "synthetic_relu": replace(OLD_TASKS["synthetic"], activation="relu"),
    "synthetic_gelu": replace(OLD_TASKS["synthetic"], activation="gelu"),
    "images_tanh": replace(OLD_TASKS["images"], activation="tanh"),
    "images_gelu": replace(OLD_TASKS["images"], activation="gelu"),
}
STEPS_AFTER = {task: layer_experiment.STEPS_AFTER["synthetic" if task.startswith("synthetic") else task.removesuffix("_tanh").removesuffix("_gelu")]
               for task in TASKS}
LENGTHS = (0.5, 1.0, 1.5, 2.0)  # of the training after the growth, in parts of the usual one
GROWTHS = [Growth(5, 2.0), Growth(10, 2.0), Growth(20, 2.0), Growth(40, 2.0), Growth(80, 2.0), Growth(10, 3.0), Growth(20, 1.5)]
NETWORKS = {task: 60 if task.startswith("synthetic") else 12 for task in TASKS}  # for every layer; made-up data is another one for every network
FIRST_NETWORK = 501  # the networks before it were seen before the rules below were written
GAPS = [gap for gap in layer_experiment.GAPS if gap == 0 or gap >= 0.001]  # smaller differences are never the best
WORKERS, THREADS_OF_A_WORKER = 2, 2  # every worker uses about 2 GB of memory
SECONDS_BETWEEN_SUMMARIES = 20
FREE_MEMORY_NEEDED = 12  # GB: no new network starts below it, so that other programs keep their memory
SECONDS_BETWEEN_MEMORY_CHECKS = 30
DEVICE = "cpu"

TEST_DIFFERENCE = 0.1
SHARES = {"numbers": 0.01, "classes": 0.003}  # of the loss
POWERS = {"tanh": 4, "gelu": 4, "relu": 3}
FIXED_NUMBERS = (0.1, 0.2)
RULES = {
    "formula": "d = (L / (p F))^(1/p), p = 4 for tanh and GELU, 3 for ReLU, F = forgetting at 0.1 / 0.1^p, L = share x n / N x loss, "
               "share = 0.01 for numbers and 0.003 for classes and words, with the loss before the growth",
    "fixed_numbers": list(FIXED_NUMBERS),
    "score": "learning minus forgetting at the difference of the rule, in % of its highest value in this layer; below 0 counts as 0",
    "decision": "the formula holds when its mean score over all layers and lengths is higher than that of every fixed number",
}


# ---------------------------------------------------------------- one network

def data_of(task: str, seed: int) -> Data:
    """Only the made-up data is another one for every network."""
    return data_on_device(TASKS[task].data, seed if task.startswith("synthetic") else 0, DEVICE)


@functools.lru_cache(maxsize=1)
def trained_small_network(task: str, neurons: int, seed: int) -> Weights:
    """The network before the growth, kept for the next growth factor of the same layer."""
    case = TASKS[task]
    return train(new_network(case, neurons, seed, DEVICE), data_of(task, seed), case, case.steps, batch_seed=seed)[0]


def measure_network(task: str, growth: Growth, seed: int) -> dict:
    """Train one small network, grow its layer with every difference, and measure the forgetting before and the loss
    during a training that is twice as long as the usual one."""
    case, data, copies = TASKS[task], data_of(task, seed), copies_of_every_neuron(growth)
    network = trained_small_network(task, growth.neurons, seed)
    generator = torch.Generator(DEVICE).manual_seed(1_000 + seed)
    changes = [changes_that_cancel_out(network[0][0], copies, generator) for _ in range(RANDOM_CHANGES)]
    answers = [forgetting(network, grown_networks(network, change, GAPS, copies), data, case.activation)["answers"] for change in changes]
    _, history = train(grown_networks(network, changes[0], GAPS, copies), data, case, round(STEPS_AFTER[task] * LENGTHS[-1]),
                       2_000 + seed, len(LENGTHS))
    return {"seed": seed, "gaps": GAPS, "answers": np.mean(answers, 0).tolist(), **history,
            "loss_before": mean_losses(network, data.validation_inputs, data.validation_targets, case.activation)[0]}


# ---------------------------------------------------------------- files and the summary

def unit_path(output: Path, task: str, growth: Growth, seed: int) -> Path:
    return output / "runs" / task / str(growth) / f"network{seed:03d}.json"


def unit_settings(task: str) -> dict:
    """What a saved network must have been made with to be used again."""
    return case_settings(TASKS[task]) | {"steps_after": STEPS_AFTER[task], "lengths": list(LENGTHS), "random_changes": RANDOM_CHANGES}


def layer_means(runs: list[dict], growth: Growth) -> dict:
    """The means of all networks of one layer. The forgetting is the distance of the new answers from the old ones."""
    return {"networks": len(runs), "neurons": growth.neurons, "added": sum(copies_of_every_neuron(growth)) - growth.neurons, "gaps": GAPS,
            "loss_before": float(np.mean([run["loss_before"] for run in runs])), "forgetting": np.mean([run["answers"] for run in runs], 0).tolist(),
            "loss_at_lengths": np.mean([run["loss"][1:] for run in runs], 0).tolist()}


def difference_from_the_formula(layer: dict, activation: str, kind: str) -> float:
    """The best difference of a layer, from what is known before its training. The kind is numbers or classes."""
    power = POWERS[activation]
    strength_of_forgetting = layer["forgetting"][GAPS.index(TEST_DIFFERENCE)] / TEST_DIFFERENCE**power
    strength_of_learning = SHARES[kind] * layer["added"] / layer["neurons"] * layer["loss_before"]
    return (strength_of_learning / (power * strength_of_forgetting)) ** (1 / power)


def scores_at_lengths(layer: dict, difference: float) -> list[float]:
    """Learning minus forgetting at this difference, in % of its highest value, for every length of the training."""
    loss = np.array(layer["loss_at_lengths"])
    net_gains = loss[:, :1] - loss - np.array(layer["forgetting"])
    return [max(0.0, 100 * float(np.interp(difference, GAPS, net_gain) / net_gain.max())) for net_gain in net_gains]


def judged(layer: dict, activation: str, kind: str) -> dict:
    """The layer with the difference of every rule and its scores."""
    differences = {"formula": difference_from_the_formula(layer, activation, kind)} | {f"always {number:g}": number for number in FIXED_NUMBERS}
    return layer | {"differences": differences, "scores": {rule: scores_at_lengths(layer, difference) for rule, difference in differences.items()}}


def write_summary(output: Path, status: str, done: int, total: int) -> dict:
    tasks = {}
    for task, case in TASKS.items():
        layers = {}
        for growth in GROWTHS:
            paths = [unit_path(output, task, growth, FIRST_NETWORK + number) for number in range(NETWORKS[task])]
            runs = [json.loads(path.read_text(encoding="utf-8")) for path in paths if path.is_file()]
            if runs:
                layers[str(growth)] = judged(layer_means(runs, growth), case.activation, "numbers" if task.startswith("synthetic") else "classes")
        if layers:
            tasks[task] = {"settings": unit_settings(task), "layers": layers}
    scores = [layer["scores"] for task in tasks.values() for layer in task["layers"].values()]
    summary = {"status": status, "done": done, "total": total, "updated_at": datetime.now().isoformat(timespec="seconds"),
               "rules": RULES, "mean_scores": {rule: float(np.mean([layer[rule] for layer in scores])) for rule in (scores or [{}])[0]},
               "lengths": list(LENGTHS), "tasks": tasks}
    write_json(output / "summary.json", summary)
    return summary


def write_progress(output: Path, status: str, done: int, total: int, started: float) -> None:
    write_json(output / "progress.json", {
        "status": status, "done": done, "total": total,
        "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_seconds": round(time.time() - started)})


# ---------------------------------------------------------------- running

def wait_for_free_memory() -> None:
    while psutil.virtual_memory().available < FREE_MEMORY_NEEDED * 1024**3:
        print(f"WAIT {psutil.virtual_memory().available / 1024**3:.0f} GB of memory are free, {FREE_MEMORY_NEEDED} are needed", flush=True)
        time.sleep(SECONDS_BETWEEN_MEMORY_CHECKS)


def run_unit(output: Path, task: str, growth: Growth, seed: int) -> None:
    """Train one network and save it, when its file is not there already."""
    path, settings = unit_path(output, task, growth, seed), unit_settings(task)
    if path.is_file() and json.loads(path.read_text(encoding="utf-8"))["settings"] == settings:
        return
    wait_for_free_memory()
    started = time.time()
    result = measure_network(task, growth, seed)
    write_json(path, {"settings": settings, "seconds": round(time.time() - started, 1), **result})
    learning = result["loss_before"] - np.array(result["loss"][-1])
    print(f"DONE {task} {growth} network {seed} in {time.time() - started:.0f}s: learning {learning[0]:.4f} with exact copies, "
          f"best {learning.max():.4f} at difference {GAPS[learning.argmax()]:g}", flush=True)


def run_units(output: Path, units: list[tuple[str, Growth, int]], workers: int) -> Iterator[None]:
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(THREADS_OF_A_WORKER,)) as pool:
        for finished in as_completed([pool.submit(run_unit, output, *unit) for unit in units]):
            yield finished.result()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--networks", type=int, default=max(NETWORKS.values()), help="at most this many for every layer")
    parser.add_argument("--workers", type=int, default=WORKERS, help="networks measured at the same time")
    parser.add_argument("--only-summary", action="store_true", help="rewrite the summary from the saved networks")
    arguments = parser.parse_args()
    # one network of every layer first, so that a run that is still going has seen all layers equally often
    units = [(task, growth, FIRST_NETWORK + number) for number in range(arguments.networks)
             for task in arguments.tasks if number < NETWORKS[task] for growth in GROWTHS]
    started, done, written = time.time(), 0, 0.0
    if arguments.only_summary:
        done = sum(unit_path(arguments.output, *unit).is_file() for unit in units)
        status = "complete" if done == len(units) else "partial"
        write_summary(arguments.output, status, done, len(units))
        write_progress(arguments.output, status, done, len(units), started)
        return
    if not (arguments.output / "rules.json").is_file():
        write_json(arguments.output / "rules.json", {"written_at": datetime.now().isoformat(timespec="seconds"), **RULES})
    for _ in run_units(arguments.output, units, arguments.workers):
        done += 1
        if time.time() - written > SECONDS_BETWEEN_SUMMARIES:
            write_summary(arguments.output, "running", done, len(units))
            written = time.time()
        write_progress(arguments.output, "running", done, len(units), started)
    write_summary(arguments.output, "complete", done, len(units))
    write_progress(arguments.output, "complete", done, len(units), started)


if __name__ == "__main__":
    main()
