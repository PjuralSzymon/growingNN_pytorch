"""Experiment 046, growing several times: a small network grows again and again, as in growingnn. Which way to add neurons ends best?

The fair comparison (``exp046_fair_comparison_of_the_ways.py``) grows one layer once. Here a network starts with START_WIDTH neurons in
every hidden layer and doubles all hidden layers GROWTHS times. Between two growths it trains for one generation (GENERATION of the
training of its task), every time with a new optimizer, as growingnn starts one after every action. Every way grows its own network, so
what a way did in the first growth is there in the second one. All ways train on the same batches. Next to them:

    never_grows           the start network, trained as long, with the same new optimizers
    big_from_the_start    a network that has the last size from its first step, trained as long, with the same new optimizers

The first generation has the learning rate of the task. The later ones are trained once with every rate of the fair comparison.

The rounds (ROUNDS), as in the fair comparison: a later round has other ways and repeats two ways of round 1 on the same networks.

    1    the published ways next to our copies
    2    the kinds of neurons that the rounds 2 to 5 of the fair comparison found
    3    the ways of round 7 of the fair comparison, with plain SGD (the datasets *_plain_sgd)
    4    our adjusted way (round 8 of the fair comparison) next to the kinds of neurons it is made of and to the three kinds of
         GradMax, on all datasets
    5    the same ways and the two with shorter weights of round 6, so that it holds every candidate of our adjusted way and can
         start before one is chosen; the network grows five times instead of three: 4, 8, 16, 32, 64, 128 neurons
    6    the two new ways of round 4 with quieter neurons (round 9 of the fair comparison), on the networks of round 4

From the repository root:

    $env:PYTHONPATH = "."; python experiments\\exp046_growing_several_times.py --datasets made_up mnist fashion_mnist text
    $env:PYTHONPATH = "."; python experiments\\exp046_growing_several_times.py --only-summary
    $env:PYTHONPATH = "."; python experiments\\exp046_growing_several_times.py --round all        one summary of the rounds 1 and 2
    $env:PYTHONPATH = "."; python experiments\\exp046_growing_several_times.py --round 1+4        one summary of the rounds 1 and 4
    $env:PYTHONPATH = "."; python experiments\\exp046_growing_several_times.py --round 4+6        one summary of the rounds 4 and 6

One JSON file for every network; a finished one is not trained again. ``progress.json`` and ``summary.json`` are rewritten while it runs.
The results of a round are in ``round<round>``. ``--round all``, ``--round 1+4`` and ``--round 4+6`` train nothing: they put the ways of their rounds
side by side, for the networks that every one of these rounds has, and write that summary to ``all_rounds``, ``rounds_1_and_4`` and ``rounds_4_and_6``.
``1+4`` and ``4+6`` also hold our adjusted way: where growing round 4 did not train the way that was chosen (the one with shorter weights, for
SGD), its numbers come from growing round 6, which trained it on the same start networks.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections.abc import Callable
from concurrent.futures import as_completed
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import experiments.exp024_1_difference_of_copied_neurons as report_022
import experiments.exp041_formula_sets_for_new_neurons as exp041
import experiments.exp046_fair_comparison_of_the_ways as comparison
import experiments.exp046_grades_of_the_ways as grades
import experiments.exp046_ways_to_add_neurons as ways_to_add
import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: these networks are not growingnn models

OUTPUT = comparison.OUTPUT / "growing_several_times"
WORKERS, THREADS_OF_A_WORKER = 4, 2
SECONDS_BETWEEN_SUMMARIES = 120

START_WIDTH = 4  # neurons of every hidden layer at the start: clearly too few for every task
GROWTHS = 3  # every one doubles all hidden layers: 4, 8, 16, 32 neurons
GENERATION = 1 / 3  # of the training of the task
DEPTHS = (1, 2, 4)
SEEDS = (5, 6, 7, 8, 9)
MORE_GROWTHS = 5  # round 5: 4, 8, 16, 32, 64, 128 neurons
ROUNDS = {"1": ways_to_add.WAYS_THAT_GROW_SEVERAL_TIMES, "2": ways_to_add.WAYS_THAT_GROW_SEVERAL_TIMES_IN_ROUND_2, "3": ways_to_add.WAYS_OF_ROUND_7,
          "4": ways_to_add.WAYS_OF_ROUND_8, "5": ways_to_add.WAYS_OF_ROUND_8 | ways_to_add.WAYS_OF_ROUND_9, "6": ways_to_add.WAYS_OF_ROUND_9,
          "7": ways_to_add.WAYS_WITH_A_NAME}
GROWTHS_OF_THE_ROUND = {"1": GROWTHS, "2": GROWTHS, "3": GROWTHS, "4": GROWTHS, "5": MORE_GROWTHS, "6": GROWTHS, "7": GROWTHS}
RATES_OF_THE_ROUND = {"7": (1.0,)}  # round 7 trains only with the same learning rate after a growth, as growingnn does; every other round with comparison.RATES
ALL_ROUNDS, PUBLISHED_WITH_ADJUSTED, ADJUSTED_WITH_QUIET = "all", "1+4", "4+6"
# rounds on the same networks whose ways stand side by side in one summary, the folder of that summary, and the rounds that our
# adjusted way takes its numbers from where the rounds of the summary did not train the chosen way (round 6 trained the way with
# shorter weights that was chosen for SGD). Round 3 has its own datasets (plain SGD), so it is not a part of "all"
ROUNDS_TOGETHER = {ALL_ROUNDS: (("1", "2"), "all_rounds", ()), PUBLISHED_WITH_ADJUSTED: (("1", "4"), "rounds_1_and_4", ("6",)),
                   ADJUSTED_WITH_QUIET: (("4",), "rounds_4_and_6", ("6",))}

Weights = exp041.Weights


def batch_seed(seed: int, generation: int) -> int:
    """The same batches for everything that is compared in one generation of one network."""
    return exp041.SEED_OF_THE_TRAINING_AFTER * generation + seed


def left_the_range_of_the_numbers(network: Weights, loss: float) -> bool:
    """The training before went so far wrong that the loss or a weight is not a finite number any more."""
    return not math.isfinite(loss) or not all(bool(torch.isfinite(weight).all()) for weight in network)


def grown_in_every_layer(network: Weights, way: Callable[[ways_to_add.LayerThatGrows], Weights], task: report_022.Task, data: report_022.Data, loss: float, seed: int) -> Weights:
    """Every hidden layer gets as many new neurons as it has, the first layer first.

    A network that left the range of the numbers has nothing a way could calculate from (GradMax and our copies stop with an error
    there). It only gets the new size, with random neurons with output 0, and stays what it is: its loss is not a number, and the
    summary counts it (not_a_number). The other ways of the same start network go on."""
    if left_the_range_of_the_numbers(network, loss):
        way = ways_to_add.random_without_output
    for place in range(len(network) // 2 - 1):
        network = way(ways_to_add.LayerThatGrows(network, place, task, data, loss, seed))
    return network


def one_copy(weights: Weights, copy: int) -> Weights:
    return [weight[copy:copy + 1] for weight in weights]


def generations_of_the_ways(start: Weights, loss: float, task: report_022.Task, data: report_022.Data, rate: float, steps: int, seed: int,
                            ways: comparison.Ways, growths: int = GROWTHS) -> list[dict]:
    """Grow the network of every way and train all of them together, *growths* times. One record for every generation."""
    networks, losses, records = {name: start for name in ways}, {name: loss for name in ways}, []
    for generation in range(1, growths + 1):
        grown = [grown_in_every_layer(networks[name], way, task, data, losses[name], 10 * seed + generation) for name, way in ways.items()]
        record, trained = comparison.train_with_records([torch.cat(weights) for weights in zip(*grown)], data, task, rate, steps, batch_seed(seed, generation))
        networks = {name: one_copy(trained, copy) for copy, name in enumerate(ways)}
        losses = {name: record["loss"][-1][copy] for copy, name in enumerate(ways)}
        records.append(record)
    return records


def generations_without_growth(network: Weights, task: report_022.Task, data: report_022.Data, rate: float, steps: int, seed: int, growths: int = GROWTHS) -> list[dict]:
    """The same generations for a network that keeps its size."""
    records = []
    for generation in range(1, growths + 1):
        record, network = comparison.train_with_records(network, data, task, rate, steps, batch_seed(seed, generation))
        records.append(record)
    return records


def settings_of(task: report_022.Task, ways: comparison.Ways, growths: int = GROWTHS, rates: tuple[float, ...] = comparison.RATES) -> dict:
    return asdict(task) | {"data": task.data.__name__, "start_width": START_WIDTH, "growths": growths, "generation": GENERATION, "rates": list(rates),
                           "ways": list(ways), "little_noise": ways_to_add.LITTLE_NOISE, "fixed_difference": ways_to_add.FIXED_DIFFERENCE,
                           "gradmax_examples": ways_to_add.GRADMAX_EXAMPLES, "training_precision": str(exp041.TRAINING_PRECISION)}


def network_file(output: Path, dataset: str, depth: int, seed: int) -> Path:
    return output / "runs" / dataset / f"{depth}_layers" / f"seed{seed}.json"


def run_network(output: Path, round_name: str, dataset: str, depth: int, seed: int) -> str:
    """*output*: the folder of the round."""
    task, ways, name = comparison.TASKS[dataset], ROUNDS[round_name], f"{dataset} {depth} layers seed {seed}"
    growths, rates = GROWTHS_OF_THE_ROUND[round_name], RATES_OF_THE_ROUND.get(round_name, comparison.RATES)
    path, settings = network_file(output, dataset, depth, seed), settings_of(task, ways, growths, rates)
    if report_022.is_finished(path, settings):
        return f"SKIP {name}"
    report_022.wait_for_free_memory()
    report_022.ACTIVATIONS["relu"] = ways_to_add.relu_with_slope_one_at_zero
    print(f"START {name}", flush=True)
    started, data = time.time(), comparison.data_of(dataset, seed if dataset in comparison.OTHER_DATA_FOR_EVERY_SEED else 0)
    steps, last_width = round(GENERATION * task.steps), START_WIDTH * 2**growths
    first, start = comparison.train_with_records(comparison.network_with_widths(task, [START_WIDTH] * depth, seed), data, task, 1.0, steps, seed)
    first_of_big, big = comparison.train_with_records(comparison.network_with_widths(task, [last_width] * depth, seed), data, task, 1.0, steps, seed)
    after = {str(rate): {"ways": generations_of_the_ways(start, first["loss"][-1][0], task, data, rate, steps, seed, ways, growths),
                         "never_grows": generations_without_growth(start, task, data, rate, steps, seed, growths),
                         "big_from_the_start": generations_without_growth(big, task, data, rate, steps, seed, growths)} for rate in rates}
    report_022.write_json(path, {"settings": settings, "dataset": dataset, "depth": depth, "seed": seed, "ways": list(ways), "first_generation": first,
                                 "first_generation_of_big": first_of_big, "after": after})
    return f"DONE {name} after {time.time() - started:.0f}s: loss after the first generation {first['loss'][-1][0]:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--round", choices=[*ROUNDS, *ROUNDS_TOGETHER], default="1")
    parser.add_argument("--datasets", nargs="+", choices=comparison.TASKS, default=list(exp041.TASKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS, help="the first ones choose the learning rates, see the grades")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--only-summary", action="store_true")
    arguments = parser.parse_args()
    if arguments.round in ROUNDS_TOGETHER:
        rounds, folder, with_the_chosen_ways = ROUNDS_TOGETHER[arguments.round]
        grades.write_summary_of_all_rounds([arguments.output / f"round{name}" for name in rounds], arguments.output / folder,
                                           tuple(arguments.output / f"round{name}" for name in with_the_chosen_ways))
        print("\n".join(grades.lines_of_the_summary_of_growing(arguments.output / folder)))
        return
    output = arguments.output / f"round{arguments.round}"
    units = [(dataset, depth, seed) for seed in arguments.seeds for dataset in arguments.datasets for depth in DEPTHS]
    if arguments.only_summary:
        grades.write_summary_of_growing(output, "from the saved networks", 0, len(units))
        print("\n".join(grades.lines_of_the_summary_of_growing(output)))
        return
    exp041.write_code_version(output)
    started = written = time.time()
    report_022.write_progress(output, "running", 0, len(units), started)
    with exp041.pool_of_workers(arguments.workers, THREADS_OF_A_WORKER) as pool:
        for done, finished in enumerate(as_completed([pool.submit(run_network, output, arguments.round, *unit) for unit in units]), 1):
            print(finished.result(), flush=True)
            status = "complete" if done == len(units) else "running"
            report_022.write_progress(output, status, done, len(units), started)
            if time.time() - written > SECONDS_BETWEEN_SUMMARIES or done == len(units):
                grades.write_summary_of_growing(output, status, done, len(units))
                written = time.time()
    print("\n".join(grades.lines_of_the_summary_of_growing(output)))


if __name__ == "__main__":
    main()
