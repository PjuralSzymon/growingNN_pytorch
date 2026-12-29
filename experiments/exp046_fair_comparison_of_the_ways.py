"""Experiment 046, the fair comparison: our way to add neurons next to the published ways, on new networks.

Two questions: is our way (copies with a calculated difference) already better at something than the other ways, and how should it be
adjusted to be better? The ways are in ``exp046_ways_to_add_neurons.py``. Here every way gets the same network, the same number of new
neurons and the same batches, and the zero of every measurement is the same network without new neurons.

For every network (dataset, hidden layers, width, seed):

    1. train it for the training before, with the learning rate of its task
    2. train it on without new neurons, once with every rate of RATES (a rate is a part of the learning rate before)
    3. for every hidden layer and every number of new neurons (a case):
       a. grow the layer in every way, and measure the Change of the answers
       b. train all grown networks on together, once with every rate, with the batches of step 2 and a new optimizer, as growingnn
          starts one after every action. The loss is recorded at many moments, the first ones after 1, 2, 3 and 5 steps
       c. at the end: what the new neurons became (unused, as big as the old ones, similar to another neuron)
       d. train a network that has the bigger layer from the start, with the same two trainings

The first test showed that the learning rate after the growth decides more than the way. So every way is trained with every rate, and
the grades (``exp046_grades_of_the_ways.py``) give every rate, and the best rate of every way as chosen on the seeds TUNING_SEEDS.

The rounds (ROUNDS). A round is a set of ways. A later round answers what the round before left open, on the same networks: a network
with the same seed trains the same again, and every later round repeats two ways of round 1, which shows that the rounds can be compared.

    1    the published ways next to ours, and a network that has the bigger layer from the start
    2    our way adjusted: relatives of old neurons that forget nothing (see the ways)
    3    new neurons with output 0: how long should their incoming weights be, and where should their bias be? (see the ways)
    4    which end of a new neuron should be 0, the outgoing or the incoming one, and how long should the other end be?
    5    both kinds of neurons in one layer, and more lengths
    6    the published ways, our copies and the kinds that the rounds 2 to 5 found, on new seeds and all datasets
    7    the ways of round 6 and GradMax filled up with neurons that have input 0, with plain SGD, the optimizer that growingnn
         trains with by default (the datasets *_plain_sgd)
    8    our adjusted way next to the kinds it is made of and to the kinds of GradMax. For one growth this round need not be
         trained: in a single layer each of its two new ways is one of the kinds of round 6 and 7, and the grades repeat their
         numbers (exp046_grades_of_the_ways.py). It is here so that this can be checked with a trained network
    9    the two new ways of round 8 with quieter neurons; trained only in the growing experiment
    10   a little forgetting on purpose: random neurons whose outgoing weights are 0, 0.03, 0.1, 0.3 and 1 times as long as those
         of the old neurons, next to our copies and to random neurons with input 0

The parts (PARTS). All take the datasets, networks and training of Experiment 041, with new seeds. Two more datasets,
fashion_mnist_sgd and mnist_sgd, train Fashion-MNIST and MNIST with SGD (momentum 0.9), as the images with SGD of report 022: SGD is
what GradMax was made for. (mnist_sgd came after round 5, where what is best with SGD differed from what is best with Adam, so that
this does not rest on one dataset.) Round 7 has two more, fashion_mnist_plain_sgd and mnist_plain_sgd: SGD without momentum, which is
what growingnn trains with when the user sends no optimizer. No round before it had this optimizer, so it tests what they found.
After its first results two more datasets with plain SGD joined round 7, made_up_plain_sgd and text_plain_sgd, so that it does not rest
on two datasets. Their learning rates come from exp046_learning_rate_for_plain_sgd.py, which looks only at networks that never grow.

    main     hidden layers of 8 and 32 neurons that get N/4, N and 4N new ones at the end of the training; they train on for a third of it
    long     N new neurons, and the training after is as long as the training before: does a lead last?
    early    N new neurons after 30% of the training, when the network is still learning by itself
    wide     hidden layers of 128 neurons that get N new ones

GradMax needs an activation with a slope at 0, so ReLU has the slope 1 at exactly 0 here, for all ways. With the usual ReLU its new
neurons never change (tested), and it is the same as no new neurons.

From the repository root (CIFAR-10 is for the cluster):

    $env:PYTHONPATH = "."; python experiments\\exp046_fair_comparison_of_the_ways.py --part main --datasets made_up mnist fashion_mnist text
    $env:PYTHONPATH = "."; python experiments\\exp046_fair_comparison_of_the_ways.py --part main --datasets cifar10
    $env:PYTHONPATH = "."; python experiments\\exp046_fair_comparison_of_the_ways.py --round 2 --part main --datasets made_up mnist fashion_mnist text
    $env:PYTHONPATH = "."; python experiments\\exp046_fair_comparison_of_the_ways.py --part main --only-summary

One JSON file for every network; a finished one is not trained again. ``progress.json`` and ``summary.json`` are rewritten while it
runs. The results of a round and a part are in ``round<round>/<part>``.
"""

from __future__ import annotations

import argparse
import functools
import itertools
import sys
import time
from collections.abc import Callable
from concurrent.futures import as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import experiments.exp024_1_difference_of_copied_neurons as report_022
import experiments.exp041_formula_sets_for_new_neurons as exp041
import experiments.exp046_grades_of_the_ways as grades
import experiments.exp046_ways_to_add_neurons as ways_to_add
import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: these networks are not growingnn models

OUTPUT = ROOT / "experiments/output/exp046_fair_comparison_of_the_ways"
WORKERS, THREADS_OF_A_WORKER = 4, 2
SECONDS_BETWEEN_SUMMARIES = 120

WITH_SGD = {"optimizer": "sgd", "learning_rate": 0.01, "steps": 6_000}
PLAIN_SGD = "plain_sgd"  # SGD without momentum: what growingnn trains with when the user sends no optimizer
WITH_PLAIN_SGD = {"optimizer": PLAIN_SGD, "learning_rate": 0.1, "steps": 6_000}  # ten times the rate of WITH_SGD: a momentum of 0.9 makes its steps ten times as long
TASKS = exp041.TASKS | {"fashion_mnist_sgd": replace(exp041.TASKS["fashion_mnist"], **WITH_SGD), "mnist_sgd": replace(exp041.TASKS["mnist"], **WITH_SGD),
                        "fashion_mnist_plain_sgd": replace(exp041.TASKS["fashion_mnist"], **WITH_PLAIN_SGD), "mnist_plain_sgd": replace(exp041.TASKS["mnist"], **WITH_PLAIN_SGD)}
RATES_OF_PLAIN_SGD = {"made_up": 0.03, "text": 1.0}  # chosen by exp046_learning_rate_for_plain_sgd.py, which looks only at networks that never grow
TASKS |= {f"{name}_plain_sgd": replace(exp041.TASKS[name], optimizer=PLAIN_SGD, learning_rate=rate) for name, rate in RATES_OF_PLAIN_SGD.items()}
OTHER_DATA_FOR_EVERY_SEED = (*exp041.OTHER_DATA_FOR_EVERY_SEED, "made_up_plain_sgd")  # the made-up numbers: every network has its own data
DEPTHS = (1, 2, 4)  # hidden layers
SEEDS = tuple(range(5, 12))  # new networks: Experiment 041 has the seeds 0 to 4
RATES = (1.0, 0.3, 0.1)  # learning rates after the growth, as parts of the one before
FIRST_STEPS_WITH_A_RECORD = (1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200)
PARTS_OF_THE_TRAINING_WITH_A_RECORD = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
UNUSED_BELOW = 0.01  # of the outgoing weights of an old neuron: a new neuron with less is not used

Weights = exp041.Weights
Ways = dict[str, Callable[[ways_to_add.LayerThatGrows], Weights]]


@dataclass(frozen=True)
class Round:
    ways: Ways
    with_a_big_network: bool  # also train a network that has the bigger layer from the start


ROUNDS = {"1": Round(ways_to_add.WAYS_OF_THE_FAIR_COMPARISON, True), "2": Round(ways_to_add.WAYS_OF_ROUND_2, False),
          "3": Round(ways_to_add.WAYS_OF_ROUND_3, False), "4": Round(ways_to_add.WAYS_OF_ROUND_4, False),
          "5": Round(ways_to_add.WAYS_OF_ROUND_5, False), "6": Round(ways_to_add.WAYS_OF_ROUND_6, False),
          "7": Round(ways_to_add.WAYS_OF_ROUND_7, False), "8": Round(ways_to_add.WAYS_OF_ROUND_8, False), "9": Round(ways_to_add.WAYS_OF_ROUND_9, False),
          "10": Round(ways_to_add.WAYS_OF_ROUND_10, False)}


@dataclass(frozen=True)
class Part:
    widths: tuple[int, ...]  # neurons of every hidden layer
    growths: tuple[float, ...]  # new neurons for every old one
    moment: float  # of the training before, at which the neurons are added
    training_after: float  # as a part of the whole training before


PARTS = {
    "main": Part((8, 32), (0.25, 1.0, 4.0), 1.0, 1 / 3),
    "long": Part((8, 32), (1.0,), 1.0, 1.0),
    "early": Part((8, 32), (1.0,), 0.3, 1 / 3),
    "wide": Part((128,), (1.0,), 1.0, 1 / 3),
}


# ---------------------------------------------------------------- training

@functools.lru_cache(maxsize=1)
def data_of(dataset: str, seed: int) -> report_022.Data:
    return TASKS[dataset].data(seed)


def steps_with_a_record(steps: int) -> list[int]:
    """Close together at the start, where a grown network can get worse for a moment, and then at fixed parts of the training."""
    parts = {round(part * steps) for part in PARTS_OF_THE_TRAINING_WITH_A_RECORD}
    return sorted({0, steps} | parts | {step for step in FIRST_STEPS_WITH_A_RECORD if step < steps})


def network_with_widths(task: report_022.Task, widths: list[int], seed: int) -> Weights:
    """As the networks of Experiment 041, with its own number of neurons for every hidden layer."""
    generator, weights = torch.Generator().manual_seed(seed), []
    for comes_in, neurons in itertools.pairwise([task.inputs, *widths, task.outputs]):
        weights += [torch.randn(1, neurons, comes_in, generator=generator, dtype=torch.float64) / comes_in**0.5, torch.zeros(1, neurons, 1, dtype=torch.float64)]
    return weights


def new_optimizer(weights: Weights, task: report_022.Task, rate: float) -> torch.optim.Optimizer:
    """The optimizer of the task with *rate* times its learning rate: Adam, SGD with a momentum of 0.9, or SGD without momentum."""
    if task.optimizer == "adam":
        return torch.optim.Adam(weights, lr=rate * task.learning_rate)
    return torch.optim.SGD(weights, lr=rate * task.learning_rate, momentum=0.0 if task.optimizer == PLAIN_SGD else 0.9)


def train_with_records(weights: Weights, data: report_022.Data, task: report_022.Task, rate: float, steps: int, batch_seed: int) -> tuple[dict, Weights]:
    """Train every network of *weights* on the same batches with a new optimizer and *rate* times the learning rate of the task, as
    Experiment 041 trains. Validation loss and accuracy of every network at steps_with_a_record, and the weights at the end."""
    weights = [weight.detach().to(exp041.TRAINING_PRECISION, copy=True).requires_grad_() for weight in weights]
    optimizer = new_optimizer(weights, task, rate)
    generator, wanted = torch.Generator().manual_seed(batch_seed), set(steps_with_a_record(steps))
    record = {"steps": [], "loss": [], "accuracy": []}
    for step in range(steps + 1):
        if step in wanted:
            loss, accuracy = exp041.validation(weights, data, task.activation)
            record["steps"].append(step)
            record["loss"].append(loss)
            record["accuracy"].append(accuracy)
        if step == steps:
            break
        chosen = torch.randint(len(data.inputs), (report_022.BATCH,), generator=generator)
        optimizer.zero_grad()
        report_022.losses(exp041.outputs_of_networks(weights, data.inputs[chosen], task.activation), data.targets[chosen]).sum().backward()
        optimizer.step()
    return record, [weight.detach().double() for weight in weights]


# ---------------------------------------------------------------- one case, one network

def what_the_new_neurons_became(incoming: torch.Tensor, outgoing: torch.Tensor, new_places: list[int]) -> dict[str, float]:
    """After the training, from the weights of the grown layer (one row for a neuron) and of its reader (one column for a neuron):

    unused     the part of the new neurons whose outgoing weights are shorter than UNUSED_BELOW of those of an old neuron
    size       the length of the outgoing weights of a new neuron, in lengths of an old one
    similar    how close the incoming weights of a new neuron are to those of the most similar other neuron: the |cosine|, 1 for the same"""
    is_new = torch.zeros(len(incoming), dtype=torch.bool)
    is_new[new_places] = True
    sizes = outgoing.norm(dim=0)
    of_an_old_one = sizes[~is_new].mean()
    directions = incoming / incoming.norm(dim=1, keepdim=True).clamp_min(1e-12)
    cosines = (directions @ directions.T).abs()
    cosines.fill_diagonal_(0)
    return {"unused": float((sizes[is_new] < UNUSED_BELOW * of_an_old_one).double().mean()), "size": float(sizes[is_new].mean() / of_an_old_one),
            "similar": float(cosines[is_new].max(dim=1).values.mean())}


def measure_case(network: Weights, loss_before: float, place: int, new: int, task: report_022.Task, data: report_022.Data, seed: int, steps_after: int,
                 ways: Ways) -> dict:
    """Grow the hidden layer *place* by *new* neurons in every way, and train all grown networks on together with every rate."""
    neurons, grown, seconds = network[2 * place].shape[1], [], {}
    for name, way in ways.items():
        layer = ways_to_add.LayerThatGrows(network, place, task, data, loss_before, seed, new)
        started = time.perf_counter()
        grown.append(way(layer))
        seconds[name] = time.perf_counter() - started
    together = [torch.cat(weights) for weights in zip(*grown)]
    change = exp041.changes_of_the_answers(network, together, data, task.activation)
    after = {}
    for rate in RATES:
        record, trained = train_with_records(together, data, task, rate, steps_after, exp041.SEED_OF_THE_TRAINING_AFTER + seed)
        record["new_neurons"] = [what_the_new_neurons_became(trained[2 * place][copy], trained[2 * place + 2][copy], ways_to_add.places_of_the_new_neurons(name, neurons, new))
                                 for copy, name in enumerate(ways)]
        after[str(rate)] = record
    return {"layer": place + 1, "N": neurons, "n": new, "ways": list(ways), "seconds": seconds, "change": change, "after": after}


def big_from_the_start(task: report_022.Task, data: report_022.Data, widths: list[int], seed: int, steps_before: int, steps_after: int) -> dict:
    """A network that has *widths* from its first step, with the two trainings of the grown ones."""
    _, trained = train_with_records(network_with_widths(task, widths, seed), data, task, 1.0, steps_before, seed)
    return {str(rate): train_with_records(trained, data, task, rate, steps_after, exp041.SEED_OF_THE_TRAINING_AFTER + seed)[0] for rate in RATES}


def settings_of(part: Part, task: report_022.Task, ways: Ways) -> dict:
    """What a saved network must have been made with to be used again."""
    return asdict(task) | {"data": task.data.__name__, "part": asdict(part) | {"widths": list(part.widths), "growths": list(part.growths)}, "rates": list(RATES), "ways": list(ways), "little_noise": ways_to_add.LITTLE_NOISE,
                           "fixed_difference": ways_to_add.FIXED_DIFFERENCE, "gradmax_examples": ways_to_add.GRADMAX_EXAMPLES, "unused_below": UNUSED_BELOW,
                           "first_steps_with_a_record": list(FIRST_STEPS_WITH_A_RECORD), "parts_of_the_training_with_a_record": list(PARTS_OF_THE_TRAINING_WITH_A_RECORD),
                           "training_precision": str(exp041.TRAINING_PRECISION)}


def network_file(output: Path, dataset: str, depth: int, width: int, seed: int) -> Path:
    return output / "runs" / dataset / f"{depth}x{width}" / f"seed{seed}.json"


def run_network(output: Path, round_name: str, part_name: str, dataset: str, depth: int, width: int, seed: int) -> str:
    """Train one network and measure every case of it. *output*: the folder of the round and the part."""
    part, this_round, task, name = PARTS[part_name], ROUNDS[round_name], TASKS[dataset], f"{dataset} {depth}x{width} seed {seed}"
    path, settings = network_file(output, dataset, depth, width, seed), settings_of(part, task, this_round.ways)
    if report_022.is_finished(path, settings):
        return f"SKIP {name}"
    report_022.wait_for_free_memory()
    report_022.ACTIVATIONS["relu"] = ways_to_add.relu_with_slope_one_at_zero
    print(f"START {name}", flush=True)
    started, data = time.time(), data_of(dataset, seed if dataset in OTHER_DATA_FOR_EVERY_SEED else 0)
    steps_before, steps_after = round(part.moment * task.steps), round(part.training_after * task.steps)
    before, network = train_with_records(network_with_widths(task, [width] * depth, seed), data, task, 1.0, steps_before, seed)
    loss_before = before["loss"][-1][0]
    unchanged = {str(rate): train_with_records(network, data, task, rate, steps_after, exp041.SEED_OF_THE_TRAINING_AFTER + seed)[0] for rate in RATES}
    cases = []
    for place in range(depth):
        for growth in part.growths:
            new = round(growth * width)
            case = measure_case(network, loss_before, place, new, task, data, seed, steps_after, this_round.ways)
            if this_round.with_a_big_network:
                widths = [width + new * (layer == place) for layer in range(depth)]
                case["big_from_the_start"] = big_from_the_start(task, data, widths, seed, steps_before, steps_after)
            cases.append(case)
    report_022.write_json(path, {"settings": settings, "part": part_name, "dataset": dataset, "depth": depth, "width": width, "seed": seed, "before": before,
                                 "unchanged": unchanged, "cases": cases})
    accuracy = "" if before["accuracy"][-1] is None else f", accuracy {100 * before['accuracy'][-1][0]:.1f}%"
    return f"DONE {name} after {time.time() - started:.0f}s: {len(cases)} cases, loss before the growth {loss_before:.4f}{accuracy}"


# ---------------------------------------------------------------- running

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--round", choices=ROUNDS, default="1")
    parser.add_argument("--part", choices=PARTS, default="main")
    parser.add_argument("--datasets", nargs="+", choices=TASKS, default=list(exp041.TASKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS, help="the first ones choose the learning rates, see the grades")
    parser.add_argument("--depths", nargs="+", type=int, default=DEPTHS, help="hidden layers")
    parser.add_argument("--widths", nargs="+", type=int, help="neurons of every hidden layer, of those of the part")
    parser.add_argument("--workers", type=int, default=WORKERS, help="networks trained at the same time")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--only-summary", action="store_true", help="rewrite the summary from the saved networks")
    arguments = parser.parse_args()
    output, part = arguments.output / f"round{arguments.round}" / arguments.part, PARTS[arguments.part]
    # one seed of every structure first, so that a run that is still going has seen all structures equally often
    units = [(dataset, depth, width, seed) for seed in arguments.seeds for dataset in arguments.datasets for width in arguments.widths or part.widths for depth in arguments.depths]
    if arguments.only_summary:
        grades.write_summary(output, "from the saved networks", 0, len(units))
        print("\n".join(grades.lines_of_the_summary(output)))
        return
    exp041.write_code_version(output)
    started = written = time.time()
    report_022.write_progress(output, "running", 0, len(units), started)
    with exp041.pool_of_workers(arguments.workers, THREADS_OF_A_WORKER) as pool:
        for done, finished in enumerate(as_completed([pool.submit(run_network, output, arguments.round, arguments.part, *unit) for unit in units]), 1):
            print(finished.result(), flush=True)
            status = "complete" if done == len(units) else "running"
            report_022.write_progress(output, status, done, len(units), started)
            if time.time() - written > SECONDS_BETWEEN_SUMMARIES or done == len(units):
                grades.write_summary(output, status, done, len(units))
                written = time.time()
    print("\n".join(grades.lines_of_the_summary(output)))


if __name__ == "__main__":
    main()
