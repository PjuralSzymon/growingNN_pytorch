"""Experiment 040: how learning and forgetting change with the number of new neurons.

The networks of report 022 (one hidden layer, four tasks) get n new neurons in their hidden layer, for many n from 1 to four
times the layer. The new neurons are copies with the difference that the formula of report 022 calculates, which is what
growingnn does. Every network is measured twice after the same training, on the same batches and for the same number of steps:

    learning     the loss of the same network trained on without new neurons, minus the loss of the grown network
    forgetting   the squared Change of the answers right after the new neurons were added

One JSON file per task, layer and network; a finished file is not trained again:

    python experiments/exp040_learning_and_forgetting_by_number_of_neurons.py
    python experiments/exp040_learning_and_forgetting_by_number_of_neurons.py --one synthetic 16 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import experiments.exp024_1_difference_of_copied_neurons as report_022
import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: these networks are not growingnn models

OUTPUT = ROOT / "experiments/output/exp040_learning_and_forgetting_by_number_of_neurons/runs"
SIZES = (4, 8, 16, 32, 64)  # neurons of the hidden layer
CANDIDATE_NUMBERS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)  # of new neurons, up to MOST_NEW_NEURONS times the layer
MOST_NEW_NEURONS = 4
NETWORKS = {"synthetic": 20, "images": 10, "images_sgd": 10, "language": 6}
MOMENTS = 5  # of the training after the growth, at which the validation loss is measured
LARGEST_DIFFERENCE = 1.0  # as in growingnn
WORKERS = 6


def numbers_of_new_neurons(neurons: int) -> list[int]:
    return [number for number in CANDIDATE_NUMBERS if number <= MOST_NEW_NEURONS * neurons]


def difference_of_the_formula(new: int, neurons: int, loss: float, change_in_the_test: float) -> float:
    """The formula of report 022, at most LARGEST_DIFFERENCE; when the small test changes nothing, the largest difference."""
    if change_in_the_test == 0:
        return LARGEST_DIFFERENCE
    return min(LARGEST_DIFFERENCE, report_022.our_formula(new / neurons, loss, change_in_the_test))


def measure(task_name: str, neurons: int, seed: int, output: Path = OUTPUT) -> str:
    """Train one network, then grow it by every number of new neurons, each in its own copy, and train every copy on."""
    torch.set_num_threads(1)
    path = output / f"{task_name}_{neurons}_{seed}.json"
    if path.exists():
        return f"SKIP {path.name}"
    started, task = time.time(), report_022.FOUR_TASKS[task_name]
    data = report_022.data_on_device(task.data, 0 if task_name in report_022.TASKS_WITH_THE_SAME_DATA else seed)
    network, _ = report_022.train(report_022.new_network(task, neurons, seed), data, task, task.steps, batch_seed=seed)
    loss_before = report_022.validation_losses(network, data, task.activation)[0]
    _, unchanged = report_022.train(network, data, task, task.steps_after, 2_000 + seed, MOMENTS)
    rows = []
    for new in numbers_of_new_neurons(neurons):
        copies = report_022.copies_of_every_neuron(report_022.Growth(neurons, (neurons + new) / neurons))
        changes = report_022.changes_that_cancel_out(network[0][0], copies, torch.Generator().manual_seed(1_000 * seed + new))
        (test,), _ = report_022.forgetting(network, changes, copies, [report_022.TEST_DIFFERENCE], data, task.activation)
        difference = difference_of_the_formula(new, neurons, loss_before, test)
        (change,), _ = report_022.forgetting(network, changes, copies, [difference], data, task.activation)
        _, grown = report_022.train(report_022.grown_networks(network, changes, [difference], copies), data, task, task.steps_after, 2_000 + seed, MOMENTS)
        rows.append({"n": new, "d": difference, "change": change, "loss": [loss[0] for loss in grown["loss"]]})
    output.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"task": task_name, "N": neurons, "seed": seed, "loss_before": loss_before, "steps": unchanged["steps"],
                                "unchanged": [loss[0] for loss in unchanged["loss"]], "rows": rows}))
    return f"DONE {path.name} {time.time() - started:.0f}s"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--one", nargs=3, metavar=("TASK", "NEURONS", "SEED"), help="measure only this network")
    parser.add_argument("--workers", type=int, default=WORKERS)
    arguments = parser.parse_args()
    if arguments.one:
        units = [(arguments.one[0], int(arguments.one[1]), int(arguments.one[2]))]
    else:
        units = [(task, neurons, seed) for seed in range(max(NETWORKS.values())) for task in NETWORKS if seed < NETWORKS[task] for neurons in SIZES]
    with ProcessPoolExecutor(min(arguments.workers, len(units))) as pool:
        for finished in as_completed([pool.submit(measure, *unit) for unit in units]):
            print(finished.result(), flush=True)


if __name__ == "__main__":
    main()
