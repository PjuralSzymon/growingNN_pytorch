"""Experiment 046: which learning rate plain SGD gets on made-up numbers and on text.

Round 7 of the fair comparison trains with plain SGD (no momentum), the optimizer growingnn uses when the user sends none. MNIST and
Fashion-MNIST got ten times the rate of SGD with momentum. Made-up numbers and text were only trained with Adam, so they have no rate
for SGD. This script chooses one by a rule that looks at no way to add neurons:

    Every start network of growing several times (1, 2 and 4 hidden layers of 4 neurons, the two tuning seeds) trains all its
    generations without growing, with every rate of RATES. The rate of a dataset is the one with the lowest validation loss at the
    end: the mean over its networks of the loss in % of the lowest loss of that network. A rate at an end of RATES is no answer.

Run (minutes on a CPU):
    $env:PYTHONPATH = "."; python experiments\\exp046_learning_rate_for_plain_sgd.py

It writes ``summary.json`` to its folder. The chosen rates are then written into TASKS of the fair comparison by hand.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

import experiments.exp024_1_difference_of_copied_neurons as report_022
import experiments.exp041_formula_sets_for_new_neurons as exp041
import experiments.exp046_fair_comparison_of_the_ways as comparison
import experiments.exp046_growing_several_times as growing
import experiments.exp046_ways_to_add_neurons as ways_to_add
import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: these networks are not growingnn models

OUTPUT = comparison.OUTPUT / "learning_rate_for_plain_sgd"
THREADS = 2
DATASETS = ("made_up", "text")  # the datasets of Experiment 041 that have no rate for SGD yet
RATES = (3.0, 1.0, 0.3, 0.1, 0.03, 0.01)
SEEDS = (5, 6)  # the tuning seeds of the fair comparison


def loss_at_the_end(dataset: str, depth: int, seed: int, rate: float) -> float:
    """The validation loss of the start network after all generations with plain SGD and *rate*; infinite when the training broke."""
    task = replace(comparison.TASKS[dataset], optimizer=comparison.PLAIN_SGD, learning_rate=rate)
    data = comparison.data_of(dataset, seed if dataset in exp041.OTHER_DATA_FOR_EVERY_SEED else 0)
    network = comparison.network_with_widths(task, [growing.START_WIDTH] * depth, seed)
    record, network = comparison.train_with_records(network, data, task, 1.0, round(growing.GENERATION * task.steps), seed)
    records = [record, *growing.generations_without_growth(network, task, data, 1.0, round(growing.GENERATION * task.steps), seed)]
    loss = records[-1]["loss"][-1][0]
    return loss if math.isfinite(loss) else math.inf


def rate_of(losses: dict[str, dict[str, float]]) -> tuple[float, dict[str, float]]:
    """*losses*: for every network, the loss at the end with every rate. The chosen rate, and for every rate the mean over the
    networks of the loss in % of the lowest loss of that network."""
    means = {str(rate): sum(100 * of_network[str(rate)] / min(of_network.values()) for of_network in losses.values()) / len(losses) for rate in RATES}
    return float(min(means, key=means.get)), means


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    torch.set_num_threads(THREADS)
    report_022.ACTIVATIONS["relu"] = ways_to_add.relu_with_slope_one_at_zero
    summary = {"rates": list(RATES), "seeds": list(SEEDS), "depths": list(growing.DEPTHS), "datasets": {}}
    for dataset in arguments.datasets:
        losses = {}
        for depth in growing.DEPTHS:
            for seed in SEEDS:
                losses[f"{depth} layers seed {seed}"] = {str(rate): loss_at_the_end(dataset, depth, seed, rate) for rate in RATES}
                print(f"DONE {dataset} {depth} layers seed {seed}: " + ", ".join(f"{rate:g}: {loss:.4f}" for rate, loss in zip(RATES, losses[f'{depth} layers seed {seed}'].values())), flush=True)
        rate, means = rate_of(losses)
        summary["datasets"][dataset] = {"rate": rate, "at_an_end_of_the_rates": rate in (RATES[0], RATES[-1]), "loss_in_percent_of_the_lowest": means, "losses": losses}
        report_022.write_json(arguments.output / "summary.json", summary)
        print(f"RATE {dataset}: {rate:g}   (loss in % of the lowest: " + ", ".join(f"{name}: {mean:.1f}" for name, mean in means.items()) + ")", flush=True)


if __name__ == "__main__":
    main()
