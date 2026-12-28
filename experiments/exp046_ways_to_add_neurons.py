"""Experiment 046: our way to add neurons next to other published ways. How much does each one learn, and how much does it forget?

A layer of N neurons gets n = N new ones. The number is given, because this experiment asks only how the new neurons start. Every way
(WAYS) grows a copy of the same trained network, and all copies train on with the same batches, next to the network without new neurons:

    ours                    copies with the difference of report 045 (L02 with F10, D through all layers), from the weights alone
    net2net                 exact copies (Net2Net, Chen et al. 2015): the copies share the old outgoing weight
    net2net_with_noise      the same with a difference of 0.01. The paper asks for a little noise and gives no size
    random                  random incoming and outgoing weights, as long as those of the old neurons ("random pad" of Net2Net)
    random_without_output   random incoming weights, outgoing weights 0: nothing changes at first (the start of NORTH*, Maile et al. 2022)
    opposite_pairs          pairs with the same random incoming weights and opposite outgoing ones, so they cancel out (the idea of Variance
                            Transfer, Yuan et al. 2023, without its scaling of the old weights and of the learning rates)
    gradmax                 incoming weights 0, outgoing weights from the gradient (GradMax, Evci et al. 2022). The only one that needs
                            data: a forward and a backward run on GRADMAX_EXAMPLES training examples

These are our own short versions of the methods, not the code of their authors. NEEDS_DATA says which ones use examples. As GradMax asks
for it, ReLU has the slope 1 at exactly 0 here, for all ways; with the usual 0 its neurons would never learn.

The part *first look* uses the trained networks that Experiment 041 saved, so only the training after the growth is new. Learning is the
loss of the network without new neurons minus the loss of the grown one, after the same training. Forgetting is the squared Change of the
answers right after the growth (report 022). Both are counted in % of the loss before.

From the repository root (CIFAR-10 is for the cluster):

    $env:PYTHONPATH = "."; python experiments\\exp046_ways_to_add_neurons.py --datasets made_up mnist fashion_mnist text
    $env:PYTHONPATH = "."; python experiments\\exp046_ways_to_add_neurons.py --datasets cifar10
    $env:PYTHONPATH = "."; python experiments\\exp046_ways_to_add_neurons.py --only-summary

One JSON file for every network; a finished one is not trained again. ``progress.json`` and ``summary.json`` are rewritten while it runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import experiments.exp024_1_difference_of_copied_neurons as report_022
import experiments.exp041_change_through_all_layers as through_all_layers
import experiments.exp041_formula_sets_for_new_neurons as exp041
import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: these networks are not growingnn models

OUTPUT = ROOT / "experiments/output/exp046_ways_to_add_neurons"
WORKERS, THREADS_OF_A_WORKER = 4, 2
MOMENTS_OF_ADDING = exp041.MOMENTS_OF_ADDING
LITTLE_NOISE = 0.01  # difference of net2net_with_noise
GRADMAX_EXAMPLES = 512  # training examples for the gradient
SECONDS_BETWEEN_SUMMARIES = 60

Weights = exp041.Weights


# ---------------------------------------------------------------- the layer that grows

def relu_with_slope_one_at_zero(values: torch.Tensor) -> torch.Tensor:
    return values * (values >= 0)


class LayerThatGrows:
    """One hidden layer of a trained network, and what the ways may use of it. Weights are (1, neurons, inputs)."""

    def __init__(self, network: Weights, place: int, task: report_022.Task, data: report_022.Data, loss: float, seed: int):
        self.network, self.place, self.task, self.data, self.loss = network, place, task, data, loss
        self.weight, self.bias, self.reader = network[2 * place][0], network[2 * place + 1][0], network[2 * place + 2][0]
        self.neurons = len(self.weight)
        self.generator = torch.Generator().manual_seed(1_000 * seed + place)

    def random_rows(self, rows: int, length: int, size: torch.Tensor) -> torch.Tensor:
        """*rows* random directions, each as long as *size*."""
        values = torch.randn(rows, length, generator=self.generator, dtype=torch.float64)
        return values * size / values.norm(dim=1, keepdim=True)

    def random_incoming(self, rows: int) -> torch.Tensor:
        """As long as the incoming weights of the old neurons are on average."""
        return self.random_rows(rows, self.weight.shape[1], self.weight.norm(dim=1).mean())

    def random_outgoing(self, columns: int) -> torch.Tensor:
        return self.random_rows(columns, len(self.reader), self.reader.norm(dim=0).mean()).T

    def with_neurons_next_to_the_old_ones(self, incoming: torch.Tensor, outgoing: torch.Tensor) -> Weights:
        """The old neurons stay as they are. New neurons have the bias 0."""
        grown = [weight.clone() for weight in self.network]
        grown[2 * self.place] = torch.cat([self.weight, incoming])[None]
        grown[2 * self.place + 1] = torch.cat([self.bias, torch.zeros(len(incoming), 1, dtype=torch.float64)])[None]
        grown[2 * self.place + 2] = torch.cat([self.reader, outgoing], 1)[None]
        return grown

    def with_copies(self, difference: float) -> Weights:
        """Every neuron becomes two, which differ by *difference*, as in report 022."""
        copies = [2] * self.neurons
        changes = report_022.changes_that_cancel_out(self.weight, copies, self.generator)
        return exp041.grown_networks(self.network, self.place, changes, [difference], copies)


# ---------------------------------------------------------------- the ways to add neurons

def ours(layer: LayerThatGrows) -> Weights:
    layers = [(weight[0], bias[0, :, 0]) for weight, bias in zip(layer.network[::2], layer.network[1::2])]
    tokens = not layer.data.inputs.is_floating_point()
    return layer.with_copies(through_all_layers.best_difference_of_a_layer(layers, layer.place, layer.task.activation, layer.neurons, layer.loss, tokens))


def net2net(layer: LayerThatGrows) -> Weights:
    return layer.with_copies(0.0)


def net2net_with_noise(layer: LayerThatGrows) -> Weights:
    return layer.with_copies(LITTLE_NOISE)


def random_neurons(layer: LayerThatGrows) -> Weights:
    return layer.with_neurons_next_to_the_old_ones(layer.random_incoming(layer.neurons), layer.random_outgoing(layer.neurons))


def random_without_output(layer: LayerThatGrows) -> Weights:
    incoming = layer.random_incoming(layer.neurons)
    return layer.with_neurons_next_to_the_old_ones(incoming, torch.zeros(len(layer.reader), layer.neurons, dtype=torch.float64))


def opposite_pairs(layer: LayerThatGrows) -> Weights:
    pairs = layer.neurons // 2
    incoming, outgoing = layer.random_incoming(pairs), layer.random_outgoing(pairs)
    return layer.with_neurons_next_to_the_old_ones(torch.cat([incoming, incoming]), torch.cat([outgoing, -outgoing], 1))


def gradmax(layer: LayerThatGrows) -> Weights:
    """The outgoing weights are the directions of the next layer in which the loss would fall fastest: the largest left singular vectors
    of the mean of dL/dz (next layer) times the inputs of the growing layer. The mean length of all new ones is that of the old ones. A
    layer has at most as many such directions as it has inputs or readers; further neurons start with 0."""
    chosen = torch.randint(len(layer.data.inputs), (GRADMAX_EXAMPLES,), generator=layer.generator)
    inputs, activation = layer.data.inputs[chosen], report_022.ACTIVATIONS[layer.task.activation]
    if inputs.is_floating_point():
        signal = inputs.double()
    else:  # tokens: every one is a column of the first layer
        signal = torch.zeros(len(inputs), layer.network[0].shape[2], dtype=torch.float64).scatter_add_(1, inputs, torch.ones_like(inputs, dtype=torch.float64))
    comes_in = signal
    for index, (weight, bias) in enumerate(zip(layer.network[::2], layer.network[1::2])):
        if index == layer.place:
            comes_in = signal
        signal = signal @ weight[0].T + bias[0, :, 0]
        if index == layer.place + 1:
            signal = read = signal.detach().requires_grad_()
        if index < len(layer.network) // 2 - 1:
            signal = activation(signal)
    slope, = torch.autograd.grad(report_022.losses(signal[None], layer.data.targets[chosen]).sum(), read)
    directions, sizes, _ = torch.linalg.svd(slope.T @ comes_in, full_matrices=False)
    outgoing = torch.zeros(len(layer.reader), layer.neurons, dtype=torch.float64)
    found = min(layer.neurons, directions.shape[1])
    outgoing[:, :found] = directions[:, :found]
    outgoing *= layer.reader.norm(dim=0).mean()
    return layer.with_neurons_next_to_the_old_ones(torch.zeros(layer.neurons, layer.weight.shape[1], dtype=torch.float64), outgoing)


WAYS = {"ours": ours, "net2net": net2net, "net2net_with_noise": net2net_with_noise, "random": random_neurons, "random_without_output": random_without_output,
        "opposite_pairs": opposite_pairs, "gradmax": gradmax}
NEEDS_DATA = ("gradmax",)


# ---------------------------------------------------------------- one network

def measure_layer(network: Weights, unchanged: dict, place: int, task: report_022.Task, data: report_022.Data, seed: int) -> dict:
    """Grow one layer in every way, measure what is forgotten, and train all of them on together."""
    loss, grown, seconds = unchanged["loss"][0][0], [], {}
    for name, way in WAYS.items():
        layer = LayerThatGrows(network, place, task, data, loss, seed)
        started = time.perf_counter()
        grown.append(way(layer))
        seconds[name] = time.perf_counter() - started
    together = [torch.cat(weights) for weights in zip(*grown)]
    change = exp041.changes_of_the_answers(network, together, data, task.activation)
    history, _ = exp041.train(together, data, task, task.steps_after, exp041.SEED_OF_THE_TRAINING_AFTER + seed, exp041.MOMENTS)
    return {"layer": place + 1, "ways": list(WAYS), "seconds": seconds, "change": change, **history, "unchanged": unchanged}


def run_network(output: Path, dataset: str, depth: int, width: int, seed: int) -> str:
    name, path = f"{dataset} {depth}x{width} seed {seed}", output / "runs" / dataset / f"{depth}x{width}" / f"seed{seed}.json"
    source = exp041.network_folder(exp041.OUTPUT, dataset, depth, width, seed) / "network.pt"
    if path.is_file():
        return f"SKIP {name}"
    if not source.is_file():
        return f"MISSING {name}: Experiment 041 has not trained this network"
    report_022.wait_for_free_memory()
    report_022.ACTIVATIONS["relu"] = relu_with_slope_one_at_zero
    started, task = time.time(), exp041.TASKS[dataset]
    data, saved = exp041.data_of(dataset, seed if dataset in exp041.OTHER_DATA_FOR_EVERY_SEED else 0), torch.load(source, weights_only=False)
    cases = [{"moment": moment, **measure_layer(saved["moments"][moment]["weights"], saved["moments"][moment]["unchanged"], place, task, data, seed)}
             for moment in MOMENTS_OF_ADDING for place in range(depth)]
    path.parent.mkdir(parents=True, exist_ok=True)
    report_022.write_json(path, {"dataset": dataset, "depth": depth, "width": width, "seed": seed, "cases": cases})
    return f"DONE {name} after {time.time() - started:.0f}s"


# ---------------------------------------------------------------- the summary

def grades_of_a_case(case: dict) -> dict[str, np.ndarray]:
    """One number for every way, in % of the loss before. *learning_early*: after the first fifth of the training."""
    loss, without = np.array(case["loss"]), np.array([moment[0] for moment in case["unchanged"]["loss"]])
    learning, forgetting = 100 * (without[:, None] - loss) / without[0], 100 * np.square(case["change"]) / without[0]
    return {"learning": learning[-1], "learning_early": learning[1], "forgetting": forgetting, "net": learning[-1] - forgetting, "rise": -learning[0],
            "pays": 100.0 * (learning[-1] > 0), "seconds": np.array([case["seconds"][name] for name in case["ways"]])}


def write_summary(output: Path, status: str) -> None:
    """The mean over the seeds of every kind of growth, then over the kinds, then over the datasets, so every dataset counts the same."""
    kinds = defaultdict(list)
    for path in sorted((output / "runs").glob("*/*/seed*.json")):
        network = json.loads(path.read_text(encoding="utf-8"))
        for case in network["cases"]:
            kinds[network["dataset"], network["depth"], network["width"], case["layer"], case["moment"]].append(grades_of_a_case(case))
    if not kinds:
        return
    keys = sorted(kinds)
    means = {grade: np.array([np.mean([case[grade] for case in kinds[key]], 0) for key in keys]) for grade in kinds[keys[0]][0]}
    datasets, widths = np.array([key[0] for key in keys]), np.array([key[2] for key in keys])
    summary = {"status": status, "ways": list(WAYS), "needs_data": NEEDS_DATA, "networks": len(list((output / "runs").glob("*/*/seed*.json"))), "kinds_of_growth": len(keys), "keys": keys,
               "of_every_kind": {name: values.tolist() for name, values in means.items()}}
    for group, own in {"all": widths > 0, **{str(width): widths == width for width in sorted(set(widths.tolist()))}}.items():
        by_dataset = {name: {grade: values[own & (datasets == name)].mean(0).tolist() for grade, values in means.items()} for name in sorted(set(datasets.tolist()))}
        summary[group] = {"by_dataset": by_dataset, "mean": {grade: np.mean([one[grade] for one in by_dataset.values()], 0).tolist() for grade in means}}
    report_022.write_json(output / "summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", choices=exp041.TASKS, default=list(exp041.TASKS))
    parser.add_argument("--seeds", type=int, default=exp041.SEEDS)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--only-summary", action="store_true")
    arguments = parser.parse_args()
    output = arguments.output
    if arguments.only_summary:
        write_summary(output, "from the saved networks")
        return
    exp041.write_code_version(output)
    units = [(dataset, depth, width, seed) for seed in range(arguments.seeds) for dataset in arguments.datasets for width in exp041.WIDTHS for depth in exp041.DEPTHS]
    started = written = time.time()
    with exp041.pool_of_workers(arguments.workers, THREADS_OF_A_WORKER) as pool:
        for done, finished in enumerate(as_completed([pool.submit(run_network, output, *unit) for unit in units]), 1):
            print(finished.result(), flush=True)
            status = "complete" if done == len(units) else "running"
            report_022.write_progress(output, status, done, len(units), started)
            if time.time() - written > SECONDS_BETWEEN_SUMMARIES or done == len(units):
                write_summary(output, status)
                written = time.time()


if __name__ == "__main__":
    main()
