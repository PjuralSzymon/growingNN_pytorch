"""Experiment 047: where should a network get new neurons, and how many?

Report 046 found that new neurons should start with random incoming weights and outgoing weights of 0. Then nothing is forgotten when
they are added, and one question is left: which layer gains the most from new neurons, and from how many. This experiment looks for
signals that say it before anything is added. A signal may use the structure, the weights, the recorded loss and the gradients of the
training that has already happened. It may not train or try a grown network.

Part "signals" (round 1). Small dense networks with layers of different sizes train for one generation. Then, for every hidden layer
and every number of new neurons of NEW_NEURONS, a copy of the network gets the neurons and trains on for one more generation, next to
the network without new neurons, on the same batches. Measured: the gain, the loss without new neurons minus the loss of the grown
network, in % of the loss before. Calculated before the growth: the signals of every layer (signals_of_a_layer).

Part "policies" (round 2). A network grows GROWTHS times. Before every growth a policy chooses the layer that gets the new neurons:
always the first layer, the narrowest layer, a random layer, the layer that a signal names, or the layer that a short trial of every
choice names (what growingnn's search does today, with training). Measured: the loss at the end.

From the repository root, on a CPU:

    $env:PYTHONPATH = "."; python experiments\\exp047_where_and_how_much_to_grow.py --part signals
    $env:PYTHONPATH = "."; python experiments\\exp047_where_and_how_much_to_grow.py --part policies
    $env:PYTHONPATH = "."; python experiments\\exp047_where_and_how_much_to_grow.py --part signals --only-summary

One JSON file for every network; a finished network is not trained again. ``progress.json`` and ``summary.json`` are rewritten while it runs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import as_completed
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

import experiments.exp024_1_difference_of_copied_neurons as report_022
import experiments.exp041_change_through_all_layers as through_all_layers
import experiments.exp041_formula_sets_for_new_neurons as exp041
import experiments.exp042_methods_for_the_number_of_neurons as number_of_neurons
import experiments.exp046_fair_comparison_of_the_ways as comparison
import experiments.exp046_ways_to_add_neurons as ways_to_add
import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: these networks are not growingnn models

OUTPUT = ROOT / "experiments/output/exp047_where_and_how_much_to_grow"
WORKERS, THREADS_OF_A_WORKER = 12, 2
SECONDS_BETWEEN_SUMMARIES = 60
DATASETS = ("made_up", "mnist", "fashion_mnist")
GENERATION = 1 / 3  # of the training of the task: before the growth, and again after it
SEEDS = (30, 31, 32)
STRUCTURES = ((4, 4), (4, 16), (4, 64), (16, 4), (16, 16), (16, 64), (64, 4), (64, 16), (64, 64),
              (4, 16, 16), (16, 4, 16), (16, 16, 4), (16, 16, 16))  # neurons of the hidden layers
NEW_NEURONS = (2, 8, 32)
EXAMPLES_OF_THE_GRADIENT = 512  # training examples of the last steps, whose gradient the signals read
SHORT_TRIAL = 0.1  # of a generation: a second place where the gain is read, as long as a short trial would train
NO_DIRECTION = 1e-10  # of the largest singular value: below it a direction is not used

Weights = exp041.Weights


# ---------------------------------------------------------------- the signals of a layer

def answers_with_their_gradients(network: Weights, task: report_022.Task, inputs: torch.Tensor, targets: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
    """One run forward and backward of training examples through the network as it is, without a step. For every layer: what it
    reads (examples, inputs), the gradient of the loss at its sums (examples, neurons), and the gradient of its weights."""
    activation = report_022.ACTIVATIONS[task.activation]
    weights = [weight.detach().clone().requires_grad_() for weight in network]
    signal, reads, sums = inputs.double(), [], []
    for index, (weight, bias) in enumerate(zip(weights[::2], weights[1::2])):
        reads.append(signal)
        total = signal @ weight[0].T + bias[0, :, 0]
        total.retain_grad()
        sums.append(total)
        signal = total if index == len(weights) // 2 - 1 else activation(total)
    report_022.losses(signal[None], targets).sum().backward()
    return [read.detach() for read in reads], [total.grad for total in sums], [weight.grad[0] for weight in weights[::2]]


def effective_rank(matrix: torch.Tensor) -> float:
    """How many directions a matrix really uses: e to the entropy of its singular values, as parts of their sum."""
    sizes = torch.linalg.svdvals(matrix)
    parts = sizes / sizes.sum()
    parts = parts[parts > 0]
    return float(torch.exp(-(parts * parts.log()).sum()))


def most_similar_neighbour(rows: torch.Tensor) -> float:
    """The mean, over the neurons, of how similar a neuron is to the neuron most like it (the size of the cosine of their weights)."""
    if len(rows) < 2:
        return 0.0
    unit = rows / rows.norm(dim=1, keepdim=True).clamp_min(1e-300)
    cosines = (unit @ unit.T).abs()
    cosines.fill_diagonal_(0.0)
    return float(cosines.max(1).values.mean())


def signals_of_a_layer(network: Weights, place: int, reads: list[torch.Tensor], at_the_sums: list[torch.Tensor], of_the_weights: list[torch.Tensor],
                       numbers: tuple[int, ...]) -> dict:
    """What can be said about one hidden layer before anything is added.

    From the structure and the weights alone:
        neurons, inputs, readers       the sizes
        narrow                         1 / neurons
        inputs_for_a_neuron            inputs / neurons
        rank_used                      the effective rank of the weights of the layer (with the biases), for every neuron
        similar_neurons                how similar every neuron is to the one most like it
        outgoing_length                how long the outgoing weights of a neuron are on average: how much the next layer listens

    From the gradients of the last training steps (examples of the training itself, no step, no grown network):
        gradient_at_the_readers        the squared gradient at the sums of the next layer
        gradient_at_the_layer          the squared gradient at the sums of the layer itself
        gradient_of_the_weights        the squared gradient of the weights of the layer
        wanted                         the squared size of M = (gradient at the sums of the next layer)^T (what the layer reads): how
                                       strongly the loss asks for something new between the inputs of the layer and its readers
        wanted_by_the_best             number of new neurons -> the sum of the largest squared singular values of M, one for every
                                       new neuron: the most that this many new neurons can pick up at their first step (GradMax)
        wanted_in_new_directions       the part of *wanted* in the directions of the inputs that no old neuron of the layer uses
        directions_wanted              the effective rank of M: in how many directions the loss asks for something new"""
    weight, bias, reader = network[2 * place][0], network[2 * place + 1][0], network[2 * place + 2][0]
    with_bias = torch.cat([weight, bias], 1)
    wanted = at_the_sums[place + 1].T @ reads[place]  # (readers, inputs)
    sizes = torch.linalg.svdvals(wanted)
    _, of_the_old_neurons, directions = torch.linalg.svd(weight, full_matrices=True)
    kernel = directions[int((of_the_old_neurons > NO_DIRECTION * of_the_old_neurons.max()).sum()):]
    return {
        "neurons": len(weight), "inputs": weight.shape[1], "readers": len(reader),
        "narrow": 1 / len(weight), "inputs_for_a_neuron": weight.shape[1] / len(weight),
        "rank_used": effective_rank(with_bias) / len(weight), "similar_neurons": most_similar_neighbour(with_bias),
        "outgoing_length": float(reader.norm(dim=0).mean()),
        "gradient_at_the_readers": float(at_the_sums[place + 1].square().sum()), "gradient_at_the_layer": float(at_the_sums[place].square().sum()),
        "gradient_of_the_weights": float(of_the_weights[place].square().sum()),
        "wanted": float(sizes.square().sum()),
        "wanted_by_the_best": {str(new): float(sizes[:new].square().sum()) for new in numbers},
        "wanted_in_new_directions": float((wanted @ kernel.T).square().sum()) if len(kernel) else 0.0,
        "directions_wanted": effective_rank(wanted),
    }


def signals_of_every_layer(network: Weights, task: report_022.Task, data: report_022.Data, seed: int, numbers: tuple[int, ...] = NEW_NEURONS) -> list[dict]:
    """*numbers*: the numbers of new neurons that wanted_by_the_best is calculated for."""
    chosen = torch.randint(len(data.inputs), (EXAMPLES_OF_THE_GRADIENT,), generator=torch.Generator().manual_seed(seed))
    reads, at_the_sums, of_the_weights = answers_with_their_gradients(network, task, data.inputs[chosen], data.targets[chosen])
    return [signals_of_a_layer(network, place, reads, at_the_sums, of_the_weights, numbers) for place in range(len(network) // 2 - 1)]


# ---------------------------------------------------------------- part "signals": the real gain of every layer

def name_of(structure: tuple[int, ...]) -> str:
    return "x".join(str(neurons) for neurons in structure)


def network_file(output: Path, dataset: str, structure: tuple[int, ...], seed: int) -> Path:
    return output / "runs" / dataset / name_of(structure) / f"seed{seed}.json"


def grown(network: Weights, place: int, new: int, task: report_022.Task, data: report_022.Data, loss: float, seed: int) -> Weights:
    """The layer gets *new* neurons with random incoming weights and outgoing weights of 0: the start that report 046 recommends."""
    return ways_to_add.random_without_output(ways_to_add.LayerThatGrows(network, place, task, data, loss, seed, new))


def settings_of(task: report_022.Task, numbers: tuple[int, ...] = NEW_NEURONS) -> dict:
    return asdict(task) | {"data": task.data.__name__, "generation": GENERATION, "new_neurons": list(numbers), "examples_of_the_gradient": EXAMPLES_OF_THE_GRADIENT,
                           "start_of_new_neurons": "random incoming weights, outgoing weights 0"}


def run_network(output: Path, dataset: str, structure: tuple[int, ...], seed: int, numbers: tuple[int, ...] = NEW_NEURONS) -> str:
    """*numbers*: how many new neurons every layer is tried with."""
    task, name = comparison.TASKS[dataset], f"{dataset} {name_of(structure)} seed {seed}"
    path, settings = network_file(output, dataset, structure, seed), settings_of(comparison.TASKS[dataset], numbers)
    if report_022.is_finished(path, settings):
        return f"SKIP {name}"
    report_022.wait_for_free_memory()
    started, data = time.time(), comparison.data_of(dataset, seed if dataset in comparison.OTHER_DATA_FOR_EVERY_SEED else 0)
    steps = round(GENERATION * task.steps)
    before, network = comparison.train_with_records(comparison.network_with_widths(task, list(structure), seed), data, task, 1.0, steps, seed)
    loss = before["loss"][-1][0]
    signals = signals_of_every_layer(network, task, data, seed, numbers)
    batches = exp041.SEED_OF_THE_TRAINING_AFTER + seed
    unchanged, _ = comparison.train_with_records(network, data, task, 1.0, steps, batches)
    layers = []
    for place in range(len(structure)):
        after = {str(new): comparison.train_with_records(grown(network, place, new, task, data, loss, seed), data, task, 1.0, steps, batches)[0] for new in numbers}
        layers.append({"layer": place + 1, "signals": signals[place], "after": after})
    report_022.write_json(path, {"settings": settings, "dataset": dataset, "structure": list(structure), "seed": seed, "before": before, "unchanged": unchanged, "layers": layers})
    return f"DONE {name} after {time.time() - started:.0f}s: loss before {loss:.4f}"


def saved_networks(output: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((output / "runs").glob("*/*/seed*.json"))]


def loss_at(record: dict, part: float) -> float:
    """The validation loss at the record closest to *part* of the training."""
    steps = record["steps"]
    wanted = part * steps[-1]
    return record["loss"][min(range(len(steps)), key=[abs(step - wanted) for step in steps].__getitem__)][0]


def cases_of(networks: list[dict]) -> list[dict]:
    """One row for every layer of every network and every number of new neurons: the signals of the layer and the measured gain, in
    % of the loss before, at the end of the generation after the growth and after SHORT_TRIAL of it."""
    rows = []
    for network in networks:
        before = network["before"]["loss"][-1][0]
        for layer in network["layers"]:
            for new, record in layer["after"].items():
                signals = {name: value for name, value in layer["signals"].items() if name != "wanted_by_the_best"}
                rows.append({"dataset": network["dataset"], "structure": name_of(tuple(network["structure"])), "seed": network["seed"], "layer": layer["layer"],
                             "layers": len(network["structure"]), "new": int(new), "loss_before": before, **signals,
                             "wanted_by_the_best": layer["signals"]["wanted_by_the_best"][new],
                             "gain": 100 * (loss_at(network["unchanged"], 1.0) - loss_at(record, 1.0)) / before,
                             "gain_of_a_short_trial": 100 * (loss_at(network["unchanged"], SHORT_TRIAL) - loss_at(record, SHORT_TRIAL)) / before,
                             "new_weights": int(new) * (layer["signals"]["inputs"] + 1 + layer["signals"]["readers"])})
    return rows


def write_summary(output: Path, status: str, done: int, total: int) -> None:
    networks = saved_networks(output)
    report_022.write_json(output / "summary.json", {"status": status, "done": done, "total": total, "updated_at": datetime.now().isoformat(timespec="seconds"),
                                                    "networks": len(networks), "cases": cases_of(networks)})


def units_of_the_signals(datasets: list[str], seeds: list[int]) -> list[tuple]:
    return [(dataset, structure, seed) for seed in seeds for dataset in datasets for structure in STRUCTURES]


# ---------------------------------------------------------------- part "check": the formula of round 1 on new networks and new numbers

NUMBERS_OF_THE_CHECK = (1, 4, 16, 64)  # none of them was tried in the part "signals"
SEEDS_OF_THE_CHECK = (33, 34)  # new networks


def units_of_the_check(datasets: list[str]) -> list[tuple]:
    return [(dataset, structure, seed, NUMBERS_OF_THE_CHECK) for seed in SEEDS_OF_THE_CHECK for dataset in datasets for structure in STRUCTURES]


# ---------------------------------------------------------------- part "policies": a network that grows where a rule says

GROWTHS = 4
NEURONS_OF_A_GROWTH = 8  # every policy adds the same number of neurons at every growth; only the layer differs
STARTS_OF_THE_POLICIES = ((4, 4), (4, 4, 4), (8, 8, 8, 8))  # clearly too small for every task; the last one joined in round 4
NO_GROWTH, SHORT_TRIAL_OF_EVERY_LAYER, FORMULA = "no_growth", "short_trial", "formula"
FIRST_LAYER_IN_THE_FORMULA = 2.7  # P of the formula of round 1 for the first hidden layer; 1 for every later one
POLICIES_WITHOUT_A_SIGNAL = ("first_layer", "last_layer", "narrowest_layer", "random_layer")
SIGNALS_OF_THE_POLICIES = ("wanted", "wanted_for_a_neuron", "wanted_in_new_directions", "directions_wanted", "different_neurons", "rank_used")
POLICIES = (NO_GROWTH, *POLICIES_WITHOUT_A_SIGNAL, *SIGNALS_OF_THE_POLICIES, SHORT_TRIAL_OF_EVERY_LAYER, FORMULA)  # the formula joined in round 4


def gain_by_the_formula(neurons: int, new: int, first_layer: bool) -> float:
    """The formula of round 1 without G, which is the same for every choice of one network: P (1 / sqrt(N) - 1 / sqrt(N + n))."""
    return (FIRST_LAYER_IN_THE_FORMULA if first_layer else 1.0) * (neurons ** -0.5 - (neurons + new) ** -0.5)


def value_of_a_signal(name: str, signals: dict) -> float:
    """The saved signals, and the two that are made from them (see exp047_grades_of_the_signals.with_more_signals)."""
    if name == "wanted_for_a_neuron":
        return signals["wanted"] / signals["neurons"]
    if name == "different_neurons":
        return 1 - signals["similar_neurons"]
    return signals[name]


def loss_after_a_short_trial(network: Weights, place: int, task: report_022.Task, data: report_022.Data, loss: float, seed: int, steps: int) -> float:
    """What growingnn's search does today: the layer gets the neurons and trains for a short time; the loss after it is its grade."""
    record, _ = comparison.train_with_records(grown(network, place, NEURONS_OF_A_GROWTH, task, data, loss, seed), data, task, 1.0, round(SHORT_TRIAL * steps), seed)
    return record["loss"][-1][0]


def layer_of_the_policy(policy: str, network: Weights, task: report_022.Task, data: report_022.Data, loss: float, seed: int, steps: int) -> int:
    """The place of the hidden layer that the policy gives the new neurons."""
    hidden = len(network) // 2 - 1
    if policy == "first_layer":
        return 0
    if policy == "last_layer":
        return hidden - 1
    if policy == "narrowest_layer":
        return int(np.argmin([len(network[2 * place][0]) for place in range(hidden)]))
    if policy == "random_layer":
        return int(torch.randint(hidden, (1,), generator=torch.Generator().manual_seed(seed)))
    if policy == FORMULA:
        return int(np.argmax([gain_by_the_formula(len(network[2 * place][0]), NEURONS_OF_A_GROWTH, place == 0) for place in range(hidden)]))
    if policy == SHORT_TRIAL_OF_EVERY_LAYER:
        return int(np.argmin([loss_after_a_short_trial(network, place, task, data, loss, seed, steps) for place in range(hidden)]))
    return int(np.argmax([value_of_a_signal(policy, signals) for signals in signals_of_every_layer(network, task, data, seed)]))


def policy_file(output: Path, dataset: str, structure: tuple[int, ...], seed: int, policy: str) -> Path:
    return output / "runs" / dataset / name_of(structure) / f"seed{seed}" / f"{policy}.json"


def settings_of_the_policies(task: report_022.Task) -> dict:
    return settings_of(task) | {"growths": GROWTHS, "neurons_of_a_growth": NEURONS_OF_A_GROWTH, "short_trial": SHORT_TRIAL}


def run_policy(output: Path, dataset: str, structure: tuple[int, ...], seed: int, policy: str) -> str:
    """One network that grows GROWTHS times, every time in the layer that the policy names."""
    task, name = comparison.TASKS[dataset], f"{dataset} {name_of(structure)} seed {seed} {policy}"
    path, settings = policy_file(output, dataset, structure, seed, policy), settings_of_the_policies(comparison.TASKS[dataset])
    if report_022.is_finished(path, settings):
        return f"SKIP {name}"
    report_022.wait_for_free_memory()
    started, data = time.time(), comparison.data_of(dataset, seed if dataset in comparison.OTHER_DATA_FOR_EVERY_SEED else 0)
    steps = round(GENERATION * task.steps)
    record, network = comparison.train_with_records(comparison.network_with_widths(task, list(structure), seed), data, task, 1.0, steps, seed)
    generations, chosen = [record], []
    for growth in range(1, GROWTHS + 1):
        if policy != NO_GROWTH:
            place = layer_of_the_policy(policy, network, task, data, record["loss"][-1][0], 10 * seed + growth, steps)
            network = grown(network, place, NEURONS_OF_A_GROWTH, task, data, record["loss"][-1][0], 10 * seed + growth)
            chosen.append(place + 1)
        record, network = comparison.train_with_records(network, data, task, 1.0, steps, exp041.SEED_OF_THE_TRAINING_AFTER * growth + seed)
        generations.append(record)
    report_022.write_json(path, {"settings": settings, "dataset": dataset, "structure": list(structure), "seed": seed, "policy": policy, "chosen_layers": chosen,
                                 "neurons_at_the_end": [len(network[2 * place][0]) for place in range(len(structure))],
                                 "weights_at_the_end": int(sum(weight.numel() for weight in network)), "generations": generations})
    return f"DONE {name} after {time.time() - started:.0f}s: loss at the end {record['loss'][-1][0]:.4f}, layers {chosen}"


def rows_of_the_policies(output: Path) -> list[dict]:
    """One row for every grown network: its loss and accuracy at the end, the layers that were chosen, and its size."""
    rows = []
    for path in sorted((output / "runs").glob("*/*/seed*/*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        last = saved["generations"][-1]
        rows.append({name: saved[name] for name in ("dataset", "seed", "policy", "chosen_layers", "neurons_at_the_end", "weights_at_the_end")}
                    | {"structure": name_of(tuple(saved["structure"])), "loss": last["loss"][-1][0], "accuracy": None if last["accuracy"][-1] is None else last["accuracy"][-1][0],
                       "loss_after_the_first_generation": saved["generations"][0]["loss"][-1][0],
                       "loss_after_every_generation": [generation["loss"][-1][0] for generation in saved["generations"]]})
    return rows


def write_summary_of_the_policies(output: Path, status: str, done: int, total: int) -> None:
    report_022.write_json(output / "summary.json", {"status": status, "done": done, "total": total, "updated_at": datetime.now().isoformat(timespec="seconds"),
                                                    "rows": rows_of_the_policies(output)})


def units_of_the_policies(datasets: list[str], seeds: list[int]) -> list[tuple]:
    return [(dataset, structure, seed, policy) for seed in seeds for dataset in datasets for structure in STARTS_OF_THE_POLICIES for policy in POLICIES]


# ---------------------------------------------------------------- part "budget" (round 5): a budget of weights, split between the layers

BUDGET = 0.5  # every growth may add this part of the weights that the network has
FIRST_LAYER_WITH_BUDGET, NARROWEST_WITH_BUDGET, SAME_PART_WITH_BUDGET, FORMULA_WITH_BUDGET, TRIAL_WITH_BUDGET = (
    "budget_first_layer", "budget_narrowest_layer", "budget_same_part", "budget_formula", "budget_short_trial")
PLANS_WITH_A_BUDGET = (FIRST_LAYER_WITH_BUDGET, NARROWEST_WITH_BUDGET, SAME_PART_WITH_BUDGET, FORMULA_WITH_BUDGET)
POLICIES_WITH_A_BUDGET = (NO_GROWTH, *PLANS_WITH_A_BUDGET, TRIAL_WITH_BUDGET)


def sizes_of(network: Weights) -> list[int]:
    """The inputs of the network, the neurons of every hidden layer, and its outputs."""
    return [network[0].shape[2], *(len(weight[0]) for weight in network[::2])]


def weights_of(sizes: list[int]) -> int:
    """All weights and biases of a network with these sizes (inputs, hidden layers, outputs)."""
    return sum((comes_in + 1) * neurons for comes_in, neurons in zip(sizes, sizes[1:]))


def with_new_neurons(sizes: list[int], plan: list[int]) -> list[int]:
    return [sizes[0], *(neurons + new for neurons, new in zip(sizes[1:-1], plan)), sizes[-1]]


def weights_of_a_plan(sizes: list[int], plan: list[int]) -> int:
    """How many weights the new neurons of a plan add, with the weights between two layers that both grow."""
    return weights_of(with_new_neurons(sizes, plan)) - weights_of(sizes)


def one_more(plan: list[int], place: int) -> list[int]:
    return [new + (at == place) for at, new in enumerate(plan)]


def plan_of_the_formula(sizes: list[int], budget: float) -> list[int]:
    """New neurons for every hidden layer, so that the gain by the formula is as high as the budget of weights allows: one neuron
    at a time goes to the layer where it brings the most gain for the weights it adds, until no layer can pay for another one."""
    plan = [0] * (len(sizes) - 2)
    while True:
        worth = {}
        for place in range(len(plan)):
            if weights_of_a_plan(sizes, one_more(plan, place)) <= budget:
                cost = weights_of_a_plan(sizes, one_more(plan, place)) - weights_of_a_plan(sizes, plan)
                worth[place] = gain_by_the_formula(sizes[place + 1] + plan[place], 1, place == 0) / cost
        if not worth:
            return plan if any(plan) else one_more(plan, int(np.argmin(sizes[1:-1])))
        plan = one_more(plan, max(worth, key=worth.get))


def most_neurons_for(sizes: list[int], budget: float, shares: list[float]) -> list[int]:
    """The largest plan with new neurons in the proportions of *shares* (one number for every hidden layer) that the budget pays
    for; a layer with a share gets at least one neuron."""
    lowest, highest = 0.0, 1.0
    while weights_of_a_plan(sizes, [round(highest * share) for share in shares]) <= budget:
        highest *= 2
    for _ in range(40):
        middle = (lowest + highest) / 2
        if weights_of_a_plan(sizes, [round(middle * share) for share in shares]) <= budget:
            lowest = middle
        else:
            highest = middle
    return [max(1, round(lowest * share)) if share else 0 for share in shares]


def plan_with_a_budget(policy: str, sizes: list[int], budget: float) -> list[int]:
    """How many new neurons every hidden layer gets from a budget of weights."""
    hidden = len(sizes) - 2
    if policy == FORMULA_WITH_BUDGET:
        return plan_of_the_formula(sizes, budget)
    if policy == SAME_PART_WITH_BUDGET:  # every layer grows by the same part of its neurons
        return most_neurons_for(sizes, budget, [float(neurons) for neurons in sizes[1:-1]])
    place = 0 if policy == FIRST_LAYER_WITH_BUDGET else int(np.argmin(sizes[1:-1]))
    return most_neurons_for(sizes, budget, [float(at == place) for at in range(hidden)])


def grown_by_a_plan(network: Weights, plan: list[int], task: report_022.Task, data: report_022.Data, loss: float, seed: int) -> Weights:
    for place, new in enumerate(plan):
        if new:
            network = grown(network, place, new, task, data, loss, seed)
    return network


def plan_of_the_short_trial(network: Weights, budget: float, task: report_022.Task, data: report_022.Data, loss: float, seed: int, steps: int) -> list[int]:
    """Every plan of PLANS_WITH_A_BUDGET is tried for a short time, and the one with the lowest loss is taken."""
    plans = [plan_with_a_budget(policy, sizes_of(network), budget) for policy in PLANS_WITH_A_BUDGET]
    losses = [comparison.train_with_records(grown_by_a_plan(network, plan, task, data, loss, seed), data, task, 1.0, round(SHORT_TRIAL * steps), seed)[0]["loss"][-1][0] for plan in plans]
    return plans[int(np.argmin(losses))]


def run_with_a_budget(output: Path, dataset: str, structure: tuple[int, ...], seed: int, policy: str) -> str:
    """One network that grows GROWTHS times; every growth may add BUDGET of the weights it has, and the policy says which layers get them."""
    task, name = comparison.TASKS[dataset], f"{dataset} {name_of(structure)} seed {seed} {policy}"
    path, settings = policy_file(output, dataset, structure, seed, policy), settings_of(comparison.TASKS[dataset]) | {"growths": GROWTHS, "budget": BUDGET, "short_trial": SHORT_TRIAL}
    if report_022.is_finished(path, settings):
        return f"SKIP {name}"
    report_022.wait_for_free_memory()
    started, data = time.time(), comparison.data_of(dataset, seed if dataset in comparison.OTHER_DATA_FOR_EVERY_SEED else 0)
    steps = round(GENERATION * task.steps)
    record, network = comparison.train_with_records(comparison.network_with_widths(task, list(structure), seed), data, task, 1.0, steps, seed)
    generations, plans = [record], []
    for growth in range(1, GROWTHS + 1):
        if policy != NO_GROWTH:
            budget, loss = BUDGET * sum(weight.numel() for weight in network), record["loss"][-1][0]
            if policy == TRIAL_WITH_BUDGET:
                plan = plan_of_the_short_trial(network, budget, task, data, loss, 10 * seed + growth, steps)
            else:
                plan = plan_with_a_budget(policy, sizes_of(network), budget)
            network = grown_by_a_plan(network, plan, task, data, loss, 10 * seed + growth)
            plans.append(plan)
        record, network = comparison.train_with_records(network, data, task, 1.0, steps, exp041.SEED_OF_THE_TRAINING_AFTER * growth + seed)
        generations.append(record)
    report_022.write_json(path, {"settings": settings, "dataset": dataset, "structure": list(structure), "seed": seed, "policy": policy, "chosen_layers": plans,
                                 "neurons_at_the_end": sizes_of(network)[1:-1], "weights_at_the_end": int(sum(weight.numel() for weight in network)), "generations": generations})
    return f"DONE {name} after {time.time() - started:.0f}s: loss at the end {record['loss'][-1][0]:.4f}, neurons {sizes_of(network)[1:-1]}"


def units_with_a_budget(datasets: list[str], seeds: list[int]) -> list[tuple]:
    return [(dataset, structure, seed, policy) for seed in seeds for dataset in datasets for structure in STARTS_OF_THE_POLICIES for policy in POLICIES_WITH_A_BUDGET]


# ---------------------------------------------------------------- part "letters" (round 6): the letters of the earlier formulas

PARTS_WITH_GAINS = {"signals": NEW_NEURONS, "check": NUMBERS_OF_THE_CHECK}  # the parts whose networks get their letters, with their numbers of new neurons


def letters_of_a_layer(network: Weights, place: int, task: report_022.Task, loss: float, numbers: tuple[int, ...]) -> dict:
    """What the formulas of the reports 025, 026 and 045 calculate for a layer, from the weights and the recorded loss alone:

        q_r, q_kappa, C      the letters of Experiment 042: the rank that the weights of the layer leave unused, the direction they
                             lose, and how much the next layer listens to few neurons only
        rank_of_the_readers  the effective rank of the weights that read the layer (report 045)
        last_weights         the mean square of the weights of the output layer (report 045)
        for every number of new neurons:
        reach                D of report 045: how far a change of the layer changes the outputs of the network, through all layers
        learning             L of report 045: n loss / (150 (N + n))
        forgetting           F of report 045: D / (4 last_weights) x rank_of_the_readers
        difference           the best difference d of report 045, (L / (4 F))^(1/4)"""
    layers = [(weight[0], bias[0, :, 0]) for weight, bias in zip(network[::2], network[1::2])]
    before = number_of_neurons.layer_before_growth(layers, place, task.activation, False)
    last_weights, readers = through_all_layers.size_of_the_last_weights(layers), through_all_layers.rank_of_the_readers(layers, place)
    by_number = {}
    for new in numbers:
        reach = through_all_layers.change_through_all_layers(layers, place, task.activation, new, False)
        learning = through_all_layers.strength_of_learning(new, before.neurons, loss)
        forgetting = through_all_layers.strength_of_forgetting(reach, last_weights, readers)
        by_number[str(new)] = {"reach": reach, "learning": learning, "forgetting": forgetting, "difference": through_all_layers.best_difference(learning, forgetting)}
    return {"q_r": before.rank_deficit, "q_kappa": before.lost_direction, "C": before.concentration, "rank_of_the_readers": readers, "last_weights": last_weights,
            "by_number": by_number}


def letters_file(output: Path, part: str, dataset: str, structure: tuple[int, ...], seed: int) -> Path:
    return output / "runs" / part / dataset / name_of(structure) / f"seed{seed}.json"


def run_letters(output: Path, part: str, dataset: str, structure: tuple[int, ...], seed: int) -> str:
    """The network of another part is trained again to the moment before its growth, and the letters of its layers are saved. The
    training is the same to the last number, so the loss before must be the one that the other part saved."""
    task, name, numbers = comparison.TASKS[dataset], f"{part} {dataset} {name_of(structure)} seed {seed}", PARTS_WITH_GAINS[part]
    path, settings = letters_file(output, part, dataset, structure, seed), settings_of(comparison.TASKS[dataset], numbers)
    if report_022.is_finished(path, settings):
        return f"SKIP {name}"
    data = comparison.data_of(dataset, seed if dataset in comparison.OTHER_DATA_FOR_EVERY_SEED else 0)
    before, network = comparison.train_with_records(comparison.network_with_widths(task, list(structure), seed), data, task, 1.0, round(GENERATION * task.steps), seed)
    loss = before["loss"][-1][0]
    saved = json.loads(network_file(output.parent / part, dataset, structure, seed).read_text(encoding="utf-8"))["before"]["loss"][-1][0]
    assert abs(loss - saved) <= 1e-6 * abs(saved), f"{name}: the network trained to another loss than before ({loss} and {saved})"
    layers = [{"layer": place + 1, "letters": letters_of_a_layer(network, place, task, loss, numbers)} for place in range(len(structure))]
    report_022.write_json(path, {"settings": settings, "part": part, "dataset": dataset, "structure": list(structure), "seed": seed, "loss_before": loss, "layers": layers})
    return f"DONE {name}: loss before {loss:.4f}"


def write_summary_of_the_letters(output: Path, status: str, done: int, total: int) -> None:
    rows = []
    for path in sorted((output / "runs").glob("*/*/*/seed*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        for layer in saved["layers"]:
            letters = layer["letters"]
            for new, of_number in letters["by_number"].items():
                rows.append({"part": saved["part"], "dataset": saved["dataset"], "structure": name_of(tuple(saved["structure"])), "seed": saved["seed"], "layer": layer["layer"],
                             "new": int(new), **{name: value for name, value in letters.items() if name != "by_number"}, **of_number})
    report_022.write_json(output / "summary.json", {"status": status, "done": done, "total": total, "updated_at": datetime.now().isoformat(timespec="seconds"), "rows": rows})


def units_of_the_letters(datasets: list[str]) -> list[tuple]:
    seeds = {"signals": SEEDS, "check": SEEDS_OF_THE_CHECK}
    return [(part, dataset, structure, seed) for part in PARTS_WITH_GAINS for seed in seeds[part] for dataset in datasets for structure in STRUCTURES]


# ---------------------------------------------------------------- part "features": many more quantities of every layer (round 7)

HALF_OF_THE_TRAINING = 0.5  # of the training before the growth: where the network is looked at a second time, for what moved since
NOT_MOVING = 1e-12  # the variance of the output of a neuron over the examples below which the neuron counts as silent


def relative_change(now: torch.Tensor, before: torch.Tensor) -> float:
    """How far the weights moved, as a part of their length before."""
    return float((now - before).norm() / before.norm().clamp_min(1e-300))


def stable_rank(matrix: torch.Tensor) -> float:
    """The squared length of all weights for the squared largest singular value: a rank that small directions do not raise."""
    return float(matrix.square().sum() / torch.linalg.svdvals(matrix)[0].square().clamp_min(1e-300))


def part_that_the_layer_cannot_give(outputs: torch.Tensor, wanted_at_the_readers: torch.Tensor) -> tuple[float, float]:
    """The expressivity bottleneck of TINY (Verbockhaven et al., 2024), for the layer whose outputs the readers get: the change that
    the loss asks of the sums of the readers, less the best that new weights from the outputs of the layer as it is can give. The
    squared size of what is left, and that as a part of all that is asked."""
    with_one = torch.cat([outputs, torch.ones(len(outputs), 1, dtype=outputs.dtype)], 1)
    left = wanted_at_the_readers - with_one @ torch.linalg.lstsq(with_one, wanted_at_the_readers).solution
    return float(left.square().sum()), float(left.square().sum() / wanted_at_the_readers.square().sum().clamp_min(1e-300))


def features_of_a_layer(network: Weights, at_the_start: Weights, at_the_half: Weights, place: int, reads: list[torch.Tensor], at_the_sums: list[torch.Tensor],
                        of_the_weights: list[torch.Tensor]) -> dict:
    """More that can be said about one hidden layer before anything is added (round 7).

    The structure: readers_for_a_neuron, weights_of_a_neuron, place, layers, neurons_to_widest, neurons_to_mean
    The weights: size_of_incoming and size_of_outgoing (mean squares), spread_of_neurons (how unequal the lengths of the neurons
        are), stable_rank_in and stable_rank_out (for every neuron)
    The history of the training: moved_since_start_in / _out and moved_in_last_half_in / _out: how far the weights into the layer
        and out of it moved since the start of the training and in its last half, as parts of their length
    The outputs of the layer on training examples: silent_neurons (the part whose output never changes), rank_of_the_outputs (the
        effective rank of the outputs for every neuron: the trigger of NORTH, Maile et al., 2022)
    The gradients of the training: bottleneck and bottleneck_part (TINY), gradient_for_the_weights (the length of the gradient of
        the incoming weights for the length of the weights)"""
    weight, bias, reader = network[2 * place][0], network[2 * place + 1][0], network[2 * place + 2][0]
    sizes = [len(network[2 * index][0]) for index in range(len(network) // 2 - 1)]
    lengths = torch.cat([weight, bias], 1).norm(dim=1)
    outputs = reads[place + 1]
    bottleneck, bottleneck_part = part_that_the_layer_cannot_give(outputs, at_the_sums[place + 1])
    return {
        "readers_for_a_neuron": len(reader) / len(weight), "weights_of_a_neuron": weight.shape[1] + len(reader) + 1, "place": place + 1, "layers": len(sizes),
        "neurons_to_widest": len(weight) / max(sizes), "neurons_to_mean": len(weight) / (sum(sizes) / len(sizes)),
        "size_of_incoming": float(weight.square().mean()), "size_of_outgoing": float(reader.square().mean()),
        "spread_of_neurons": float(lengths.std(unbiased=False) / lengths.mean().clamp_min(1e-300)),
        "stable_rank_in": stable_rank(weight) / len(weight), "stable_rank_out": stable_rank(reader) / len(weight),
        "moved_since_start_in": relative_change(weight, at_the_start[2 * place][0]), "moved_since_start_out": relative_change(reader, at_the_start[2 * place + 2][0]),
        "moved_in_last_half_in": relative_change(weight, at_the_half[2 * place][0]), "moved_in_last_half_out": relative_change(reader, at_the_half[2 * place + 2][0]),
        "silent_neurons": float((outputs.var(dim=0) < NOT_MOVING).double().mean()),
        "rank_of_the_outputs": effective_rank(outputs - outputs.mean(0)) / len(weight),
        "bottleneck": bottleneck, "bottleneck_part": bottleneck_part,
        "gradient_for_the_weights": float(of_the_weights[place].norm() / weight.norm().clamp_min(1e-300)),
    }


def features_of_the_network(network: Weights, before: dict, at_the_sums: list[torch.Tensor]) -> dict:
    """What the training before the growth says about the whole network: the loss, the part of the first loss that is gone, how far
    the loss fell in the last half (as a part of the loss), the squared gradient at all sums for the squared loss, and the sizes."""
    losses, steps = [loss[0] for loss in before["loss"]], before["steps"]
    half = losses[min(range(len(steps)), key=[abs(step - HALF_OF_THE_TRAINING * steps[-1]) for step in steps].__getitem__)]
    return {"loss": losses[-1], "part_of_the_loss_gone": 1 - losses[-1] / losses[0], "fall_in_the_last_half": (half - losses[-1]) / losses[-1],
            "gradient_for_the_loss": float(sum(one.square().sum() for one in at_the_sums[1:])) / (EXAMPLES_OF_THE_GRADIENT * losses[-1] ** 2),
            "weights_of_the_network": int(sum(weight.numel() for weight in network)), "neurons_of_the_network": int(sum(len(weight[0]) for weight in network[:-2:2]))}


def features_file(output: Path, part: str, dataset: str, structure: tuple[int, ...], seed: int) -> Path:
    return output / "runs" / part / dataset / name_of(structure) / f"seed{seed}.json"


def run_features(output: Path, part: str, dataset: str, structure: tuple[int, ...], seed: int) -> str:
    """The network of another part is trained again to the moment before its growth (the same to the last number), once more to the
    half of that training, and the features of its layers are saved. No grown network is trained."""
    task, name = comparison.TASKS[dataset], f"{part} {dataset} {name_of(structure)} seed {seed}"
    path, settings = features_file(output, part, dataset, structure, seed), settings_of(comparison.TASKS[dataset], PARTS_WITH_GAINS[part])
    if report_022.is_finished(path, settings):
        return f"SKIP {name}"
    data, steps = comparison.data_of(dataset, seed if dataset in comparison.OTHER_DATA_FOR_EVERY_SEED else 0), round(GENERATION * task.steps)
    before, network = comparison.train_with_records(comparison.network_with_widths(task, list(structure), seed), data, task, 1.0, steps, seed)
    loss = before["loss"][-1][0]
    saved = json.loads(network_file(output.parent / part, dataset, structure, seed).read_text(encoding="utf-8"))["before"]["loss"][-1][0]
    assert abs(loss - saved) <= 1e-6 * abs(saved), f"{name}: the network trained to another loss than before ({loss} and {saved})"
    _, at_the_half = comparison.train_with_records(comparison.network_with_widths(task, list(structure), seed), data, task, 1.0, round(HALF_OF_THE_TRAINING * steps), seed)
    at_the_start = comparison.network_with_widths(task, list(structure), seed)
    chosen = torch.randint(len(data.inputs), (EXAMPLES_OF_THE_GRADIENT,), generator=torch.Generator().manual_seed(seed))
    reads, at_the_sums, of_the_weights = answers_with_their_gradients(network, task, data.inputs[chosen], data.targets[chosen])
    layers = [{"layer": place + 1, "features": features_of_a_layer(network, at_the_start, at_the_half, place, reads, at_the_sums, of_the_weights)} for place in range(len(structure))]
    report_022.write_json(path, {"settings": settings, "part": part, "dataset": dataset, "structure": list(structure), "seed": seed,
                                 "network": features_of_the_network(network, before, at_the_sums), "layers": layers})
    return f"DONE {name}: loss before {loss:.4f}"


def write_summary_of_the_features(output: Path, status: str, done: int, total: int) -> None:
    rows = []
    for path in sorted((output / "runs").glob("*/*/*/seed*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        for layer in saved["layers"]:
            rows.append({"part": saved["part"], "dataset": saved["dataset"], "structure": name_of(tuple(saved["structure"])), "seed": saved["seed"], "layer": layer["layer"],
                         **layer["features"], **saved["network"]})
    report_022.write_json(output / "summary.json", {"status": status, "done": done, "total": total, "updated_at": datetime.now().isoformat(timespec="seconds"), "rows": rows})


# ---------------------------------------------------------------- the run

def run_all(output: Path, units: list[tuple], workers: int, run_one, write_the_summary) -> None:
    """Train every unit in its own process, and rewrite the progress and the summary while they finish."""
    exp041.write_code_version(output)
    started = written = time.time()
    report_022.write_progress(output, "running", 0, len(units), started)
    with exp041.pool_of_workers(workers, THREADS_OF_A_WORKER) as pool:
        for done, finished in enumerate(as_completed([pool.submit(run_one, output, *unit) for unit in units]), 1):
            print(finished.result(), flush=True)
            status = "complete" if done == len(units) else "running"
            report_022.write_progress(output, status, done, len(units), started)
            if time.time() - written > SECONDS_BETWEEN_SUMMARIES or done == len(units):
                write_the_summary(output, status, done, len(units))
                written = time.time()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--part", choices=["signals", "policies", "check", "budget", "letters", "features"], default="signals")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--only-summary", action="store_true")
    arguments = parser.parse_args()
    output = arguments.output / arguments.part
    if arguments.part == "policies":
        units, run_one, write_the_summary = units_of_the_policies(arguments.datasets, arguments.seeds), run_policy, write_summary_of_the_policies
    elif arguments.part == "letters":
        units, run_one, write_the_summary = units_of_the_letters(arguments.datasets), run_letters, write_summary_of_the_letters
    elif arguments.part == "features":
        units, run_one, write_the_summary = units_of_the_letters(arguments.datasets), run_features, write_summary_of_the_features
    elif arguments.part == "budget":
        units, run_one, write_the_summary = units_with_a_budget(arguments.datasets, arguments.seeds), run_with_a_budget, write_summary_of_the_policies
    elif arguments.part == "check":
        units, run_one, write_the_summary = units_of_the_check(arguments.datasets), run_network, write_summary
    else:
        units, run_one, write_the_summary = units_of_the_signals(arguments.datasets, arguments.seeds), run_network, write_summary
    if arguments.only_summary:
        write_the_summary(output, "from the saved networks", 0, len(units))
        return
    run_all(output, units, arguments.workers, run_one, write_the_summary)


if __name__ == "__main__":
    main()
