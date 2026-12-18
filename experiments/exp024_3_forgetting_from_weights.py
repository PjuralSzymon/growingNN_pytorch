"""Experiment 024.3: can the forgetting be calculated from the weights of a layer, before any copy is made?

Experiments 024.1 and 024.2 measured the forgetting of a layer whose neurons become copies that differ by the copy
gap d. It grew like d^4 with tanh and GELU and like d^3 with ReLU, and a fitted number gave its size. This experiment
calculates that number instead, and compares it with the measured forgetting of the same networks.

The calculation. A neuron has the weights w and gets the example x. Its input sum is a = w x + bias, it gives
act(a), and the next layer reads it with the weights o. The neuron becomes k copies with the weights w + d v_j, each
read with o / k. The changes v_j are as long as w and their sum is zero. So the input sum of copy j is a + e_j, the
e_j of one neuron cancel out, and for a random change e_j has the mean square d^2 t^2 with t^2 = |w|^2 |x|^2 / D,
where D is the number of inputs.

    tanh, GELU   the neuron now gives the mean of act(a + e_j) instead of act(a). The straight part of act drops
                 out because the e_j cancel out, and the curve is left: act''(a) / 2 times the mean of e_j^2. This is
                 d^2, and the forgetting is its square:

                     forgetting = d^4 (shift + spread) / (4 variation)
                     shift      = sum over examples of |sum over neurons of o act''(a) t^2|^2
                     spread     = sum over examples and neurons of |o|^2 (act''(a) t^2)^2 S(k)
                     S(k)       = (1 + 2 / (k - 1)) D / (D + 2) - 1

                 The shift is the change that every random change makes. The spread is what differs between them.

    ReLU         has no curve, only a corner at 0. Only the examples whose input sum is closer to 0 than the change
                 are touched: a part d of them, each by an amount d. Squared and counted this is d^3:

                     forgetting = d^3 sum over neurons of I(k) |o|^2 z / variation
                     z          = sum of t^3 over the examples whose input sum is at 0, for every unit of the sum
                     I(k)       = 0.266 for two copies, less for more (corner_number)

``variation`` is how much the signal of the layer varies between examples, as in Experiment 024.2. Nothing is fitted.

The networks are those of Experiment 024.2: the same tasks, the same training before the growth and the same way of
making copies. Every network is measured with half of its neurons copied (factor 1.5), all of them (factor 2) and all
of them twice (factor 3).

    python -m experiments.exp024_3_forgetting_from_weights

Every finished network is one JSON file in OUTPUT, and is not run again. ``summary.json`` and ``progress.json`` are
rewritten after every network.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from experiments.exp024_1_neuron_difference import ACTIVATIONS, Weights, case_settings, write_json
from experiments.exp024_2_layer_size_and_growth import (
    EXAMPLES_AT_ONCE,
    GAPS as GAPS_OF_SECOND_EXPERIMENT,
    TASKS,
    Growth,
    changes_that_cancel_out,
    copies_of_every_neuron,
    data_of,
    grown_networks,
    signal_to_next_layer,
    trained_small_network,
)

OUTPUT = Path(__file__).parent / "output" / "exp024_3_forgetting_from_weights"
DEVICE = "cpu"  # the networks are small, and several are measured at the same time
WORKERS, THREADS_OF_A_WORKER = 6, 2

SIZES = (4, 8, 16, 32, 64)
FACTORS = (1.5, 2.0, 3.0)
NETWORKS = 10  # for every size
GAPS = [gap for gap in GAPS_OF_SECOND_EXPERIMENT if 0.001 <= gap <= 1]
COMPARED_GAP = 0.03  # small enough for the power, and with ReLU enough examples are still close to the corner
RANDOM_CHANGES = 16  # over which the measured forgetting is averaged
NEAR_ZERO = 0.05  # an input sum counts as "at 0" when it is closer to 0 than this part of its usual spread
CORNER_SAMPLES = 1_000_000
MOST_COPIES = 6  # corner numbers are saved for 2 to this many copies, for the forgetting of layers that grow up to 5 times
POWERS = {"tanh": 4, "gelu": 4, "relu": 3}


# ---------------------------------------------------------------- the calculation

def second_derivative_of_tanh(sums: torch.Tensor) -> torch.Tensor:
    return -2 * torch.tanh(sums) * (1 - torch.tanh(sums) ** 2)


def second_derivative_of_gelu(sums: torch.Tensor) -> torch.Tensor:
    return (2 - sums**2) * torch.exp(-sums**2 / 2) / math.sqrt(2 * math.pi)


SECOND_DERIVATIVES = {"tanh": second_derivative_of_tanh, "gelu": second_derivative_of_gelu}


@functools.lru_cache(maxsize=None)
def corner_number(copies: int) -> float:
    """I(k) of the ReLU formula. The copies of one neuron get changes of size 1 that cancel out, and the input sum
    of the neuron goes through every place around 0. This is the squared change of what the neuron gives, added up
    over all these places, as a mean of many random changes. For two copies it is sqrt(2 / pi) / 3 = 0.266."""
    changes = np.random.default_rng(0).standard_normal((CORNER_SAMPLES, copies))
    changes = (changes - changes.mean(1, keepdims=True)) * math.sqrt(copies / (copies - 1))
    # between two corners the given value is a straight line, so its square is added up exactly
    corners = np.sort(np.concatenate([-changes, np.zeros((CORNER_SAMPLES, 1))], 1), 1)
    given = np.maximum(corners[:, :, None] + changes[:, None, :], 0).mean(2) - np.maximum(corners, 0)
    squares = (given[:, :-1] ** 2 + given[:, :-1] * given[:, 1:] + given[:, 1:] ** 2) / 3
    return float((np.diff(corners, axis=1) * squares).sum(1).mean())


def spread_of_changes(copies: torch.Tensor, inputs_of_a_neuron: int) -> torch.Tensor:
    """S(k): how much the mean squared change of the copies of one neuron differs between random changes, as a part
    of its squared mean. 0 for a neuron that is not copied."""
    more_than_one = (copies - 1).clamp(min=1)
    spread = (1 + 2 / more_than_one) * inputs_of_a_neuron / (inputs_of_a_neuron + 2) - 1
    return spread * (copies > 1)


def input_sums(network: Weights, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The input sum of every neuron for every example, (neurons, examples), and the squared length of every example."""
    layer, layer_bias = network[0][0], network[1][0]
    if inputs.is_floating_point():
        return layer @ inputs.T + layer_bias, (inputs**2).sum(1)
    received = layer.index_select(1, inputs.flatten()).view(len(layer), *inputs.shape).sum(2)  # every token picks one column
    return received + layer_bias, torch.full((len(inputs),), float(inputs.shape[1]),
                                                         dtype=layer.dtype, device=layer.device)


@torch.no_grad()
def calculated_forgetting(network: Weights, inputs: torch.Tensor, activation: str, copies: list[int]) -> dict:
    """The forgetting divided by d^p for a small copy gap d, from the weights of the layer and one pass over the
    examples. ``of_single_neurons`` leaves out that the changes of different neurons can add up."""
    layer, next_layer = network[0][0], network[2][0]
    sums, squared_lengths = input_sums(network, inputs)
    old = next_layer @ ACTIVATIONS[activation](sums)
    variation = ((old - old.mean(1, keepdim=True)) ** 2).sum()
    squared_change = (layer**2).sum(1, keepdim=True) * squared_lengths / layer.shape[1]  # of an input sum, for d = 1
    how_strongly_read = (next_layer**2).sum(0)
    copies_of_neuron = torch.tensor(copies, dtype=layer.dtype, device=layer.device)
    if activation == "relu":
        width = NEAR_ZERO * sums.std(1, keepdim=True)
        examples_at_zero = (sums.abs() < width) / (2 * width)  # for every unit of the input sum
        corners = torch.tensor([corner_number(count) if count > 1 else 0.0 for count in copies],
                               dtype=layer.dtype, device=layer.device)
        constant = (how_strongly_read * corners * (squared_change**1.5 * examples_at_zero).sum(1)).sum() / variation
        return {"constant": constant.item(), "of_single_neurons": constant.item(), "part_of_shift": 0.0}
    curve = SECOND_DERIVATIVES[activation](sums) * squared_change * (copies_of_neuron > 1)[:, None]
    of_every_neuron = how_strongly_read * (curve**2).sum(1)
    shift = ((next_layer @ curve) ** 2).sum()
    spread = (of_every_neuron * spread_of_changes(copies_of_neuron, layer.shape[1])).sum()
    return {"constant": ((shift + spread) / 4 / variation).item(),
            "of_single_neurons": ((of_every_neuron.sum() + spread) / 4 / variation).item(),
            "part_of_shift": (shift / (shift + spread)).item()}


# ---------------------------------------------------------------- the measurement

@torch.no_grad()
def measured_forgetting(network: Weights, inputs: torch.Tensor, activation: str, copies: list[int],
                        generator: torch.Generator) -> list[float]:
    """For every copy gap, as in Experiment 024.2: the squared change of the signal that the next layer gets, as a
    part of how much this signal varies between examples. The mean of RANDOM_CHANGES random changes."""
    parts = inputs.split(EXAMPLES_AT_ONCE)
    old = [signal_to_next_layer(network, some_inputs, activation) for some_inputs in parts]
    together = torch.cat(old, 2)
    variation = ((together - together.mean(2, keepdim=True)) ** 2).sum()
    changed = 0.0
    for _ in range(RANDOM_CHANGES):
        grown = grown_networks(network, changes_that_cancel_out(network[0][0], copies, generator), GAPS, copies)
        for some_inputs, some_old in zip(parts, old):
            changed = changed + ((signal_to_next_layer(grown, some_inputs, activation) - some_old) ** 2).sum((1, 2))
    return (changed / RANDOM_CHANGES / variation).tolist()


def measure_network(task: str, neurons: int, seed: int) -> dict:
    """Train one small network, then calculate and measure its forgetting for every growth factor."""
    case, inputs = TASKS[task], data_of(task, seed, DEVICE).validation_inputs
    network = trained_small_network(task, neurons, seed, DEVICE)
    generator = torch.Generator(DEVICE).manual_seed(3_000 + seed)
    factors = {}
    for factor in FACTORS:
        copies = copies_of_every_neuron(Growth(neurons, factor))
        factors[f"{factor:g}"] = calculated_forgetting(network, inputs, case.activation, copies) | {
            "measured": measured_forgetting(network, inputs, case.activation, copies, generator)}
    return {"seed": seed, "neurons": neurons, "gaps": GAPS, "examples": len(inputs), "factors": factors}


# ---------------------------------------------------------------- files and summaries

def unit_path(output: Path, task: str, neurons: int, seed: int) -> Path:
    return output / "runs" / task / str(neurons) / f"network{seed:03d}.json"


def unit_settings(task: str) -> dict:
    """What a saved network must have been made with to be used again."""
    return case_settings(TASKS[task]) | {"factors": list(FACTORS), "gaps": GAPS, "random_changes": RANDOM_CHANGES,
                                         "near_zero": NEAR_ZERO}


def read_finished(output: Path, task: str, neurons: int) -> list[dict]:
    folder = unit_path(output, task, neurons, 0).parent
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(folder.glob("network*.json"))]


def summary_of_layer(runs: list[dict], factor: str, power: int) -> dict:
    """One layer size with one growth factor: the means of its networks, and measured / calculated for each of them."""
    compared = GAPS.index(COMPARED_GAP)
    of_networks = [run["factors"][factor] for run in runs]
    constants = np.array([network["constant"] for network in of_networks])
    measured = np.array([network["measured"] for network in of_networks])
    return {"networks": len(runs), "measured": measured.mean(0).tolist(), "constant": float(constants.mean()),
            "of_single_neurons": float(np.mean([network["of_single_neurons"] for network in of_networks])),
            "part_of_shift": float(np.mean([network["part_of_shift"] for network in of_networks])),
            "measured_by_calculated": (measured[:, compared] / (constants * COMPARED_GAP**power)).tolist()}


def write_summary(output: Path, status: str, done: int, total: int) -> dict:
    """From every network saved so far, of every task."""
    summary = {"status": status, "done": done, "total": total, "updated_at": datetime.now().isoformat(timespec="seconds"),
               "gaps": GAPS, "compared_gap": COMPARED_GAP,
               "corner_numbers": {str(copies): corner_number(copies) for copies in range(2, MOST_COPIES + 1)}, "tasks": {}}
    for task, case in TASKS.items():
        power, layers = POWERS[case.activation], {}
        for neurons in SIZES:
            runs = read_finished(output, task, neurons)
            if runs:
                layers |= {f"{neurons}x{factor:g}": summary_of_layer(runs, f"{factor:g}", power) for factor in FACTORS}
        if layers:
            summary["tasks"][task] = {"settings": unit_settings(task), "power": power, "layers": layers}
    write_json(output / "summary.json", summary)
    return summary


def write_progress(output: Path, status: str, done: int, total: int, started: float) -> None:
    write_json(output / "progress.json", {
        "status": status, "done": done, "total": total,
        "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_seconds": round(time.time() - started)})


# ---------------------------------------------------------------- running

def run_unit(output: Path, task: str, neurons: int, seed: int) -> bool:
    """Train and measure one network and save it. Returns False when its file was already there."""
    path, settings = unit_path(output, task, neurons, seed), unit_settings(task)
    if path.is_file() and json.loads(path.read_text(encoding="utf-8"))["settings"] == settings:
        return False
    started = time.time()
    print(f"START {task} {neurons} neurons, network {seed}", flush=True)
    result = measure_network(task, neurons, seed)
    write_json(path, {"settings": settings, "seconds": round(time.time() - started, 1), **result})
    power, compared = POWERS[TASKS[task].activation], GAPS.index(COMPARED_GAP)
    ratios = ", ".join(f"{of_factor['measured'][compared] / (of_factor['constant'] * COMPARED_GAP**power):.3f} (factor {factor})"
                       for factor, of_factor in result["factors"].items())
    print(f"DONE {task} {neurons} neurons, network {seed} in {time.time() - started:.0f}s: measured / calculated {ratios}",
          flush=True)
    return True


def run_units(output: Path, units: list[tuple[str, int, int]], workers: int) -> Iterator[bool]:
    """Run the units, *workers* at once. Yields what run_unit returned for every finished one."""
    if workers == 1:
        for unit in units:
            yield run_unit(output, *unit)
        return
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(THREADS_OF_A_WORKER,)) as pool:
        for future in as_completed([pool.submit(run_unit, output, *unit) for unit in units]):
            yield future.result()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--networks", type=int, default=NETWORKS, help="for every layer size")
    parser.add_argument("--workers", type=int, default=WORKERS, help="networks measured at the same time")
    arguments = parser.parse_args()
    units = [(task, neurons, seed) for task in arguments.tasks for seed in range(arguments.networks) for neurons in SIZES]
    started, done = time.time(), 0
    write_progress(arguments.output, "running", done, len(units), started)
    for _ in run_units(arguments.output, units, arguments.workers):
        done += 1
        write_summary(arguments.output, "running", done, len(units))
        write_progress(arguments.output, "running", done, len(units), started)
    write_summary(arguments.output, "complete", done, len(units))
    write_progress(arguments.output, "complete", done, len(units), started)


if __name__ == "__main__":
    main()
