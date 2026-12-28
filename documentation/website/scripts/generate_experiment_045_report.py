"""The report of Experiment 045: the best formula for the difference of new neurons that needs no data.

    python documentation/website/scripts/generate_experiment_045_report.py              the charts and the page, from the snapshot
    python documentation/website/scripts/generate_experiment_045_report.py --collect    read the result files again first (a few minutes)

--collect reads the saved cases and networks of Experiment 041 (100 formula sets), those of Experiment 042 (how many neurons to add, not
finished) that came from the cluster on 28 December 2026, and the older networks of report 026, which are saved in the worktree of the
branch work/forgetting-at-the-layer (OLDER). Nothing is trained. The formula is in experiments/exp041_change_through_all_layers.py.
The text is in experiment_045_report.md, where every [[name]] is filled in from here.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
NAME = "experiment-045-best-formula-without-data"
REPORT = ROOT / f"documentation/website/content/experiments/{NAME}.md"
SNAPSHOT = ROOT / f"documentation/website/data/experiments/{NAME}.json"
CHARTS = ROOT / "documentation/website/app/public/assets/experiments"
TEXT = Path(__file__).with_name("experiment_045_report.md")
SETS_RUN = ROOT / "experiments/output/exp041_formula_sets_for_new_neurons"
WAYS_RUN = ROOT / "experiments/output/exp046_ways_to_add_neurons"
NUMBERS_RUN = ROOT / "experiments/output/exp041_exp042_1228/exp042_how_many_neurons_to_add/main"
FORMULA_FILE = ROOT / "experiments/neuron_learning_forgetting_100_formula_sets_exp026.csv"
OLDER = ROOT.parent / "growingNN_pytorch-forgetting-at-the-layer/experiments/output/exp038_forgetting_at_the_layer"

PLANNED_CASES = 2100
RESAMPLES = 2000
WORKERS = 6
TEST_DIFFERENCE = 0.1
FIXED, BIG_FIXED = 0.2, 0.55  # the best fixed differences: by learning minus forgetting, and by learning alone
MEASURED_WIDTH, SHOWN_WIDTH = 8, 32  # of the networks in the picture with only the measurements, and in the one with the functions
WAYS = {  # of Experiment 046, in the order of the report
    "random_without_output": "Random neurons, output 0", "opposite_pairs": "Opposite pairs", "gradmax": "GradMax (needs data)", "ours": "Our copies, calculated d",
    "net2net_with_noise": "Net2Net, a little noise", "net2net": "Net2Net, exact copies", "random": "Random neurons"}
TIMED_WIDTHS, TIMED_LAYERS, TIMED_INPUTS, TIMED_OUTPUTS = (8, 32, 128, 512, 1024), 4, 3072, 10  # networks for the time of the calculation, as large at both ends as those for CIFAR-10
SHOWN_LAYERS = ((1, 1), (2, 2), (4, 3))  # hidden layers of the network, and the one that grows
DATASETS = {"made_up": "made-up numbers", "mnist": "MNIST", "fashion_mnist": "Fashion-MNIST", "cifar10": "CIFAR-10", "text": "text"}
ACTIVATION = {"made_up": "tanh", "mnist": "relu", "fashion_mnist": "relu", "cifar10": "relu", "text": "gelu"}
ACTIVATION_NAMES = {"tanh": "tanh", "relu": "ReLU", "gelu": "GELU"}
RANGE_OF_THE_EXPONENT = (0.05, 0.55)  # differences between which the measured forgetting is taken as a power of d
MOMENTS_SHOWN = {0: "after 20%", 2: "after 60%", 4: "at the end"}  # of the training that follows, by the place of the saved moment
WHAT_IS_IN_IT = {
    "L01": "the formula of Experiment 022", "L02": "new neurons as a part of the layer after the growth", "L03": "the square root of the loss", "L04": "ln(1 + loss)",
    "L05": "a loss that cannot count for more than 1", "L06": "the rank of the incoming weights", "L07": "how different the neurons are",
    "L08": "the rank of the incoming and of the outgoing weights", "L09": "the part of active neurons", "L10": "no loss, all four letters of the weights",
    "F01": "the formula of Experiment 026", "F02": "ln(1 + K), which also works with one output", "F03": "D divided by the size of the last weights", "F04": "the change at the next layer",
    "F05": "the change at the layer itself", "F06": "inputs that change together", "F07": "an upper limit of the change", "F08": "the square root of loss / ln(1 + K)",
    "F09": "the part of active neurons", "F10": "no loss, the rank of the outgoing weights"}

INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
LEARNING_COLOR, FORGETTING_COLOR, EXACT_COPIES_COLOR, MEASURED_BEST_COLOR = "#2a78d6", "#eb6834", "#d03b3b", "#1baf7a"  # as in report 022
NEW_COLOR, BEFORE_COLOR, HIGHEST_COLOR = "#c2317a", "#4a3aa7", "#c98a00"  # the formula of report 026 has its colour of that report
WIDTH = 6.8  # inches, of every chart
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "grid.color": GRID, "axes.grid": True, "axes.axisbelow": True, "font.size": 10, "legend.frameon": False, "mathtext.fontset": "cm"})


# ---------------------------------------------------------------- the ways to choose the difference

@dataclass(frozen=True)
class Known:
    """What a formula may know about a layer. *change*: D of report 026. *change_through*: D followed through all layers.
    *change_on_examples* is for the comparison with report 022 only: the squared Change of the answers in the small test, in %^2, which
    needs examples of the data and a run of the whole network."""

    new: int
    neurons: int
    outputs: int
    loss: float
    change: float
    change_through: float
    size_of_the_last_weights: float  # |W_last|^2 / K, what F10 divides D by
    rank_out: float  # r_out: the effective rank of the weights that read the growing layer
    change_on_examples: float = math.nan


def capped_root(fourth_power: float) -> float:
    return min(1.0, fourth_power**0.25) if math.isfinite(fourth_power) else 1.0


def report_026(layer: Known) -> float:
    """L01 with F01, as in Experiment 026."""
    return capped_root(layer.new * math.log(layer.outputs) / (150 * layer.neurons * max(layer.change, 1e-12)))


def strength_of_forgetting_f10(layer: Known, through: bool) -> float:
    return (layer.change_through if through else layer.change) / (4 * layer.size_of_the_last_weights) * layer.rank_out


def formula_of_this_report(layer: Known, through: bool = True) -> float:
    """L02 with F10. With *through* it is the formula of this report, without it the same formulas with the D of Experiment 026."""
    learning = layer.new * layer.loss / (150 * (layer.neurons + layer.new))
    return capped_root(learning / (4 * max(strength_of_forgetting_f10(layer, through), 1e-12)))


def other_pair_with_the_new_change(layer: Known, learning_formula: str) -> float:
    """L01 or L02 with F08, with D followed through all layers: the two pairs that come closest to ours."""
    neurons = layer.neurons if learning_formula == "L01" else layer.neurons + layer.new
    strength = layer.change_through / 4 * math.sqrt(layer.loss / math.log(1 + layer.outputs))
    return capped_root(layer.new * layer.loss / (150 * neurons) / (4 * max(strength, 1e-12)))


def report_022_with_examples(layer: Known) -> float:
    """The formula that is in growingnn now. It is no candidate, because it needs examples."""
    return capped_root(layer.new * layer.loss / (600 * layer.neurons * max(layer.change_on_examples, 1e-12)))


def one_fixed(layer: Known, difference: float) -> float:
    return difference


RULES = {"new": formula_of_this_report, "old_d": partial(formula_of_this_report, through=False), "l01f08": partial(other_pair_with_the_new_change, learning_formula="L01"), "026": report_026, "022": report_022_with_examples,
         "fixed": partial(one_fixed, difference=FIXED), "big_fixed": partial(one_fixed, difference=BIG_FIXED)}
RIVALS = {"L02F08": partial(other_pair_with_the_new_change, learning_formula="L02")}


# ---------------------------------------------------------------- D of the saved networks

def layers_of(weights: list) -> list:
    """The saved lists hold weights and biases in turn, each with one leading axis for the copies."""
    return [(weight.reshape(-1, weight.shape[-1]).double(), bias.flatten().double()) for weight, bias in zip(weights[::2], weights[1::2])]


def changes_of_a_network(path: Path) -> list[tuple]:
    """D through all layers for every growth of one network of Experiment 041."""
    import torch
    from experiments.exp041_change_through_all_layers import change_through_all_layers

    torch.set_num_threads(1)
    dataset, shape, seed = path.parts[-4:-1]
    found = []
    for moment, saved in torch.load(path, weights_only=False)["moments"].items():
        layers = layers_of(saved["weights"])
        for place in range(len(layers) - 1):
            neurons = len(layers[place][0])
            for new in (neurons // 2, neurons, 2 * neurons):
                change = change_through_all_layers(layers, place, ACTIVATION[dataset], new, tokens=dataset == "text")
                found.append(((dataset, shape, int(seed[4:]), float(moment), place + 1, new), change))
    return found


def change_of_an_older_network(path: Path) -> tuple:
    """The same for a network of report 026, and the two letters of F10. Several layers may grow at once: their D are added, and r_out is
    the mean of their readers, weighted with their D. None where the network is not a plain row of dense layers (convolution, residual
    blocks, transformer): there the readers of F10 are not one weight matrix."""
    import torch
    import experiments.exp041_change_through_all_layers as through

    torch.set_num_threads(1)
    saved = torch.load(path, weights_only=False)
    weights, key = saved["weights"], (saved["task"], saved["layer"], saved["seed"])
    if saved["set"] == "small":
        layers, places = layers_of([weight[0] for weight in weights]), [0]
    elif "weight0" in weights and weights["weight0"].dim() == 2 and "leave" not in weights:
        depth = sum(name.startswith("weight") for name in weights)
        layers = [(weights[f"weight{place}"].double(), weights[f"bias{place}"].double()) for place in range(depth)]
        places = [int(name.removeprefix("weight")) for name in saved["changes"] if name.startswith("weight")]
    else:
        return key, None
    part, text = min(1.0, saved["added"] / saved["neurons"]), saved["task"] in ("language", "text")
    changes = [through.change_through_all_layers(layers, place, saved["activation"], part * len(layers[place][0]), tokens=text) for place in places]
    ranks = [through.rank_of_the_readers(layers, place) for place in places]
    return key, {"change": sum(changes), "rank": sum(change * rank for change, rank in zip(changes, ranks)) / max(sum(changes), 1e-300), "size": through.size_of_the_last_weights(layers)}


# ---------------------------------------------------------------- the cases of Experiment 041

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def group_of(case: dict) -> tuple:
    return case["dataset"], case["depth"], case["width"], case["layer"], case["n"], case["moment"]


def measured_case(case: dict, change_through: float) -> dict:
    """Everything is in % of the loss before the growth. Learning: from the network without new neurons."""
    fixed, before = case["fixed"], case["unchanged"]["loss"][0][0]
    loss, without = np.array(case["loss"]), np.array([moment[0] for moment in case["unchanged"]["loss"]])
    learning, forgetting = 100 * (without[-1] - loss[-1]) / before, 100 * np.square(case["change"]) / before
    copies = np.array([one["copy"] for one in case["formula_sets"]])
    values, differences = case["values"], np.array(case["differences"][1:fixed])
    in_the_small_test = 1 + int(np.abs(differences - TEST_DIFFERENCE).argmin())
    return {"group": group_of(case), "differences": differences, "learning_exact": learning[0], "learning": learning[1:fixed],
            "learning_at_the_moments": 100 * (without[1:, None] - loss[1:, 1:fixed]) / before,
            "loss_curves": {"without": 100 * without / before, "exact": 100 * loss[:, 0] / before, "small": 100 * loss[:, 1 + int(np.abs(differences - FIXED).argmin())] / before},
            "forgetting": forgetting[1:fixed], "rise": 100 * (loss[0, 1:fixed] - without[0]) / before, "sets": (learning - forgetting)[copies], "sets_difference": np.array([one["d_used"] for one in case["formula_sets"]]),
            "known": Known(case["n"], case["N"], case["K"], values["loss"], values["D_all"], change_through, values["D_all"] / max(values["D_norm"], 1e-300), values["r_out"],
                           1e4 * case["change"][in_the_small_test] ** 2)}


def read_along(differences: np.ndarray, values: np.ndarray, at_zero: float, difference: float) -> float:
    """Between two measured differences a straight line over ln d, and below the smallest one a straight line to exact copies."""
    if difference < differences[0]:
        return float(at_zero + (values[0] - at_zero) * difference / differences[0])
    return float(np.interp(math.log(difference), np.log(differences), values))


def forgetting_at(differences: np.ndarray, forgetting: np.ndarray, difference: float) -> float:
    """Between two measured differences a power of d, as in report 022."""
    return float(np.exp(np.interp(math.log(max(difference, differences[0])), np.log(differences), np.log(np.maximum(forgetting, 1e-12)))))


def learning_at(case: dict, difference: float) -> float:
    return read_along(case["differences"], case["learning"], case["learning_exact"], difference)


def over_the_seeds(groups: dict, value) -> np.ndarray:
    """*value* of a case, as the mean of every group."""
    return np.array([np.mean([value(case) for case in groups[key]], 0) for key in sorted(groups)])


def difference_of(case: dict, rule) -> float:
    return rule(case["known"])


def learning_with(case: dict, rule) -> float:
    return learning_at(case, rule(case["known"]))


def forgetting_with(case: dict, rule) -> float:
    return forgetting_at(case["differences"], case["forgetting"], rule(case["known"]))


def rise_with(case: dict, rule) -> float:
    return read_along(case["differences"], case["rise"], 0.0, rule(case["known"]))


def net_of_a_set_read_along(case: dict, place: int) -> float:
    """What a formula set would get if it had not been trained: read between the fixed differences, as the rules here are."""
    difference = case["sets_difference"][place]
    return learning_at(case, difference) - forgetting_at(case["differences"], case["forgetting"], difference)


def part_of(case: dict, name: str):
    return case[name]


def net_of_the_fixed(case: dict) -> np.ndarray:
    return case["learning"] - case["forgetting"]


def by_dataset(values: np.ndarray, datasets: np.ndarray, middle=np.mean) -> dict:
    return {name: middle(values[datasets == name], 0) for name in DATASETS}


def over_the_datasets(values: np.ndarray, datasets: np.ndarray) -> np.ndarray:
    """Every dataset counts the same."""
    return np.mean(list(by_dataset(values, datasets).values()), 0)


def lead(first: np.ndarray, second: np.ndarray, datasets: np.ndarray, layers: np.ndarray) -> list[float]:
    """The mean lead, and the range of 95% of it when the layers of every dataset are drawn again with all their growths."""
    generator, difference, drawn = np.random.default_rng(0), first - second, []
    members = {name: [np.flatnonzero((datasets == name) & (layers == layer)) for layer in np.unique(layers[datasets == name])] for name in DATASETS}
    for _ in range(RESAMPLES):
        means = [np.mean(difference[np.concatenate([own[place] for place in generator.integers(0, len(own), len(own))])]) for own in members.values()]
        drawn.append(np.mean(means))
    return [float(over_the_datasets(difference, datasets)), *(float(value) for value in np.percentile(drawn, [2.5, 97.5]))]


def strengths_of_forgetting(known: Known) -> dict[str, float]:
    return {"026": known.change / 4 * known.loss / math.log(known.outputs), "old_d": strength_of_forgetting_f10(known, through=False), "new": strength_of_forgetting_f10(known, through=True)}


def forgetting_in_the_small_test(case: dict, name: str) -> float:
    """At d = 0.1, in % of the loss before: the measured forgetting, or the one that a strength of forgetting gives."""
    if name == "measured":
        return case["forgetting"][int(np.abs(case["differences"] - TEST_DIFFERENCE).argmin())]
    return 100 * strengths_of_forgetting(case["known"])[name] * TEST_DIFFERENCE**4 / case["known"].loss


def part_of_the_heights(cases: list[dict]) -> dict:
    """For the middle case: the forgetting behind the first of four hidden layers, and how many times the calculated one is off."""
    found = {"behind_the_first_layer": {}, "times_off": {}}
    datasets, depth, layer = (np.array([case["group"][place] for case in cases]) for place in (0, 1, 3))
    deep, measured = (depth == 4) & (layer > 1), np.array([forgetting_in_the_small_test(case, "measured") for case in cases])
    for name in ("measured", "026", "old_d", "new"):
        values = np.array([forgetting_in_the_small_test(case, name) for case in cases])
        found["behind_the_first_layer"][name] = {one: float(np.median(values[deep & (datasets == one)])) for one in DATASETS}
        if name == "measured":
            continue
        off = np.exp(np.abs(np.log(measured / values)))
        found["times_off"][name] = {str(one): float(np.mean([np.median(off[(depth == one) & (datasets == data)]) for data in DATASETS])) for one in (1, 2, 4)}
        found["times_off"][name]["behind the first of four"] = float(np.mean([np.median(off[deep & (datasets == data)]) for data in DATASETS]))
    return found


def fitted_start(differences: np.ndarray, learning: np.ndarray, strength: float) -> float:
    """The d0 with which strength x ln(d / d0) lies in the middle of the measured learning, from d = 0.05 up to the highest one."""
    inside = (differences >= 0.05) & (np.arange(len(differences)) <= max(int(learning.argmax()), 7))
    return float(np.exp(np.mean(np.log(differences[inside]) - learning[inside] / strength)))


def measured_panel(cases: list[dict]) -> dict:
    """The measurements of one layer that is doubled, the mean of its networks, with our two functions. Learning is counted from the
    network without new neurons, as everywhere. The learning function starts at the level of exact copies."""
    differences, known = cases[0]["differences"], [case["known"] for case in cases]
    learning, exact = np.mean([case["learning"] for case in cases], 0), float(np.mean([case["learning_exact"] for case in cases]))
    strength = 100 * known[0].new / (150 * (known[0].neurons + known[0].new))
    return {"networks": len(cases), "learning": learning, "forgetting": np.mean([case["forgetting"] for case in cases], 0), "exact": exact, "L": strength, "d0": fitted_start(differences, learning - exact, strength),
            "loss_curves": {name: np.mean([case["loss_curves"][name] for case in cases], 0) for name in ("without", "exact", "small")},
            **{name: float(np.mean([getattr(one, name) for one in known])) for name in ("loss", "change", "change_through", "size_of_the_last_weights", "rank_out")},
            "F": {name: float(np.mean([100 * strengths_of_forgetting(one)[name] / one.loss for one in known])) for name in ("026", "new")},
            "chosen": {name: float(np.mean([RULES[name](one) for one in known])) for name in ("026", "new")}}


def part_of_the_panels(groups: dict) -> list[dict]:
    """Every layer of every dataset and width that is doubled at the end of the training."""
    return [{"dataset": dataset, "depth": depth, "width": width, "layer": layer, **measured_panel(cases)}
            for (dataset, depth, width, layer, new, moment), cases in sorted(groups.items()) if new == width and moment == 1.0]


def exponent_of(differences: np.ndarray, forgetting: np.ndarray) -> float:
    """p of forgetting ~ d^p: the slope of the straight line through ln forgetting over ln d."""
    inside = (differences >= RANGE_OF_THE_EXPONENT[0]) & (differences <= RANGE_OF_THE_EXPONENT[1])
    return float(np.polyfit(np.log(differences[inside]), np.log(forgetting[inside]), 1)[0])


def loss_strength(case: dict) -> float:
    """L02, in the unit of the loss."""
    known = case["known"]
    return known.new * known.loss / (150 * (known.neurons + known.new))


def part_of_the_two_functions(groups: dict, datasets: np.ndarray, summary: dict) -> dict:
    """In the middle group of every dataset: the measured exponent of the forgetting, and what L02 would need in place of 150. The
    measured L is the one of the summary of the experiment; a group whose learning does not rise with d like the function has none."""
    keys, measured = sorted(groups), {tuple(one["group"]): one for one in summary["measured"]}
    exponents = np.array([exponent_of(groups[key][0]["differences"], np.mean([case["forgetting"] for case in groups[key]], 0)) for key in keys])
    strengths = np.array([measured[key]["L"] for key in keys], dtype=float)
    formula = over_the_seeds(groups, loss_strength)
    return {"exponent": by_dataset(exponents, datasets, np.median), "in_place_of_150": by_dataset(150 * formula / strengths, datasets, np.nanmedian),
            "groups_that_fit": int(np.isfinite(strengths).sum()),
            "times_off": {one[kind]: one["times_away"] for kind in ("learning", "forgetting") for one in summary[kind]}}


def right_sides_of_the_formulas() -> dict[str, str]:
    found = {}
    with FORMULA_FILE.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            found[row["learning_id"]] = row["learning_strength_L"].split("=", 1)[1].strip()
            found[row["forgetting_id"]] = row["forgetting_strength_F"].split("=", 1)[1].strip()
    return found


def learning_by_the_number(groups: dict, datasets: np.ndarray) -> dict:
    """Learning with BIG_FIXED for N/2, N and 2N new neurons."""
    place = int(np.argmin(np.abs(next(iter(groups.values()))[0]["differences"] - BIG_FIXED)))
    learning, growth = over_the_seeds(groups, partial(part_of, name="learning"))[:, place], np.array([key[4] / key[2] for key in sorted(groups)])
    return {name: [float(learning[(datasets == name) & (growth == one)].mean()) for one in (0.5, 1.0, 2.0)] for name in DATASETS}


def how_often_it_pays(learning: np.ndarray, forgetting: np.ndarray, exact: np.ndarray, keys: list[tuple], datasets: np.ndarray) -> dict:
    """With the new formula, for the layers of each width: the net gain, and in % of the kinds of growth how often the network ends
    better than without new neurons. Every dataset counts the same."""
    widths, found = np.array([key[2] for key in keys]), {}
    for name, own in (("8", widths == 8), ("32", widths == 32), ("all", widths > 0)):
        found[name] = {"net": float(over_the_datasets((learning - forgetting)[own], datasets[own])), "pays": float(100 * over_the_datasets(learning[own] > 0, datasets[own])),
                       "net_by_dataset": by_dataset((learning - forgetting)[own], datasets[own]), "better_than_exact_copies": float(100 * over_the_datasets((learning > exact)[own], datasets[own]))}
    return found


# ---------------------------------------------------------------- how long the calculation takes

def answers_of(layers: list, inputs):
    import torch

    for place, (weight, bias) in enumerate(layers):
        inputs = inputs @ weight.T + bias
        if place < len(layers) - 1:
            inputs = torch.relu(inputs)
    return inputs.softmax(1).sqrt()


def small_test_on_examples(layers: list, place: int, examples) -> float:
    """What the formula of report 022 needs: grow the layer with d = 0.1 and compare the answers of both networks to the examples."""
    import torch

    (weight, bias), (reader, reader_bias) = layers[place], layers[place + 1]
    change = torch.randn_like(weight)
    change *= TEST_DIFFERENCE * weight.norm(dim=1, keepdim=True) / change.norm(dim=1, keepdim=True)
    grown = [*layers[:place], (torch.cat([weight + change, weight - change]), torch.cat([bias, bias])), (torch.cat([reader, reader], 1) / 2, reader_bias), *layers[place + 2:]]
    old, new = answers_of(layers, examples), answers_of(grown, examples)
    return float((old - new).norm() / max(old.norm(), new.norm()))


def middle_time(calculation, repeats: int) -> float:
    """In milliseconds. The first run does not count."""
    calculation()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        calculation()
        times.append(1000 * (time.perf_counter() - start))
    return float(np.median(times))


def collect_the_times() -> list[dict]:
    """On one CPU core, for the third of four hidden layers of networks with random weights."""
    import torch
    from experiments.exp041_change_through_all_layers import change_through_all_layers

    torch.set_num_threads(1)
    examples, found = torch.randn(100, TIMED_INPUTS), []
    for width in TIMED_WIDTHS:
        sizes = [TIMED_INPUTS, *[width] * TIMED_LAYERS, TIMED_OUTPUTS]
        layers = [(torch.randn(after, before) / math.sqrt(before), torch.zeros(after)) for before, after in zip(sizes, sizes[1:])]
        found.append({"width": width, "calculated": middle_time(partial(change_through_all_layers, layers, 2, "relu", width, False), 5),
                      "examples": middle_time(partial(small_test_on_examples, layers, 2, examples), 20)})
    return found


def example_of_a_cell() -> dict:
    """One cell of Figure 3 (L02 with F10) in one network: CIFAR-10, one hidden layer of 8 neurons that is doubled at the end, seed 0."""
    case = read_json(SETS_RUN / f"runs/cifar10/1x{MEASURED_WIDTH}/seed0/moment100_layer1_n{MEASURED_WIDTH}.json")
    one = next(one for one in case["formula_sets"] if (one["learning"], one["forgetting"]) == ("L02", "F10"))
    without = case["unchanged"]["loss"]
    return {"loss": case["values"]["loss"], "change": case["values"]["D_all"], "size": case["values"]["D_all"] / case["values"]["D_norm"], "rank": case["values"]["r_out"], "L": one["L"], "F": one["F"], "d": one["d_used"], "loss_before": without[0][0], "loss_without": without[-1][0],
            "loss_with": case["loss"][-1][one["copy"]], "change_of_the_answers": case["change"][one["copy"]]}


def collect_the_sets() -> dict:
    paths = sorted((SETS_RUN / "runs").glob("*/*/*/network.pt"))
    with ProcessPoolExecutor(WORKERS) as pool:
        changes = dict(pair for found in pool.map(changes_of_a_network, paths) for pair in found)
    cases = []
    for path in sorted((SETS_RUN / "runs").glob("*/*/*/moment*.json")):
        case = read_json(path)
        cases.append(measured_case(case, changes[case["dataset"], f"{case['depth']}x{case['width']}", case["seed"], float(case["moment"]), case["layer"], case["n"]]))
        names = [(one["set"], one["learning"], one["forgetting"]) for one in case["formula_sets"]]
    groups, summary = defaultdict(list), read_json(SETS_RUN / "summary.json")
    assert summary["cases"] == len(cases), "the summary is older than the saved cases: rewrite it with --only-summary of the experiment"
    for case in cases:
        groups[case["group"]].append(case)
    keys = sorted(groups)
    datasets, layers = np.array([key[0] for key in keys]), np.array([str(key[1:4]) for key in keys])
    fixed, sets = over_the_seeds(groups, net_of_the_fixed), over_the_seeds(groups, partial(part_of, name="sets"))
    rules, nets = {}, {}
    for name, rule in RULES.items():
        learning, forgetting = over_the_seeds(groups, partial(learning_with, rule=rule)), over_the_seeds(groups, partial(forgetting_with, rule=rule))
        nets[name] = learning - forgetting
        if name == "new":
            payoff = how_often_it_pays(learning, forgetting, over_the_seeds(groups, partial(part_of, name="learning_exact")), keys, datasets)
        rules[name] = {"net": over_the_datasets(nets[name], datasets), "net_by_dataset": by_dataset(nets[name], datasets), "learning": over_the_datasets(learning, datasets),
                       "forgetting": over_the_datasets(forgetting, datasets), "rise": over_the_datasets(over_the_seeds(groups, partial(rise_with, rule=rule)), datasets),
                       "learning_by_dataset": by_dataset(learning, datasets),
                       "difference_by_dataset": by_dataset(over_the_seeds(groups, partial(difference_of, rule=rule)), datasets, np.median)}
    means = over_the_datasets(sets, datasets)
    rivals = {name: over_the_seeds(groups, partial(learning_with, rule=rule)) - over_the_seeds(groups, partial(forgetting_with, rule=rule)) for name, rule in RIVALS.items()}
    best_set, same_formula = int(means.argmax()), names.index(next(one for one in names if one[1:] == ("L02", "F10")))
    previous_choice = names.index(next(one for one in names if one[1:] == ("L01", "F08")))
    chosen_elsewhere = {name: int(np.mean([np.mean(sets[datasets == other], 0) for other in DATASETS if other != name], 0).argmax()) for name in DATASETS}
    return {"cases": len(cases), "groups": len(keys), "cases_by_dataset": {name: sum(case["group"][0] == name for case in cases) for name in DATASETS},
            "differences": cases[0]["differences"], "fixed_net": over_the_datasets(fixed, datasets), "fixed_net_by_dataset": by_dataset(fixed, datasets),
            "fixed_learning": over_the_datasets(over_the_seeds(groups, partial(part_of, name="learning")), datasets),
            "exact_copies": float(over_the_datasets(over_the_seeds(groups, partial(part_of, name="learning_exact")), datasets)),
            "sets": [{"set": one[0], "learning_formula": one[1], "forgetting_formula": one[2], "net": means[place], "net_by_dataset": by_dataset(sets[:, place], datasets)} for place, one in enumerate(names)],
            "chosen_on_the_other_datasets": {name: names[place][0] for name, place in chosen_elsewhere.items()},
            "rivals": {name: {"net": over_the_datasets(net, datasets), "behind_ours": lead(nets["new"], net, datasets, layers)} for name, net in rivals.items()},
            "our_pair_over_the_previous_choice": lead(sets[:, same_formula], sets[:, previous_choice], datasets, layers), "example_of_a_cell": example_of_a_cell(),
            "example_group": float(np.mean(sets[keys.index(("cifar10", 1, MEASURED_WIDTH, 1, MEASURED_WIDTH, 1.0)), same_formula])),
            "payoff": payoff, "read_along": {name: over_the_datasets(over_the_seeds(groups, partial(net_of_a_set_read_along, place=place)), datasets) for name, place in (("best_set", best_set), ("ours", same_formula))},
            "rules": rules, "leads": {name: lead(nets["new"], nets[name], datasets, layers) for name in RULES if name != "new"},
            "learning_at_the_moments": over_the_datasets(over_the_seeds(groups, partial(part_of, name="learning_at_the_moments")), datasets),
            "functions": part_of_the_two_functions(groups, datasets, summary), "formulas": right_sides_of_the_formulas(), "learning_by_the_number": learning_by_the_number(groups, datasets),
            "difference_of_the_new_formula": float(np.median(over_the_seeds(groups, partial(difference_of, rule=RULES["new"])))),
            "best_fixed_net": float(over_the_datasets(fixed.max(1), datasets)), "heights": part_of_the_heights(cases), "panels": part_of_the_panels(groups)}


# ---------------------------------------------------------------- the older networks of report 026

def older_layers() -> list[dict]:
    """One entry for every layer or kind of network: the measured means, and the means of what the formulas know."""
    sys.path.insert(0, str(Path(__file__).parent))
    import generate_experiment_022_report as report_022

    with ProcessPoolExecutor(WORKERS) as pool:
        through = dict(pool.map(change_of_an_older_network, sorted((OLDER / "networks").rglob("*.pt")), chunksize=8))
    networks = defaultdict(list)
    for one in read_json(OLDER / "forgetting_without_a_factor/summary.json")["networks"]:
        if not one["new"]:
            networks[one["task"], one["layer"]].append(one)
    results, found = report_022.read_results(), []
    left_out = 0
    for kind, layers in (("small", results.grown), ("deeper", results.grown_deeper)):
        for grown in layers:
            layer, own = grown.layer, networks.get((grown.layer.task, grown.layer.name))
            if not own:
                continue
            letters = [through[one["task"], one["layer"], one["seed"]] for one in own]
            if letters[0] is None:
                left_out += 1
                continue
            known = Known(layer.added, layer.neurons, own[0]["outputs"], float(np.mean([one["loss"] for one in own])), 1e4 * float(np.mean([one["change"] for one in own])),
                          float(np.mean([one["change"] for one in letters])), float(np.mean([one["size"] for one in letters])), float(np.mean([one["rank"] for one in letters])),
                          1e4 * float(np.mean([one["measured"] for one in own])))
            found.append({"kind": kind, "layer": layer, "known": known})
    return found, left_out


def net_of_an_older_layer(one: dict, difference: float) -> float:
    """Learning from exact copies minus forgetting at the end of the training, in % of the loss before."""
    return 100 * float(one["layer"].net_gain(min(max(difference, 1e-3), 1.0))) / one["layer"].loss_before


def collect_the_older_networks() -> dict:
    layers, left_out = older_layers()
    kinds = np.array([one["kind"] for one in layers])
    tried = np.geomspace(0.01, 1, 81)
    fixed = np.array([[net_of_an_older_layer(one, difference) for difference in tried] for one in layers])
    nets = {name: np.array([net_of_an_older_layer(one, rule(one["known"])) for one in layers]) for name, rule in RULES.items()}
    generator, found = np.random.default_rng(0), {}
    for kind in ("small", "deeper"):
        own = np.flatnonzero(kinds == kind)
        draws = generator.integers(0, len(own), (RESAMPLES, len(own)))
        found[kind] = {"layers": len(own), "net": {name: float(values[own].mean()) for name, values in nets.items()},
                       "best_fixed": float(tried[fixed[own].mean(0).argmax()]), "best_fixed_net": float(fixed[own].mean(0).max()),
                       "leads": {name: [float((nets["new"] - values)[own].mean()), *np.percentile((nets["new"] - values)[own][draws].mean(1), [2.5, 97.5]).tolist()] for name, values in nets.items() if name != "new"}}
    return found | {"left_out": left_out}


# ---------------------------------------------------------------- Experiment 042, not finished

def forgetting_of_the_numbers(case: dict, layers: list) -> dict:
    """The measured forgetting when the layer is doubled, and what both calculations say, in % of the loss before."""
    import experiments.exp041_change_through_all_layers as through
    from experiments.exp041_formulas_from_the_weights import letters_of_a_layer

    neurons, loss, place = case["N"], float(np.ravel(case["unchanged"]["loss"])[0]), case["layer"] - 1
    grown = next(one for one in case["counts"] if one["n"] == neurons and not one["exact_copies"])
    known = Known(neurons, neurons, case["K"], loss, letters_of_a_layer(layers, place, "relu", neurons, False)["D_all"], through.change_through_all_layers(layers, place, "relu", neurons, False),
                  through.size_of_the_last_weights(layers), through.rank_of_the_readers(layers, place))
    strengths = strengths_of_forgetting(known)
    return {"measured": 100 * grown["change"] ** 2 / loss, "difference": grown["d"], "new_difference": RULES["new"](known),
            "026": 100 * strengths["026"] * grown["d"] ** 4 / loss, "new": 100 * strengths["new"] * grown["d"] ** 4 / loss}


def collect_the_numbers() -> dict:
    import torch

    found = []
    for path in sorted((NUMBERS_RUN / "runs/cifar10").glob("*/*/layer*.json")):
        case = read_json(path)
        layers = layers_of(torch.load(path.with_name("network.pt"), weights_only=False)["weights"])
        without = np.array(case["unchanged"]["loss"], dtype=float).reshape(-1)
        grown = sorted((one["n"], one["loss"]) for one in case["counts"] if not one["exact_copies"] and one["n"] in case["grid"])
        found.append({"depth": case["depth"], "neurons": case["N"], "layer": case["layer"], "seed": case["seed"], "new": [n for n, _ in grown],
                      "learning_after_a_tenth": [100 * (without[1] - loss[1]) / without[0] for _, loss in grown], "learning_at_the_end": [100 * (without[-1] - loss[-1]) / without[0] for _, loss in grown],
                      "rise_without_new_neurons": 100 * (without[-1] - without[0]) / without[0], "forgetting": forgetting_of_the_numbers(case, layers)})
    progress = read_json(NUMBERS_RUN / "progress.json")
    return {"networks": progress["done"], "planned": progress["total"], "layers": found}


def copies_with_the_best_difference(keys: list[tuple]) -> np.ndarray:
    """For every kind of growth of Experiment 046: the learning of copies with the best of the 20 fixed differences of Experiment 041."""
    found = []
    for dataset, depth, width, layer, moment in keys:
        learning = []
        for path in (SETS_RUN / "runs" / dataset / f"{depth}x{width}").glob(f"seed*/moment{round(100 * moment)}_layer{layer}_n{width}.json"):
            case = read_json(path)
            without = case["unchanged"]["loss"]
            learning.append(100 * (without[-1][0] - np.array(case["loss"][-1][1:case["fixed"]])) / without[0][0])
        found.append(np.mean(learning, 0).max())
    return np.array(found)


def collect_the_ways() -> dict:
    """The first look of Experiment 046: every way to add neurons on the saved networks of Experiment 041, n = N."""
    summary = read_json(WAYS_RUN / "summary.json")
    assert summary["status"] == "complete", "Experiment 046 is still running"
    keys, grades = summary["keys"], {name: np.array(values) for name, values in summary["of_every_kind"].items()}
    datasets, widths, layers = np.array([key[0] for key in keys]), np.array([key[2] for key in keys]), np.array([str(key[1:4]) for key in keys])
    names, places = sorted(set(datasets.tolist())), {name: summary["ways"].index(name) for name in WAYS}
    generator, found, best = np.random.default_rng(0), {}, copies_with_the_best_difference(keys)
    members = {name: [np.flatnonzero((datasets == name) & (layers == layer)) for layer in np.unique(layers[datasets == name])] for name in names}
    draws = [[np.concatenate([own[place] for place in generator.integers(0, len(own), len(own))]) for own in members.values()] for _ in range(RESAMPLES)]
    for name, place in places.items():
        lead = {grade: grades[grade][:, place] - grades[grade][:, places["ours"]] for grade in ("learning", "net")}
        found[name] = {**{grade: float(np.mean([values[datasets == one, place].mean() for one in names])) for grade, values in grades.items() if grade != "seconds"},
                       "learning_by_dataset": {one: float(grades["learning"][datasets == one, place].mean()) for one in names},
                       "learning_by_width": {str(width): float(np.mean([grades["learning"][(datasets == one) & (widths == width), place].mean() for one in names])) for width in (8, 32)},
                       "milliseconds": 1000 * float(np.median(grades["seconds"][:, place])),
                       "lead": {grade: [float(np.mean([values[datasets == one].mean() for one in names])), *np.percentile([np.mean([values[own].mean() for own in draw]) for draw in draws], [2.5, 97.5]).tolist()]
                                for grade, values in lead.items()},
                       "better_than_ours": 100 * float(np.mean([(lead["learning"][datasets == one] > 0).mean() for one in names]))}
    return {"networks": summary["networks"], "kinds_of_growth": len(keys), "datasets": names, "ways": found, "copies_with_the_best_difference": float(np.mean([best[datasets == one].mean() for one in names]))}


def rounded(value):
    if isinstance(value, (float, np.floating)):
        return float(f"{value:.6g}")
    if isinstance(value, dict):
        return {str(key): rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [rounded(item) for item in value]
    return value.item() if isinstance(value, np.generic) else value


def collect() -> None:
    snapshot = {"collected_at": datetime.now().isoformat(timespec="minutes"), "sets_run": collect_the_sets(), "older": collect_the_older_networks(), "numbers_run": collect_the_numbers(),
                "times": collect_the_times(), "ways": collect_the_ways()}
    SNAPSHOT.write_text(json.dumps(rounded(snapshot), indent=1), encoding="utf-8")
    print(f"wrote {SNAPSHOT.relative_to(ROOT)}")


# ---------------------------------------------------------------- the charts

def save_chart(figure, name: str) -> None:
    figure.savefig(CHARTS / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def net_of(one: dict) -> float:
    return one["net"]


def set_named(results: dict, learning: str, forgetting: str) -> dict:
    return next(one for one in results["sets_run"]["sets"] if (one["learning_formula"], one["forgetting_formula"]) == (learning, forgetting))


def net_of_the_pairs(results: dict) -> np.ndarray:
    """Rows: L01 to L10. Columns: F01 to F10."""
    return np.array([[set_named(results, f"L{row:02d}", f"F{column:02d}")["net"] for column in range(1, 11)] for row in range(1, 11)])


def chart_of_the_sets(results: dict) -> None:
    """10 formulas for L times 10 for F, with the mean of every row and column, and three marked cells."""
    nets = net_of_the_pairs(results)
    table = np.full((11, 11), np.nan)
    table[:10, :10], table[10, :10], table[:10, 10] = nets, nets.mean(0), nets.mean(1)
    figure, axis = plt.subplots(figsize=(WIDTH * 1.25, 5.9))
    axis.imshow(table, cmap="Greys", vmin=-0.4, vmax=1.7, aspect="auto")
    for row, column in np.argwhere(np.isfinite(table)):
        is_mean = 10 in (row, column)
        axis.text(column, row, number(table[row, column]), ha="center", va="center", color=INK, fontsize=9, fontweight="bold" if is_mean else None)
    for line in (axis.axvline, axis.axhline):
        line(9.5, color="white", lw=6)
    rules = results["sets_run"]["rules"]
    marks = (((1, 9), NEW_COLOR, f"our choice, the highest value here: L02 with F10, {number(nets[1, 9])} (with the new D {number(rules['new']['net'])})"),
             ((0, 7), HIGHEST_COLOR, f"the best once D is calculated the new way: L01 with F08, {number(nets[0, 7])} (with the new D {number(rules['l01f08']['net'])})"),
             ((0, 0), BEFORE_COLOR, f"the formula before (Experiment 026): L01 with F01, {number(nets[0, 0])}"))
    for (row, column), color, _ in marks:
        axis.add_patch(plt.Rectangle((column - 0.47, row - 0.47), 0.94, 0.94, fill=False, lw=3.4, edgecolor=color, zorder=5))
    axis.set_xticks(range(11), [*(f"F{place:02d}" for place in range(1, 11)), "mean"])
    axis.set_yticks(range(11), [*(f"L{place:02d}" for place in range(1, 11)), "mean"])
    axis.set_xlabel("10 formulas for the strength of forgetting F", color=FORGETTING_COLOR)
    axis.set_ylabel("10 formulas for the strength of learning L", color=LEARNING_COLOR)
    axis.grid(False)
    axis.tick_params(length=0, labelcolor=INK)
    axis.spines[["left", "bottom"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, fill=False, lw=3, edgecolor=color, label=label) for _, color, label in marks]
    axis.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), fontsize=9.5)
    save_chart(figure, "045-net-gain-of-the-100-sets.png")


def forgetting_shown(results: dict, name: str, dataset: str) -> float:
    """As the report writes it, so that a reader can check the differences."""
    return round(results["sets_run"]["heights"]["behind_the_first_layer"][name][dataset], 4)


def chart_of_the_heights(results: dict) -> None:
    """For every dataset three bars on one axis: what the network really forgets, and what the old and the new calculation say."""
    bars = (("measured", "really forgotten (measured)", FORGETTING_COLOR), ("old_d", "old calculation of D", BEFORE_COLOR), ("new", "new calculation of D", NEW_COLOR))
    figure, axis = plt.subplots(figsize=(WIDTH * 1.2, 4.2))
    for place, (name, label, color) in enumerate(bars):
        values = [forgetting_shown(results, name, dataset) for dataset in DATASETS]
        drawn = axis.bar(np.arange(len(DATASETS)) + 0.27 * (place - 1), values, width=0.25, color=color, label=label)
        axis.bar_label(drawn, labels=[number(value, 4) for value in values], fontsize=7, padding=2)
    axis.set_xticks(range(len(DATASETS)), [titled(dataset) for dataset in DATASETS])
    axis.set_ylabel("forgetting in % of the loss before")
    axis.set_ylim(0, 0.07)
    axis.grid(False, axis="x")
    axis.legend(loc="upper right")
    save_chart(figure, "045-forgetting-measured-and-calculated.png")


def panel_of(results: dict, dataset: str, depth: int, layer: int, width: int) -> dict:
    return next(panel for panel in results["sets_run"]["panels"] if (panel["dataset"], panel["depth"], panel["layer"], panel["width"]) == (dataset, depth, layer, width))


def draw_the_measurements(axis, results: dict, panel: dict, size: float) -> None:
    """As in report 022: the difference on a plain axis from 0 to 1, exact copies in red, and the picture as high as the learning. The
    orange dots go on above it."""
    differences, learning = np.array(results["sets_run"]["differences"]), np.array(panel["learning"])
    shown = differences <= 1
    axis.plot(differences[shown], learning[shown], "o", ms=size, color=LEARNING_COLOR, zorder=3)
    axis.plot(differences[shown], np.array(panel["forgetting"])[shown], "o", ms=size, color=FORGETTING_COLOR, zorder=3)
    axis.plot(0, panel["exact"], "o", ms=1.9 * size, color=EXACT_COPIES_COLOR, zorder=4, clip_on=False)
    axis.axhline(0, color=INK, lw=1.3, zorder=2)
    highest = learning[shown].max()
    height = highest - panel["exact"]
    axis.set(xlim=(-0.03, 1.04), ylim=(min(0, panel["exact"]) - 0.12 * height, max(highest + 0.25 * height, 0.6 * height)))
    axis.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0", "0.2", "0.4", "0.6", "0.8", "1"])


def best_measured_difference(results: dict, panel: dict) -> float:
    """Of the fixed differences up to 1: the one with the most learning minus forgetting."""
    differences = np.array(results["sets_run"]["differences"])
    net = np.array(panel["learning"]) - np.array(panel["forgetting"])
    return float(differences[int(np.argmax(np.where(differences <= 1, net, -np.inf)))])


def at_the_difference(results: dict, panel: dict, difference: float) -> tuple[float, float]:
    """The measured learning and forgetting there, read between the dots."""
    differences = np.array(results["sets_run"]["differences"])
    return (read_along(differences, np.array(panel["learning"]), panel["exact"], difference), forgetting_at(differences, np.array(panel["forgetting"]), difference))


def draw_the_functions(axis, results: dict, panel: dict, with_026: bool) -> None:
    line = np.linspace(0.002, 1, 500)
    rising = line[line >= panel["d0"]]
    if with_026:
        axis.axvline(panel["chosen"]["026"], color=BEFORE_COLOR, lw=1.5, ls=(0, (4, 2)), zorder=1)
    else:
        axis.axvline(best_measured_difference(results, panel), color=MEASURED_BEST_COLOR, lw=2, ls=(0, (4, 2)), zorder=1)
    axis.axvline(panel["chosen"]["new"], color=NEW_COLOR, lw=2, zorder=2)
    axis.plot(rising, panel["exact"] + panel["L"] * np.log(rising / panel["d0"]), color=LEARNING_COLOR, lw=1.6)
    axis.plot(line, panel["F"]["new"] * line**4, color=FORGETTING_COLOR, lw=1.6)


def dots(color: str, label: str, size: float = 5):
    return plt.Line2D([], [], marker="o", ms=size, ls="", color=color, label=label)


def handles_of_the_measurements() -> list:
    return [plt.Line2D([], [], color=INK, lw=1.3, label="0 = no new neurons"), dots(LEARNING_COLOR, "learning, measured"), dots(FORGETTING_COLOR, "forgetting, measured"), dots(EXACT_COPIES_COLOR, "exact copies, d = 0", 9)]


def handle_of_a_dashed_line(color: str, label: str):
    return plt.Line2D([], [], color=color, lw=1.8, ls=(0, (4, 2)), label=label)


def handles_of_the_functions() -> list:
    return [plt.Line2D([], [], color=LEARNING_COLOR, lw=1.6, label="learning, L ln(d / d\u2080)"), plt.Line2D([], [], color=FORGETTING_COLOR, lw=1.6, label="forgetting, F d\u2074"),
            plt.Line2D([], [], color=NEW_COLOR, lw=2, label="best d, new formula")]


def titled(dataset: str) -> str:
    return DATASETS[dataset][0].upper() + DATASETS[dataset][1:]


def chart_of_the_gain(results: dict) -> None:
    """What learning is: the loss of the same network with and without new neurons, while both train on."""
    curves = panel_of(results, "cifar10", 1, 1, MEASURED_WIDTH)["loss_curves"]
    trained = np.linspace(0, 100, len(curves["without"]))
    figure, axis = plt.subplots(figsize=(WIDTH * 1.05, 3.5))
    for name, color, label in (("exact", EXACT_COPIES_COLOR, "with exact copies, d = 0"), ("without", INK, "without new neurons: our zero"), ("small", LEARNING_COLOR, f"with new neurons, d = {FIXED}")):
        axis.plot(trained, curves[name], "-o", ms=4, lw=2, color=color, label=label)
    axis.annotate("", (103, curves["small"][-1]), (103, curves["without"][-1]), arrowprops={"arrowstyle": "<->", "color": LEARNING_COLOR, "lw": 2}, annotation_clip=False)
    axis.text(105, (curves["small"][-1] + curves["without"][-1]) / 2, f"learning:\n{curves['without'][-1] - curves['small'][-1]:.1f}% of\nthe loss", color=LEARNING_COLOR, va="center")
    axis.annotate("the neurons are added here:\nforgetting is measured", (0, 99.8), (1, 96.2), color=FORGETTING_COLOR, va="top", arrowprops={"arrowstyle": "->", "color": FORGETTING_COLOR, "lw": 1.6})
    axis.set(xlim=(-2, 103), xlabel="training after the neurons are added, in %", ylabel="loss in % of the loss before")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.2), ncol=3, fontsize=9, columnspacing=1.2)
    save_chart(figure, "045-what-we-count.png")


def chart_of_the_measurements(results: dict, with_the_formula: bool) -> None:
    """One picture for every dataset: only what was measured, or the same picture with the formula drawn on it."""
    figure, axes = plt.subplots(2, 3, figsize=(WIDTH * 1.35, 5.4 if not with_the_formula else 5.8))
    handles = handles_of_the_measurements()
    for axis, dataset in zip(axes.flat, DATASETS):
        panel = panel_of(results, dataset, 1, 1, MEASURED_WIDTH)
        draw_the_measurements(axis, results, panel, 4.5)
        axis.set_title(titled(dataset), fontsize=11)
        if with_the_formula:
            draw_the_functions(axis, results, panel, with_026=False)
            axis.set_title(f"{titled(dataset)}\nformula {number(panel['chosen']['new'])}, measured best {number(best_measured_difference(results, panel))}", fontsize=10)
    if with_the_formula:
        handles += [*handles_of_the_functions(), handle_of_a_dashed_line(MEASURED_BEST_COLOR, "best d, from the dots")]
    axes.flat[-1].axis("off")
    axes.flat[-1].legend(handles=handles, loc="center", fontsize=11 if not with_the_formula else 10)
    figure.supxlabel("difference d", fontsize=10)
    figure.supylabel("% of the loss before", fontsize=10)
    figure.tight_layout()
    save_chart(figure, "045-the-formula-on-the-measurements.png" if with_the_formula else "045-learning-and-forgetting-measured.png")


def chart_of_the_two_functions(results: dict) -> None:
    """One row for every dataset, one column for every layer of SHOWN_LAYERS."""
    figure, axes = plt.subplots(len(DATASETS), len(SHOWN_LAYERS), figsize=(WIDTH * 1.5, 11.5))
    for row, dataset in zip(axes, DATASETS):
        for axis, (depth, layer) in zip(row, SHOWN_LAYERS):
            panel = panel_of(results, dataset, depth, layer, SHOWN_WIDTH)
            draw_the_measurements(axis, results, panel, 3.6)
            draw_the_functions(axis, results, panel, with_026=True)
            axis.set_title(titled(dataset) + (", 1 hidden layer" if depth == 1 else f", layer {layer} of {depth}"), fontsize=9.5)
    figure.legend(handles=[*handles_of_the_measurements(), *handles_of_the_functions(), handle_of_a_dashed_line(BEFORE_COLOR, "best d, Experiment 026")], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.045), fontsize=10)
    figure.supxlabel("difference d", fontsize=10)
    figure.supylabel("% of the loss before", fontsize=10)
    figure.tight_layout()
    save_chart(figure, "045-learning-and-forgetting-with-the-functions.png")


def chart_of_the_comparison(results: dict) -> None:
    """For every way to choose d: what is learned, the part of it that the forgetting takes away, and what is left."""
    rules = results["sets_run"]["rules"]
    rows = (("new", "New formula:\nL02 with F10"), ("l01f08", "L01 with F08"), ("026", "Experiment 026"), ("fixed", f"Always d = {FIXED}"), ("022", "Experiment 022\n(needs examples)"))
    figure, axis = plt.subplots(figsize=(WIDTH * 1.1, 3.9))
    for row, (name, _) in enumerate(rows):
        net, learning = rules[name]["net"], rules[name]["learning"]
        axis.barh(row, net, height=0.6, color=LEARNING_COLOR, label="net gain: what is left" if row == 0 else None)
        axis.barh(row, learning - net, left=net, height=0.6, color=FORGETTING_COLOR, alpha=0.45, label="taken away by the forgetting" if row == 0 else None)
        axis.text(net - 0.015, row, f"{net:.2f}%", va="center", ha="right", color="white", fontweight="bold")
    axis.axvline(0, color=INK, lw=2)
    axis.set_yticks(range(len(rows)), [label for _, label in rows])
    axis.set(ylim=(len(rows) - 0.5, -0.6), xlim=(0, 1.2), xlabel="% of the loss before (0 = the same network without new neurons)")
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.grid(False, axis="y")
    axis.legend(loc="upper center", bbox_to_anchor=(0.45, 1.17), ncol=2)
    save_chart(figure, "045-is-the-new-formula-better.png")


def chart_of_the_moments(results: dict) -> None:
    run = results["sets_run"]
    differences, moments = np.array(run["differences"]), run["learning_at_the_moments"]
    figure, axis = plt.subplots(figsize=(WIDTH, 3.6))
    axis.axhline(0, color=INK, lw=1.6)
    axis.text(0.0105, 0.07, "no new neurons", color=INK, va="bottom", fontsize=9)
    for (moment, label), color in zip(MOMENTS_SHOWN.items(), ("#a9c8f0", "#6ba1e4", "#1c5cab")):
        best = int(np.argmax(moments[moment]))
        axis.plot(differences, moments[moment], "-", lw=2, color=color, label=label)
        axis.plot(differences[best], moments[moment][best], "o", ms=9, color=color)
    axis.axvline(run["difference_of_the_new_formula"], color=NEW_COLOR, lw=2)
    axis.text(run["difference_of_the_new_formula"] * 0.95, -2.9, "new formula", color=NEW_COLOR, ha="right", va="bottom")
    axis.set_xscale("log")
    axis.set_xticks([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1], ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5", "1"])
    axis.minorticks_off()
    axis.set(xlim=(0.01, 1.05), ylim=(-3, 1.9), xlabel="difference d", ylabel="learning in % of the loss before")
    axis.legend(loc="upper left", bbox_to_anchor=(0, 1.16), ncol=3)
    save_chart(figure, "045-learning-while-the-network-trains-on.png")


def chart_of_the_ways(results: dict) -> None:
    """Left: learning. Right: forgetting. One row for every way to add neurons."""
    ways = results["ways"]["ways"]
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH * 1.35, 3.9), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]})
    for axis, grade, color, limits in zip(axes, ("learning", "forgetting"), (LEARNING_COLOR, FORGETTING_COLOR), ((-2.2, 3.6), (0, 0.6))):
        for row, name in enumerate(WAYS):
            value = ways[name][grade]
            shown = min(max(value, limits[0]), limits[1])
            axis.barh(row, shown, height=0.62, color=color, alpha=1 if name in ("ours", "random_without_output") else 0.5)
            cut = "" if shown == value else "  (bar is cut)"
            inside = shown != value
            axis.text(limits[0] + 0.05 if inside and value < 0 else 0.02 * limits[1] if inside else max(shown, 0) + 0.02 * (limits[1] - limits[0]), row, f"{number(value, 0 if abs(value) > 20 else 2)}%{cut}",
                      va="center", ha="left", color=INK, fontsize=9)
        axis.axvline(0, color=INK, lw=2)
        axis.set_xlim(*limits)
        axis.grid(False, axis="y")
        axis.tick_params(axis="y", length=0, labelcolor=INK)
    axes[0].set_yticks(range(len(WAYS)), WAYS.values())
    axes[0].set_ylim(len(WAYS) - 0.5, -0.6)
    axes[0].set_title("Learning (more is better)", fontsize=11)
    axes[1].set_title("Forgetting (less is better)", fontsize=11)
    axes[0].set_xlabel("% of the loss before (0 = no new neurons)")
    axes[1].set_xlabel("% of the loss before")
    figure.tight_layout()
    save_chart(figure, "045-other-ways-to-add-neurons.png")


def table_of_the_ways(results: dict) -> str:
    run = results["ways"]
    lines = [f"| Way to add neurons | {' | '.join(titled(name) for name in DATASETS if name in run['datasets'])} | **Learning, mean** | Forgetting | Time to calculate |", "| --- |" + " --- |" * (len(run["datasets"]) + 3)]
    for name, label in WAYS.items():
        way = run["ways"][name]
        by_dataset = " | ".join(number(way["learning_by_dataset"][one]) for one in DATASETS if one in run["datasets"])
        lines.append(f"| {label} | {by_dataset} | **{number(way['learning'])}** | {number(way['forgetting'], 0 if way['forgetting'] > 20 else 2)} | {duration(way['milliseconds'])} |")
    return "\n".join(lines)


def table_of_the_older_networks(results: dict) -> str:
    """Differences between two formulas, so it does not matter what the learning is counted from."""
    lines = ["| The new formula gains more than | One hidden layer ([[older_small]] kinds) | Deeper ([[older_deeper]] kinds) |", "| --- | --- | --- |"]
    for name, label in (("l01f08", "L01 with F08, new D"), ("026", "Experiment 026"), ("fixed", f"always d = {FIXED}"), ("022", "Experiment 022 (needs examples)")):
        cells = [f"{signed(middle)} ({signed(low)} to {signed(high)})" for middle, low, high in (results["older"][kind]["leads"][name] for kind in ("small", "deeper"))]
        lines.append(f"| {label} | {' | '.join(cells)} |")
    return "\n".join(lines).replace("[[older_small]]", str(results["older"]["small"]["layers"])).replace("[[older_deeper]]", str(results["older"]["deeper"]["layers"]))


def signed(value: float, digits: int = 2) -> str:
    return ("+" if round(value, digits) > 0 else "") + number(value, digits)


def first_layers(results: dict) -> list[dict]:
    return sorted((one for one in results["numbers_run"]["layers"] if one["depth"] == 1), key=neurons_of)


def neurons_of(layer: dict) -> int:
    return layer["neurons"]


def chart_of_the_numbers(results: dict) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH * 1.15, 3.4), sharey=True)
    shades = ("#a9c8f0", "#6ba1e4", "#2a78d6", "#123f78")
    for axis, name, title in zip(axes, ("learning_after_a_tenth", "learning_at_the_end"), ("after a tenth of the further training", "at its end")):
        axis.axhline(0, color=INK, lw=1.6)
        for layer, color in zip(first_layers(results), shades):
            axis.plot(np.array(layer["new"]) / layer["neurons"], layer[name], "-o", ms=4.5, lw=1.8, color=color, label=f"{layer['neurons']} neurons")
        axis.set_xscale("log", base=2)
        axis.set_xticks([0.0625, 0.25, 1, 4], ["1/16", "1/4", "1", "4"])
        axis.set(xlabel="new neurons for every old one, n / N", ylim=(-30, 18))
        axis.set_title(title, fontsize=10)
    axes[0].set_ylabel("learning in % of the loss before")
    axes[0].text(0.035, -1.2, "no new neurons", color=INK, va="top", fontsize=9)
    axes[0].legend(loc="lower left")
    figure.tight_layout()
    save_chart(figure, "045-learning-by-the-number-of-new-neurons.png")


# ---------------------------------------------------------------- the text

def number(value: float, digits: int = 2) -> str:
    text = f"{value:.{digits}f}"
    return text.replace("-", "\u2212") if float(text) else text.replace("-", "")


def example_panel(results: dict) -> dict:
    return panel_of(results, "cifar10", 4, 3, SHOWN_WIDTH)


def example_difference(results: dict) -> float:
    panel = example_panel(results)
    return formula_of_this_report(Known(SHOWN_WIDTH, SHOWN_WIDTH, 10, panel["loss"], panel["change"], panel["change_through"], panel["size_of_the_last_weights"], panel["rank_out"]))


def examples_of_the_formula(results: dict) -> dict[str, dict]:
    """The five layers of the picture with the measurements: what the formula chooses, and what this difference really brings."""
    found = {}
    for dataset in DATASETS:
        panel = panel_of(results, dataset, 1, 1, MEASURED_WIDTH)
        best = best_measured_difference(results, panel)
        (learning, forgetting), (best_learning, best_forgetting) = (at_the_difference(results, panel, one) for one in (panel["chosen"]["new"], best))
        found[dataset] = {"chosen": panel["chosen"]["new"], "best": best, "learning": learning, "forgetting": forgetting, "net": learning - forgetting, "best_net": best_learning - best_forgetting}
    return found


def table_of_the_examples(results: dict) -> str:
    lines = ["| Dataset | d of the formula | Learning there | Forgetting there | Net gain | Best d, from the dots | Net gain there |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for dataset, one in examples_of_the_formula(results).items():
        lines.append(f"| {titled(dataset)} | {number(one['chosen'])} | {number(one['learning'])} | {number(one['forgetting'])} | **{number(one['net'])}** | {number(one['best'])} | {number(one['best_net'])} |")
    return "\n".join(lines)


def part_of_the_best(one: dict) -> float:
    return 100 * one["net"] / one["best_net"]


def table_of_the_functions(results: dict) -> str:
    functions = results["sets_run"]["functions"]
    lines = ["| Dataset | Activation | Exponent of the forgetting | Number in place of 150 |", "| --- | --- | --- | --- |"]
    for name, title in DATASETS.items():
        lines.append(f"| {title[0].upper() + title[1:]} | {ACTIVATION_NAMES[ACTIVATION[name]]} | {number(functions['exponent'][name])} | {number(functions['in_place_of_150'][name], 0)} |")
    return "\n".join(lines)


def table_of_the_heights(results: dict) -> str:
    lines = ["| Dataset | Really forgotten | Old calculation | Difference | New calculation | Difference |", "| --- | --- | --- | --- | --- | --- |"]
    for dataset in DATASETS:
        real, old, new = (forgetting_shown(results, name, dataset) for name in ("measured", "old_d", "new"))
        lines.append(f"| {titled(dataset)} | {number(real, 4)} | {number(old, 4)} | {signed(old - real, 4)} | {number(new, 4)} | {signed(new - real, 4)} |")
    return "\n".join(lines)


def table_of_the_formulas(results: dict, letter: str) -> str:
    run = results["sets_run"]
    nets = net_of_the_pairs(results).mean(1 if letter == "L" else 0)
    lines = ["| Name | Formula | What is in it | Mean net gain | Times off |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {name} | `{run['formulas'][name]}` | {WHAT_IS_IN_IT[name]} | {number(nets[int(name[1:]) - 1])} | {number(run['functions']['times_off'][name], 1)} |" for name in sorted(run["formulas"]) if name.startswith(letter)]
    return "\n".join(lines)


def best_differences_at_the_moments(results: dict) -> list[float]:
    run = results["sets_run"]
    return [run["differences"][int(np.argmax(run["learning_at_the_moments"][moment]))] for moment in MOMENTS_SHOWN]


def shown_panels(results: dict) -> list[dict]:
    return [panel_of(results, dataset, depth, layer, SHOWN_WIDTH) for dataset in DATASETS for depth, layer in SHOWN_LAYERS]


def learning_at_the_chosen(results: dict, panel: dict) -> float:
    return float(np.interp(panel["chosen"]["new"], results["sets_run"]["differences"], panel["learning"]))


def duration(milliseconds: float) -> str:
    if milliseconds >= 1000:
        return f"{milliseconds / 1000:.1f} s"
    return f"{milliseconds:.0f} ms" if milliseconds >= 10 else f"{milliseconds:.1f} ms"


def table_of_the_times(results: dict) -> str:
    lines = ["| Neurons in the layer | New formula, from the weights | Experiment 022, 100 examples |", "| --- | --- | --- |"]
    return "\n".join(lines + [f"| {one['width']:,} | {duration(one['calculated'])} | {duration(one['examples'])} |" for one in results["times"]])


def times_slower(one: dict) -> float:
    return one["calculated"] / one["examples"]


def facts(results: dict) -> dict[str, str]:
    run, older, numbers = results["sets_run"], results["older"], results["numbers_run"]
    rules, leads, off, nets = run["rules"], run["leads"], run["heights"]["times_off"], net_of_the_pairs(results)
    columns, by_width = nets.mean(0), {layer["neurons"]: layer for layer in first_layers(results)}
    last = {layer: panel_of(results, "cifar10", 4, layer, SHOWN_WIDTH)["chosen"] for layer in (3, 4)}
    example, cell, ours = example_panel(results), run["example_of_a_cell"], set_named(results, "L02", "F10")
    learned, forgotten_there = 100 * (cell["loss_without"] - cell["loss_with"]) / cell["loss_before"], 100 * cell["change_of_the_answers"] ** 2 / cell["loss_before"]
    found = {
        "cases": f"{run['cases']:,}", "fixed": f"{FIXED:g}", "big_fixed": f"{BIG_FIXED:g}", "groups": str(run["groups"]),
        "net_new": number(rules["new"]["net"]), "net_026": number(rules["026"]["net"]), "net_fixed": number(rules["fixed"]["net"]), "net_022": number(rules["022"]["net"]),
        "net_l01f08": number(rules["l01f08"]["net"]), "net_old_d": number(rules["old_d"]["net"]), "ours_cell": number(nets[1, 9]), "l01f08_net": number(nets[0, 7]), "read_ours": number(run["read_along"]["ours"]),
        "f08_mean": number(columns[7]), "f10_mean": number(columns[9]), "f10_low": number(nets[:, 9].min()), "f10_high": number(nets[:, 9].max()),
        "row_l01": number(nets[0].mean()), "row_l02": number(nets[1].mean()), "bad_l01": number(nets[0, 2]), "bad_l02": number(nets[1, 2]),
        "cell_loss": number(cell["loss"], 3), "cell_change": number(cell["change"]), "cell_size": number(cell["size"], 3), "cell_rank": number(cell["rank"], 3), "cell_L": number(cell["L"], 4), "cell_F": number(cell["F"], 3),
        "cell_d": number(cell["d"]), "cell_without": number(cell["loss_without"], 3), "cell_with": number(cell["loss_with"], 3), "cell_learning": number(learned), "cell_forgetting": number(forgotten_there),
        "cell_answers": number(100 * cell["change_of_the_answers"], 1), "cell_net": number(learned - forgotten_there), "cell_group": number(run["example_group"]), "cell_dataset": number(ours["net_by_dataset"]["cifar10"]),
        "table_of_the_heights": table_of_the_heights(results), 
        "d3_026": number(last[3]["026"]), "d4_026": number(last[4]["026"]), "d3_new": number(last[3]["new"]), "d4_new": number(last[4]["new"]),
        "older_layers": str(older["small"]["layers"] + older["deeper"]["layers"]), "older_deeper": str(older["deeper"]["layers"] + older["left_out"]), "older_left_out": str(older["left_out"]),
        "table_of_the_older_networks": table_of_the_older_networks(results), "older_best_fixed": number(older["deeper"]["best_fixed"]),
        "behind_022": number(-leads["022"][0]), "behind_022_low": number(-leads["022"][2]), "behind_022_high": number(-leads["022"][1]), 
        "cifar10_old_d": number(rules["old_d"]["net_by_dataset"]["cifar10"]), "text_d": number(rules["new"]["difference_by_dataset"]["text"]),
        "rise_big": number(rules["big_fixed"]["rise"], 1), 
        "extra_learning": number(rules["big_fixed"]["learning"] - rules["new"]["learning"]),
        "numbers_done": str(numbers["networks"]), "numbers_planned": str(numbers["planned"]), "n32_lowest": number(min(by_width[32]["learning_at_the_end"]), 0), "n16_lowest": number(min(by_width[16]["learning_at_the_end"]), 0),
        "n4_best": number(max(by_width[4]["learning_at_the_end"]), 0), "n32_doubled": number(-by_width[32]["learning_at_the_end"][by_width[32]["new"].index(32)], 0), "n32_unchanged": number(by_width[32]["rise_without_new_neurons"], 0),
        "later_best": number(max(max(layer["learning_at_the_end"]) for layer in numbers["layers"] if layer["layer"] > 1), 0),
        
        
        "example_loss": number(example["loss"]), "example_old": number(example["change"], 1), "example_new": number(example["change_through"], 1), "example_size": number(example["size_of_the_last_weights"], 2),
        "example_rank": number(example["rank_out"], 2), "example_d": number(example_difference(results))}
    for dataset in DATASETS:
        found |= {f"{dataset}_{name}": number(rules[name]["net_by_dataset"][dataset]) for name in ("new", "l01f08", "026", "fixed", "022")} | {f"cases_{dataset}": str(run["cases_by_dataset"][dataset])}
    for name, (middle, low, high) in {"026": leads["026"], "fixed": leads["fixed"], "old_d": leads["old_d"], "prev": run["our_pair_over_the_previous_choice"]}.items():
        found |= {f"lead_{name}": number(middle), f"lead_{name}_low": number(low), f"lead_{name}_high": number(high)}
    middle, low, high = leads["l01f08"]
    found |= {"behind_l01f08": number(-middle), "behind_l01f08_low": number(-high), "behind_l01f08_high": number(-low)}
    found["off_new_1"] = number(off["new"]["1"], 1)
    functions, moments = run["functions"], best_differences_at_the_moments(results)
    learning_off = [value for name, value in functions["times_off"].items() if name.startswith("L")]
    found |= {"table_of_the_functions": table_of_the_functions(results), "table_of_learning_formulas": table_of_the_formulas(results, "L"), "table_of_forgetting_formulas": table_of_the_formulas(results, "F"),
              "learning_off_low": number(min(learning_off), 1), "learning_off_high": number(max(learning_off), 1), "constant_low": number(min(functions["in_place_of_150"].values()), 0),
              "constant_high": number(max(functions["in_place_of_150"].values()), 0), "panels": str(len(shown_panels(results))), "panels_below": str(sum(learning_at_the_chosen(results, panel) < 0 for panel in shown_panels(results))),
              "panels_always_below": str(sum(max(panel["learning"]) < 0 for panel in shown_panels(results))), "groups_that_do_not_fit": str(run["groups"] - functions["groups_that_fit"]),
              "moment_1": f"{moments[0]:g}", "moment_2": f"{moments[1]:g}", }
    ways = results["ways"]["ways"]
    zero = ways["random_without_output"]
    found |= {"table_of_the_ways": table_of_the_ways(results), "ways_networks": str(results["ways"]["networks"]), "zero_learning": number(zero["learning"]), 
              "zero_lead": number(zero["lead"]["learning"][0]), "zero_lead_low": number(zero["lead"]["learning"][1]), "zero_lead_high": number(zero["lead"]["learning"][2]), "zero_better": number(zero["better_than_ours"], 0),
              "zero_8": number(zero["learning_by_width"]["8"]), "zero_32": number(zero["learning_by_width"]["32"]), "ours_8": number(ways["ours"]["learning_by_width"]["8"]), "ours_32": number(ways["ours"]["learning_by_width"]["32"]),
              "best_copies": number(results["ways"]["copies_with_the_best_difference"]), }
    payoff, slower = run["payoff"], list(map(times_slower, results["times"]))
    found |= {"table_of_the_times": table_of_the_times(results), "slower_low": number(math.floor(min(slower) / 10) * 10, 0), "slower_high": number(math.ceil(max(slower) / 10) * 10, 0),
              
              "pays_all": number(payoff["all"]["pays"], 0), "pays_8": number(payoff["8"]["pays"], 0), "pays_32": number(payoff["32"]["pays"], 0), "payoff_8": number(payoff["8"]["net"]), "payoff_32": number(payoff["32"]["net"]),
              }
    return found


def check_claims(results: dict) -> None:
    """Every claim of the text that is not a number."""
    run, older, numbers = results["sets_run"], results["older"], results["numbers_run"]
    rules, leads, nets, off = run["rules"], run["leads"], net_of_the_pairs(results), run["heights"]["times_off"]
    assert np.argmax(nets) == 19 and nets.mean(1).argmax() == 1 and nets.mean(0).argmax() == 7, "'L02 with F10 has the highest value, L02 the highest row, F08 the highest column'"
    assert nets[0, 2] < 0 < nets[1, 2], "'with F03 L02 repairs a part of the mistake'"
    assert run["our_pair_over_the_previous_choice"][1] < 0 < run["our_pair_over_the_previous_choice"][0], "'its lead over L01 with F08 can be chance'"
    assert leads["l01f08"][2] < 0 and older["deeper"]["leads"]["l01f08"][2] < 0, "'with the new D, L01 with F08 is ahead, not by chance, also on the older deeper networks'"
    assert leads["026"][1] > 0 and leads["fixed"][1] < 0 < leads["fixed"][0] and leads["old_d"][1] < 0 < leads["old_d"][0], "'clearly better than 026; the leads over a fixed d and over the old D can be chance'"
    assert run["differences"][int(np.argmax(run["fixed_net"]))] == FIXED and run["differences"][int(np.argmax(run["fixed_learning"]))] == BIG_FIXED, "the two fixed differences are the best ones"
    assert leads["022"][2] < 0, "'with examples it is still better'"
    assert abs(rules["new"]["net_by_dataset"]["cifar10"] - rules["fixed"]["net_by_dataset"]["cifar10"]) < 0.03, "'on CIFAR-10 the two are equal'"
    assert all(rules[name]["net_by_dataset"]["fashion_mnist"] < 0 for name in ("new", "026", "fixed", "022")), "'on Fashion-MNIST adding neurons does not pay with any of them'"
    assert rules["new"]["net_by_dataset"]["text"] < 0 < rules["026"]["net_by_dataset"]["text"] and rules["new"]["difference_by_dataset"]["text"] == max(rules["new"]["difference_by_dataset"].values()), "'on text below 0, its d is the biggest there'"
    assert rules["new"]["net_by_dataset"]["cifar10"] - rules["old_d"]["net_by_dataset"]["cifar10"] > 0.1, "'the new D helps on CIFAR-10'"
    assert older["small"]["leads"]["022"][1] < 0 < older["small"]["leads"]["022"][2] and older["deeper"]["leads"]["022"][1] < 0 < older["deeper"]["leads"]["022"][2], "'no clear difference to 022 on the older networks'"
    assert all(older[kind]["leads"]["026"][1] < 0 < older[kind]["leads"]["026"][2] for kind in ("small", "deeper")) and older["deeper"]["leads"]["fixed"][1] > 0, "'as good as 026 there, much better than a fixed d'"
    assert off["new"]["1"] == off["old_d"]["1"] > off["026"]["1"] and off["new"]["deep" if False else "behind the first of four"] < off["old_d"]["behind the first of four"], "Table 7"
    misses = {name: {dataset: forgetting_shown(results, name, dataset) - forgetting_shown(results, "measured", dataset) for dataset in DATASETS} for name in ("old_d", "new")}
    assert all(abs(misses["new"][name]) < abs(misses["old_d"][name]) and misses["new"][name] < 0 for name in ("mnist", "fashion_mnist", "cifar10")), "'pictures: closer, but still too low'"
    assert misses["old_d"]["text"] > 0 > misses["new"]["text"] and misses["old_d"]["made_up"] < 0 and all(value < 0 for value in misses["new"].values()), "'text: old too much; the new one says too little on every dataset'"
    assert all(panel["chosen"]["026"] > 1.5 * panel["chosen"]["new"] for panel in run["panels"] if (panel["dataset"], panel["width"]) == ("cifar10", SHOWN_WIDTH) and panel["layer"] > 2), "'it repairs the last two layers'"
    assert abs(example_difference(results) - example_panel(results)["chosen"]["new"]) < 0.005, "the example is the layer of Figure 5"
    assert {layer["seed"] for layer in numbers["layers"]} == {0}, "'all with the same seed'"
    for layer in first_layers(results):
        assert layer["learning_after_a_tenth"][layer["new"].index(layer["neurons"])] > 0 and min(layer["learning_after_a_tenth"]) > 0, "'still look good in all four networks'"
    below = [panel["dataset"] for panel in shown_panels(results) if max(panel["learning"]) < 0]
    assert below.count("text") == 3, "'among them all three layers of text'"
    ways = results["ways"]["ways"]
    assert all(learning_at_the_chosen(results, panel_of(results, dataset, 1, 1, MEASURED_WIDTH)) > 0 for dataset in DATASETS), "'the small layers of Figure 2 gain on every dataset'"
    assert all(ways[name]["lead"]["learning"][1] < 0 < ways[name]["lead"]["learning"][2] for name in ("gradmax", "opposite_pairs")), "'GradMax and opposite pairs learn about as much as our copies'"
    ways, best_copies = results["ways"]["ways"], results["ways"]["copies_with_the_best_difference"]
    zero = ways["random_without_output"]
    assert zero["learning"] == max(way["learning"] for way in ways.values()) and zero["learning"] > best_copies, "'learns the most, more than copies with the best difference'"
    assert all(zero["learning_by_dataset"][name] == max(way["learning_by_dataset"][name] for way in ways.values()) for name in results["ways"]["datasets"]), "'on every dataset'"
    assert zero["forgetting"] < 1e-9 and zero["lead"]["learning"][1] > 0, "'forgets nothing', and the lead is not chance"
    assert all(ways[name]["lead"]["learning"][2] < 0 for name in ("net2net", "net2net_with_noise", "random")), "'Net2Net learns less than ours'"
    payoff = run["payoff"]
    assert payoff["8"]["net"] > 1 > 0.1 > abs(payoff["32"]["net"]) and payoff["8"]["pays"] > 70 > 50 > payoff["32"]["pays"], "'it pays in small layers, in wide ones on average not'"
    assert all(value > 0 for value in payoff["8"]["net_by_dataset"].values()), "'on every dataset'"
    assert min(map(times_slower, results["times"])) > 10, "'much slower than running examples'"
    exponents, moments = run["functions"]["exponent"], best_differences_at_the_moments(results)
    assert all((2.9 < exponents[name] < 3.1) if ACTIVATION[name] == "relu" else (3.7 < exponents[name] < 4) for name in DATASETS), "'about 3 for ReLU, almost 4 for tanh and GELU'"
    assert moments[0] < moments[1] < moments[2] == BIG_FIXED, "'the best difference for the learning alone grows'"
    rises = [name for name in DATASETS if run["learning_by_the_number"][name] == sorted(run["learning_by_the_number"][name])]
    assert rises == [name for name in DATASETS if name != "fashion_mnist"], "'on four of the five datasets'"
    small = first_layers(results)[0]
    assert small["neurons"] == 4 and small["new"][int(np.argmax(small["learning_at_the_end"]))] == 16, "'with 4 neurons, 16 new ones'"


def filled(text: str, values: dict[str, str]) -> str:
    unused = [name for name in values if f"[[{name}]]" not in text]
    assert not unused, f"the text does not use {unused}"
    for name, value in values.items():
        text = text.replace(f"[[{name}]]", value)
    assert "[[" not in text, text[text.index("[["):][:60]
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collect", action="store_true", help="read the result files again and rewrite the snapshot")
    if parser.parse_args().collect:
        collect()
    results = read_json(SNAPSHOT)
    check_claims(results)
    chart_of_the_sets(results)
    chart_of_the_heights(results)
    chart_of_the_gain(results)
    chart_of_the_measurements(results, with_the_formula=False)
    chart_of_the_measurements(results, with_the_formula=True)
    chart_of_the_two_functions(results)
    chart_of_the_comparison(results)
    chart_of_the_moments(results)
    chart_of_the_numbers(results)
    chart_of_the_ways(results)
    REPORT.write_text(filled(TEXT.read_text(encoding="utf-8"), facts(results)), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
