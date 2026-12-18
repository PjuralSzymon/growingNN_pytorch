"""Build the Experiment 023 report: one rule for learning and forgetting when neurons are added to a layer.

The report puts the results of three scripts together, and trains nothing itself:

    exp024_1  the long training of a layer of 4 neurons: every difference ends at the same learning, a smaller one later
    exp024_2  35 layers of 2 to 96 neurons that get 0.25 to 4 times as many new neurons, with 42 differences
    exp024_3  the forgetting calculated from the weights of a layer against the measured one

One thing is fitted here: the three letters of the learning formula (G, W and d0) of every layer, to all differences up
to half of its LFI and all moments of its training at once. A run that is still going is shown as partial.

    python documentation/website/scripts/generate_experiment_023_report.py
"""

from __future__ import annotations

import json
from operator import attrgetter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-023-rule-for-learning-and-forgetting.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-023-rule-for-learning-and-forgetting.json"
LONG_RUNS = ROOT / "experiments/output/exp024_1_neuron_difference"
LAYER_RUNS = ROOT / "experiments/output/exp024_2_layer_size_and_growth"
WEIGHT_RUNS = ROOT / "experiments/output/exp024_3_forgetting_from_weights"
SCRIPTS = ["experiments/exp024_1_neuron_difference.py", "experiments/exp024_2_layer_size_and_growth.py",
           "experiments/exp024_3_forgetting_from_weights.py"]
COPY_CHART = "023-copying-a-neuron.png"
LONG_CHART = "023-long-training.png"
SIZE_INTERSECTION_CHART = "023-lfi-and-layer-size.png"
FORGETTING_CHART = "023-forgetting.png"
LEARNING_CHART = "023-learning.png"
ADDED_INTERSECTION_CHART = "023-lfi-and-added-neurons.png"
ADDED_RISE_CHART = "023-learning-and-forgetting-and-added-neurons.png"
ADDED_CHART = "023-added-neurons.png"
SIZE_RISE_CHART = "023-learning-and-forgetting-and-layer-size.png"
BOTH_CHART = "023-learning-and-forgetting.png"
FOUR_STEPS_CHART = "023-four-steps.png"
CROSSING_CHART = "023-loss-jump-and-learning.png"

TASKS = {"synthetic": "Made-up data", "images": "Images, Adam", "images_sgd": "Images, SGD", "language": "Text"}
ACTIVATIONS = {"synthetic": "tanh", "images": "ReLU", "images_sgd": "ReLU", "language": "GELU"}
POWERS = {"tanh": 4, "GELU": 4, "ReLU": 3}
SMOOTH_TASKS = ("synthetic", "language")  # where one waiting describes the layer
MAIN_LAYER = "8x2"  # 8 neurons that get 8 more: in the middle of all sizes and all numbers of added neurons
EXAMPLE_TASK, EXAMPLE_LAYERS = "language", ("8x1.5", "8x2")  # the example of how to use the rule
EXAMPLE = 0.1  # the difference marked in Figures 8 and 10
FITTED_PART_OF_INTERSECTION = 0.5  # the learning formula is fitted to the differences up to this part of the LFI
SMALL_GAPS = (0.001, 0.05)  # where the power of the forgetting is measured
STARTS = ((0.1, 100, 1.0), (0.01, 300, 1.0), (1.0, 50, 0.5), (0.1, 1000, 1.0), (0.05, 600, 0.5), (0.2, 60, 0.3))  # G, W, d0
TABLE_SIZES = (4, 8, 16, 32, 64)
ACCEPTED_FORGETTING = (0.05, 0.1, 0.2, 0.5)  # as a part of the forgetting at the LFI
SMALLEST_CROSSING = 0.01  # below it the loss jump and the learning are both too close to 0 to compare
TRIAL_GAP = 0.05  # a small difference to measure c with
STEADY_SIZES = ("4x2", "6x2", "8x2", "12x2", "16x2", "24x2", "32x2")  # made-up data: where k is about the same
FEWER_NEURONS, MOST_NEURONS = ("8x1.25", "8x1.5", "8x1.75"), "8x5"  # added to the layer of 8
HALF_AS_MANY = ("4x1.5", "8x1.5", "16x1.5", "32x1.5", "64x1.5")
LONG_USUAL = (1e-6, 0.57)  # the differences of the long training that end at the same place
TINY, WITHOUT_INTERSECTION = 0.001, 0.2  # a difference that already learns with ReLU; the one to start with when the LFI is not known

# Same palette as the other reports (checked with the dataviz validator); the numbers are also in tables.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6a4ce2")
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
LEARNING_COLOR, FORGETTING_COLOR, FORMULA_COLOR = SERIES[0], SERIES[1], INK
TASK_COLORS = dict(zip(TASKS, SERIES))
SHOWN_SIZES = {4: "#9cc4f2", 16: "#2a78d6", 64: "#0d366b"}
SIZE_ROWS = {f"{size} neurons": f"{size}x2" for size in SHOWN_SIZES}
ADDED_ROWS = {"4 neurons added": "8x1.5", "16 neurons added": "8x3", "32 neurons added": "8x5"}
LONG_GAPS = {0.0: (MUTED, "0 (exact copies)"), 1e-6: ("#9cc4f2", "0.000001"), 1e-4: ("#2a78d6", "0.0001"),
             1e-2: ("#0d366b", "0.01")}
# The made-up network of Figure 1: the inputs, and for every neuron its weights from the inputs and to the output.
EXAMPLE_INPUTS = {"x1": 1.0, "x2": 0.5}
EXAMPLE_NEURONS = {"n1": ((0.6, 0.4), 1.5), "n2": ((-0.1, 0.8), 2.0), "n3": ((0.3, 0.4), -1.0)}
COPIED_COLOR, COPY_COLOR = "#d03b3b", SERIES[2]
NEURON_FILLS = {COPIED_COLOR: "#fbe4e2", COPY_COLOR: "#dcf3ea", MUTED: "#f1f0ec"}
NEURON_RADIUS = 0.22
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "axes.grid": True, "axes.axisbelow": True, "font.size": 9, "legend.frameon": False,
})


# ---------------------------------------------------------------- reading results

def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def size_of(layer_name: str) -> int:
    return int(layer_name.split("x")[0])


def added_to(layer_name: str) -> int:
    """How many neurons the layer gets: "8x1.5" is 8 neurons that become 12."""
    size, factor = layer_name.split("x")
    return round(int(size) * float(factor)) - int(size)


def place_of(values, value: float) -> int:
    """The place of the measured value closest to *value*."""
    return int(np.abs(np.array(values) - value).argmin())


def learning_during_training(layer: dict) -> np.ndarray:
    """What the new neurons learn, for every saved moment and every difference: the learning above exact copies."""
    learning = np.array(layer["learning_during_training"])
    return learning - learning[:, :1]


def learning_of_new_neurons(layer: dict) -> np.ndarray:
    """At the end of the training, for every difference."""
    return learning_during_training(layer)[-1]


def place_of_intersection(layer: dict) -> int:
    """The place of the LFI, the difference with the most learning, among the measured differences."""
    return place_of(layer["gaps"], layer["letters"]["best_gap"])


def intersection_of(layer: dict) -> float:
    return float(layer["gaps"][place_of_intersection(layer)])


def shares_of_value_at_intersection(layer: dict) -> tuple[np.ndarray, np.ndarray]:
    """What the new neurons learn and the forgetting for every difference, both in % of their value at the LFI."""
    intersection, learned, forgotten = place_of_intersection(layer), learning_of_new_neurons(layer), np.array(layer["forgetting"])
    return 100 * learned / learned[intersection], 100 * forgotten / forgotten[intersection]


def forgetting_at(layer: dict, gap: float) -> float:
    """Between two measured differences the forgetting follows a power, so it is a straight line between the logarithms."""
    return float(np.exp(np.interp(np.log(gap), np.log(layer["gaps"][1:]), np.log(np.maximum(layer["forgetting"][1:], 1e-300)))))


def shares_at_gap(layer: dict, gap: float) -> tuple[float, float]:
    """Learning and forgetting at *gap*, in % of their value at the LFI."""
    learned, forgotten = learning_of_new_neurons(layer), np.array(layer["forgetting"])
    intersection = place_of_intersection(layer)
    return (100 * float(np.interp(gap, layer["gaps"], learned)) / learned[intersection],
            100 * forgetting_at(layer, gap) / forgotten[intersection])


def loss_right_after_adding(layer: dict, gap: float) -> float:
    """How much higher the loss is right after the neurons are added, as a part of the highest learning."""
    rise = -learning_during_training(layer)[0]
    return float(np.interp(gap, layer["gaps"], rise)) / learning_of_new_neurons(layer).max()


def loss_jump(layer: dict) -> np.ndarray:
    """How much higher the loss is right after the neurons are added, in the units of the loss, for every difference."""
    return -learning_during_training(layer)[0]


def crossing_of(layer: dict) -> float | None:
    """The difference where the loss jump right after adding gets as big as what the new neurons learn, on a straight
    line between the two measured differences around it. None when the jump stays smaller."""
    gaps, ahead = np.array(layer["gaps"]), learning_of_new_neurons(layer) - loss_jump(layer)
    crossed = np.flatnonzero((ahead <= 0) & (gaps > SMALLEST_CROSSING))
    if not len(crossed):
        return None
    after = crossed[0]
    return float(np.interp(0, [ahead[after], ahead[after - 1]], [gaps[after], gaps[after - 1]]))


def start_at_the_end(layer: dict, letters: dict) -> float:
    """The start s at the end of the training: it gets 10 times smaller every W steps."""
    return letters["d0"] * 10 ** (-layer["steps"][-1] / letters["W"])


def rise_to_intersection(layer: dict) -> tuple[np.ndarray, np.ndarray]:
    """The differences up to the LFI as a part of the LFI, and what the new neurons learn there as a part of the LFI value."""
    gaps, intersection, learned = np.array(layer["gaps"]), place_of_intersection(layer), learning_of_new_neurons(layer)
    return gaps[1:intersection + 1] / gaps[intersection], learned[1:intersection + 1] / learned[intersection]


def error_of_mirror(layer: dict, power: int) -> float:
    """The typical distance of (d / LFI)^(1 / power), the mirror image of the forgetting, from the measured learning."""
    part_of_intersection, learned = rise_to_intersection(layer)
    return float(np.sqrt(np.mean((learned - part_of_intersection ** (1 / power)) ** 2)))


def best_power_of_learning(layer: dict) -> float:
    """The power q for which (d / LFI)^q is closest to the measured learning."""
    part_of_intersection, learned = rise_to_intersection(layer)
    powers = np.linspace(0.02, 2.5, 497)
    return float(powers[np.argmin([np.mean((learned - part_of_intersection ** power) ** 2) for power in powers])])


def shares_for_accepted_forgetting(summary: dict, power: int, accepted: float) -> np.ndarray:
    """Learning and forgetting at the difference LFI x accepted^(1 / power), in % of their value at the LFI: one row for
    every layer."""
    return np.array([shares_at_gap(layer, accepted ** (1 / power) * intersection_of(layer)) for layer in summary["layers"].values()])


def forgetting_of_layer(layer: dict, power: int) -> float:
    """n x c of a layer as a part of its signal: the forgetting measured at a small difference, divided by d^p."""
    return forgetting_at(layer, TRIAL_GAP) / TRIAL_GAP**power


def intersection_from_formula(layer: dict, letters: dict, power: int, cost: float) -> float:
    """The LFI from the formula (g / (2.3 p k c))^(1/p); *cost* is k as a part of the loss before adding."""
    return (letters["G"] / (np.log(10) * power * cost * layer["loss_before"] * forgetting_of_layer(layer, power))) ** (1 / power)


def cost_of_forgetting(layer: dict, letters: dict, power: int) -> float:
    """k as a part of the loss before adding: the value for which the formula gives the measured LFI of this layer."""
    return intersection_from_formula(layer, letters, power, 1.0) ** power / intersection_of(layer) ** power


def formula_by_measured_intersection(summary: dict, letters: dict, power: int, names) -> list[float]:
    """The LFI from the formula with one k for all these layers (their middle one), as a part of the measured LFI."""
    layers = summary["layers"]
    cost = middle(cost_of_forgetting(layers[name], letters[name], power) for name in names)
    return [intersection_from_formula(layers[name], letters[name], power, cost) / intersection_of(layers[name]) for name in names]


def meeting_of_cost_and_learning(layer: dict, cost: float) -> float | None:
    """The first difference where k x forgetting gets as big as what the new neurons learn; None when it stays smaller."""
    gaps, learned = np.array(layer["gaps"]), learning_of_new_neurons(layer)
    ahead = learned - cost * layer["loss_before"] * np.array(layer["forgetting"])
    met = np.flatnonzero((ahead <= 0) & (gaps > SMALLEST_CROSSING))
    if not len(met):
        return None
    return float(np.interp(0, [ahead[met[0]], ahead[met[0] - 1]], [gaps[met[0]], gaps[met[0] - 1]]))


def span(values, form: str = ".0f") -> str:
    """"lowest to highest", or the one number when both print the same."""
    low, high = format(min(values), form), format(max(values), form)
    return low if low == high else f"{low} to {high}"


def plain(value: float, digits: int = 2) -> str:
    """Significant digits without an exponent: 0.000046."""
    return np.format_float_positional(value, precision=digits, fractional=False, trim="-")


def middle(values) -> float:
    return float(np.median(list(values)))


# ---------------------------------------------------------------- the two formulas

def learning_formula(letters: dict, gaps: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """What the new neurons learn for every moment (rows) and difference (columns):
    G / 2 log10(1 + (D / d0)^2), where D = d 10^(t / W) is the grown difference. G is n g."""
    ratio = np.log(np.maximum(gaps, 1e-300))[None, :] + np.log(10) * np.asarray(steps, float)[:, None] / letters["W"] - np.log(letters["d0"])
    return letters["G"] / 2 * np.logaddexp(0, 2 * ratio) / np.log(10)


def distances_from_measured(logarithms: np.ndarray, gaps: np.ndarray, steps: np.ndarray, measured: np.ndarray) -> np.ndarray:
    """Of the formula with these letters, as a part of the highest measured learning."""
    letters = dict(zip(("G", "W", "d0"), np.exp(logarithms)))
    return ((learning_formula(letters, gaps, steps) - measured) / measured.max()).ravel()


def fitted_up_to(layer: dict) -> float:
    return FITTED_PART_OF_INTERSECTION * intersection_of(layer)


def fitted_letters(layer: dict) -> dict:
    """G, W and d0 of one layer, and the typical distance of the formula from the measured means as a part of the
    highest of them. The best of several starts."""
    gaps, steps = np.array(layer["gaps"]), np.array(layer["steps"], float)
    used = (gaps > 0) & (gaps <= fitted_up_to(layer) + 1e-9)
    measured = learning_during_training(layer)[1:, used]
    fits = [least_squares(distances_from_measured, np.log(start), args=(gaps[used], steps[1:], measured)) for start in STARTS]
    best = min(fits, key=attrgetter("cost"))
    return dict(zip(("G", "W", "d0"), map(float, np.exp(best.x)))) | {"error": float(np.sqrt(np.mean(best.fun**2)))}


def formula_at_the_end(layer: dict, letters: dict, gap: float) -> float:
    return float(learning_formula(letters, np.array([gap]), np.array(layer["steps"][-1:]))[0, 0])


def power_for_small_gaps(layer: dict) -> float:
    """How fast the measured forgetting grows for small differences: the slope between the logarithms."""
    gaps = np.array(layer["gaps"])
    small = (gaps >= SMALL_GAPS[0]) & (gaps <= SMALL_GAPS[1])
    return float(np.polyfit(np.log(gaps[small]), np.log(np.array(layer["forgetting"])[small]), 1)[0])


def forgetting_with_copies(copies: int, activation: str, weights: dict) -> float:
    """How much a neuron that gets *copies* copies forgets, one copy = 1. More copies cancel their changes better. With
    ReLU these are the corner numbers of the calculation."""
    if copies == 0:
        return 0.0
    if activation == "ReLU":
        return weights["corner_numbers"][str(copies + 1)] / weights["corner_numbers"]["2"]
    return (1 + 2 / copies) / 3


def calculated_part_of_forgetting(added_as_part_of_layer: float, activation: str, weights: dict) -> float:
    """The forgetting with this many added neurons as a part of the forgetting with one copy of every neuron, when the
    neurons forget on their own. When the added neurons do not go round, some neurons have one copy more."""
    copies, part_with_one_more = int(added_as_part_of_layer), added_as_part_of_layer % 1
    return ((1 - part_with_one_more) * forgetting_with_copies(copies, activation, weights)
            + part_with_one_more * forgetting_with_copies(copies + 1, activation, weights))


def measured_part_of_forgetting(layers: dict, name: str) -> float:
    """The forgetting of a layer at a small difference as a part of that of the same layer with one copy of every neuron."""
    return forgetting_at(layers[name], SMALL_GAPS[1]) / forgetting_at(layers[f"{size_of(name)}x2"], SMALL_GAPS[1])


def measured_part_of_learning(layers: dict, name: str) -> float:
    return learning_of_new_neurons(layers[name]).max() / learning_of_new_neurons(layers[f"{size_of(name)}x2"]).max()


def widest_place(layer: dict) -> float:
    """The difference where learning is furthest ahead of forgetting, both as a part of their value at the LFI."""
    intersection = place_of_intersection(layer)
    learned, forgotten = shares_of_value_at_intersection(layer)
    return float(layer["gaps"][int((learned - forgotten)[:intersection + 1].argmax())])


# ---------------------------------------------------------------- charts, all on plain scales

def save_chart(figure, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    figure.savefig(ASSETS / name, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def save_chart_with_legend_on_top(figure, axes_with_labels, name: str, title: str | None = None) -> None:
    """One legend for all panels above them, with the labels of *axes_with_labels*."""
    figure.tight_layout()
    handles, labels = [], []
    for axis in axes_with_labels:
        of_axis = axis.get_legend_handles_labels()
        handles, labels = handles + of_axis[0], labels + of_axis[1]
    figure.legend(handles, labels, title=title, loc="lower center", ncols=5, bbox_to_anchor=(0.5, 1.0))
    save_chart(figure, name)


def four_panels(rows: int = 1, height: float = 3.2):
    figure, axes = plt.subplots(rows, 4, figsize=(11.5, height * rows), squeeze=False)
    for axis, name in zip(axes[0], TASKS.values()):
        axis.set_title(name, fontsize=10)
    return figure, axes


def panels_for_layers(rows: dict):
    """One row of four task panels for every layer in *rows*, named on the left."""
    figure, axes = four_panels(rows=len(rows), height=2.6)
    for axis in axes[-1]:
        axis.set_xlabel("difference d")
    for axis, label in zip(axes[:, 0], rows):
        axis.set_ylabel(f"{label}\n\nmean, in % of\nthe value at the LFI")
    return figure, axes


def draw_neuron(axis, center: tuple, name: str, value: float, color: str) -> None:
    axis.add_patch(plt.Circle(center, NEURON_RADIUS, facecolor=NEURON_FILLS[color], edgecolor=color, lw=1.4, zorder=3))
    axis.text(center[0], center[1] + 0.07, name, ha="center", va="center", fontsize=8, color=INK, zorder=4)
    axis.text(center[0], center[1] - 0.08, f"{value:g}", ha="center", va="center", fontsize=9, fontweight="bold", color=INK, zorder=4)


def draw_connection(axis, start: tuple, end: tuple, weight: float, color: str, place: float) -> None:
    """A line from *start* to *end* with its weight written at *place*, a part of the way."""
    axis.plot([start[0], end[0]], [start[1], end[1]], lw=1.3, color=color, zorder=1)
    middle_of_line = (start[0] + place * (end[0] - start[0]), start[1] + place * (end[1] - start[1]))
    axis.text(*middle_of_line, f"{weight:g}", ha="center", va="center", fontsize=8, zorder=2,
              color=INK if color == MUTED else color, fontweight="normal" if color == MUTED else "bold",
              bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none"})


def draw_small_network(axis, neurons: list[tuple], title: str) -> float:
    """Inputs, one hidden layer and one output. *neurons* are (name, weights from the inputs, weight to the output,
    color) from the top down. Each neuron gives the weighted sum of its inputs. Returns the output."""
    input_places, output_place = [(0, 2.5), (0, 1.5)], (3.2, 2.0)
    top, output, terms = 2.0 + (len(neurons) - 1) / 2, 0.0, []
    for row, (name, weights, weight_to_output, color) in enumerate(neurons):
        place = (1.6, top - row)
        value = round(sum(weight * value for weight, value in zip(weights, EXAMPLE_INPUTS.values())), 6)
        for weight, input_place in zip(weights, input_places):
            draw_connection(axis, input_place, place, weight, color, 0.75)
        draw_connection(axis, place, output_place, weight_to_output, color, 0.5)
        draw_neuron(axis, place, name, value, color)
        output += weight_to_output * value
        terms.append(("− " if weight_to_output < 0 else "+ ") + f"{abs(weight_to_output):g}×{value:g}")
    for (name, value), place in zip(EXAMPLE_INPUTS.items(), input_places):
        draw_neuron(axis, place, name, value, MUTED)
    output = round(output, 6)
    draw_neuron(axis, output_place, "out", output, MUTED)
    axis.text(1.6, -0.2, "out = " + " ".join(terms)[2:] + f" = {output:g}", ha="center", fontsize=8.5, color=INK)
    axis.set_title(title, fontsize=10)
    axis.set_xlim(-0.4, 3.6)
    axis.set_ylim(-0.45, 3.85)
    axis.set_aspect("equal")
    axis.axis("off")
    return output


def chart_copying_a_neuron() -> None:
    """The made-up network before and after neuron n1 gets an exact copy n1'."""
    (n1_in, n1_out), (n2_in, n2_out), (n3_in, n3_out) = EXAMPLE_NEURONS.values()
    others = [("n2", n2_in, n2_out, MUTED), ("n3", n3_in, n3_out, MUTED)]
    figure, (before, after) = plt.subplots(1, 2, figsize=(10, 4.6))
    old = draw_small_network(before, [("n1", n1_in, n1_out, COPIED_COLOR), *others], "Before adding neurons")
    new = draw_small_network(after, [("n1'", n1_in, n1_out / 2, COPY_COLOR), ("n1", n1_in, n1_out / 2, COPIED_COLOR), *others],
                             "After n1 gets an exact copy n1'")
    assert old == new, "the copy does not change the output"
    figure.tight_layout()
    save_chart(figure, COPY_CHART)


def end_of_shown_training(steps: np.ndarray, slowest: np.ndarray) -> float:
    """A bit after the slowest shown line has reached most of its final learning."""
    return min(steps[-1], 1.25 * steps[int(np.argmax(slowest >= 0.9 * slowest[-1]))])


def chart_long_training(long: dict) -> None:
    """Learning during the long training for differences that are 100 times apart."""
    figure, axes = four_panels()
    for axis, task in zip(axes[0], TASKS):
        steps, learning = np.array(long[task]["steps"]), np.array(long[task]["improvement"])
        for gap, (color, label) in LONG_GAPS.items():
            axis.plot(steps, learning[:, place_of(long[task]["differences"], gap)], lw=1.7, color=color, label=label)
        slowest = learning[:, place_of(long[task]["differences"], min(gap for gap in LONG_GAPS if gap > 0))]
        axis.set_xlim(0, end_of_shown_training(steps, slowest))
        axis.set_xlabel("training steps after adding")
    axes[0, 0].set_ylabel("mean learning = loss before adding\nminus loss at this step")
    save_chart_with_legend_on_top(figure, [axes[0, 0]], LONG_CHART, title="difference d")


def mark_intersection(axis, intersection: float, end: float) -> None:
    """The LFI as a dashed line, with its value at the bottom of the panel; *end* is where the panel ends."""
    axis.axvline(intersection, lw=1.2, ls="--", color=MUTED)
    axis.text(intersection + 0.02 * end, 0.04, f"LFI = {intersection:g}", fontsize=8, color=INK, transform=axis.get_xaxis_transform())


def chart_intersection_of_layers(summaries: dict, rows: dict, name: str) -> None:
    """Learning and forgetting up to past the LFI, for every layer in *rows*."""
    figure, axes = panels_for_layers(rows)
    for row, layer_name in enumerate(rows.values()):
        for axis, summary in zip(axes[row], summaries.values()):
            layer = summary["layers"][layer_name]
            gaps, (learned, forgotten) = np.array(layer["gaps"]), shares_of_value_at_intersection(layer)
            intersection = gaps[place_of_intersection(layer)]
            end = min(gaps[-1], max(1.0, 2 * intersection))
            shown = gaps <= end + 1e-9
            axis.plot(gaps[shown], learned[shown], "o-", ms=2.5, lw=1.1, color=LEARNING_COLOR, label="learning")
            axis.plot(gaps[shown], forgotten[shown], "o-", ms=2.5, lw=1.1, color=FORGETTING_COLOR, label="forgetting")
            mark_intersection(axis, intersection, end)
            axis.set_xlim(-0.02 * end, 1.02 * end)
            axis.set_ylim(max(-60, min(-5, 1.1 * learned[shown].min())), 160)
    save_chart_with_legend_on_top(figure, [axes[0, 0]], name)


def chart_rise_of_layers(summaries: dict, rows: dict, name: str) -> None:
    """Learning and forgetting from no difference to the LFI for every layer in *rows*, with the example difference as a
    dotted line."""
    figure, axes = panels_for_layers(rows)
    for row, layer_name in enumerate(rows.values()):
        for axis, summary in zip(axes[row], summaries.values()):
            layer = summary["layers"][layer_name]
            gaps, (learned, forgotten) = np.array(layer["gaps"]), shares_of_value_at_intersection(layer)
            intersection = place_of_intersection(layer)
            axis.plot(gaps[:intersection + 1], learned[:intersection + 1], "o-", ms=2.5, lw=1.1, color=LEARNING_COLOR, label="learning")
            axis.plot(gaps[:intersection + 1], forgotten[:intersection + 1], "o-", ms=2.5, lw=1.1, color=FORGETTING_COLOR, label="forgetting")
            axis.axvline(EXAMPLE, lw=1, ls=":", color=INK, label=f"difference {EXAMPLE:g}")
            axis.set_xlim(-0.02 * gaps[intersection], 1.02 * gaps[intersection])
            axis.set_ylim(-5, 105)
    save_chart_with_legend_on_top(figure, [axes[0, 0]], name)


def chart_forgetting(summaries: dict, weights: dict) -> None:
    """The measured forgetting of the main layer with the forgetting calculated from the weights of the same networks,
    from no difference to the LFI of this layer."""
    figure, axes = four_panels()
    for axis, task in zip(axes[0], TASKS):
        calculated, intersection = weights["tasks"][task]["layers"][MAIN_LAYER], intersection_of(summaries[task]["layers"][MAIN_LAYER])
        gaps, line = np.array(weights["gaps"]), np.linspace(0, intersection, 300)
        shown = gaps <= intersection + 1e-9
        axis.plot(gaps[shown], 100 * np.array(calculated["measured"])[shown], "o", ms=3.5, color=FORGETTING_COLOR,
                  label="measured forgetting (mean)")
        axis.plot(line, 100 * calculated["constant"] * line ** weights["tasks"][task]["power"], lw=1.4, color=FORMULA_COLOR,
                  label="calculated from the weights: n × c × d^p")
        axis.set_xlim(-0.02 * intersection, 1.02 * intersection)
        axis.set_xlabel("difference d")
    axes[0, 0].set_ylabel("forgetting,\nin % of the layer's signal")
    save_chart_with_legend_on_top(figure, [axes[0, 0]], FORGETTING_CHART)


def chart_learning(summaries: dict, letters: dict) -> None:
    """The measured learning of the main layer in the units of the loss, from no difference to the LFI, with the learning
    formula on top of the learning of exact copies. The line is dashed above half of the LFI, where it was not fitted."""
    figure, axes = four_panels()
    for axis, task in zip(axes[0], TASKS):
        layer = summaries[task]["layers"][MAIN_LAYER]
        gaps, learning, intersection = np.array(layer["gaps"]), np.array(layer["learning"]), place_of_intersection(layer)
        end = np.array(layer["steps"][-1:])
        axis.axhline(0, lw=0.8, color=MUTED)
        axis.plot(gaps[:intersection + 1], learning[:intersection + 1], "o", ms=3.5, color=LEARNING_COLOR, label="measured learning (mean)")
        half = fitted_up_to(layer)
        for style, label, line in (("-", "learning formula, up to half of the LFI", np.linspace(0, half, 300)),
                                   ("--", "the same formula above half of the LFI", np.linspace(half, gaps[intersection], 300))):
            axis.plot(line, learning[0] + learning_formula(letters[task][MAIN_LAYER], line, end)[0], lw=1.4, ls=style,
                      color=FORMULA_COLOR, label=label)
        axis.annotate("exact copies", (0, learning[0]), xytext=(10, -14), textcoords="offset points", fontsize=8,
                      color=INK, arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.8})
        low, high = axis.get_ylim()
        axis.set_ylim(low - 0.12 * (high - low), high)  # room for the note below the first dot
        axis.set_xlim(-0.02 * gaps[intersection], 1.02 * gaps[intersection])
        axis.set_xlabel("difference d")
    axes[0, 0].set_ylabel("learning = loss before adding\nminus loss after the training")
    save_chart_with_legend_on_top(figure, [axes[0, 0]], LEARNING_CHART)


def chart_added_neurons(summaries: dict, weights: dict) -> None:
    """For every number of neurons added to the layer of 8: what the new neurons learn at the LFI (top) and the
    forgetting at a small difference (bottom), both as a part of their value with 8 added neurons."""
    figure, axes = four_panels(rows=2, height=2.5)
    size, parts = size_of(MAIN_LAYER), np.arange(0, 4.01, 0.25)
    for (learning_axis, forgetting_axis), (task, summary) in zip(axes.T, summaries.items()):
        names = sorted(summary["steps"]["factor"], key=added_to)
        added = [added_to(name) for name in names]
        learning_axis.plot([0, 4 * size], [0, 4], lw=1.2, ls=":", color=INK, label="every added neuron brings the same")
        learning_axis.plot(added, [measured_part_of_learning(summary["layers"], name) for name in names], "o", ms=4.5,
                           color=LEARNING_COLOR, label="learning at the LFI (mean)")
        forgetting_axis.plot(size * parts, [calculated_part_of_forgetting(part, ACTIVATIONS[task], weights) for part in parts],
                             lw=1.4, color=FORMULA_COLOR, label="calculated forgetting")
        forgetting_axis.plot(added, [measured_part_of_forgetting(summary["layers"], name) for name in names], "o", ms=4.5,
                             color=FORGETTING_COLOR, label=f"forgetting at difference {SMALL_GAPS[1]:g} (mean)")
        for axis in (learning_axis, forgetting_axis):
            axis.axvline(size, lw=0.8, color=MUTED)
            axis.set_xticks(range(0, 4 * size + 1, size))
            axis.set_xlim(0, 4 * size + 1.5)
            axis.set_ylim(0)
        forgetting_axis.set_xlabel(f"added neurons n (the layer has {size})")
    axes[0, 0].set_ylabel(f"learning,\n{size} added neurons = 1")
    axes[1, 0].set_ylabel(f"forgetting,\n{size} added neurons = 1")
    save_chart_with_legend_on_top(figure, axes[:, 0], ADDED_CHART)


def chart_both(summaries: dict) -> None:
    """Learning and forgetting of the main layer from no difference to the LFI, with half of the LFI as a dotted line."""
    figure, axes = four_panels()
    for axis, task in zip(axes[0], TASKS):
        layer = summaries[task]["layers"][MAIN_LAYER]
        gaps, (learned, forgotten), intersection = np.array(layer["gaps"]), shares_of_value_at_intersection(layer), place_of_intersection(layer)
        axis.plot(gaps[:intersection + 1], learned[:intersection + 1], "o-", ms=3, lw=1.2, color=LEARNING_COLOR, label="learning")
        axis.plot(gaps[:intersection + 1], forgotten[:intersection + 1], "o-", ms=3, lw=1.2, color=FORGETTING_COLOR, label="forgetting")
        axis.axvline(gaps[intersection] / 2, lw=1, ls=":", color=INK, label="half of the LFI")
        axis.set_xlim(-0.02 * gaps[intersection], 1.02 * gaps[intersection])
        axis.set_xlabel("difference d")
    axes[0, 0].set_ylabel("mean, in % of the value\nat the LFI")
    save_chart_with_legend_on_top(figure, [axes[0, 0]], BOTH_CHART)


def chart_four_steps(summaries: dict, letters: dict, weights: dict) -> None:
    """The four steps of the rule on the example layer: forgetting with its formula, learning with its formula, and
    both together with the LFI and half of it."""
    layer, of_layer = summaries[EXAMPLE_TASK]["layers"][MAIN_LAYER], letters[EXAMPLE_TASK][MAIN_LAYER]
    calculated, power = weights["tasks"][EXAMPLE_TASK]["layers"][MAIN_LAYER], weights["tasks"][EXAMPLE_TASK]["power"]
    gaps, intersection, learned = np.array(layer["gaps"]), intersection_of(layer), learning_of_new_neurons(layer)
    figure, (forgetting_axis, learning_axis, both_axis) = plt.subplots(1, 3, figsize=(11.5, 3.3))
    line, shown = np.linspace(0, intersection, 300), np.array(weights["gaps"]) <= intersection + 1e-9
    forgetting_axis.plot(np.array(weights["gaps"])[shown], 100 * np.array(calculated["measured"])[shown], "o", ms=3.5,
                         color=FORGETTING_COLOR, label="measured forgetting (mean)")
    forgetting_axis.plot(line, 100 * calculated["constant"] * line**power, lw=1.4, color=FORMULA_COLOR, label="formula")
    forgetting_axis.set_title("Step 1: forgetting(d)", fontsize=10)
    forgetting_axis.set_ylabel("forgetting,\nin % of the layer's signal")
    up_to_intersection = gaps <= intersection + 1e-9
    learning_axis.plot(gaps[up_to_intersection], learned[up_to_intersection], "o", ms=3.5, color=LEARNING_COLOR, label="measured learning (mean)")
    half = fitted_up_to(layer)
    for style, part in (("-", np.linspace(0, half, 300)), ("--", np.linspace(half, intersection, 300))):
        learning_axis.plot(part, learning_formula(of_layer, part, np.array(layer["steps"][-1:]))[0], lw=1.4, ls=style, color=FORMULA_COLOR)
    learning_axis.set_title("Step 2: learning(d)", fontsize=10)
    learning_axis.set_ylabel("what the new neurons learn,\nin the units of the loss")
    share_of_learning, share_of_forgetting = shares_of_value_at_intersection(layer)
    end = 1.5 * intersection
    past_intersection = gaps <= end + 1e-9
    both_axis.plot(gaps[past_intersection], share_of_learning[past_intersection], "o-", ms=3, lw=1.2, color=LEARNING_COLOR)
    both_axis.plot(gaps[past_intersection], share_of_forgetting[past_intersection], "o-", ms=3, lw=1.2, color=FORGETTING_COLOR)
    both_axis.axvline(intersection, lw=1.2, ls="--", color=MUTED, label=f"LFI = {intersection:g}")
    both_axis.axvline(intersection / 2, lw=1, ls=":", color=INK, label=f"half of the LFI = {intersection / 2:g}")
    both_axis.set_ylim(-5, 160)
    both_axis.set_title("Steps 3 and 4: the LFI and half of it", fontsize=10)
    both_axis.set_ylabel("in % of the value at the LFI")
    for axis, last in ((forgetting_axis, intersection), (learning_axis, intersection), (both_axis, end)):
        axis.set_xlim(-0.02 * last, 1.02 * last)
        axis.set_xlabel("difference d")
    save_chart_with_legend_on_top(figure, [forgetting_axis, learning_axis, both_axis], FOUR_STEPS_CHART)


def chart_crossing(summaries: dict) -> None:
    """What the new neurons learn and the loss jump right after adding, both in the units of the loss, for the main
    layer of every task, with the LFI."""
    figure, axes = four_panels()
    for axis, task in zip(axes[0], TASKS):
        layer = summaries[task]["layers"][MAIN_LAYER]
        gaps, learned, jump, intersection = np.array(layer["gaps"]), learning_of_new_neurons(layer), loss_jump(layer), intersection_of(layer)
        end = 1.6 * max(intersection, crossing_of(layer) or intersection)
        shown = gaps <= end + 1e-9
        axis.plot(gaps[shown], learned[shown], "o-", ms=3, lw=1.2, color=LEARNING_COLOR, label="what the new neurons learn")
        axis.plot(gaps[shown], jump[shown], "o-", ms=3, lw=1.2, color=FORGETTING_COLOR, label="loss jump right after adding")
        axis.axvline(intersection, lw=1.2, ls="--", color=MUTED, label="LFI")
        axis.axhline(0, lw=0.8, color=MUTED)
        axis.set_xlim(-0.02 * end, 1.02 * end)
        axis.set_ylim(min(-0.15 * learned.max(), 1.2 * jump[shown].min()), 1.7 * learned.max())
        axis.set_xlabel("difference d")
    axes[0, 0].set_ylabel("mean, in the units of the loss")
    save_chart_with_legend_on_top(figure, [axes[0, 0]], CROSSING_CHART)


# ---------------------------------------------------------------- numbers of the three parts

def waiting_for_ten_times_smaller_gap(result: dict) -> float:
    """Long training: how many steps later a 10 times smaller difference reaches half of the final learning. The script
    fitted the waiting as a straight line of the natural logarithm of the difference."""
    return -result["waiting_law"]["slope"] * np.log(10)


def steps_for_ten_times_the_distance(result: dict) -> float:
    """Long training: in how many steps the distance between a neuron and its copy grows 10 times, the middle network."""
    return float(np.log(10) / np.nanmedian(np.array(result["waiting_law"]["rate_from_distance_per_seed"], float)))


def part_of_most_learning_at_the_end(result: dict) -> np.ndarray:
    """Long training: the final learning of every difference as a part of the most learning."""
    final = np.array(result["improvement"])[-1]
    return final / final.max()


def ratios_of_networks(weights: dict, task: str, factor: str) -> list[float]:
    """Calculation: measured / calculated forgetting of every network of every layer size, for one growth."""
    return [ratio for name, layer in weights["tasks"][task]["layers"].items() if name.split("x")[1] == factor
            for ratio in layer["measured_by_calculated"]]


def measured_part_of_formula(weights: dict, task: str, gap: float) -> float:
    """Calculation: the measured forgetting at *gap* as a part of the calculated one, the middle of the layer sizes."""
    place, power = place_of(weights["gaps"], gap), weights["tasks"][task]["power"]
    return middle(layer["measured"][place] / (layer["constant"] * gap**power)
                  for name, layer in weights["tasks"][task]["layers"].items() if name.split("x")[1] == "2")


def forgetting_of_one_neuron(weights: dict, task: str, size: int) -> float:
    """c in % of the layer's signal: the calculated forgetting with one copy of every neuron, for every neuron."""
    return 100 * weights["tasks"][task]["layers"][f"{size}x2"]["constant"] / size


def together_by_one_by_one(weights: dict, task: str, size: int) -> float:
    """Calculation: the forgetting of a layer as a part of what its neurons would forget each on its own. Above 1 the
    neurons shift the signal in the same direction."""
    layer = weights["tasks"][task]["layers"][f"{size}x2"]
    return layer["constant"] / layer["of_single_neurons"]


def calculated_with_two_copies(weights: dict, task: str, size: int) -> float:
    """The whole calculation, with the shift: the forgetting of a layer whose neurons get two copies each, as a part of
    its forgetting with one copy each."""
    layers = weights["tasks"][task]["layers"]
    return layers[f"{size}x3"]["constant"] / layers[f"{size}x2"]["constant"]


def crossings_as_part_of_intersection(summaries: dict) -> list[float]:
    """Where the loss jump crosses what the new neurons learn, as a part of the LFI, for every layer that has a crossing."""
    return [crossing_of(layer) / intersection_of(layer) for layer in all_layers(summaries) if crossing_of(layer) is not None]


def typical_and_range(values) -> str:
    """The middle value, and the range of 8 of 10 values."""
    low, high = np.percentile(list(values), [10, 90])
    return f"**{middle(values):.2f}** ({low:.2f} to {high:.2f})"


# ---------------------------------------------------------------- tables

def parts_table(long: dict, summaries: dict, weights: dict) -> str:
    main, pair = summaries["images"]["layers"][MAIN_LAYER], summaries["images"]["layers"]["16x3"]
    text = summaries["language"]["layers"][MAIN_LAYER]
    steps = [summary["layers"][MAIN_LAYER]["steps"][-1] for summary in summaries.values()]
    calculated = weights["tasks"]["language"]["layers"][MAIN_LAYER]
    return "\n".join([
        "| | Long training | Main trainings | Calculation |",
        "| --- | --- | --- | --- |",
        "| Used in | Figure 3, Table 2 | Figures 4 and 6 to 10 | Figure 5, Table 3 |",
        f"| Layers | 4 neurons that get 4 more | {len(summaries['language']['layers'])} layers: 2 to 96 neurons that get as many more, "
        "8 neurons that get 2 to 32 more, and 14 other pairs | 4 to 64 neurons that get half as many, as many and twice as many more |",
        f"| Small networks | {long['images']['seeds']} for each task, {long['language']['seeds']} for text | {main['networks']} for each layer, "
        f"{pair['networks']} for the 14 pairs, {text['networks']} for text | {calculated['networks']} for each layer size |",
        f"| Differences | {len(long['language']['differences'])}, from 0 to 3.2 | {len(main['gaps'])}, from 0 to 2 | {len(weights['gaps'])}, from 0.001 to 1 |",
        f"| Training after adding the neurons | 3,000 to 9,000 steps | {min(steps)} to {max(steps)} steps | none |"])


def waiting_table(long: dict) -> str:
    rows = ["| Task | Difference 0.01 | Difference 0.0001 | Difference 0.000001 | Extra steps for a 10 times smaller difference |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for task, name in TASKS.items():
        waiting = [long[task]["waiting"][place_of(long[task]["differences"], gap)] for gap in (1e-2, 1e-4, 1e-6)]
        rows.append(f"| {name} | " + " | ".join(f"{steps:,.0f}" for steps in waiting)
                    + f" | **{waiting_for_ten_times_smaller_gap(long[task]):,.0f}** |")
    return "\n".join(rows)


def forgetting_table(summaries: dict, weights: dict) -> str:
    rows = ["| Task | Activation | Power p | Power, measured | Measured ÷ calculated, n = N / 2 | n = N | n = 2 × N |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for task, name in TASKS.items():
        powers = [power_for_small_gaps(layer) for layer in summaries[task]["layers"].values()]
        cells = [typical_and_range(ratios_of_networks(weights, task, factor)) for factor in ("1.5", "2", "3")]
        rows.append(f"| {name} | {ACTIVATIONS[task]} | {POWERS[ACTIVATIONS[task]]} | {span(powers, '.2f')} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def letters_table(summaries: dict, letters: dict) -> str:
    rows = ["| Task | g | s | W | Typical error, this layer | Typical error, all layers | Learning of exact copies |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for task, name in TASKS.items():
        of_layer, layer = letters[task][MAIN_LAYER], summaries[task]["layers"][MAIN_LAYER]
        errors = [100 * of_any["error"] for of_any in letters[task].values()]
        rows.append(f"| {name} | {plain(of_layer['G'] / added_to(MAIN_LAYER))} | {plain(start_at_the_end(layer, of_layer))} | "
                    f"{of_layer['W']:,.0f} steps | {100 * of_layer['error']:.1f}% | {middle(errors):.1f}% | {layer['learning'][0]:+.4f} |")
    return "\n".join(rows)


def sizes_table(summaries: dict, letters: dict, weights: dict) -> str:
    rows = ["| Task | Neurons N | c | g | s | W | LFI | Learning at d = 0.1 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for task in SMOOTH_TASKS:
        for size in TABLE_SIZES:
            of_layer, layer = letters[task][f"{size}x2"], summaries[task]["layers"][f"{size}x2"]
            rows.append(f"| {TASKS[task]} | {size} | {plain(forgetting_of_one_neuron(weights, task, size))}% | "
                        f"{plain(of_layer['G'] / size)} | {plain(start_at_the_end(layer, of_layer))} | {of_layer['W']:,.0f} | "
                        f"{intersection_of(layer):g} | {shares_at_gap(layer, EXAMPLE)[0]:.0f}% |")
    return "\n".join(rows)


def best_gap_table(summaries: dict) -> str:
    rows = ["| Task | LFI | Learning at half of the LFI | Forgetting at half of the LFI | Loss right after adding, at half of the LFI | at the LFI |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for task, name in TASKS.items():
        layers = list(summaries[task]["layers"].values())
        at_half = np.array([shares_at_gap(layer, intersection_of(layer) / 2) for layer in layers])
        jumps = [[100 * loss_right_after_adding(layer, part * intersection_of(layer)) for layer in layers] for part in (0.5, 1)]
        rows.append(f"| {name} | {middle(map(intersection_of, layers)):g} | **{middle(at_half[:, 0]):.0f}%** | **{middle(at_half[:, 1]):.0f}%** | "
                    f"{middle(jumps[0]):+.0f}% | {middle(jumps[1]):+.0f}% |")
    return "\n".join(rows)


def accepted_forgetting_table(summaries: dict) -> str:
    rows = ["| Accepted forgetting f | Difference with tanh, GELU | Difference with ReLU | Forgetting, measured | Learning: made-up data | Images, Adam | Images, SGD | Text |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for accepted in ACCEPTED_FORGETTING:
        shares = [np.median(shares_for_accepted_forgetting(summary, POWERS[ACTIVATIONS[task]], accepted), axis=0)
                  for task, summary in summaries.items()]
        rows.append(f"| {100 * accepted:.0f}% | {accepted ** (1 / POWERS['tanh']):.2f} × LFI | {accepted ** (1 / POWERS['ReLU']):.2f} × LFI | "
                    f"{span([forgotten for _, forgotten in shares])}% | " + " | ".join(f"{learned:.0f}%" for learned, _ in shares) + " |")
    return "\n".join(rows)


def formula_table(summaries: dict, letters: dict) -> str:
    rows = ["| Task | k in a layer of 4 neurons | k in a layer of 64 neurons | Formula with one k | Typical LFI of the task |", "| --- | ---: | ---: | ---: | ---: |"]
    for task, name in TASKS.items():
        summary, power = summaries[task], POWERS[ACTIVATIONS[task]]
        costs = [cost_of_forgetting(summary["layers"][layer], letters[task][layer], power) for layer in ("4x2", "64x2")]
        formula = range_of_most(formula_by_measured_intersection(summary, letters[task], power, list(summary["layers"])))
        typical = middle(map(intersection_of, summary["layers"].values()))
        plain_guess = range_of_most(typical / intersection_of(layer) for layer in summary["layers"].values())
        rows.append(f"| {name} | {plain(costs[0])} | {plain(costs[1])} | {formula[0]:.2f} to {formula[1]:.2f} | {plain_guess[0]:.2f} to {plain_guess[1]:.2f} |")
    return "\n".join(rows)


def example_of_rule(summaries: dict, letters: dict, weights: dict) -> dict:
    """The rule for the example layer at half of its LFI, with half as many and with as many added neurons as it has,
    next to the measured means. The letters are those of the layer with as many added neurons."""
    task, size = EXAMPLE_TASK, size_of(MAIN_LAYER)
    main = summaries[task]["layers"][MAIN_LAYER]
    of_layer, power, gap, steps = letters[task][MAIN_LAYER], POWERS[ACTIVATIONS[task]], intersection_of(main) / 2, main["steps"][-1]
    one_neuron = forgetting_of_one_neuron(weights, task, size)
    lines = []
    for name in EXAMPLE_LAYERS:
        added, layer = added_to(name), summaries[task]["layers"][name]
        lines.append({
            "added": added,
            "forgetting": added * one_neuron * gap**power,
            "measured_forgetting": 100 * weights["tasks"][task]["layers"][name]["measured"][place_of(weights["gaps"], gap)],
            "learning": added / size * formula_at_the_end(main, of_layer, gap),
            "measured_learning": float(np.interp(gap, layer["gaps"], learning_of_new_neurons(layer)))})
    measured = np.interp([gap / 2, gap], main["gaps"], learning_of_new_neurons(main))
    return {"intersection": intersection_of(main), "gap": gap, "steps": steps, "c": one_neuron, "p": power, "g": of_layer["G"] / size,
            "W": of_layer["W"], "s": start_at_the_end(main, of_layer), "lines": lines, "size": size,
            "bought": formula_at_the_end(main, of_layer, gap) - formula_at_the_end(main, of_layer, gap / 2),
            "bought_measured": float(measured[1] - measured[0])}


def example_table(example: dict) -> str:
    rows = ["| Added neurons n | Forgetting, rule | Forgetting, measured | Learning, rule | Learning, measured |",
            "| ---: | ---: | ---: | ---: | ---: |"]
    for line in example["lines"]:
        rows.append(f"| {line['added']} | {plain(line['forgetting'])}% | {plain(line['measured_forgetting'])}% | "
                    f"{line['learning']:.3f} | {line['measured_learning']:.3f} |")
    return "\n".join(rows)


# ---------------------------------------------------------------- numbers of the text

def all_layers(summaries: dict) -> list[dict]:
    return [layer for summary in summaries.values() for layer in summary["layers"].values()]


def lowest_end_of_usual_gaps(result: dict) -> float:
    """Long training: the lowest final learning among the differences of LONG_USUAL, as a part of the most learning."""
    gaps = np.array(result["differences"])
    return float(part_of_most_learning_at_the_end(result)[(gaps >= LONG_USUAL[0]) & (gaps <= LONG_USUAL[1])].min())


def shares_at_half_of_intersection(layers: list[dict]) -> np.ndarray:
    """Learning and forgetting at half of the LFI in % of their value at the LFI: one row for every layer."""
    return np.array([shares_at_gap(layer, intersection_of(layer) / 2) for layer in layers])


def shares_without_intersection(summary: dict) -> np.ndarray:
    """Learning and forgetting at the difference to start with, in % of their value at the LFI, for the layers whose LFI
    is not below it."""
    return np.array([shares_at_gap(layer, WITHOUT_INTERSECTION) for layer in summary["layers"].values()
                     if intersection_of(layer) >= WITHOUT_INTERSECTION])


def formula_by_measured_at_intersection(layer: dict, of_layer: dict) -> float:
    """The learning formula at the LFI as a part of the measured learning of the new neurons there."""
    return formula_at_the_end(layer, of_layer, intersection_of(layer)) / learning_of_new_neurons(layer)[place_of_intersection(layer)]


def typical_error(letters: dict, task: str) -> float:
    """Of the learning formula, in % of the highest fitted learning: the middle of all layers of the task."""
    return middle(100 * of_layer["error"] for of_layer in letters[task].values())


def furthest_from_calculated(summaries: dict, weights: dict, task: str, names) -> float:
    """How far the measured part of the forgetting is from the calculated one, at most, in these layers."""
    layers = summaries[task]["layers"]
    return max(abs(measured_part_of_forgetting(layers, name)
                   - calculated_part_of_forgetting(added_to(name) / size_of(name), ACTIVATIONS[task], weights)) for name in names)


def range_of_most(values) -> tuple[float, float]:
    """The range of 8 of 10 values."""
    low, high = np.percentile(list(values), [10, 90])
    return float(low), float(high)


def together(values, form: str = ".0f") -> str:
    """"1, 2, 3 and 4"."""
    written = [format(value, form) for value in values]
    return ", ".join(written[:-1]) + " and " + written[-1]


# ---------------------------------------------------------------- text

def check_claims(long: dict, summaries: dict, weights: dict, letters: dict) -> None:
    """Statements of the text that are written by hand; an error when the results do not support one."""
    assert weights["status"] != "running" and weights["done"] == weights["total"], "the calculation has ended"
    for task, summary in summaries.items():
        layers, power = summary["layers"], POWERS[ACTIVATIONS[task]]
        assert summary["status"] != "running" and len(layers) == 35, "the main trainings have ended and have every layer"
        # 1. preparing
        result = long[task]
        gaps = np.array(result["differences"])
        assert lowest_end_of_usual_gaps(result) > 0.94 and part_of_most_learning_at_the_end(result)[0] < 0.12, \
            "in the long training every difference ends at the same place, and exact copies never start"
        waiting = [result["waiting"][place_of(gaps, gap)] for gap in (1e-2, 1e-4, 1e-6)]
        assert waiting == sorted(waiting) and result["waiting_law"]["r_squared"] > 0.98, "a smaller difference starts later, regularly"
        assert result["waiting_law"]["points"] == 11 == sum(0 < gap < 0.04 for gap in gaps), "the waiting is fitted to 11 differences"
        moving_apart = steps_for_ten_times_the_distance(result) / waiting_for_ten_times_smaller_gap(result)
        assert {"synthetic": 0.97 < moving_apart < 1.03, "images": moving_apart < 0.5}.get(task, 0.75 < moving_apart < 1), \
            "the copies move apart as fast as the waiting says: on made-up data exactly, on images with Adam not"
        # 2. forgetting
        calculated = weights["tasks"][task]
        assert calculated["power"] == power and all(layer["networks"] == 10 for layer in calculated["layers"].values())
        assert max(abs(power_for_small_gaps(layer) - power) for layer in layers.values()) < 0.1, "the measured power is the calculated one"
        for factor in ("1.5", "2", "3"):
            assert 0.95 < middle(ratios_of_networks(weights, task, factor)) < 1.05, "the calculated forgetting is the measured one"
        lower_for_big_gaps = [measured_part_of_formula(weights, task, gap) for gap in (0.2, 0.5)]
        if ACTIVATIONS[task] != "ReLU":
            assert 1 > lower_for_big_gaps[0] > lower_for_big_gaps[1], "with a big difference the layer forgets less than the rule says"
        # 3. learning
        smooth = task in SMOOTH_TASKS
        assert (typical_error(letters, task) < 1.5) == smooth, "the learning formula fits made-up data and text, images roughly"
        assert (shares_at_gap(layers[MAIN_LAYER], TINY)[0] > 10) == (not smooth), "with ReLU a tiny difference already learns"
        too_high = middle(formula_by_measured_at_intersection(layer, letters[task][name]) for name, layer in layers.items())
        assert not smooth or too_high > 1.15, "at the LFI the formula is too high"
        fitted_by_long = letters[task]["4x2"]["W"] / waiting_for_ten_times_smaller_gap(result)
        assert {"language": abs(fitted_by_long - 1) < 0.15, "images": fitted_by_long < 0.6, "images_sgd": fitted_by_long < 0.6}.get(task, True), \
            "the fitted waiting is close to that of the long training on text, and not on images"
        # 4. the number of added neurons
        for name, part in zip(FEWER_NEURONS, (0.25, 0.5, 0.75)):
            assert abs(measured_part_of_learning(layers, name) - part) < 0.05 and abs(measured_part_of_forgetting(layers, name) - part) < 0.05, \
                "up to n = N every added neuron brings the same"
        intersectiones = [intersection_of(layers[name]) for name in (*FEWER_NEURONS, MAIN_LAYER)]
        assert max(intersectiones) - min(intersectiones) < 0.11, "the LFI stays where it was"
        assert measured_part_of_learning(layers, MOST_NEURONS) < 3.3 and 0.45 < measured_part_of_forgetting(layers, MOST_NEURONS) < 0.6, \
            "above n = N each neuron learns less, and the layer forgets less"
        assert intersection_of(layers[MOST_NEURONS]) > intersection_of(layers[MAIN_LAYER]), "with more copies the LFI moves to bigger differences"
        assert furthest_from_calculated(summaries, weights, task, summary["steps"]["factor"]) < (0.02 if task != "language" else 0.08), \
            "the calculation gives the forgetting for every number of added neurons"
        # 5. the size of the layer
        at_example = [shares_at_gap(layers[f"{size}x2"], EXAMPLE)[0] for size in (4, 64)]
        assert at_example[0] > at_example[1], "the same difference gives a bigger layer a smaller part of its learning"
        # 6. the best difference
        at_half = shares_at_half_of_intersection(list(layers.values()))
        assert 70 < np.median(at_half[:, 0]) < 95 and 6 < np.median(at_half[:, 1]) < 14, "half of the LFI: most learning, little forgetting"
        jumps = [middle(loss_right_after_adding(layer, part * intersection_of(layer)) for layer in layers.values()) for part in (0.5, 1)]
        assert jumps[0] < 0.05 and jumps[1] > 0.25, "the loss does not jump at half of the LFI, and jumps at the LFI"
    for task in SMOOTH_TASKS:
        of_sizes = [letters[task][f"{size}x2"] for size in TABLE_SIZES]
        waitings, of_one_neuron = [of_layer["W"] for of_layer in of_sizes], [of_layer["G"] / size for of_layer, size in zip(of_sizes, TABLE_SIZES)]
        assert waitings == sorted(waitings) and of_one_neuron == sorted(of_one_neuron, reverse=True), \
            "in a bigger layer one neuron learns less and the waiting is longer"
    text = summaries["language"]["layers"]
    for name, layer in text.items():
        assert (max(layer["learning"]) < layer["learning_without_growth"]) == (size_of(name) >= 32), \
            "on text, layers from 32 neurons learn less than without growing"
    assert text[MAIN_LAYER]["learning"][0] < 0 < text[MAIN_LAYER]["learning_without_growth"], "on text exact copies end worse than before"
    half_of_text = [measured_part_of_forgetting(text, name) for name in HALF_AS_MANY if size_of(name) >= 16]
    assert half_of_text == sorted(half_of_text, reverse=True) and half_of_text[0] < 0.45, \
        "big text layers forget less than half with half as many neurons"
    for task in TASKS:
        with_two_copies = calculated_with_two_copies(weights, task, 8)
        assert abs(with_two_copies - measured_part_of_forgetting(summaries[task]["layers"], "8x3")) < 0.012, \
            "with the shift, the calculation gives the measured forgetting for two copies of every neuron"
    together_of_text = [together_by_one_by_one(weights, "language", size) for size in TABLE_SIZES]
    assert together_of_text == sorted(together_of_text) and together_of_text[-1] > 3, "text neurons shift the signal in the same direction"
    assert all(abs(together_by_one_by_one(weights, "synthetic", size) - 1) < 0.02 for size in TABLE_SIZES), "made-up neurons forget on their own"
    widest = [widest_place(layer) / intersection_of(layer) for layer in all_layers(summaries)]
    assert 0.45 <= middle(widest) <= 0.55, "learning is furthest ahead of forgetting at half of the LFI"
    crossings = crossings_as_part_of_intersection(summaries)
    assert len(crossings) >= 0.9 * len(all_layers(summaries)) and 0.8 < middle(crossings) < 1.5, "the loss jump crosses the learning near the LFI"
    for task, summary in summaries.items():
        power, layers = POWERS[ACTIVATIONS[task]], summary["layers"]
        assert middle(error_of_mirror(layer, power) for layer in layers.values()) > 0.08, "learning is not the mirror image of forgetting"
        assert best_power_of_learning(layers["96x2"]) > 2 * best_power_of_learning(layers["2x2"]), "the best power grows with the layer"
        forgotten = np.median(shares_for_accepted_forgetting(summary, power, 0.2), axis=0)[1]
        assert (19 < forgotten < 21.5) if power == 3 else (20 < forgotten < 30), "the difference for 20% of the forgetting gives about that"
    made_up, of_made_up = summaries["synthetic"], letters["synthetic"]
    steady = formula_by_measured_intersection(made_up, of_made_up, POWERS["tanh"], STEADY_SIZES)
    assert 0.8 < min(steady) and max(steady) < 1.25, "on made-up data one k gives the LFI of layers of 4 to 32 neurons"
    for task, summary in summaries.items():
        power, layers = POWERS[ACTIVATIONS[task]], summary["layers"]
        formula = range_of_most(formula_by_measured_intersection(summary, letters[task], power, list(layers)))
        typical = middle(map(intersection_of, layers.values()))
        plain_guess = range_of_most(typical / intersection_of(layer) for layer in layers.values())
        closer = formula[1] / formula[0] < plain_guess[1] / plain_guess[0]
        assert closer == (task == "synthetic"), "the formula with one k is closer than the typical LFI only on made-up data"
    text_costs = [cost_of_forgetting(summaries["language"]["layers"][name], letters["language"][name], POWERS["GELU"]) for name in ("4x2", "64x2")]
    assert text_costs[0] > 50 * text_costs[1], "on text the same forgetting costs much less in a bigger layer"
    example = example_of_rule(summaries, letters, weights)
    assert abs(example["bought"] / example["bought_measured"] - 1) < 0.2, "more forgetting buys the learning that the formula says"
    for line in example_of_rule(summaries, letters, weights)["lines"]:
        assert abs(line["learning"] / line["measured_learning"] - 1) < 0.1 and abs(line["forgetting"] / line["measured_forgetting"] - 1) < 0.15, \
            "the example of the rule is close to the measured means"


def partial_line(summaries: dict, weights: dict) -> str:
    going = [f"the main trainings of {TASKS[task]}" for task, summary in summaries.items() if summary["status"] == "running"]
    if weights["status"] == "running":
        going.append(f"the calculation ({weights['done']} of {weights['total']} networks, updated {weights['updated_at']})")
    return f"\nPartial: still going: {'; '.join(going)}.\n" if going else ""


def context_and_setup(long: dict, summaries: dict, weights: dict) -> str:
    at_half = np.median(shares_at_half_of_intersection(all_layers(summaries)), axis=0)
    return f"""# Experiment 023: one rule for learning and forgetting when neurons are added to a layer
{partial_line(summaries, weights)}
## Context

Adding neurons to a layer makes copies of its neurons. Experiment 020 showed that exact copies learn nothing new: they get the same correction in every training step, so they stay the same forever. So the copies must differ a little. The size of this change is the **difference**, written **d**. A bigger difference lets the new neurons learn sooner, but the layer also forgets more of what it knew. This experiment looks for one simple rule: how much does a layer learn, and how much does it forget, when it gets n neurons with a given difference?

> [!NOTE] In short, for a layer that gets at most as many neurons as it has. **Forgetting is calculated from the weights**, without any training: `forgetting(d) = n × c × d^p`, where d is the difference and p is 4 (3 with ReLU). **Learning** rises like a logarithm of the difference; its two letters are measured in a training. **Every added neuron brings the same** learning and the same forgetting. The difference with the most learning is called the **LFI** (learning–forgetting intersection). **The best difference is half of the LFI:** there a layer typically got {at_half[0]:.0f}% of its highest learning with {at_half[1]:.0f}% of the forgetting it has at the LFI. Figure 2 shows all of this on one example.

## Setup

In every run the same thing happens: a small network with one hidden layer is trained, neurons are added to this layer, and the network trains again. There are no other actions.

Each added neuron is a copy of one neuron of the layer. A copy gets the same weights from the layer before, so it gives the same value as its original. The weight to the next layer is split between the original and its copies, so the next layer gets the same sum as before, and the network gives exactly the same answers.

![One neuron and its exact copy, with a number on every connection](/assets/experiments/{COPY_CHART})

> [!CAPTION] Figure 1. How one neuron is copied, with made-up numbers on every connection. Left: before. Right: neuron n1 (red) gets an exact copy n1' (green). Both get 0.6 and 0.4 from the inputs, so both give 0.8. The weight 1.5 to the output is split into 0.75 and 0.75, so together they still send 0.6 + 0.6 = 1.2, and the output stays 1.3. Here each neuron gives the weighted sum of its inputs; with ReLU it is the same, because every sum is positive.

Three things change between the runs:

- **Difference (d):** how much each copy is changed, as a part of the neuron's own size. With d = 0 the copies are exact. With d = 0.1 the change is 10% of the neuron. The changes of the copies of one neuron cancel each other out: with one copy, the change is added to the copy and taken away from the original.
- **Added neurons (n):** how many neurons the layer gets. With n = N every neuron gets one copy. With fewer, only n of the neurons get a copy. With more, neurons get two or more copies.
- **Layer size (N):** how many neurons the layer has before.

Two things are measured:

- **Learning:** how much the loss improves after adding the neurons: the loss right before adding them minus the loss after the training that follows. 0 means that this training brought nothing. Both losses are measured on validation data, which the network does not train on.
- **Forgetting:** how much adding the neurons changed the signal that the next layer gets from this layer, before any training. It is given in % of how much this signal normally varies from example to example. 0 means exactly the same signal.

Exact copies can learn nothing new, so we also use one more name:

- **What the new neurons learn:** the learning minus the learning of the same layer with exact copies. This is what the difference brought.

There are four tasks:

- **Made-up data:** copy the numbers that a bigger random network gives (tanh, trained with Adam).
- **Images, Adam** and **Images, SGD:** say which of 10 kinds of clothes is in a Fashion-MNIST picture (ReLU). The same data, trained with two different optimizers.
- **Text:** guess the next token of a TinyStories text from the two tokens before it (GELU, trained with Adam).

**Every dot and every result in this report is a mean value** over many small networks. Each network starts from other random weights. The results come from three parts:

{parts_table(long, summaries, weights)}

> [!CAPTION] Table 1. The three parts of the experiment. The first two train the network after adding the neurons; the calculation only adds them and looks at the layer.
"""


def the_rule(summaries: dict, letters: dict, weights: dict) -> str:
    example = example_of_rule(summaries, letters, weights)
    half, whole = example["lines"]
    layer, calculated = summaries[EXAMPLE_TASK]["layers"][MAIN_LAYER], weights["tasks"][EXAMPLE_TASK]["layers"][MAIN_LAYER]
    size, gap, power = example["size"], example["gap"], example["p"]
    typical = [middle(ratios_of_networks(weights, task, factor)) for task in TASKS for factor in ("1.5", "2", "3")]
    few = FEWER_NEURONS[0]
    of_few = [measured_part_of_forgetting(summary["layers"], few) for summary in summaries.values()]
    crossings = crossings_as_part_of_intersection(summaries)
    at_half = np.median(shares_at_half_of_intersection(all_layers(summaries)), axis=0)
    accepted = 0.2
    made_up, of_made_up = summaries["synthetic"], letters["synthetic"]
    steady_costs = [cost_of_forgetting(made_up["layers"][name], of_made_up[name], POWERS["tanh"]) for name in STEADY_SIZES]
    steady_formula = formula_by_measured_intersection(made_up, of_made_up, POWERS["tanh"], STEADY_SIZES)
    steady_meeting = [meeting_of_cost_and_learning(made_up["layers"][name], middle(steady_costs)) / intersection_of(made_up["layers"][name])
                      for name in STEADY_SIZES]
    text_costs = [cost_of_forgetting(summaries["language"]["layers"][name], letters["language"][name], POWERS["GELU"]) for name in ("4x2", "64x2")]
    usual = sum(0.25 <= intersection_of(layer) <= 1 for layer in all_layers(summaries))
    return f"""## The rule in four steps

We look for two functions of the difference d: `forgetting(d)` and `learning(d)`. With both, the difference can be chosen. The rule is for a layer of **N** neurons that gets **n** new neurons, with n at most N.

One typical example goes through all four steps: a text layer of N = {size} neurons that gets n = {size} new neurons and then trains for {example['steps']} steps.

![The four steps on the example layer: forgetting, learning, and both with the LFI](/assets/experiments/{FOUR_STEPS_CHART})

> [!CAPTION] Figure 2. The four steps on the example layer. Left: forgetting; each dot is the mean of {calculated['networks']} networks, the line is the formula of step 1. Middle: what the new neurons learn; each dot is the mean of {layer['networks']} networks, the line is the formula of step 2 (dashed above half of the LFI, where it was not fitted). Right: both in % of their value at the LFI, up to 1.5 times the LFI.

### Step 1: forgetting, from the weights alone

- `forgetting(d) = n × c × d^p`

The letters:

- **n:** the number of added neurons.
- **d:** the difference.
- **p is a constant of the activation:** 4 for tanh and GELU, 3 for ReLU. The calculation at the end of the report shows why: an activation with a smooth curve gives 4, and an activation with a corner gives 3. We measured only these three activations; for others this is a prediction.
- **c is one number of the layer:** how much the layer forgets for one added neuron. No training is needed for it.

How to get c. Call the weights of the layer before the change **W**, and after the change **W'**. W' is made once: n neurons are added with a small difference, for example d = {TRIAL_GAP:g}. W' has more neurons than W, so the two cannot be subtracted directly. They are compared by what the layer sends on for the same examples:

- `c = mean of |signal(W', x) - signal(W, x)|² / (variation × n × d^p)`

The letters:

- **x:** one example. The mean goes over many examples.
- **signal(W, x):** what the next layer gets from this layer for the example x, with the weights W.
- **variation:** how much signal(W, x) varies from example to example. It makes c a part of the layer's signal.
- **n, d, p:** the number of added neurons and the difference used for W', and the power.

It is done once. After that the formula gives the forgetting for every other d. The difference must be small here, because the formula is exact only for small differences (check 2).

c can also be calculated from the weights of the old layer alone, with the formulas at the end of the report. Both give the same: the measured forgetting was typically {span(typical, '.2f')} times the calculated one.

Does it matter which neuron is copied? For a single neuron yes: every neuron has its own value, and c is their mean. For several neurons it evens out: {added_to(few)} of {size_of(few)} neurons brought {span(of_few, '.2f')} of the forgetting of all {size_of(few)}.

In the example c = {plain(example['c'])}% and p = {power}, so `forgetting(d) = {size} × {plain(example['c'])}% × d^{power}`. At d = {gap:g} this is {plain(whole['forgetting'])}% of the layer's signal; measured: {plain(whole['measured_forgetting'])}%.

### Step 2: learning, from a training

- `learning(d) = n × g × log10(1 + (d / s)²) / 2`

This is what the new neurons learn. The letters:

- **s, the start:** the difference at which the copies are just different enough to learn in this training. Below s the new neurons learn almost nothing.
- **g:** how much one new neuron learns for every 10 times bigger difference, above s. There the formula is simply `n × g × log10(d / s)`.

Where g and s come from:

- **They are measured, not calculated.** The grown layer is trained with several differences, and the formula is fitted to the results. We do not know yet how to get them from the weights.
- **s depends on the length of the training.** During the training the copies move apart by themselves, so in a longer training a smaller difference is enough. s gets 10 times smaller every **W** training steps. So a 10 times smaller difference learns the same, W steps later.

**Learning depends on forgetting.** Both formulas have d in them. Without d, above s:

- `learning = n × g × log10(forgetting(d) / forgetting(s)) / p`

So 10 times more forgetting always buys the same amount of learning, `n × g / p`. The first bit of forgetting buys a lot of learning, and later the same learning costs 10 times more forgetting.

In the example g = {plain(example['g'])}, s = {plain(example['s'])} and W = {example['W']:.0f} steps, so `learning(d) = {size} × {plain(example['g'])} × log10(1 + (d / {plain(example['s'])})²) / 2`. At d = {gap:g} this is {whole['learning']:.3f} in the units of the loss; measured: {whole['measured_learning']:.3f}. Between d = {gap / 2:g} and d = {gap:g} the forgetting grew {2**power} times, and the learning grew by {example['bought']:.3f}; measured: {example['bought_measured']:.3f}.

### Step 3: the LFI

The **LFI** (learning–forgetting intersection) is the difference with the most learning. Below it, a bigger difference brings more learning. Above it, the forgetting takes away more than the new neurons bring, and the learning falls.

To find it we set forgetting against learning. They have different units, so one more letter is needed:

- **k:** how much loss one unit of forgetting costs after the training.
- `k × forgetting(d) = learning(d)` is where the two lines meet.
- The most learning is a bit earlier, where the two lines rise equally fast. With the formulas of steps 1 and 2 this is

- `LFI = (g / (2.3 × p × k × c))^(1/p)`

What the formula says, and what we measured:

- **n is not in it.** The LFI does not depend on how many neurons are added. Measured: it stayed where it was with 2, 4, 6 and 8 added neurons (check 4).
- **On made-up data it works.** There k was about the same in layers of {size_of(STEADY_SIZES[0])} to {size_of(STEADY_SIZES[-1])} neurons: forgetting 1% of the signal cost {span(steady_costs, '.2f')}% of the loss. With one k for all of them, the formula gave {span(steady_formula, '.2f')} times the measured LFI. The two lines met at {span(steady_meeting, '.1f')} times the LFI.
- **On text and images it does not work yet.** There k is not one number: in a bigger layer the same forgetting costs much less. On text, forgetting 1% of the signal cost {plain(text_costs[0])}% of the loss in a layer of 4 neurons and {plain(text_costs[1])}% in a layer of 64. So there the LFI is still read from the measured learning.
- **In practice it is in a narrow range:** between 0.25 and 1 in {usual} of {len(all_layers(summaries))} layers. In the example it is {example['intersection']:g}.

### Step 4: the best difference

The useful differences are between s and the LFI. Where exactly depends on how much forgetting is accepted:

- `d = LFI × f^(1/p)`
- **f:** the accepted forgetting, as a part of the forgetting at the LFI.

Half of the LFI is a good default. There f = (1/2)^p: 6% with p = 4 and 12.5% with p = 3, and a layer typically got {at_half[0]:.0f}% of its highest learning. In the example the LFI is {example['intersection']:g}, so d = {gap:g}. Accepting {100 * accepted:.0f}% of the forgetting gives d = {example['intersection']:g} × {accepted:g}^(1/{power}) = {example['intersection'] * accepted ** (1 / power):.2f}.

### What is calculated and what is measured

- **p:** a constant of the activation.
- **c:** calculated from the weights, before anything is added.
- **g, s and W:** measured in trainings of the grown layer with several differences.
- **k:** measured. It is the same in different layers only on made-up data.
- **LFI:** from the formula of step 3 where k is known; otherwise measured, as the difference with the most learning.

The next sections check every step on all results.
"""


def preparing(long: dict, summaries: dict) -> str:
    lowest_end = min(lowest_end_of_usual_gaps(result) for result in long.values())
    exact_ends = [100 * part_of_most_learning_at_the_end(result)[0] for result in long.values()]
    steps = [summary["layers"][MAIN_LAYER]["steps"][-1] for summary in summaries.values()]
    moving_apart = [steps_for_ten_times_the_distance(long[task]) for task in TASKS]
    layers = all_layers(summaries)
    usual = sum(0.25 <= intersection_of(layer) <= 1 for layer in layers)
    main, text = summaries["images"]["layers"][MAIN_LAYER], summaries["language"]["layers"][MAIN_LAYER]
    return f"""## Does the rule hold?

### 1. Preparing the meta parameters

Two values must be known before we can compare anything: how long the network trains after adding the neurons, and which differences are worth looking at.

#### How long should the network train?

We added 4 neurons to layers of 4 neurons with {len(long['language']['differences'])} different differences, trained all of them for 3,000 to 9,000 steps, and kept measuring the learning.

![Learning during the long training for four differences](/assets/experiments/{LONG_CHART})

> [!CAPTION] Figure 3. Learning during the long training, for exact copies and for three differences that are 100 times apart. Each line is the mean of {long['images']['seeds']} networks ({long['language']['seeds']} for text). Shown is the start of the training, until a bit after the smallest difference has reached 90% of its final learning.

**Answer: short enough to still see a difference between the differences.** After a long training almost every difference ends at the same place: from 0.000001 to 0.56, every one reached at least {int(100 * lowest_end)}% of the most learning. A smaller difference only starts later. Exact copies never start: they ended with {span(exact_ends)}% of the most learning.

The delay is regular: every time the difference gets 10 times smaller, the learning comes the same number of steps later. This number is the letter W of step 2.

{waiting_table(long)}

> [!CAPTION] Table 2. The number of training steps until a difference has brought half of its final learning, for three differences that are 100 times apart. The last column is the slope of a straight line through the 11 differences below 0.04. Each value is the mean of {long['images']['seeds']} networks ({long['language']['seeds']} for text).

The copies really move apart during this time. In the same trainings the distance between a neuron and its copy grew 10 times in {together(moving_apart)} steps on the four tasks (the middle network, for differences up to 0.00001). On made-up data this is the number of Table 2. On text and on images with SGD it is a bit less, and on images with Adam less than half of it.

So the main trainings are short, {min(steps)} to {max(steps)} steps: there the differences still differ, and the rule can be checked.

#### Which differences are worth looking at?

Now neurons are added with {len(main['gaps'])} differences from 0 to 2, and every network trains only for the short training.

![Learning and forgetting past the LFI in layers of 4, 16 and 64 neurons](/assets/experiments/{SIZE_INTERSECTION_CHART})

> [!CAPTION] Figure 4. Learning and forgetting in layers of 4, 16 and 64 neurons (rows) that get as many new neurons as they have, for differences up to 1, or up to twice the LFI when it is bigger. Each dot is the mean of {main['networks']} networks ({text['networks']} for text); for forgetting also of {summaries['images']['settings']['random_changes']} random changes. Both are in % of their value at the LFI (dashed line), so both lines pass through 100% there. For learning, 0% is what exact copies reach. The lines only connect the dots.

**Answer: those from 0 to the LFI.** Learning rises with the difference only up to one place, and falls after it, while forgetting grows faster and faster. We call this place the **LFI**, the learning–forgetting intersection: the difference with the most learning. It was between 0.25 and 1 in {usual} of the {len(layers)} layers. Above the LFI a layer learns less and forgets more, so **from here on we look only at differences from 0 to the LFI.**
"""


def forgetting_check(summaries: dict, weights: dict) -> str:
    typical = [middle(ratios_of_networks(weights, task, factor)) for task in TASKS for factor in ("1.5", "2", "3")]
    powers = {smooth: [power_for_small_gaps(layer) for task, summary in summaries.items() if (ACTIVATIONS[task] != "ReLU") == smooth
                       for layer in summary["layers"].values()] for smooth in (True, False)}
    relu_away = max(abs(1 - measured_part_of_formula(weights, task, gap)) for task in TASKS if ACTIVATIONS[task] == "ReLU"
                    for gap in (0.1, 0.2, 0.3, 0.5))
    lower = {task: [100 * (1 - measured_part_of_formula(weights, task, gap)) for gap in (0.2, 0.5)] for task in SMOOTH_TASKS}
    networks = weights["tasks"]["language"]["layers"][MAIN_LAYER]["networks"]
    return f"""### 2. Forgetting

What we check: can the forgetting of a layer be calculated from its weights, before any neuron is added?

For {networks} networks of every layer size we calculated c from the weights, and then measured the forgetting of the same networks with {len(weights['gaps'])} differences. The last section of this report shows how the calculation works.

![Measured and calculated forgetting, from no difference to the LFI](/assets/experiments/{FORGETTING_CHART})

> [!CAPTION] Figure 5. Forgetting of a layer of 8 neurons that gets 8 more, from no difference to the LFI of this layer. Dots: the measured forgetting, each the mean of {networks} networks, and of {weights['tasks']['language']['settings']['random_changes']} random changes for each network. Line: `n × c × d^p`, with c calculated from the weights of the same networks. Nothing is fitted. The panels have different vertical scales.

{forgetting_table(summaries, weights)}

> [!CAPTION] Table 3. "Power, measured" is how fast the measured forgetting grows for differences from {SMALL_GAPS[0]:g} to {SMALL_GAPS[1]:g}: the lowest and the highest of the 35 layers of the main trainings. The last three columns are the measured forgetting divided by the calculated one at a difference of {weights['compared_gap']:g}, for layers that get half as many, as many and twice as many neurons as they have. Bold is the typical (middle) value of {5 * networks} networks, {networks} for each layer size from 4 to 64 neurons; in brackets is the range of 8 out of 10 networks.

**Answer: yes.** At a small difference the measured forgetting was typically {span(typical, '.2f')} times the calculated one. The power is the calculated one too: the measured forgetting grew with the power {span(powers[True], '.2f')} with tanh and GELU, and {span(powers[False], '.2f')} with ReLU.

Two things limit it:

- **The calculation is for small differences.** For bigger ones we compare the middle of the five layer sizes. With ReLU the measured forgetting stayed within {np.ceil(100 * relu_away):.0f}% of the calculated one up to a difference of 0.5. With GELU it was {lower['language'][0]:.0f}% lower at 0.2 and {lower['language'][1]:.0f}% lower at 0.5, and with tanh {lower['synthetic'][0]:.0f}% and {lower['synthetic'][1]:.0f}% lower. So with tanh and GELU and a big difference, the layer forgets less than the rule says.
- **Single networks differ more with ReLU** (the ranges in Table 3). There the calculation counts only the examples near the corner of ReLU, and a small network has few of them.
"""


def learning_check(long: dict, summaries: dict, letters: dict) -> str:
    errors = {task: typical_error(letters, task) for task in TASKS}
    tiny = {task: shares_at_gap(summaries[task]["layers"][MAIN_LAYER], TINY)[0] for task in TASKS}
    fitted_waiting = {task: letters[task]["4x2"]["W"] for task in TASKS}
    long_waiting = {task: waiting_for_ten_times_smaller_gap(long[task]) for task in TASKS}
    too_high = {task: 100 * (middle(formula_by_measured_at_intersection(layer, letters[task][name])
                                    for name, layer in summaries[task]["layers"].items()) - 1) for task in SMOOTH_TASKS}
    main, text = summaries["images"]["layers"][MAIN_LAYER], summaries["language"]["layers"][MAIN_LAYER]
    mirror = [100 * middle(error_of_mirror(layer, POWERS[ACTIVATIONS[task]]) for layer in summary["layers"].values())
              for task, summary in summaries.items()]
    best_powers = [[best_power_of_learning(summary["layers"][name]) for summary in summaries.values()] for name in ("2x2", "96x2")]
    return f"""### 3. Learning

What we check: does the learning formula give what the new neurons learn, at every difference and at every moment of the training?

For every layer we fitted the formula to all differences up to half of the LFI, at {len(main['steps']) - 1} moments of the training at once. This gives g, W and the start s at every moment; the tables show s at the end of the training.

![Measured learning and the learning formula, from no difference to the LFI](/assets/experiments/{LEARNING_CHART})

> [!CAPTION] Figure 6. Learning of a layer of 8 neurons that gets 8 more, at the end of the training, from no difference to the LFI. Dots: the measured learning in the units of the loss, each the mean of {main['networks']} networks ({text['networks']} for text). Line: the learning of exact copies plus the learning formula. It is solid up to half of the LFI, where its letters were fitted, and dashed above. The panels have different vertical scales.

{letters_table(summaries, letters)}

> [!CAPTION] Table 4. The letters of the learning formula for a layer of 8 neurons that gets 8 more; s is the start at the end of the training. "Typical error" is the typical distance of the formula from the measured means, in % of the highest of them: for this layer, and the middle value of all 35 layers. "Learning of exact copies" is in the units of the loss.

**Answer: on made-up data and text yes, up to half of the LFI. On images only roughly.**

- **Made-up data and text:** the formula was typically {errors['synthetic']:.1f}% and {errors['language']:.1f}% of the highest learning away from the measured means.
- **Images:** it was {errors['images']:.1f}% and {errors['images_sgd']:.1f}% away. With ReLU the new neurons learn at once: a difference of {TINY:g} already brought {tiny['images']:.0f}% and {tiny['images_sgd']:.0f}% of the highest learning, and {tiny['synthetic']:.1f}% and {tiny['language']:.1f}% on made-up data and text. One waiting does not describe this. For a layer of 4 neurons the fit gave W = {fitted_waiting['images']:.0f} and {fitted_waiting['images_sgd']:.0f} steps, and the long training {long_waiting['images']:.0f} and {long_waiting['images_sgd']:.0f}. On text the two are close: {fitted_waiting['language']:.0f} and {long_waiting['language']:.0f} steps.
- **Above half of the LFI the formula is too high:** at the LFI typically by {too_high['synthetic']:.0f}% on made-up data and {too_high['language']:.0f}% on text. The measured learning stops rising there, and the formula keeps rising.
- **Learning is not the mirror image of forgetting.** Up to the LFI, forgetting rises like `(d / LFI)^p`. Its mirror image would be a learning that rises like `(d / LFI)^(1/p)`, with nothing to measure. We tried it: it was typically {span(mirror)}% of the highest learning away from the measured means, on the four tasks. The power that fits best is not one number: it was at most {max(best_powers[0]):.2f} in layers of 2 neurons and {span(best_powers[1], '.2f')} in layers of 96. So forgetting alone does not give the learning. The start s is needed, and it comes from the training.
- **The learning of exact copies comes on top** (last column of Table 4), because the formula gives only what the new neurons learn. On text it is negative: a layer of 8 neurons with exact copies ended {-text['learning'][0]:.3f} worse than before adding, while the same network without new neurons got {text['learning_without_growth']:.3f} better. So on text, adding neurons costs something first. We did not test why; a likely reason is that a split neuron trains with other step sizes than a whole one.
"""


def added_neurons_check(summaries: dict, weights: dict) -> str:
    layers = {task: summary["layers"] for task, summary in summaries.items()}
    learned = [span([measured_part_of_learning(of_task, name) for of_task in layers.values()], ".2f") for name in FEWER_NEURONS]
    forgotten = [span([measured_part_of_forgetting(of_task, name) for of_task in layers.values()], ".2f") for name in FEWER_NEURONS]
    intersectiones = [span([intersection_of(layers[task][name]) for name in (*FEWER_NEURONS, MAIN_LAYER)], "g") for task in TASKS]
    most_learned = [measured_part_of_learning(of_task, MOST_NEURONS) for of_task in layers.values()]
    most_forgotten = [measured_part_of_forgetting(of_task, MOST_NEURONS) for of_task in layers.values()]
    furthest = {task: furthest_from_calculated(summaries, weights, task, summaries[task]["steps"]["factor"]) for task in TASKS}
    half = {smooth: [measured_part_of_learning(layers[task], name) for task in TASKS if (task in SMOOTH_TASKS) == smooth
                     for name in HALF_AS_MANY] for smooth in (True, False)}
    half_forgotten = [measured_part_of_forgetting(layers[task], name) for task in TASKS if task != "language" for name in HALF_AS_MANY]
    text_forgotten = [measured_part_of_forgetting(layers["language"], name) for name in HALF_AS_MANY if size_of(name) >= 16]
    text_together = [together_by_one_by_one(weights, "language", size) for size in (8, 32, 64)]
    made_up_together = [together_by_one_by_one(weights, "synthetic", size) for size in TABLE_SIZES]
    main, text = layers["images"][MAIN_LAYER], layers["language"][MAIN_LAYER]
    size, most = size_of(MAIN_LAYER), added_to(MOST_NEURONS)
    return f"""### 4. The number of added neurons

What we check: does every added neuron bring the same learning and the same forgetting?

A layer of {size} neurons got 2 to {most} new neurons. With fewer than {size}, only some of its neurons get a copy. With more, neurons get more than one copy, up to four.

![Learning and forgetting past the LFI in a layer of 8 neurons that gets 4, 16 and 32 neurons](/assets/experiments/{ADDED_INTERSECTION_CHART})

> [!CAPTION] Figure 7. Learning and forgetting in a layer of 8 neurons that gets 4, 16 and 32 new neurons (rows), for differences up to 1, or up to twice the LFI when it is bigger. Each dot is the mean of {main['networks']} networks ({text['networks']} for text); for forgetting also of {summaries['images']['settings']['random_changes']} random changes. Both are in % of their value at the LFI (dashed line). For learning, 0% is what exact copies reach.

![Learning and forgetting from no difference to the LFI in a layer of 8 neurons that gets 4, 16 and 32 neurons](/assets/experiments/{ADDED_RISE_CHART})

> [!CAPTION] Figure 8. The same layers from no difference to the LFI. 100% is the mean at the LFI; for learning, 0% is what exact copies reach. The dotted line is a difference of {EXAMPLE:g}.

![Learning and forgetting for every number of added neurons](/assets/experiments/{ADDED_CHART})

> [!CAPTION] Figure 9. A layer of 8 neurons that gets 2 to 32 new neurons. Top: what the new neurons learn at the LFI. Bottom: the forgetting at a difference of {SMALL_GAPS[1]:g}. Both are a part of their value with 8 added neurons, and each dot is the mean of {main['networks']} networks ({text['networks']} for text). Dotted line: every added neuron brings the same. Black line: the forgetting calculated for neurons that forget on their own. The thin vertical line is where the layer gets as many neurons as it has.

**Answer: yes, as long as the layer gets at most as many neurons as it has.**

- **Up to n = N both grow with n.** With 2, 4 and 6 added neurons the new neurons learned {learned[0]}, {learned[1]} and {learned[2]} of what 8 learned, and the layer forgot {forgotten[0]}, {forgotten[1]} and {forgotten[2]} of what it forgot with 8. The LFI stayed where it was: {intersectiones[0]} on made-up data, {intersectiones[1]} and {intersectiones[2]} on images with Adam and SGD, and {intersectiones[3]} on text.
- **Above n = N the simple rule ends.** More neurons still learn more, but each one less: {most} added neurons learned {span(most_learned, '.1f')} times as much as 8, not 4 times. And the layer forgets less, {span(most_forgotten, '.2f')} of what it forgot with 8, because more copies of one neuron cancel their changes better. The calculation says the same (black line in Figure 9): it was at most {max(furthest[task] for task in TASKS if task != 'language'):.2f} away on made-up data and images, and {furthest['language']:.2f} on text. The black line is for neurons that forget on their own. In text they shift the signal in the same direction, and more copies do not cancel that. With the shift, the calculation gives {calculated_with_two_copies(weights, 'language', 8):.2f} for 16 added neurons on text, and {measured_part_of_forgetting(summaries['language']['layers'], '8x3'):.2f} was measured. The LFI moves to bigger differences.
- **Other layer sizes agree.** Layers of 4 to 64 neurons that got half as many new neurons learned {span(half[True], '.2f')} of what as many learned on made-up data and text, and {span(half[False], '.2f')} on images. On made-up data and images they forgot {span(half_forgotten, '.2f')} of what the layer forgot with as many.
- **Big text layers forget differently.** In text layers of 16, 32 and 64 neurons, half as many neurons brought only {together(text_forgotten, '.2f')} of the forgetting, not 0.5. In text the neurons shift the signal in the same direction, so together they forget more than the sum of what each one forgets alone: {text_together[0]:.1f} times as much in a layer of 8 neurons, {text_together[1]:.1f} times in a layer of 32 and {text_together[2]:.1f} times in a layer of 64. On made-up data it is {span(made_up_together, '.1f')} times in every layer. The calculation has this in it and stays right (Table 3). Only the simple "times n" says too much forgetting there, when the layer gets fewer neurons than it has.
"""


def size_check(summaries: dict, letters: dict, weights: dict) -> str:
    layers = {task: summary["layers"] for task, summary in summaries.items()}
    together_learned = {task: [letters[task][f"{size}x2"]["G"] for size in (4, 8, 16)] for task in SMOOTH_TASKS}
    waitings = {task: [letters[task][f"{size}x2"]["W"] for size in (4, 64)] for task in SMOOTH_TASKS}
    at_example = {task: [shares_at_gap(layers[task][f"{size}x2"], EXAMPLE)[0] for size in (4, 64)] for task in TASKS}
    text = layers["language"]["32x2"]
    main, text_main = layers["images"][MAIN_LAYER], layers["language"][MAIN_LAYER]
    starts = {task: [start_at_the_end(layers[task][f"{size}x2"], letters[task][f"{size}x2"]) for size in (4, 64)] for task in SMOOTH_TASKS}
    return f"""### 5. The size of the layer

What we check: are the letters of the rule the same in a bigger layer?

Layers of 2 to 96 neurons got as many new neurons as they had.

![Learning and forgetting from no difference to the LFI in layers of 4, 16 and 64 neurons](/assets/experiments/{SIZE_RISE_CHART})

> [!CAPTION] Figure 10. Learning and forgetting from no difference to the LFI in layers of 4, 16 and 64 neurons (rows) that get as many new neurons as they have. Each dot is the mean of {main['networks']} networks ({text_main['networks']} for text). 100% is the mean at the LFI; for learning, 0% is what exact copies reach. The lines only connect the dots. The dotted line is a difference of {EXAMPLE:g}.

{sizes_table(summaries, letters, weights)}

> [!CAPTION] Table 5. The letters of the rule in layers of different size that get as many new neurons as they have, on the two tasks where the learning formula fits well. c is in % of the layer's signal, s is the start at the end of the training, W is in training steps. "Learning at d = {EXAMPLE:g}" is what the new neurons learn there, as a part of their highest learning.

**Answer: no. The rule holds in every layer, but its letters belong to the layer.** In a bigger layer:

- **One neuron learns less.** All new neurons together learned about the same in layers of 4 to 16 neurons: N × g was {span(together_learned['synthetic'], '.2f')} on made-up data and {span(together_learned['language'], '.2f')} on text. So each neuron gets a smaller part of it.
- **The copies need longer to move apart.** Between 4 and 64 neurons W grew from {waitings['synthetic'][0]:,.0f} to {waitings['synthetic'][1]:,.0f} steps on made-up data, and from {waitings['language'][0]:,.0f} to {waitings['language'][1]:,.0f} on text. So after the same training the start s is higher: it went from {plain(starts['synthetic'][0])} to {plain(starts['synthetic'][1])} on made-up data, and from {plain(starts['language'][0])} to {plain(starts['language'][1])} on text.

So the same difference gives a bigger layer a smaller part of its learning. On text a difference of {EXAMPLE:g} gave a layer of 4 neurons {at_example['language'][0]:.0f}% of its highest learning, and a layer of 64 neurons {at_example['language'][1]:.0f}%. On images it was {at_example['images'][0]:.0f}% and {at_example['images'][1]:.0f}% with Adam, {at_example['images_sgd'][0]:.0f}% and {at_example['images_sgd'][1]:.0f}% with SGD. On made-up data it changed little: {at_example['synthetic'][0]:.0f}% and {at_example['synthetic'][1]:.0f}%. A bigger layer needs a bigger difference or a longer training.

> [!NOTE] On text, growing did not pay off for layers of 32 neurons and more in this training. They ended behind a network that did not grow at all, at every difference: with 32 neurons the highest learning was {max(text['learning']):.3f}, and {text['learning_without_growth']:.3f} without growing. The new neurons did learn, {learning_of_new_neurons(text).max():.3f} more than exact copies, but exact copies ended {-text['learning'][0]:.3f} worse than before adding. The rule gives what the new neurons learn, not whether growing pays off.
"""


def best_gap_check(summaries: dict, letters: dict) -> str:
    layers = all_layers(summaries)
    at_half = shares_at_half_of_intersection(layers)
    learned, forgotten = range_of_most(at_half[:, 0]), range_of_most(at_half[:, 1])
    forgotten_of_task = [float(np.median(shares_at_half_of_intersection(list(summary["layers"].values()))[:, 1])) for summary in summaries.values()]
    widest = [widest_place(layer) / intersection_of(layer) for layer in layers]
    jumps = [[100 * middle(loss_right_after_adding(layer, part * intersection_of(layer)) for layer in summary["layers"].values())
              for summary in summaries.values()] for part in (0.5, 1)]
    start = {task: np.median(shares_without_intersection(summary), axis=0) for task, summary in summaries.items()}
    relu_intersectiones = [middle(map(intersection_of, summaries[task]["layers"].values())) for task in TASKS if ACTIVATIONS[task] == "ReLU"]
    main, text = summaries["images"]["layers"][MAIN_LAYER], summaries["language"]["layers"][MAIN_LAYER]
    crossings = crossings_as_part_of_intersection(summaries)
    of_tasks = [middle(crossing_of(layer) / intersection_of(layer) for layer in summary["layers"].values() if crossing_of(layer) is not None)
                for summary in summaries.values()]
    accepted = {task: np.median(shares_for_accepted_forgetting(summary, POWERS[ACTIVATIONS[task]], 0.2), axis=0)
                for task, summary in summaries.items()}
    return f"""### 6. The LFI and the best difference

What we check: is the LFI where forgetting catches up with learning, and where between 0 and the LFI should the difference be?

To compare the two directly, both are counted in the units of the loss: what the new neurons learn after the training, and how much the loss jumps up right after the neurons are added.

![What the new neurons learn and the loss jump right after adding, in the units of the loss](/assets/experiments/{CROSSING_CHART})

> [!CAPTION] Figure 12. A layer of 8 neurons that gets 8 more. Blue: what the new neurons learn after the training. Orange: how much higher the loss is right after adding the neurons, before any training. Both are in the units of the loss, and each dot is the mean of {main['networks']} networks ({text['networks']} for text). Below 0 the loss got better right after adding. The dashed line is the LFI. The orange line leaves the panel at the top.

**Answer for the LFI: roughly.** The two lines crossed typically at {middle(crossings):.1f} times the LFI, and in 8 of 10 layers between {range_of_most(crossings)[0]:.1f} and {range_of_most(crossings)[1]:.1f} times. On the four tasks the typical place was {together(of_tasks, '.1f')} times the LFI. So the crossing shows where the LFI is, but it does not give it exactly: the most learning is where the two lines rise equally fast, not where they meet.

**The formula of step 3** needs one k for a whole task. We took the middle k of all 35 layers of a task and compared the formula with the measured LFI:

{formula_table(summaries, letters)}

> [!CAPTION] Table 6. The formula `LFI = (g / (2.3 × p × k × c))^(1/p)` with one k for all 35 layers of a task. k is given as the % of the loss before adding that forgetting 1% of the signal costs, for layers of 4 and 64 neurons. The last two columns are the range of 8 of 10 layers, as a part of the measured LFI: for the formula, and for simply taking the typical LFI of the task.

**Answer for the formula: it helps only on made-up data.** There it was closer to the measured LFI than the typical LFI of the task. On text and images it was not, because k changes with the size of the layer. We do not know yet what decides k.

![Learning and forgetting from no difference to the LFI, with half of the LFI](/assets/experiments/{BOTH_CHART})

> [!CAPTION] Figure 11. Learning and forgetting of a layer of 8 neurons that gets 8 more, from no difference to the LFI. Each dot is the mean of {main['networks']} networks ({text['networks']} for text). Both are in % of their value at the LFI; for learning, 0% is what exact copies reach. The dotted line is half of the LFI.

{best_gap_table(summaries)}

> [!CAPTION] Table 7. Half of the LFI in all 35 layers of each task; every value is the typical (middle) one. Learning and forgetting are in % of their value at the LFI. The last two columns are how much the loss changes right after adding the neurons, before any training, in % of the highest learning of the layer; plus is worse.

**Answer: half of the LFI.** There a layer typically got {np.median(at_half[:, 0]):.0f}% of its highest learning with {np.median(at_half[:, 1]):.0f}% of the forgetting. 8 of 10 layers were between {learned[0]:.0f} and {learned[1]:.0f}% of the learning, and between {forgotten[0]:.0f} and {forgotten[1]:.0f}% of the forgetting.

- **Learning comes first, forgetting comes later.** Learning rises like a logarithm, so most of it is there at half of the LFI. Forgetting rises like a power, so half of the difference leaves (1/2)^p of it: 6% with the 4th power and 12.5% with the 3rd. Measured, it was {together(forgotten_of_task)}% on the four tasks.
- **It is where learning is furthest ahead of forgetting.** With both in % of their value at the LFI, the widest place between them was typically at {middle(widest):.2f} times the LFI; in 8 of 10 layers between {range_of_most(widest)[0]:.2f} and {range_of_most(widest)[1]:.2f}.
- **The loss does not jump there.** Right after adding the neurons with half of the LFI, the loss changed by {span(jumps[0], '+.0f')}% of the highest learning. With the LFI it jumped up by {span(jumps[1])}%.

Other differences follow from the accepted forgetting, with `d = LFI × f^(1/p)`:

{accepted_forgetting_table(summaries)}

> [!CAPTION] Table 8. The difference for an accepted forgetting f, and what it gave in all 35 layers of each task; every value is the typical (middle) one. Forgetting and learning are in % of their value at the LFI.

With ReLU the measured forgetting is the accepted one. With tanh and GELU it is a bit more, {accepted['synthetic'][1]:.0f}% and {accepted['language'][1]:.0f}% instead of 20%, because close to the LFI the forgetting rises slower than the power. With 20% of the forgetting, a layer typically got {together([accepted[task][0] for task in TASKS])}% of its highest learning on the four tasks.

When the LFI of a layer is not known, a difference of {WITHOUT_INTERSECTION:g} is a good start with tanh and GELU: it typically gave {start['synthetic'][0]:.0f}% and {start['language'][0]:.0f}% of the highest learning with {start['synthetic'][1]:.0f}% and {start['language'][1]:.0f}% of the forgetting. With ReLU the LFI was higher, typically {span(relu_intersectiones, 'g')}, so {WITHOUT_INTERSECTION:g} is on the careful side there: it gave {start['images'][0]:.0f}% and {start['images_sgd'][0]:.0f}% of the highest learning with {start['images'][1]:.0f}% and {start['images_sgd'][1]:.0f}% of the forgetting.
"""


def known_and_summary(summaries: dict, letters: dict, weights: dict) -> str:
    typical = [middle(ratios_of_networks(weights, task, factor)) for task in TASKS for factor in ("1.5", "2", "3")]
    errors = {task: typical_error(letters, task) for task in TASKS}
    at_half = np.median(shares_at_half_of_intersection(all_layers(summaries)), axis=0)
    example = example_of_rule(summaries, letters, weights)
    return f"""## What was already known

We compared the results with the papers we found.

- **Identical copies stay identical** in any training with SGD ([Chen et al., 2023](https://arxiv.org/abs/2306.04251)).
- **Opposite changes** are the best small way to split a neuron in two ([Liu et al., 2019](https://arxiv.org/abs/1910.02366)).
- **A smaller difference delays the learning.** The delay grows like a logarithm, which was found in 1996 for networks whose neurons start almost alike (Biehl, Riegler and Wöhler, quoted by [Worschech and Rosenow, 2024](https://arxiv.org/abs/2410.09005)).

In these papers we did not find how forgetting depends on the size of the difference, how to calculate it from the weights, or a rule that weighs it against the learning.

## Summary

- **Step 1, forgetting, is calculated:** `forgetting(d) = n × c × d^p`. p is a constant of the activation (4 for tanh and GELU, 3 for ReLU), and c comes from the weights without any training. For small differences the measured forgetting was typically {span(typical, '.2f')} times the calculated one. With tanh and GELU and a big difference, the layer forgets less than calculated.
- **Step 2, learning, is measured:** `learning(d) = n × g × log10(1 + (d / s)²) / 2`. It was typically {errors['synthetic']:.1f}% and {errors['language']:.1f}% off on made-up data and text, and {errors['images']:.0f}% and {errors['images_sgd']:.0f}% on images. A 10 times smaller difference learns the same, W steps later.
- **Learning depends on forgetting, but not on forgetting alone.** 10 times more forgetting buys `n × g / p` more learning. The start s comes from the training, and we cannot calculate it yet.
- **Step 3, the LFI:** `LFI = (g / (2.3 × p × k × c))^(1/p)`, from setting forgetting against learning. It does not depend on n, as measured. With one k it gave the LFI only on made-up data; on text and images k changes with the layer, and the LFI is still measured.
- **Step 4, the best difference:** `d = LFI × f^(1/p)` for an accepted forgetting f. Half of the LFI typically gave {at_half[0]:.0f}% of the highest learning with {at_half[1]:.0f}% of the forgetting.
- **Every added neuron brings the same** learning and the same forgetting, as long as the layer gets at most as many neurons as it has.
- **The rule does not say whether growing pays off.** It gives what the new neurons learn. On text, layers of 32 neurons and more ended behind a network that did not grow, at every difference.
- **Limits:** g, s, W, k and the LFI are measured for a layer, not calculated, and they change with its size. Everything was measured on small networks with one hidden layer.

### How to use the rule

For a layer of N neurons:

1. **How many neurons:** at most N. Every one brings the same, so n follows from how much the layer should learn, or how much it may forget.
2. **Forgetting:** get c from the weights. Then `forgetting(d) = n × c × d^p` is known for every difference.
3. **Learning and the LFI:** train the grown layer with a few differences. This gives g, s and the LFI.
4. **The difference:** half of the LFI, or `LFI × f^(1/p)` for another accepted forgetting. When the LFI is not known, start with {WITHOUT_INTERSECTION:g}: with tanh and GELU it is about half of the LFI, and with ReLU it is on the careful side.

The example of the four steps, with half as many and with as many new neurons as the layer has, at d = {example['gap']:g}:

{example_table(example)}

> [!CAPTION] Table 9. The rule and the measured means for this layer. The letters were measured with 8 added neurons, and the row with 4 uses the same letters. Forgetting is in % of the layer's signal. Learning is what the new neurons learn, in the units of the loss.
"""


def calculation(weights: dict) -> str:
    smooth = [forgetting_with_copies(copies, "tanh", weights) for copies in (2, 3, 4)]
    relu = [forgetting_with_copies(copies, "ReLU", weights) for copies in (2, 3, 4)]
    return f"""## How the forgetting is calculated

A copy with a small change gives a slightly different value than its neuron. The changes of the copies of one neuron cancel each other out, so the first effect of the change does not reach the next layer. What is left depends on the shape of the activation:

- **A smooth activation (tanh, GELU):** what is left is the bend of the activation times the square of the change. Forgetting is the square of what is left, so it grows with d^4.
- **ReLU:** it is two straight lines, so nothing is left, except for the examples that land at its corner. How many examples are that close to the corner grows with d, and what is left of each of them grows with d too. Squared and added up, this is d^3.

For a layer where every neuron gets one copy, and a smooth activation:

- `forgetting = d^4 × (shift + spread) / (4 × variation)`
- `bend_i = φ''(a_i) × |w_i|² × |x|² / m`
- `shift = sum over the examples of |Σ_i o_i × bend_i|²`
- `spread = sum over the examples of Σ_i |o_i|² × bend_i² × (3 × m / (m + 2) - 1)`

The letters mean:

- **i:** one neuron of the layer, and **x:** one example.
- **a_i:** the sum that neuron i gets from the layer before, for this example.
- **φ'':** how strongly the activation bends at this sum (its second derivative).
- **w_i:** the weights that neuron i has from the layer before, **|w_i|** their size, and **|x|** the size of the example.
- **m:** the number of inputs of the layer.
- **o_i:** the weights from neuron i to the next layer.
- **shift:** what all neurons together move the signal by.
- **spread:** what the random directions of the changes add.
- **variation:** how much the signal of the layer varies from example to example.

With ReLU only the examples near the corner count:

- `forgetting = d^3 × {weights['corner_numbers']['2']:.2f} × Σ_i |o_i|² × z_i / variation`
- `z_i = sum of (|w_i| × |x| / √m)³ over the examples whose a_i is close to 0, divided by the width of "close"`

In the rule, `N × c` is the part of these formulas that comes after `d^p`, so c is that number divided by N. When the neurons forget on their own, as on made-up data and images, each neuron has its own part of it, and a layer that gets fewer neurons forgets in proportion. A neuron with more copies forgets less, because more changes cancel better: with 2, 3 and 4 copies it is {together(smooth, '.2f')} of the forgetting with one copy for a smooth activation, and {together(relu, '.2f')} for ReLU.
"""


def report(long: dict, summaries: dict, weights: dict, letters: dict) -> str:
    return "\n".join([context_and_setup(long, summaries, weights), the_rule(summaries, letters, weights), preparing(long, summaries),
                      forgetting_check(summaries, weights), learning_check(long, summaries, letters),
                      added_neurons_check(summaries, weights), size_check(summaries, letters, weights),
                      best_gap_check(summaries, letters), known_and_summary(summaries, letters, weights), calculation(weights)])


def rounded(value):
    """Numbers with 5 significant digits, to keep the snapshot small."""
    if isinstance(value, dict):
        return {key: rounded(part) for key, part in value.items()}
    if isinstance(value, list):
        return [rounded(part) for part in value]
    return float(f"{value:.5g}") if isinstance(value, float) else value


def long_training_for_snapshot(result: dict) -> dict:
    return {key: result[key] for key in ("seeds", "differences", "steps", "improvement", "waiting", "waiting_law")}


def main() -> None:
    long = {task: case["opposite"] for task, case in read_json(LONG_RUNS / "summary.json")["cases"].items()}
    summaries = {task: read_json(LAYER_RUNS / f"summary_{task}.json") for task in TASKS}
    weights = read_json(WEIGHT_RUNS / "summary.json")
    missing = [name for task, name in TASKS.items() if len(weights["tasks"].get(task, {"layers": {}})["layers"]) < 3 * len(TABLE_SIZES)]
    if missing:
        raise SystemExit(f"the calculation has no results yet for: {', '.join(missing)} ({weights['done']} of {weights['total']} networks)")
    letters = {task: {name: fitted_letters(layer) for name, layer in summary["layers"].items()} for task, summary in summaries.items()}
    if not partial_line(summaries, weights):
        check_claims(long, summaries, weights, letters)
    chart_copying_a_neuron()
    chart_long_training(long)
    chart_intersection_of_layers(summaries, SIZE_ROWS, SIZE_INTERSECTION_CHART)
    chart_forgetting(summaries, weights)
    chart_learning(summaries, letters)
    chart_intersection_of_layers(summaries, ADDED_ROWS, ADDED_INTERSECTION_CHART)
    chart_rise_of_layers(summaries, ADDED_ROWS, ADDED_RISE_CHART)
    chart_added_neurons(summaries, weights)
    chart_rise_of_layers(summaries, SIZE_ROWS, SIZE_RISE_CHART)
    chart_both(summaries)
    chart_four_steps(summaries, letters, weights)
    chart_crossing(summaries)
    REPORT.write_text(report(long, summaries, weights, letters), encoding="utf-8")
    SNAPSHOT.write_text(json.dumps({
        "scripts": SCRIPTS, "results": [folder.relative_to(ROOT).as_posix() for folder in (LONG_RUNS, LAYER_RUNS, WEIGHT_RUNS)],
        "long_training": rounded({task: long_training_for_snapshot(result) for task, result in long.items()}),
        "main_trainings": rounded(summaries), "calculation": rounded(weights), "letters_of_the_learning_formula": rounded(letters),
    }), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
