"""Build the Experiment 021 report: how changing copied neurons affects learning and forgetting.

Script exp024_1 added neurons to a layer of small networks, a copy of every neuron, with many sizes of difference between the copies (the copy
gap) on four tasks. Its long stage gives the number of training steps for every task. Its fixed stage trains that
long with 69 copy gaps, and gives the relations between the copy gap, the improvement of the loss and the
forgetting. The report is about opposite changes, the way growingnn adds neurons to a layer; the results of the two other
ways are in the snapshot.

    python documentation/website/scripts/generate_experiment_021_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
REPORT = ROOT / "documentation/website/content/experiments/experiment-021-difference-between-copied-neurons.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-021-difference-between-copied-neurons.json"
RUNS = ROOT / "experiments/output/exp024_1_neuron_difference"
COPY_CHART = "021-copying-a-neuron.png"
SWITCH_CHART = "021-learning-forgetting-switch.png"
BOTH_CHART = "021-learning-and-forgetting.png"
LEARNING_CHART = "021-learning.png"
FORGETTING_CHART = "021-forgetting.png"

TASKS = {"synthetic": "Made-up data", "images": "Images, Adam", "images_sgd": "Images, SGD", "language": "Text"}
ACTIVATIONS = {"synthetic": "tanh", "images": "ReLU", "images_sgd": "ReLU", "language": "GELU"}
WAYS = ("opposite", "one_sided", "next_layer")  # the report is about the first one
FORMULA_NAMES = {
    "logarithm": "**Logarithm:** fast at first, then slower and slower",
    "saturating_exponential": "**Ceiling:** fast at first, then flat",
    "power": "**Power:** like a square root",
    "linear": "**Straight line:** twice the copy gap, twice the learning"}
EXAMPLE = 0.1  # the copy gap used in examples and tables
STEEP_TASKS = ("images", "images_sgd")

# Same palette as the other reports (checked with the dataviz validator); the numbers are also in tables.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6a4ce2")
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
LEARNING_COLOR, FORGETTING_COLOR, FORMULA_COLOR = SERIES[0], SERIES[1], INK
# The made-up network of Figure 1: the inputs, and for every neuron its weights from the inputs and to the output.
EXAMPLE_INPUTS = {"x1": 1.0, "x2": 0.5}
EXAMPLE_NEURONS = {"n1": ((0.6, 0.4), 1.5), "n2": ((-0.1, 0.8), 2.0), "n3": ((0.3, 0.4), -1.0)}
COPIED_COLOR, COPY_COLOR = "#d03b3b", SERIES[2]
NEURON_FILLS = {COPIED_COLOR: "#fbe4e2", COPY_COLOR: "#dcf3ea", MUTED: "#f1f0ec"}
NEURON_RADIUS = 0.22
SHOWN_DIFFERENCES = {0.0: (MUTED, "0 (exact copies)"), 1e-6: ("#9cc4f2", "0.000001"), 1e-3: ("#2a78d6", "0.001"),
                     0.1: ("#0d366b", "0.1"), 10**0.5: (SERIES[1], "3.2")}
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "axes.grid": True, "axes.axisbelow": True, "font.size": 9, "legend.frameon": False,
})


# ---------------------------------------------------------------- reading results

def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def differences_of(result: dict) -> np.ndarray:
    return np.array(result["differences"])


def position_of(result: dict, difference: float) -> int:
    """The place of the tested difference closest to *difference*."""
    return int(np.abs(differences_of(result) - difference).argmin())


def final_improvement(result: dict) -> np.ndarray:
    return np.array(result["improvement"])[-1]


def logarithm_letters(result: dict) -> tuple[float, float, float]:
    """E, G and s of  learning = E + G log10(1 + d / s). The experiment fits a log(1 + d / b), so G = a log(10)."""
    size, start = result["learning_formulas"]["logarithm"]["parameters"]
    return result["improvement"][0], size * np.log(10), start


def learning_formula(result: dict, gaps: np.ndarray) -> np.ndarray:
    exact_copies, growth, start = logarithm_letters(result)
    return exact_copies + growth * np.log10(1 + gaps / start)


def gaps_up_to_the_best(result: dict) -> np.ndarray:
    """Which of the tested copy gaps the formulas were fitted to: up to the LFS, the copy gap with the most learning."""
    return (differences_of(result) >= 0.001) & (differences_of(result) <= result["best_difference"])


def largest_miss_of_the_logarithm(result: dict) -> float:
    """The largest distance between the logarithm and a mean, as a share of the best extra improvement."""
    used = gaps_up_to_the_best(result)
    missed = learning_formula(result, differences_of(result)[used]) - np.array(result["improvement"])[used]
    return float(np.abs(missed).max() / max(result["extra_improvement"]))


def share_at_example(result: dict, measure: str) -> float:
    """The learning or the forgetting at the example gap, in % of its value at the LFS."""
    values = result[measure]
    return 100 * values[position_of(result, EXAMPLE)] / values[position_of(result, result["best_difference"])]


def networks_that_learn_before_they_forget(result: dict) -> int:
    """In how many networks the part of the learning at d = 0.1 is bigger than the part of the forgetting, both
    as a share of the network's own value at the best difference of the task."""
    example, best = position_of(result, EXAMPLE), position_of(result, result["best_difference"])
    learned, forgotten = np.array(result["improvement_per_seed"]), np.array(result["forgetting_per_seed"])
    learned = learned - learned[:, :1]  # exact copies are 0%
    assert (learned[:, best] > 0).all()
    return int((learned[:, example] / learned[:, best] > forgotten[:, example] / forgotten[:, best]).sum())


def forgetting_after_the_switch(result: dict, gap: float) -> float:
    """The forgetting at *gap* as a multiple of its value at the LFS."""
    return result["forgetting"][position_of(result, gap)] / result["forgetting"][position_of(result, result["best_difference"])]


def error_of_learning_from_forgetting(result: dict) -> float:
    """The typical error of the linking formula up to the LFS, as a share of the best extra
    improvement: the forgetting gives the gap, and the logarithm gives the learning. Nothing is fitted again."""
    used = gaps_up_to_the_best(result)
    scale, power = result["forgetting_formulas"]["power"]["parameters"]
    calculated = learning_formula(result, (np.array(result["forgetting"])[used] / scale) ** (1 / power))
    missed = calculated - np.array(result["improvement"])[used]
    return float(np.sqrt(np.mean(missed**2)) / max(result["extra_improvement"]))


def half_difference_after(result: dict, evaluation: int) -> float:
    """The difference that reaches half of the best extra improvement at an earlier moment of the training."""
    extra, differences = np.array(result["extra_improvement_during_training"])[evaluation], differences_of(result)
    best = int(extra.argmax())
    return float(np.interp(extra[best] / 2, np.maximum.accumulate(extra[:best + 1]), differences[:best + 1]))


def span(values, form: str = ".0f") -> str:
    """"lowest to highest", or the one number when both print the same."""
    low, high = format(min(values), form), format(max(values), form)
    return low if low == high else f"{low} to {high}"


def plain(value: float) -> str:
    """Two significant digits without an exponent: 0.000046."""
    return np.format_float_positional(value, precision=2, fractional=False, trim="-")


# ---------------------------------------------------------------- charts, all on plain scales

def save_chart_with_legend_on_top(figure, axis, name: str, title: str | None = None) -> None:
    """One legend for all panels, taken from *axis*, above them."""
    ASSETS.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.legend(*axis.get_legend_handles_labels(), title=title, loc="lower center", ncols=5, bbox_to_anchor=(0.5, 1.0))
    figure.savefig(ASSETS / name, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def four_panels(rows: int = 1, height: float = 3.2):
    figure, axes = plt.subplots(rows, 4, figsize=(11.5, height * rows), squeeze=False)
    for axis, name in zip(axes[0], TASKS.values()):
        axis.set_title(name, fontsize=10)
    for axis in axes[-1]:
        axis.set_xlabel("copy gap d")
    return figure, axes


def draw_neuron(axis, center: tuple, name: str, value: float, color: str) -> None:
    axis.add_patch(plt.Circle(center, NEURON_RADIUS, facecolor=NEURON_FILLS[color], edgecolor=color, lw=1.4, zorder=3))
    axis.text(center[0], center[1] + 0.07, name, ha="center", va="center", fontsize=8, color=INK, zorder=4)
    axis.text(center[0], center[1] - 0.08, f"{value:g}", ha="center", va="center", fontsize=9, fontweight="bold", color=INK, zorder=4)


def draw_connection(axis, start: tuple, end: tuple, weight: float, color: str, place: float) -> None:
    """A line from *start* to *end* with its weight written at *place*, a part of the way."""
    axis.plot([start[0], end[0]], [start[1], end[1]], lw=1.3, color=color, zorder=1)
    middle = (start[0] + place * (end[0] - start[0]), start[1] + place * (end[1] - start[1]))
    axis.text(*middle, f"{weight:g}", ha="center", va="center", fontsize=8, zorder=2,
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
    ASSETS.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(ASSETS / COPY_CHART, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def mark_switch(axis, result: dict, label_on_the_left: bool = False) -> None:
    """The LFS as a dashed line, with its value at the bottom of the panel, right of the line or left of it."""
    switch = result["best_difference"]
    axis.axvline(switch, lw=1.2, ls="--", color=MUTED)
    if label_on_the_left:
        axis.text(switch - 0.01, 0.04, f"LFS = {switch:g}", fontsize=8, color=INK, ha="right",
                  transform=axis.get_xaxis_transform())
    else:
        axis.text(switch + 0.02, 0.04, f"LFS = {switch:g}", fontsize=8, color=INK, transform=axis.get_xaxis_transform())


def chart_switch(fixed: dict) -> None:
    """Learning and forgetting for copy gaps up to 1, both in % of their value at the LFS."""
    figure, axes = four_panels()
    for axis, task in zip(axes[0], TASKS):
        result = fixed["cases"][task]["opposite"]
        differences, switch = differences_of(result), position_of(result, result["best_difference"])
        shown = differences <= 1
        lowest = 0.0
        for values, color, label in ((result["extra_improvement"], LEARNING_COLOR, "learning"),
                                     (result["forgetting"], FORGETTING_COLOR, "forgetting")):
            share = 100 * np.array(values)[shown] / values[switch]
            axis.plot(differences[shown], share, "o-", ms=3, lw=1.2, color=color, label=label)
            lowest = min(lowest, share.min())
        mark_switch(axis, result)
        axis.set_xlim(-0.02, 1.02)
        axis.set_ylim(min(-5, 1.1 * lowest), 160)
    axes[0, 0].set_ylabel("mean, in % of the value\nat the LFS")
    save_chart_with_legend_on_top(figure, axes[0, 0], SWITCH_CHART)


def chart_learning_in_loss_units(fixed: dict) -> None:
    """The measured learning up to the LFS in the units of the loss, with the learning formula and E marked."""
    figure, axes = four_panels()
    for axis, task in zip(axes[0], TASKS):
        result = fixed["cases"][task]["opposite"]
        differences, best = differences_of(result), position_of(result, result["best_difference"])
        line = np.linspace(0, differences[best], 400)
        axis.axhline(0, lw=0.8, color=MUTED)
        axis.plot(differences[:best + 1], np.array(result["improvement"])[:best + 1], "o", ms=3.5, color=LEARNING_COLOR,
                  label="measured learning (mean)")
        axis.plot(line, learning_formula(result, line), lw=1.4, color=FORMULA_COLOR, label="formula E + G × log10(1 + d / s)")
        axis.annotate("E", (0, result["improvement"][0]), xytext=(8, -12), textcoords="offset points", fontsize=9,
                      color=INK, arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.8})
        mark_switch(axis, result, label_on_the_left=True)
    axes[0, 0].set_ylabel("learning = loss before adding\nminus loss after the training")
    save_chart_with_legend_on_top(figure, axes[0, 0], LEARNING_CHART)


def chart_forgetting_in_its_units(fixed: dict) -> None:
    """The measured forgetting up to the LFS in its own units, with the forgetting formula."""
    figure, axes = four_panels()
    for axis, task in zip(axes[0], TASKS):
        result = fixed["cases"][task]["opposite"]
        differences, best = differences_of(result), position_of(result, result["best_difference"])
        scale, power = result["forgetting_formulas"]["power"]["parameters"]
        line = np.linspace(0, differences[best], 400)
        axis.plot(differences[:best + 1], np.array(result["forgetting"])[:best + 1], "o", ms=3.5, color=FORGETTING_COLOR,
                  label="measured forgetting (mean)")
        axis.plot(line, scale * line**power, lw=1.4, color=FORMULA_COLOR, label="formula C × d^p")
        mark_switch(axis, result, label_on_the_left=True)
    axes[0, 0].set_ylabel("forgetting = distance from\nthe old answers")
    save_chart_with_legend_on_top(figure, axes[0, 0], FORGETTING_CHART)


def chart_both(fixed: dict) -> None:
    figure, axes = four_panels()
    for axis, task in zip(axes[0], TASKS):
        result = fixed["cases"][task]["opposite"]
        differences, best = differences_of(result), position_of(result, result["best_difference"])
        for values, color, label in ((result["extra_improvement"], LEARNING_COLOR, "learning"),
                                     (result["forgetting"], FORGETTING_COLOR, "forgetting")):
            axis.plot(differences[:best + 1], 100 * np.array(values)[:best + 1] / values[best], "o-", ms=3, lw=1.2,
                      color=color, label=label)
    axes[0, 0].set_ylabel("mean, in % of the value\nat the LFS")
    save_chart_with_legend_on_top(figure, axes[0, 0], BOTH_CHART)


# ---------------------------------------------------------------- tables

def steps_table(long: dict, fixed: dict) -> str:
    rows = ["| Task | Training steps from now on | Most learning by then | Most learning in the end | Exact copies in the end |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for task, name in TASKS.items():
        result, steps = long["cases"][task]["opposite"], fixed["cases"][task]["opposite"]["steps"][-1]
        best_over_time = np.array(result["improvement"]).max(1)
        rows.append(f"| {name} | **{steps}** | {np.interp(steps, result['steps'], best_over_time):.2f} | {best_over_time[-1]:.2f} | "
                    f"{final_improvement(result)[0]:.2f} |")
    return "\n".join(rows)


def errors_table(fixed: dict) -> str:
    rows = ["| Formula and its shape | " + " | ".join(TASKS.values()) + " |", "| --- |" + " ---: |" * len(TASKS)]
    for formula, name in FORMULA_NAMES.items():
        errors = [fixed["cases"][task]["opposite"]["learning_formulas"][formula]["error_on_left_out_points"] for task in TASKS]
        smallest = [min(fit["error_on_left_out_points"] for fit in fixed["cases"][task]["opposite"]["learning_formulas"].values())
                    for task in TASKS]
        cells = [f"**{error:.1%}**" if error == least else f"{error:.1%}" for error, least in zip(errors, smallest)]
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def learning_table(fixed: dict) -> str:
    rows = ["| Task | E | G | s |", "| --- | ---: | ---: | ---: |"]
    for task, name in TASKS.items():
        exact_copies, growth, start = logarithm_letters(fixed["cases"][task]["opposite"])
        rows.append(f"| {name} | {exact_copies:.3f} | {growth:.3f} | {plain(start)} |")
    return "\n".join(rows)


def forgetting_table(fixed: dict) -> str:
    rows = ["| Task | Activation | C | p | Typical error |", "| --- | --- | ---: | ---: | ---: |"]
    for task, name in TASKS.items():
        fit = fixed["cases"][task]["opposite"]["forgetting_formulas"]["power"]
        scale, power = fit["parameters"]
        rows.append(f"| {name} | {ACTIVATIONS[task]} | {plain(scale)} | {power:.1f} | {fit['error_on_left_out_points']:.0%} |")
    return "\n".join(rows)


def example_table(fixed: dict) -> str:
    rows = [f"| Task | Learning at copy gap {EXAMPLE:g} | Forgetting at copy gap {EXAMPLE:g} |", "| --- | ---: | ---: |"]
    for task, name in TASKS.items():
        result = fixed["cases"][task]["opposite"]
        rows.append(f"| {name} | {share_at_example(result, 'extra_improvement'):.0f}% | {share_at_example(result, 'forgetting'):.0f}% |")
    return "\n".join(rows)


# ---------------------------------------------------------------- text

def check_claims(long: dict, fixed: dict) -> None:
    """Statements of the text that are written by hand; an error when the results do not support one."""
    assert long["status"] == fixed["status"] == "complete"
    for task in TASKS:
        result = long["cases"][task]["opposite"]
        assert result["distance_of_equal_copies_at_the_end"] == 0, "exact copies stay exact copies"
        assert final_improvement(result)[0] < 0.15 * final_improvement(result).max(), "exact copies hardly improve"
        result = fixed["cases"][task]["opposite"]
        learned, best = np.array(result["extra_improvement"]), result["best_difference"]
        assert learned[position_of(result, 3)] < learned[position_of(result, 1)] < 0.95 * learned.max(), "learning falls again"
        assert 0.2 < best < 0.4 and learned[position_of(result, 0.3)] > 0.9 * learned.max(), "best around 0.3, flat top"
        assert abs(result["improvement"][0]) < 0.15 * learned.max(), "exact copies bring almost nothing"
        assert share_at_example(result, "extra_improvement") > 60 and share_at_example(result, "forgetting") < 6
        assert networks_that_learn_before_they_forget(result) == result["seeds"], "true for every single network"
        errors = {name: fit["error_on_left_out_points"] for name, fit in result["learning_formulas"].items()}
        assert errors["logarithm"] < 0.04, "the logarithm is close on every task"
        assert max(errors, key=errors.get) == "linear", "the straight line is the worst formula"
        assert min(errors, key=errors.get) == ("logarithm" if task in STEEP_TASKS else "saturating_exponential")
        assert task not in STEEP_TASKS or errors["saturating_exponential"] > 0.12, "the ceiling fails on images"
        errors = {name: fit["error_on_left_out_points"] for name, fit in result["forgetting_formulas"].items()}
        assert min(errors, key=errors.get) == "power" and errors["exponential"] > 5, "a power, not an exponential"
        power = result["forgetting_formulas"]["power"]["parameters"][1]
        assert abs(power - (3 if ACTIVATIONS[task] == "ReLU" else 4)) < 0.15, "close to 3 for ReLU, to 4 for the others"
        others = [fixed["cases"][task][way] for way in ("one_sided", "next_layer")]
        assert others[0]["forgetting"][position_of(others[0], EXAMPLE)] > 50 * result["forgetting"][position_of(result, EXAMPLE)]
        assert max(np.abs(others[1]["forgetting"])) < 1e-12, "the other two ways are linked differently"
    assert fixed["cases"]["language"]["opposite"]["improvement"][0] < 0, "exact copies end a little worse on text"


def report(long: dict, fixed: dict) -> str:
    first = {task: long["cases"][task]["opposite"] for task in TASKS}
    second = {task: fixed["cases"][task]["opposite"] for task in TASKS}
    first_networks, networks = (sum(result["seeds"] for result in part.values()) for part in (first, second))
    gaps, text = len(second["language"]["differences"]), second["language"]
    wide = [(final_improvement(result)[position_of(result, 1e-6):position_of(result, 0.56) + 1]
             / final_improvement(result).max()).min() for result in first.values()]
    errors = {name: [100 * result["learning_formulas"][name]["error_on_left_out_points"] for result in second.values()]
              for name in FORMULA_NAMES}
    misses = [100 * largest_miss_of_the_logarithm(result) for result in second.values()]
    exact_copies, growth, start = logarithm_letters(text)
    scale, power = text["forgetting_formulas"]["power"]["parameters"]
    exponential_errors = [1 + result["forgetting_formulas"]["exponential"]["error_on_left_out_points"] for result in second.values()]
    middle = len(text["steps"]) // 2
    learned = [share_at_example(result, "extra_improvement") for result in second.values()]
    forgotten = [share_at_example(result, "forgetting") for result in second.values()]
    relation_errors = [100 * error_of_learning_from_forgetting(result) for result in second.values()]
    after_switch = [forgetting_after_the_switch(result, 1) for result in second.values()]
    return f"""# Experiment 021: how changing copied neurons affects learning and forgetting

## Context

Adding neurons to a layer makes copies of its neurons: when a layer gets as many new neurons as it has, every neuron gets one copy. Experiment 020 showed that exact copies learn nothing new: they get the same correction in every training step, so they stay the same forever. With a small difference between the copies, adding the same neurons did help. We call the size of this difference the **copy gap**. How does the copy gap affect what the network learns, and what it forgets?

> [!NOTE] In short: up to about 0.3, a bigger copy gap makes the network learn more after adding the neurons, but also forget more. The two do not grow together: **learning comes first, forgetting comes later.** With a copy gap of {EXAMPLE:g} the network already gets {span(learned)}% of its highest learning, and only {span(forgotten)}% of the forgetting. Figure 5 shows this in one picture.

## Setup

In every run the same thing happens: a small network with one hidden layer of 4 neurons is trained, 4 neurons are added to this layer, so it has 8, and the network trains again. There are no other actions.

Each added neuron is a copy of one neuron of the layer. A copy gets the same weights from the layer before, so it gives the same value as its original. The weight to the next layer is split in half between the original and its copy, so the next layer gets the same sum as before, and the network gives exactly the same answers.

![One neuron and its exact copy, with a number on every connection](/assets/experiments/{COPY_CHART})

> [!CAPTION] Figure 1. How one neuron is copied, with made-up numbers on every connection. Left: before. Right: neuron n1 (red) gets an exact copy n1' (green). Both get 0.6 and 0.4 from the inputs, so both give 0.8. The weight 1.5 to the output is split into 0.75 and 0.75, so together they still send 0.6 + 0.6 = 1.2, and the output stays 1.3. Here each neuron gives the weighted sum of its inputs; with ReLU it is the same, because every sum is positive. Adding 4 neurons to the layer of 4 copies every neuron in this way.

Only one thing changes between the runs:

- **Copy gap (d):** how much each copy is changed, as a part of the neuron's own size. With d = 0 the copies are exact. With d = 0.1 the change is 10% of the neuron: it is added to one copy and taken away from the other, as growingnn does it.

Two things are measured:

- **Learning:** how much the loss improved since adding the neurons, which is the loss right before adding them minus the loss now. 0 means that adding the neurons brought nothing.
- **Forgetting:** how far the answers of the network are from its old answers, right after adding the neurons and before any training. 0 means exactly the same answers.

There are four tasks:

- **Made-up data:** copy the numbers that a bigger random network gives (tanh, trained with Adam).
- **Images, Adam** and **Images, SGD:** say which of 10 kinds of clothes is in a Fashion-MNIST picture (ReLU). The same data, trained with two different optimizers.
- **Text:** guess the next token of a TinyStories text from the two tokens before it (GELU, trained with Adam).

**Every dot and every result in this report is a mean value** over many small networks of the same size. Each network starts from other random weights.

| | Long training | Main training |
| --- | --- | --- |
| Used in | Table 2 | Figures 2 to 5 |
| Small networks | {first['synthetic']['seeds']} for each task, {first['language']['seeds']} for text | {second['images']['seeds']} for each image task, {text['seeds']} for the others |
| Copy gaps | {len(first['language']['differences'])}, from 0 to 3.2 | {gaps}, from 0 to 3, most of them below 0.1 |
| Training after adding the neurons | 3,000 to 9,000 steps | {min(fixed_steps_of(second))} to {max(fixed_steps_of(second))} steps |

> [!CAPTION] Table 1. The two sets of trainings.

## How are learning and forgetting related?

This is the main question. We answer it in three steps: prepare the meta parameters, find a formula for learning and one for forgetting, and then link the two.

### 1. Preparing the meta parameters

Two values must be known before we can compare anything: how long the network trains after adding the neurons, and which copy gaps are worth looking at.

#### How long should the network train?

We added neurons to every network with {len(first['language']['differences'])} different copy gaps, trained all of them for 3,000 to 9,000 steps, and kept measuring the learning.

**Answer: short enough to still see a difference between the copy gaps.** After a long training almost every copy gap ends at the same place: from 0.000001 to 0.56, every one reached at least {100 * min(wide):.0f}% of the most learning. A bigger copy gap only makes the learning start earlier. Exact copies never start.

So every task gets one fixed number of steps: the moment when the copy gap that learns the most has brought a third of what it brings in the end, rounded to 50.

{steps_table(long, fixed)}

> [!CAPTION] Table 2. The chosen training. "Most learning" is the mean learning of the copy gap that learned the most, at the chosen moment and at the end of the long training. "Exact copies" is the mean learning of exact copies at the end. Each value is the mean of {first['synthetic']['seeds']} networks ({first['language']['seeds']} for text).

#### Where do learning and forgetting meet?

Now neurons are added to every network with {gaps} copy gaps, and it trains only for the steps in Table 2. Every dot in Figure 2 below is measured like this:

- **One dot** is the mean value of {second['images']['seeds']} networks for each image task and {text['seeds']} for made-up data and text, all with the same copy gap. Each network starts from other random weights.
- **Learning** is the loss right before adding the neurons minus the loss after the training of Table 2: {second['synthetic']['steps'][-1]} steps on made-up data, {second['images']['steps'][-1]} and {second['images_sgd']['steps'][-1]} on images with Adam and SGD, and {text['steps'][-1]} on text. Both losses are measured on validation data, which the network does not train on.
- **Forgetting** is how far the answers of the network are from its old answers, right after adding the neurons and before any training, also on validation data. For made-up data it is the squared difference of the numbers, and for images and text how different the predicted probabilities are (the Kullback–Leibler divergence). For every network it is the mean of 16 random changes of the same size.

![Learning and forgetting for copy gaps up to 1](/assets/experiments/{SWITCH_CHART})

> [!CAPTION] Figure 2. Learning and forgetting for copy gaps up to 1, where the change is as big as the neuron itself. Each dot is the mean of {second['images']['seeds']} networks for images and {text['seeds']} for the others; for forgetting also of 16 random changes. Both are in % of their value at the LFS (dashed line), so both lines pass through 100% there. For learning, 0% is what exact copies reach. Forgetting soon leaves the picture: at d = 1 it is {span(after_switch)} times its value at the LFS.

**Answer: at about 0.3 on every task.** Up to there, learning grows with the copy gap. Above it, learning falls, while forgetting grows faster and faster. We call this copy gap the **LFS**, the learning–forgetting switch. The top of the learning is flat, so a bit more or less changes little. Exact copies bring almost nothing; on text the loss was even a little worse than before.

Above the LFS the network learns less and forgets more, so there is nothing to gain there. **From here on we look only at the range from 0 to the LFS.**

### 2. How does the copy gap affect learning and forgetting?

These are the same trainings as in Figure 2, from no copy gap to the LFS. First learning and forgetting are shown each on its own, in its own units, and then the two together.

**Learning.** The y axis of Figure 3 is the learning of one network, as a mean of {text['seeds']} networks ({second['images']['seeds']} for images): the validation loss right before adding the neurons minus the validation loss after the training of Table 2. Above 0 the loss went down, below 0 it went up. The loss is the mean squared error on made-up data and the cross-entropy on images and text, so the numbers can only be compared within one task.

![Learning in the units of the loss, from no copy gap to the LFS](/assets/experiments/{LEARNING_CHART})

> [!CAPTION] Figure 3. Learning from no copy gap to the LFS (dashed line), in the units of the loss. Each dot is the mean of {second['images']['seeds']} networks for images and {text['seeds']} for the others. The black line is the learning formula below, with the letters of Table 3. E is the dot at d = 0: the learning of exact copies.

**Forgetting.** The y axis of Figure 4 is how far the answers of the network are from its old answers, right after adding the neurons and before any training, measured on validation data. 0 means the network answers exactly as before. On made-up data it is the mean squared difference between the new and the old output numbers. On images and text it is the Kullback–Leibler divergence between the new and the old predicted probabilities. Each network is the mean of 16 random changes of the same size.

![Forgetting in its own units, from no copy gap to the LFS](/assets/experiments/{FORGETTING_CHART})

> [!CAPTION] Figure 4. Forgetting from no copy gap to the LFS (dashed line). Each dot is the mean of {second['images']['seeds']} networks for images and {text['seeds']} for the others, each one also of 16 random changes. The black line is the forgetting formula below, with the letters of Table 5.

Learning and forgetting are measured in different units. To put them in one picture, Figure 5 shows each one as a part of its value at the LFS.

![Learning and forgetting from no copy gap to the LFS](/assets/experiments/{BOTH_CHART})

> [!CAPTION] Figure 5. Learning and forgetting from no copy gap to the LFS. Each dot is the mean of {second['images']['seeds']} networks for images and {text['seeds']} for the others; for forgetting also of 16 random changes. The lines only connect the dots. 100% is the mean at the LFS. For learning, 0% is what exact copies reach.

- `learning = E + G × log10(1 + d / s)`
- `forgetting = C × d^p`

Where each letter comes from: **d is chosen by us, E is measured, and G, s, C and p are fitted**, which means they are the numbers that bring the formula closest to the measured dots. The examples are from text.

- **d, the copy gap:** chosen by us. It is how much each copy is changed: d = 0.1 means a change of 10% of the neuron's weights, added to one copy and taken away from the other.
- **E, the learning of exact copies:** measured, and it is the dot at d = 0 in Figure 3. We add exact copies (d = 0), train for the steps of Table 2, and measure the learning: the loss right before adding the neurons minus the loss after the training. E is the mean of {text['seeds']} networks ({second['images']['seeds']} for images), so it is simply the learning at d = 0. On text E = {exact_copies:.3f}: after {text['steps'][-1]} steps of training the loss was {-exact_copies:.3f} higher than right before the neurons were added. Exact copies stay exact copies, so they bring nothing new, and the training after adding them even made the loss a little worse.
- **s, the start:** fitted, and it is a copy gap. It is where a bigger copy gap starts to help: much smaller copy gaps learn about as much as exact copies, and at d = s the formula gives E + 0.3 × G. On text s = {start:.4f}.
- **G, the growth:** fitted, and it is an amount of learning, in the units of the loss like E. It is what a 10 times bigger copy gap adds: at d = 9 × s the formula gives E + G, and at d = 99 × s it gives E + 2 × G. On text, at d = 9 × {start:.4f} = {9 * start:.3f} the formula gives {exact_copies:.3f} + {growth:.3f} = {exact_copies + growth:.3f}.
- **p, the power:** fitted. It says how fast the forgetting speeds up: a 2 times bigger copy gap forgets 2^p times more, so 8 times more for p = 3 and 16 times more for p = 4. On text p = {power:.2f}.
- **C, the size of the forgetting:** fitted. It is the forgetting the formula gives at d = 1, where the change is as big as the neuron itself. Each task measures forgetting in its own units, so C can only be compared within one task. On text C = {scale:.2f}, so at d = 0.1 the forgetting is only {scale:.2f} × 0.1^{power:.2f} = {plain(scale * 0.1**power)}, and at d = 0.3 it is already {3**power:.0f} times more.

How G and s are fitted: from the smallest copy gap up to the LFS, we take the measured learning minus E, and look for the G and s that make the squared distances between `G × log10(1 + d / s)` and these values as small as possible. C and p are fitted in the same way to the measured forgetting from d = 0.001 up to the LFS, but there each 10 times bigger forgetting counts the same, so the small values close to 0 count as much as the big ones.

**Answer: learning comes first, and forgetting comes later.** Learning grows like a logarithm: fast at first, then slower and slower. Forgetting does the opposite: almost nothing at first, then faster and faster.

#### Learning

The letters of every task:

{learning_table(fixed)}

> [!CAPTION] Table 3. The measured letters for every task. On text, for example: `learning = {exact_copies:.3f} + {growth:.3f} × log10(1 + d / {plain(start)})`.

We compared four simple formulas. Each one had to predict copy gaps it had not seen:

{errors_table(fixed)}

> [!CAPTION] Table 4. How far each formula is from a mean it has not seen, as a part of the highest learning. Smaller is better; the best one for each task is bold.

The logarithm is the only one that is close on all four tasks, with a typical error of at most {max(errors['logarithm']):.1f}%. The ceiling is closer on made-up data and text, but it fails on images. The logarithm is not exact either: it keeps growing close to the LFS, where the measured learning on made-up data and text is already flat. There it misses by up to {max(misses):.0f}% of the highest learning.

The start s also depends on the training: the longer the network trains, the smaller the copy gap it needs. On text, half of the highest learning needed a {half_difference_after(text, middle) / half_difference_after(text, -1):.0f} times smaller copy gap after {text['steps'][-1]} steps than after {text['steps'][middle]}.

#### Forgetting

The forgetting is measured on the same networks right after adding the neurons, before any training. The letters of every task:

{forgetting_table(fixed)}

> [!CAPTION] Table 5. The measured letters for every task, up to the LFS. The typical error is for copy gaps the formula has not seen. On text, for example: `forgetting = {scale:.1f} × d^{power:.1f}`.

**The power seems to come from the activation:** it is close to 3 for ReLU and close to 4 for tanh and GELU. Each task used only one activation, so this still has to be checked. An exponential looks similar, but it does not fit: it was typically {span(exponential_errors)} times off.

### 3. Learning and forgetting together

Between the two lines of Figure 5 there is a range where the network learns a lot and forgets very little. A copy gap of {EXAMPLE:g} is inside this range on every task:

{example_table(fixed)}

> [!CAPTION] Table 6. Learning and forgetting at a copy gap of {EXAMPLE:g}, as a part of their values at the LFS.

This is not only true for the means: at {EXAMPLE:g}, every one of the {networks} networks had a bigger part of its learning than of its forgetting.

**One formula links the two.** The forgetting tells us how big the copy gap was, and the copy gap tells us how much was learned:

- `learning = E + G × log10(1 + (forgetting / C)^(1/p) / s)`

The letters are the same as in step 2, and nothing was fitted again. The learning calculated this way was typically {span(relation_errors)}% of the highest learning away from the measured one.

The numbers hold for opposite changes of the two copies. We also tried two other ways of making the copies differ, and there learning and forgetting are linked differently, so they are not part of this report.

## What was already known

We compared the results with the papers we found.

- **Identical copies stay identical** in any training with SGD ([Chen et al., 2023](https://arxiv.org/abs/2306.04251)).
- **Opposite changes** are the best small way to split a neuron in two ([Liu et al., 2019](https://arxiv.org/abs/1910.02366)).
- **A smaller difference delays the learning.** The delay grows like a logarithm, which was found in 1996 for networks whose neurons start almost alike (Biehl, Riegler and Wöhler, quoted by [Worschech and Rosenow, 2024](https://arxiv.org/abs/2410.09005)).

In these papers we did not find how learning after a fixed training, or forgetting, depends on the size of the difference, or a formula that links the two.

## Summary

- **Learning comes first, forgetting comes later.** A copy gap of {EXAMPLE:g}, which is about what growingnn uses, gives {span(learned)}% of the highest learning with {span(forgotten)}% of the forgetting.
- **Learning** grows like a logarithm of the copy gap, up to the LFS at about 0.3. Above it, learning falls and forgetting grows faster and faster. Without a copy gap there is no learning.
- **Forgetting** grows like a power of the copy gap: about the 3rd power on the tasks with ReLU, and the 4th on those with tanh and GELU.
- **One formula links them,** and it was {span(relation_errors)}% off on the four tasks.
- **So far this is shown only for one small layer.** The letters were measured on each task, not predicted.
"""


def fixed_steps_of(results: dict) -> list[int]:
    return [result["steps"][-1] for result in results.values()]


def without_single_networks(result: dict) -> dict:
    return {key: value for key, value in result.items() if not key.endswith("_per_seed")}


def main() -> None:
    long, fixed = read_json(RUNS / "summary.json"), read_json(RUNS / "summary_fixed_steps.json")
    check_claims(long, fixed)
    chart_copying_a_neuron()
    chart_switch(fixed)
    chart_learning_in_loss_units(fixed)
    chart_forgetting_in_its_units(fixed)
    chart_both(fixed)
    REPORT.write_text(report(long, fixed), encoding="utf-8")
    during_training = {task: {label: np.array(case["opposite"]["improvement"])[:, position_of(case["opposite"], difference)].tolist()
                              for difference, (_, label) in SHOWN_DIFFERENCES.items()} | {"steps": case["opposite"]["steps"]}
                       for task, case in long["cases"].items()}
    tasks = {task: {"settings": case["settings"], **{way: without_single_networks(case[way]) for way in WAYS}}
             for task, case in fixed["cases"].items()}
    SNAPSHOT.write_text(json.dumps({"script": "experiments/exp024_1_neuron_difference.py",
                                    "results": RUNS.relative_to(ROOT).as_posix(), "updated_at": fixed["updated_at"],
                                    "improvement_during_the_long_training": during_training, "fixed_steps": tasks}), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
