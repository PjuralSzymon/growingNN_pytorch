"""Build the Experiment 025 report: one short formula for the best difference, checked on every layer saved so far.

Trains nothing. The measured learning and forgetting of the 140 layers are those of report 023 (the same trainings as in
report 022), and the forgetting calculated from the weights is that of reports 023 and 024. Both are read from the
snapshots of these reports:

    python documentation/website/scripts/generate_experiment_025_report.py
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
DATA = ROOT / "documentation/website/data/experiments"
NAME = "experiment-025-one-formula-for-the-best-difference"
REPORT = ROOT / f"documentation/website/content/experiments/{NAME}.md"
SNAPSHOT = DATA / f"{NAME}.json"
LAYERS_OF_023 = DATA / "experiment-023-rule-for-learning-and-forgetting.json"
LAYERS_OF_024 = DATA / "experiment-024-simple-formulas-on-many-layers.json"
EXAMPLE_CHART, LEARNING_CHART = "025-example.png", "025-learning-at-best-difference.png"
SIZES_CHART, EDGE_CHART = "025-layer-sizes.png", "025-layers-with-a-smaller-edge.png"

TASKS = {"synthetic": "Made-up data", "images": "Images, Adam", "images_sgd": "Images, SGD", "language": "Text"}
POWERS = {"tanh": 4, "gelu": 4, "relu": 3}
EXAMPLE = ("language", "96x2")
SIZE_ROWS = {f"{size} neurons": f"{size}x2" for size in (4, 16, 64)}
SMALL_DIFFERENCE = 0.05  # where the forgetting is measured once to get c
LOWEST_DIFFERENCE = 0.001  # the smallest difference the square root is compared with, as in Experiment 024
FIXED_DIFFERENCE = 0.5  # the simplest guess

SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
LEARNING_COLOR, FORGETTING_COLOR, FIXED_COLOR = SERIES
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "axes.grid": True, "axes.axisbelow": True, "font.size": 9, "legend.frameon": False, "mathtext.fontset": "cm",
})


# ---------------------------------------------------------------- one layer

@dataclass(frozen=True)
class Layer:
    """The measured means of one layer that gets new neurons, for every difference above 0."""

    task: str
    name: str  # neurons x growth factor, as in Experiment 023
    neurons: int
    added: int
    power: int
    networks: int
    differences: np.ndarray
    learning: np.ndarray  # what the new neurons learn: exact copies are 0
    learning_at_moments: np.ndarray  # the same at 5 moments of the training, one row each
    forgetting: np.ndarray
    forgetting_from_weights: float | None  # n x c calculated from the weights; None when it was never calculated

    @property
    def forgetting_at_one(self) -> float:
        """n x c, from the forgetting measured once at a small difference."""
        place = int(np.abs(self.differences - SMALL_DIFFERENCE).argmin())
        return float(self.forgetting[place] / self.differences[place] ** self.power)

    @property
    def difference_with_most_learning(self) -> float:
        return float(self.differences[self.learning.argmax()])

    def learning_at(self, difference: float) -> float:
        """In % of the highest learning, on a straight line between the two closest measured differences."""
        return 100 * learning_between(self.differences, self.learning, difference) / float(self.learning.max())

    def forgetting_at(self, difference: float) -> float:
        """Measured, in % of the signal."""
        return 100 * math.exp(np.interp(math.log(difference), np.log(self.differences), np.log(self.forgetting)))


def learning_between(differences: np.ndarray, learning: np.ndarray, difference: float) -> float:
    return float(np.interp(math.log(difference), np.log(differences), learning))


def read_layers() -> list[Layer]:
    of_023 = json.loads(LAYERS_OF_023.read_text(encoding="utf-8"))
    of_024 = json.loads(LAYERS_OF_024.read_text(encoding="utf-8"))["cases"]
    layers = []
    for task in TASKS:
        trainings, from_weights = of_023["main_trainings"][task], of_023["calculation"]["tasks"][task]["layers"]
        for name, saved in trainings["layers"].items():
            neurons, factor = name.split("x")
            during = np.array(saved["learning_during_training"])[1:]
            calculated = from_weights.get(name, {}).get("constant")
            if calculated is None and f"{task}/{name}" in of_024:
                calculated = of_024[f"{task}/{name}"]["forgetting"].get("calculated_fixed_power", {}).get("coefficient")
            layers.append(Layer(
                task, name, int(neurons), round(int(neurons) * (float(factor) - 1)), POWERS[trainings["settings"]["activation"]],
                saved["networks"], np.array(saved["gaps"])[1:], (np.array(saved["learning"]) - saved["learning"][0])[1:],
                (during - during[:, :1])[:, 1:], np.array(saved["forgetting"])[1:], calculated))
    return layers


def of_task(layers: list[Layer], task: str | None) -> list[Layer]:
    return [layer for layer in layers if task in (None, layer.task)]


# ---------------------------------------------------------------- the formula, and what it is compared with

def part_of_edge(power: int) -> float:
    """Where the gap between the square root and the power is widest, as a part of the edge."""
    return (1 / (2 * power)) ** (1 / (power - 0.5))


def difference_with_the_whole_signal_forgotten(layer: Layer, forgetting_at_one: float) -> float:
    return (1 / forgetting_at_one) ** (1 / layer.power)


def edge(layer: Layer) -> float:
    return min(1.0, difference_with_the_whole_signal_forgotten(layer, layer.forgetting_at_one))


def best_difference(layer: Layer) -> float:
    return part_of_edge(layer.power) * edge(layer)


def best_difference_with_weights(layer: Layer) -> float:
    """The same formula with c calculated from the weights."""
    return part_of_edge(layer.power) * min(1.0, difference_with_the_whole_signal_forgotten(layer, layer.forgetting_from_weights))


def best_difference_without_forgetting(layer: Layer) -> float:
    """The edge is always 1, so n and c are not used."""
    return part_of_edge(layer.power)


def best_difference_without_limit(layer: Layer) -> float:
    """The edge comes only from the forgetting. Cut at the largest measured difference, where the learning ends."""
    unlimited = part_of_edge(layer.power) * difference_with_the_whole_signal_forgotten(layer, layer.forgetting_at_one)
    return min(float(layer.differences[-1]), unlimited)


def fixed_difference(layer: Layer) -> float:
    return FIXED_DIFFERENCE


RULES = {"The formula": best_difference, f"Always {FIXED_DIFFERENCE:g}": fixed_difference,
         "The formula, edge always 1": best_difference_without_forgetting,
         "The formula, edge only from the forgetting": best_difference_without_limit}


def has_smaller_edge(layer: Layer) -> bool:
    return edge(layer) < 1


# ---------------------------------------------------------------- numbers

def middle(values) -> float:
    return float(np.median(list(values)))


def worst_tenth(values) -> float:
    return float(np.percentile(list(values), 10))


def highest_tenth(values) -> float:
    return float(np.percentile(list(values), 90))


def below_80(learned: list[float]) -> int:
    return sum(value < 80 for value in learned)


def learning_of_rule(layers: list[Layer], rule) -> list[float]:
    return [layer.learning_at(rule(layer)) for layer in layers]


def forgetting_of_rule(layers: list[Layer], rule) -> list[float]:
    return [layer.forgetting_at(rule(layer)) for layer in layers]


def measured_by_formula(layer: Layer, difference: float) -> float:
    """Measured forgetting divided by n x c x d^p."""
    return layer.forgetting_at(difference) / 100 / (layer.forgetting_at_one * difference**layer.power)


def fitted_height(layer: Layer) -> float:
    """The height h in learning = h x root(d) that is closest to the measured learning, up to the most learning."""
    used = (layer.differences >= LOWEST_DIFFERENCE) & (layer.differences <= layer.difference_with_most_learning)
    root = np.sqrt(layer.differences[used])
    return float(root @ layer.learning[used] / (root @ root))


def distance_of_square_root(layer: Layer) -> float:
    """From the measured learning, in % of the highest learning."""
    used = (layer.differences >= LOWEST_DIFFERENCE) & (layer.differences <= layer.difference_with_most_learning)
    distances = fitted_height(layer) * np.sqrt(layer.differences[used]) - layer.learning[used]
    return float(100 * np.sqrt(np.mean(distances**2)) / layer.learning.max())


def height_of_one_added_part(layers: list[Layer], layer: Layer) -> float:
    """H of a layer divided by H of the same layer when it gets as many neurons as it has. 1 when learning grows with n / N."""
    reference = next(other for other in layers if other.task == layer.task and other.name == f"{layer.neurons}x2")
    return fitted_height(layer) / (layer.added / layer.neurons) / fitted_height(reference)


def place_of_widest_measured_gap(layer: Layer, learning_from_formula: bool = False, forgetting_from_formula: bool = False) -> float:
    """The difference where learning and forgetting, each from 0 to 1 inside the edge, are furthest apart. Either of the two
    can be taken from its formula instead."""
    parts = np.linspace(0.002, 1, 3000)
    places = np.log(parts * edge(layer))
    learned = np.interp(places, np.log(layer.differences), layer.learning)
    forgotten = np.exp(np.interp(places, np.log(layer.differences), np.log(layer.forgetting)))
    learned = np.sqrt(parts) if learning_from_formula else learned / learned.max()
    forgotten = parts**layer.power if forgetting_from_formula else forgotten / forgotten[-1]
    return float(parts[(learned - forgotten).argmax()] * edge(layer))


def past_the_widest_gap(layer: Layer, **from_formula: bool) -> float:
    return best_difference(layer) / place_of_widest_measured_gap(layer, **from_formula)


def learning_at_moment(layer: Layer, moment: int) -> float:
    """What the new neurons have learned at the calculated best difference after a part of the training, in % of the most."""
    learning = layer.learning_at_moments[moment]
    return 100 * learning_between(layer.differences, learning, best_difference(layer)) / float(learning.max())


def calculated_lfi_of_024() -> dict[tuple[str, str], float]:
    cases = json.loads(LAYERS_OF_024.read_text(encoding="utf-8"))["cases"].values()
    return {(case["task"], case["growth"]): case["calculated"]["top"] for case in cases}


def typical_of_other_sizes(layers: list[Layer], layer: Layer) -> float:
    """The middle of the differences with the most learning in the layers of the same task with another size."""
    return middle(other.difference_with_most_learning for other in of_task(layers, layer.task) if other.neurons != layer.neurons)


# ---------------------------------------------------------------- charts

def save_chart(figure, name: str) -> None:
    figure.savefig(ASSETS / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def chart_example(layer: Layer) -> None:
    figure, (box, measured) = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    parts, best = np.linspace(0, 1, 400), part_of_edge(layer.power)
    box.plot(parts, 100 * np.sqrt(parts), color=LEARNING_COLOR, lw=2, label="learning")
    box.plot(parts, 100 * parts**layer.power, color=FORGETTING_COLOR, lw=2, label="forgetting")
    box.annotate("", (best, 100 * math.sqrt(best)), (best, 100 * best**layer.power), arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.6})
    box.text(best + 0.02, 45, f"widest gap\nat x = {best:.2f}", fontsize=9, color=INK)
    box.set(title="Steps 4 and 5: the formulas", xlabel="x = difference d / edge", ylabel="%", xlim=(0, 1.02), ylim=(-4, 106))

    end = 1.2 * edge(layer)
    shown, line = layer.differences <= end, np.linspace(0, edge(layer), 300)
    measured.plot(layer.differences[shown], 100 * layer.learning[shown] / layer.learning.max(), "o", ms=5, color=LEARNING_COLOR,
                  label="learning, % of the highest")
    measured.plot(layer.differences[shown], 100 * layer.forgetting[shown], "o", ms=5, color=FORGETTING_COLOR, label="forgetting, % of the signal")
    measured.plot(line, 100 * layer.forgetting_at_one * line**layer.power, color=FORGETTING_COLOR, lw=1.4, label="n × c × d^p")
    measured.axvline(best_difference(layer), color=INK, lw=1.6, label=f"calculated best difference, {best_difference(layer):.2f}")
    measured.axvline(layer.difference_with_most_learning, color=MUTED, lw=1.4, ls=":",
                     label=f"most learning, measured, {layer.difference_with_most_learning:.2f}")
    measured.axvline(edge(layer), color=MUTED, lw=1.2, ls="--", label=f"edge, {edge(layer):.2f}")
    measured.set(title="The measured layer", xlabel="difference d", xlim=(0, end))
    box.legend(loc="upper left", fontsize=8)
    measured.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8)
    figure.tight_layout()
    save_chart(figure, EXAMPLE_CHART)


def chart_learning_at_best_difference(layers: list[Layer]) -> None:
    figure, axis = plt.subplots(figsize=(8.6, 3.6))
    lowest_shown = 0
    for place, task in enumerate(TASKS):
        values = np.sort(learning_of_rule(of_task(layers, task), best_difference))
        inside = values[values >= lowest_shown]
        axis.plot(place + np.linspace(-0.3, 0.3, len(values))[values >= lowest_shown], inside, "o", ms=5, color=LEARNING_COLOR, alpha=0.8,
                  label="one layer" if place == 0 else None)
        for value in values[values < lowest_shown]:
            axis.annotate(f"one layer at {value:.0f}%", (place - 0.3, 1), (place - 0.2, 14), fontsize=8, color=INK,
                          arrowprops={"arrowstyle": "->", "color": INK})
        axis.hlines(middle(values), place - 0.38, place + 0.38, color=INK, lw=1.8, label="middle layer" if place == 0 else None)
        axis.text(place + 0.4, middle(values), f"{middle(values):.0f}%", fontsize=9, color=INK, va="center")
    axis.set_xticks(range(len(TASKS)), TASKS.values())
    axis.set(ylabel="learning at the calculated best\ndifference, % of the highest", ylim=(0, 104), xlim=(-0.6, 3.75))
    axis.grid(axis="x", visible=False)
    axis.legend(loc="lower right", fontsize=8)
    save_chart(figure, LEARNING_CHART)


def draw_layer_with_formulas(axis, layer: Layer) -> None:
    shown, line = layer.differences <= 1, np.linspace(0, edge(layer), 300)
    at_edge = layer.forgetting_at_one * edge(layer) ** layer.power
    axis.plot(line, 100 * np.sqrt(line / edge(layer)), color=LEARNING_COLOR, lw=1.3, label="learning, formula")
    axis.plot(layer.differences[shown], 100 * layer.learning[shown] / layer.learning[shown].max(), "o", ms=3.2, color=LEARNING_COLOR, label="learning, measured")
    axis.plot(line, 100 * (line / edge(layer)) ** layer.power, color=FORGETTING_COLOR, lw=1.3, label="forgetting, formula")
    axis.plot(layer.differences[shown], 100 * layer.forgetting[shown] / at_edge, "o", ms=3.2, color=FORGETTING_COLOR, label="forgetting, measured")
    axis.axvline(best_difference(layer), color=INK, lw=1.5, label="best difference, calculated")
    axis.axvline(layer.difference_with_most_learning, color=MUTED, lw=1.4, ls=":", label="most learning, measured")
    axis.text(0.98, 0.04, f"best {best_difference(layer):.2f}", fontsize=8, color=INK, ha="right", transform=axis.transAxes,
              bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1})
    axis.set(xlim=(-0.02, 1.04), ylim=(-15, 115))


def chart_layer_sizes(layers: list[Layer]) -> None:
    figure, axes = plt.subplots(len(SIZE_ROWS), 4, figsize=(11.5, 2.5 * len(SIZE_ROWS)), sharex=True, sharey=True)
    for row, (label, name) in zip(axes, SIZE_ROWS.items()):
        for axis, task in zip(row, TASKS):
            draw_layer_with_formulas(axis, next(layer for layer in of_task(layers, task) if layer.name == name))
        row[0].set_ylabel(f"{label}\n\n%")
    for axis, title in zip(axes[0], TASKS.values()):
        axis.set_title(title)
    for axis in axes[-1]:
        axis.set_xlabel("difference d")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.tight_layout()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    save_chart(figure, SIZES_CHART)


def name_for_chart(layer: Layer) -> str:
    return f"{TASKS[layer.task]}: {layer.neurons} + {layer.added}"


def chart_layers_with_smaller_edge(layers: list[Layer]) -> None:
    """Learning at the calculated difference and at the fixed one, for the layers where n x c is above 1."""
    chosen = sorted((layer for layer in layers if has_smaller_edge(layer)), key=best_difference, reverse=True)
    figure, axis = plt.subplots(figsize=(8.6, 5.4))
    lowest_shown = -120
    for place, layer in enumerate(chosen):
        formula, fixed = layer.learning_at(best_difference(layer)), layer.learning_at(FIXED_DIFFERENCE)
        axis.plot([max(fixed, lowest_shown), formula], [place, place], color=GRID, lw=2.5, zorder=1)
        axis.plot(formula, place, "o", ms=5, color=INK, zorder=3, label="the formula" if place == 0 else None)
        if fixed >= lowest_shown:
            axis.plot(fixed, place, "D", ms=8, color=FIXED_COLOR, label=f"always {FIXED_DIFFERENCE:g}" if place == 0 else None)
        else:
            axis.text(lowest_shown - 2, place, f"← {fixed:,.0f}%", fontsize=8, color=INK, va="center", ha="right")
    axis.set_yticks(range(len(chosen)), [f"{name_for_chart(layer)}   ({best_difference(layer):.2f})" for layer in chosen])
    axis.set(xlabel="learning, % of the highest learning of the layer", xlim=(lowest_shown - 35, 106))
    axis.invert_yaxis()
    axis.grid(axis="y", visible=False)
    axis.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    save_chart(figure, EDGE_CHART)


# ---------------------------------------------------------------- text

FORMULA_STEPS = r"""**Step 1. Learning.** It rises with the difference like a square root, and with the number of added neurons.

$$\text{learning}(d) = H \cdot \frac{n}{N} \cdot \sqrt{d}$$

**Step 2. Forgetting.** It is almost nothing for small differences and then rises fast.

$$\text{forgetting}(d) = n \cdot c \cdot d^{\,p}$$

**Step 3. The edge.** This is the largest difference that makes sense: 1, where a neuron is changed by its own size, or the difference where the forgetting reaches the whole signal, whichever comes first.

$$d_{\text{edge}} = \min\left(1,\ \left(\frac{1}{n \cdot c}\right)^{1/p}\right)$$

**Step 4. Both from 0 to 1.** Learning and forgetting have different units, so each is divided by its value at the edge. H and n / N drop out.

$$x = \frac{d}{d_{\text{edge}}}, \qquad \text{gap}(x) = \sqrt{x} - x^{\,p}$$

**Step 5. The widest gap.** It is where both rise equally fast.

$$\frac{1}{2\sqrt{x}} = p\,x^{\,p-1} \quad\Rightarrow\quad x = \left(\frac{1}{2p}\right)^{\frac{1}{p - 1/2}}$$

**Step 6. The best difference.**

$$d_{\text{best}} = \left(\frac{1}{2p}\right)^{\frac{1}{p - 1/2}} \cdot \min\left(1,\ \left(\frac{1}{n \cdot c}\right)^{1/p}\right)$$"""


def result_table(layers: list[Layer]) -> str:
    rows = []
    for task, title in (*TASKS.items(), (None, "**All layers**")):
        chosen = of_task(layers, task)
        best, most = [best_difference(layer) for layer in chosen], [layer.difference_with_most_learning for layer in chosen]
        learned, forgotten = learning_of_rule(chosen, best_difference), forgetting_of_rule(chosen, best_difference)
        calculated = f"{min(best):.2f}" if max(best) - min(best) < 0.005 else f"{min(best):.2f} to {max(best):.2f}"
        rows.append(f"| {title} | {calculated} | {middle(most):.2g} ({worst_tenth(most):.2g} to {highest_tenth(most):.2g}) "
                    f"| **{middle(learned):.0f}%** | {worst_tenth(learned):.0f}% | {min(learned):.0f}% | {middle(forgotten):.1f}% |")
    return "\n".join(["| Task | Calculated best difference | Difference with the most learning | Learning, middle layer | Learning, worst tenth | Learning, worst layer | Forgetting, middle layer |",
                      "| --- |" + " ---: |" * 6, *rows])


def rules_table(layers: list[Layer]) -> str:
    rows = []
    for name, rule in RULES.items():
        learned, forgotten = learning_of_rule(layers, rule), forgetting_of_rule(layers, rule)
        rows.append(f"| {name} | {middle(learned):.0f}% | {worst_tenth(learned):.0f}% | {min(learned):,.0f}% | {middle(forgotten):.1f}% | {highest_tenth(forgotten):.1f}% |")
    return "\n".join(["| How the difference is chosen | Learning, middle layer | Learning, worst tenth | Learning, worst layer | Forgetting, middle layer | Forgetting, highest tenth |",
                      "| --- |" + " ---: |" * 5, *rows])


def functions_table(layers: list[Layer]) -> str:
    rows = []
    for task, title in TASKS.items():
        chosen = of_task(layers, task)
        rows.append(f"| {title} | {middle(distance_of_square_root(layer) for layer in chosen):.0f}% "
                    f"| {middle(measured_by_formula(layer, best_difference(layer)) for layer in chosen):.2f} "
                    f"| {middle(measured_by_formula(layer, edge(layer)) for layer in chosen):.2f} |")
    return "\n".join(["| Task | Learning: distance from the square root | Forgetting: measured ÷ formula, at the best difference | The same, at the edge |",
                      "| --- |" + " ---: |" * 3, *rows])


def widest_gap_table(layers: list[Layer]) -> str:
    rows = []
    for task, title in TASKS.items():
        chosen = of_task(layers, task)
        cells = []
        for rule in (best_difference, place_of_widest_measured_gap):
            learned = learning_of_rule(chosen, rule)
            cells.append(f"{middle(learned):.0f}% ({worst_tenth(learned):.0f}%) | {middle(forgetting_of_rule(chosen, rule)):.1f}%")
        rows.append(f"| {title} | {middle(best_difference(layer) for layer in chosen):.2f} | {middle(map(place_of_widest_measured_gap, chosen)):.2f} | "
                    + " | ".join(cells) + " |")
    return "\n".join(["| Task | Calculated difference | Widest measured gap | Learning, calculated | Forgetting, calculated | Learning, widest measured gap | Forgetting, widest measured gap |",
                      "| --- |" + " ---: |" * 6, *rows])


def moments_table(layers: list[Layer]) -> str:
    moments = range(layers[0].learning_at_moments.shape[0])
    values = [[learning_at_moment(layer, moment) for layer in layers] for moment in moments]
    return "\n".join(["| Part of the training | " + " | ".join(f"{20 * (moment + 1)}%" for moment in moments) + " |", "| --- |" + " ---: |" * len(moments),
                      "| Learning, middle layer | " + " | ".join(f"{middle(found):.0f}%" for found in values) + " |",
                      "| Learning, worst tenth | " + " | ".join(f"{worst_tenth(found):.0f}%" for found in values) + " |"])


def report(layers: list[Layer]) -> str:
    learned, learned_fixed = learning_of_rule(layers, best_difference), learning_of_rule(layers, fixed_difference)
    smaller = [layer for layer in layers if has_smaller_edge(layer)]
    learned_smaller, fixed_smaller = learning_of_rule(smaller, best_difference), learning_of_rule(smaller, fixed_difference)
    forgotten_smaller, forgotten_fixed = forgetting_of_rule(smaller, best_difference), forgetting_of_rule(smaller, fixed_difference)
    example = next(layer for layer in layers if (layer.task, layer.name) == EXAMPLE)
    with_weights = [layer for layer in layers if layer.forgetting_from_weights]
    learned_weights = learning_of_rule(with_weights, best_difference_with_weights)
    apart = max(abs(best_difference_with_weights(layer) / best_difference(layer) - 1) for layer in with_weights)
    of_024 = calculated_lfi_of_024()
    shared = [layer for layer in layers if (layer.task, layer.name) in of_024]
    learned_024, learned_shared = [layer.learning_at(of_024[layer.task, layer.name]) for layer in shared], learning_of_rule(shared, best_difference)
    typical = [layer.learning_at(typical_of_other_sizes(layers, layer)) for layer in layers]
    adam, made_up, text = (of_task(layers, task) for task in ("images", "synthetic", "language"))
    doubled_adam = learning_of_rule([layer for layer in adam if layer.added == layer.neurons], best_difference)
    few = [height_of_one_added_part(layers, layer) for layer in layers if layer.added < layer.neurons]
    many = [height_of_one_added_part(layers, layer) for layer in layers if layer.added == 4 * layer.neurons]
    cut = sum(best_difference_without_limit(layer) >= layer.differences[-1] for layer in layers)
    smooth, corner = part_of_edge(4), part_of_edge(3)
    return f"""# Experiment 025: one short formula for the best difference

## Context

When neurons are added to a layer, each new neuron is a slightly changed copy of an old one. The size of the change is the **difference**, written **d**. A bigger difference lets the new neurons learn more, but the layer also forgets more of what it knew. Experiments 022 to 024 found formulas for both, but to choose the difference they always needed letters that come from trainings. Here we test a new formula that needs no training. It puts learning and forgetting next to each other and takes the place where the gap between them is widest.

> [!NOTE] In short: in a typical layer the formula gives a difference that reaches **{middle(learned):.0f}% of the highest learning**. But a typical layer gets the same from simply always taking {FIXED_DIFFERENCE:g} ({middle(learned_fixed):.0f}%). The formula helps in the {len(smaller)} of {len(layers)} layers that forget a lot, because there it makes the difference smaller: {below_80(fixed_smaller)} of them got less than 80% of their highest learning with always {FIXED_DIFFERENCE:g}, and only {below_80(learned_smaller)} with the formula. On images trained with Adam its difference is too small, and a typical layer gets only {middle(learning_of_rule(adam, best_difference)):.0f}%.

## Setup

Nothing new was trained. We use every layer measured so far, the same ones as in Experiments 022 and 023, and check the formula on them. In each of them a small network with one hidden layer was trained, neurons were added to this layer, and the network was trained again, with 42 differences from 0 to 2.

| | |
| --- | --- |
| Tasks | made-up data (tanh), images trained with Adam and with SGD (ReLU), text (GELU) |
| Layers | {len(layers)}, which is {len(made_up)} for each task: 2 to 96 neurons that get a quarter to four times as many new ones |
| Networks | 84 to 100 for each layer, 30 for text. Every result of a layer is their mean |

> [!CAPTION] Table 1. The data.

- **Learning:** how much the loss improves after adding the neurons, minus the same for exact copies (d = 0).
- **Forgetting:** how much adding the neurons changes the signal that the next layer gets, before any training. 100% is as much as this signal normally varies.
- **How we judge a difference:** how much the layer learns there, in % of the highest learning of this layer at any difference.
- **Middle layer and worst tenth:** half of the layers are below the middle one, and one layer in ten is below the worst tenth.

## The formula

The formula looks for the difference where the gap between learning and forgetting is widest.

{FORMULA_STEPS}

The first part does not depend on the layer: it is {smooth:.2f} for tanh and GELU, and {corner:.2f} for ReLU. So the best difference is always this part of the edge.

The letters:

- **n** is the number of added neurons, and **N** the number the layer had. Both are known.
- **p** is a constant of the activation: 4 for tanh and GELU, 3 for ReLU.
- **c** is the forgetting of one added neuron at d = 1, as a part of the signal. It needs no training after adding the neurons. Experiment 023 gave two ways to get it: calculate it from the weights, or add the neurons once with a small difference and measure the forgetting. Here we use the second way with d = {SMALL_DIFFERENCE:g}, because the first was done for only {len(with_weights)} of the layers. In those, the two ways gave best differences at most {100 * apart:.0f}% apart, and the same learning ({middle(learned_weights):.0f}% in the middle layer).
- **H** is the height of the learning. It would have to be measured, but it drops out in step 4.

### One example

A text layer of {example.neurons} neurons that gets {example.added} more. Here n × c = {example.forgetting_at_one:.2f} and p = {example.power}:

$$d_{{\\text{{edge}}}} = \\min\\left(1,\\ \\left(\\frac{{1}}{{{example.forgetting_at_one:.2f}}}\\right)^{{1/4}}\\right) = {edge(example):.2f}$$

$$d_{{\\text{{best}}}} = {smooth:.2f} \\cdot {edge(example):.2f} = {best_difference(example):.2f}$$

![The widest gap between the two formulas, and the measured example layer](/assets/experiments/{EXAMPLE_CHART})

> [!CAPTION] Figure 1. Left: the two formulas between 0 and the edge, each in % of its value at the edge. The arrow is the widest gap. Right: the example layer. Each dot is the mean of {example.networks} networks; the orange line is the forgetting formula.

The layer learned the most at {example.difference_with_most_learning:.2f}. At the calculated {best_difference(example):.2f} it reached {example.learning_at(best_difference(example)):.0f}% of that, and forgot {example.forgetting_at(best_difference(example)):.0f}% of the signal. With {FIXED_DIFFERENCE:g} it would reach {example.learning_at(FIXED_DIFFERENCE):.0f}% and forget {example.forgetting_at(FIXED_DIFFERENCE):.0f}%.

## Does it work?

### 1. How much does a layer learn at the calculated difference?

![Learning at the calculated best difference in all {len(layers)} layers](/assets/experiments/{LEARNING_CHART})

> [!CAPTION] Figure 2. How much each layer learns at the calculated best difference, in % of its highest learning. Each dot is one of the {len(layers)} layers, sorted from the worst to the best inside each task.

{result_table(layers)}

> [!CAPTION] Table 2. The calculated best difference and what it gives. "Difference with the most learning" is measured: the middle layer, and in brackets the range of 8 of 10 layers. Learning is in % of the highest learning of the layer, forgetting in % of the signal. Below 0% the new neurons did worse than exact copies. Values between two measured differences are read from a straight line between them.

**Answer: on made-up data and text almost all of it, on images with SGD most of it, on images with Adam too little.**

- **Made-up data and text:** {middle(learning_of_rule(made_up, best_difference)):.0f}% and {middle(learning_of_rule(text, best_difference)):.0f}% in the middle layer. The one layer that fails is the biggest on made-up data, 96 neurons that get 96 more. It learned the most at 0.14, the formula gave {best_difference(next(layer for layer in made_up if layer.name == "96x2")):.2f}, and there the new neurons did worse than exact copies.
- **Images:** the formula gives {corner:.2f} for every layer. With Adam most layers want more, typically {middle(layer.difference_with_most_learning for layer in adam):.2g}, and bigger layers lose more: when a layer gets as many neurons as it has, the learning goes from {doubled_adam[0]:.0f}% with 2 neurons down to {doubled_adam[-1]:.0f}% with 96.

![Measured and calculated learning and forgetting in layers of 4, 16 and 64 neurons](/assets/experiments/{SIZES_CHART})

> [!CAPTION] Figure 3. Layers of 4, 16 and 64 neurons (rows) that get as many new neurons as they have. Dots: measured. Lines: the two formulas from 0 to the edge. Black line: the calculated best difference; dotted line: the measured difference with the most learning. Measured learning is in % of its highest value shown, everything else in % of the formula at the edge.

### 2. Is it better than one fixed difference?

The calculated difference is close to {FIXED_DIFFERENCE:g} in most layers, so the simplest guess is to always take {FIXED_DIFFERENCE:g}. We also leave out each half of step 3, to see what it brings.

{rules_table(layers)}

> [!CAPTION] Table 3. Four ways to choose the difference, for all {len(layers)} layers. "Edge always 1" does not use n and c. "Edge only from the forgetting" leaves out the limit of 1; it is cut at 2, the largest measured difference, in {cut} layers. One layer in ten is above the "highest tenth".

**Answer: not in a typical layer, only in layers that forget a lot.** The edge is below 1 in only {len(smaller)} of the {len(layers)} layers: {sum(layer.task == "synthetic" for layer in smaller)} on made-up data and {sum(layer.task == "language" for layer in smaller)} on text, all with 12 neurons or more. Only there n and c change the result.

![Learning with the formula and with always 0.5, in the layers where the edge is below 1](/assets/experiments/{EDGE_CHART})

> [!CAPTION] Figure 4. The {len(smaller)} layers where the edge is below 1. "64 + 32" is a layer of 64 neurons that gets 32 more; in brackets is the calculated best difference. A number with an arrow is a value to the left of the chart.

- **In these {len(smaller)} layers the formula protects the learning.** In the worst tenth it kept {worst_tenth(learned_smaller):.0f}% of the learning, and always {FIXED_DIFFERENCE:g} kept {worst_tenth(fixed_smaller):.0f}%. In the middle both are about the same, {middle(learned_smaller):.0f}% and {middle(fixed_smaller):.0f}%, but the formula forgets less: {middle(forgotten_smaller):.1f}% of the signal against {middle(forgotten_fixed):.1f}%.
- **Both halves of the edge are needed.** Without n × c the worst layers get much worse. Without the limit of 1 the formula fails on images: the forgetting is so small there that it would allow differences far above 1.
- **Rules that know the task are still better.** The typical difference with the most learning of the other layer sizes of the same task gives {middle(typical):.0f}%, and {worst_tenth(typical):.0f}% in the worst tenth. On the {len(shared)} layers of Experiment 024, its calculated LFI (the difference with the most learning) gives {middle(learned_024):.1f}% and {worst_tenth(learned_024):.0f}%, and the new formula {middle(learned_shared):.0f}% and {worst_tenth(learned_shared):.0f}%. But both of these need trainings of many other layers of the same task, and the new formula needs none.

### 3. Which part of the formula is weak?

The formula stands on three things: the square root for learning, the power for forgetting, and the idea that the widest gap is the best place.

**The two functions.**

{functions_table(layers)}

> [!CAPTION] Table 4. The middle of the {len(made_up)} layers of each task. First column: the square root fitted to the learning up to its highest place, in % of the highest learning. Last two columns: 1.00 means that the forgetting formula is exactly right.

- **Learning:** the square root is typically {middle(distance_of_square_root(layer) for layer in layers):.0f}% off. It also never falls. The measured learning does: in all {len(made_up) + len(text)} layers of made-up data and text it was highest before the edge.
- **Forgetting:** right on images. With tanh and GELU the formula says too much for big differences, as in Experiment 023. So the edge is not really the place where the whole signal is forgotten: in the {sum(layer.task == "synthetic" for layer in smaller)} layers of made-up data with an edge below 1, {min(layer.forgetting_at(edge(layer)) for layer in smaller if layer.task == "synthetic"):.0f} to {max(layer.forgetting_at(edge(layer)) for layer in smaller if layer.task == "synthetic"):.0f}% of it was forgotten there.
- **n / N drops out, so its error does not matter here.** Up to n = N the learning really grows like n / N: the height H was {min(few):.2f} to {max(few):.2f} of its value at n = N. With four times as many new neurons it was only {min(many):.2f} to {max(many):.2f}.

**The widest gap.** Here we look for it in the measured dots instead of the formulas, also between 0 and the edge. This needs trainings, so it is not a rule to use, only a check of the idea.

{widest_gap_table(layers)}

> [!CAPTION] Table 5. The calculated best difference, and the difference where the measured gap is widest (learning in % of its highest value, forgetting in % of its value at the edge). Every number is the middle of the {len(made_up)} layers; in brackets is the worst tenth.

**Answer: on made-up data and text the square root is the weak part, on images the edge.**

- **Made-up data and text: the idea is good, the formula misses the place.** The measured gap is widest at a smaller difference. There the layers learn about as much, the worst ones more, and they forget about {middle(forgetting_of_rule(made_up, best_difference)) / middle(forgetting_of_rule(made_up, place_of_widest_measured_gap)):.0f} times less. The formula goes {middle(past_the_widest_gap(layer) for layer in made_up):.1f} and {middle(past_the_widest_gap(layer) for layer in text):.1f} times too far, mostly because the square root keeps rising up to the edge.
- **Images: the formula finds the place, but the place is not good enough.** Step 4 stretches the forgetting to 100% at the edge, also when it is really only {middle(layer.forgetting_at(edge(layer)) for layer in adam):.1f}% of the signal. So the formula avoids a forgetting that costs almost nothing, and stops too early.

### 4. Does the length of the training matter?

The formula does not know how long the network trains after the neurons are added. The learning was also measured during the training, so we can check it at earlier moments.

{moments_table(layers)}

> [!CAPTION] Table 6. Learning at the calculated best difference in all {len(layers)} layers, at five moments of the training, in % of the highest learning at that moment. 100% of the training is 100, 550, 400 and 750 steps on the four tasks.

**Answer: only when the training is very short.** After a fifth of the training the worst layers, big ones on made-up data and text, did best with smaller differences than at the end. A likely reason is that they had no time yet to recover from what they forgot. From 60% of the training on, the result changes little.

## Summary

- **The formula works without any training after adding the neurons:** {middle(learned):.0f}% of the highest learning in the middle layer, {worst_tenth(learned):.0f}% in the worst tenth.
- **For most layers it is the same as always taking about {FIXED_DIFFERENCE:g}.** What n × c adds is safety for layers that forget a lot.
- **The widest gap is a good definition of the best difference on made-up data and text.** Measured there, it gives about the same learning with about five times less forgetting.
- **The formula is weakest on images with Adam,** where {below_80(learning_of_rule(adam, best_difference))} of {len(adam)} layers got less than 80%. The reason is step 4: it does not see whether the forgetting at the edge is 1% or 100% of the signal.
- **Two things to improve:** a learning formula that stops rising before the edge, for tanh and GELU, and an edge that knows how much forgetting a layer can really afford, for images.

> [!NOTE] The formula has no fitted numbers, but its form was chosen on these same layers: the square root was picked from several shapes, and the edge from several ways to bring back n and c. So the numbers may be a bit too good, until it is tried on new layers.
"""


def check_claims(layers: list[Layer]) -> None:
    """Every claim of the text that is written in words and not filled in from the data."""
    smaller = [layer for layer in layers if has_smaller_edge(layer)]
    learned = {name: learning_of_rule(layers, rule) for name, rule in RULES.items()}
    formula, fixed, without_forgetting, without_limit = learned.values()
    by_task = {task: learning_of_rule(of_task(layers, task), best_difference) for task in TASKS}
    adam, made_up = of_task(layers, "images"), of_task(layers, "synthetic")
    assert len(layers) == 140 and all(len(of_task(layers, task)) == 35 for task in TASKS)
    assert {layer.added / layer.neurons for layer in layers} >= {0.25, 4} and max(layer.added / layer.neurons for layer in layers) == 4
    assert {layer.networks for layer in layers if layer.task != "language"} == {84, 100}
    assert {layer.networks for layer in layers if layer.task == "language"} == {30}
    assert all(layer.neurons >= 12 and layer.task in ("synthetic", "language") for layer in smaller)
    assert abs(middle(formula) - middle(fixed)) < 1 and worst_tenth(formula) > worst_tenth(fixed)
    assert [layer.name for layer in layers if layer.learning_at(best_difference(layer)) < 0] == ["96x2"] and min(by_task["synthetic"]) < 0
    assert next(layer for layer in made_up if layer.name == "96x2").difference_with_most_learning == 0.14
    assert sum(layer.difference_with_most_learning > best_difference(layer) for layer in adam) > 30
    assert all(abs(best_difference(layer) - part_of_edge(3)) < 1e-9 for task in ("images", "images_sgd") for layer in of_task(layers, task))
    assert min(without_forgetting) < 10 * min(formula) and worst_tenth(without_limit) < 0
    assert middle(learning_of_rule(adam, best_difference_without_limit)) < 50
    assert middle(learning_of_rule(of_task(layers, "images_sgd"), best_difference_without_limit)) < 50
    assert middle(abs(math.log(past_the_widest_gap(layer))) for task in ("images", "images_sgd") for layer in of_task(layers, task)) < math.log(1.2)
    for task in ("synthetic", "language"):
        chosen = of_task(layers, task)  # the square root moves the widest gap more than the forgetting formula does
        assert (middle(past_the_widest_gap(layer, forgetting_from_formula=True) for layer in chosen)
                > middle(past_the_widest_gap(layer, learning_from_formula=True) for layer in chosen))
        assert all(layer.difference_with_most_learning < edge(layer) for layer in chosen)
        assert middle(past_the_widest_gap(layer) for layer in chosen) > 1.3
        at_gap = learning_of_rule(chosen, place_of_widest_measured_gap)
        assert abs(middle(at_gap) - middle(by_task[task])) < 2.5 and worst_tenth(at_gap) > worst_tenth(by_task[task])
        assert 4.5 < middle(forgetting_of_rule(chosen, best_difference)) / middle(forgetting_of_rule(chosen, place_of_widest_measured_gap)) < 5.5
    doubled = [layer for layer in adam if layer.added == layer.neurons]
    assert [doubled[0].neurons, doubled[-1].neurons] == [2, 96]
    assert np.all(np.diff(learning_of_rule(doubled, best_difference)) < 0)
    moments = [[learning_at_moment(layer, moment) for layer in layers] for moment in range(5)]
    for layer in sorted(layers, key=partial(learning_at_moment, moment=0))[:14]:
        assert layer.task in ("synthetic", "language") and layer.neurons >= 16
        assert layer.differences[layer.learning_at_moments[0].argmax()] < layer.difference_with_most_learning
    assert worst_tenth(moments[0]) < 0 and max(map(middle, moments[2:])) - min(map(middle, moments[2:])) < 3


def for_snapshot(layers: list[Layer]) -> dict:
    """What the report shows for every layer. The measured curves are in the snapshot of report 023."""
    return {"script": "documentation/website/scripts/generate_experiment_025_report.py",
            "data": [LAYERS_OF_023.name, LAYERS_OF_024.name], "small_difference": SMALL_DIFFERENCE,
            "layers": [{"task": layer.task, "layer": layer.name, "neurons": layer.neurons, "added": layer.added, "power": layer.power,
                        "networks": layer.networks, "n_times_c": layer.forgetting_at_one, "n_times_c_from_weights": layer.forgetting_from_weights,
                        "edge": edge(layer), "difference_with_most_learning": layer.difference_with_most_learning,
                        "widest_measured_gap": place_of_widest_measured_gap(layer),
                        "rules": {name: {"difference": rule(layer), "learning_percent": layer.learning_at(rule(layer)),
                                         "forgetting_percent": layer.forgetting_at(rule(layer))} for name, rule in RULES.items()}}
                       for layer in layers]}


def main() -> None:
    layers = read_layers()
    check_claims(layers)
    chart_example(next(layer for layer in layers if (layer.task, layer.name) == EXAMPLE))
    chart_learning_at_best_difference(layers)
    chart_layer_sizes(layers)
    chart_layers_with_smaller_edge(layers)
    REPORT.write_text(report(layers), encoding="utf-8")
    SNAPSHOT.write_text(json.dumps(for_snapshot(layers)), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
