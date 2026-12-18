"""Build the Experiment 026 report: three changes of the formula of report 025, checked on the same 140 layers.

Trains nothing. The layers, the formula of 025 and the way a difference is judged come from the generator of report 025:

    python documentation/website/scripts/generate_experiment_026_report.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from functools import partial

import matplotlib.pyplot as plt
import numpy as np

from generate_experiment_025_report import (
    DATA, FORGETTING_COLOR, GRID, INK, LEARNING_COLOR, LOWEST_DIFFERENCE, MUTED, ROOT, SIZE_ROWS, TASKS, Layer, best_difference,
    edge, fixed_difference, forgetting_of_rule, learning_of_rule, middle, of_task, read_layers,
    save_chart, worst_tenth,
)

NAME = "experiment-026-better-place-for-the-best-difference"
REPORT = ROOT / f"documentation/website/content/experiments/{NAME}.md"
SNAPSHOT = DATA / f"{NAME}.json"
PANELS_CHART, REASONS_CHART = "026-best-place-in-12-layers.png", "026-two-reasons.png"
SIZES_CHART = "026-difference-and-layer-size.png"

# The six of the 12 layers in Figure 1 where the formula of 025 is furthest from the widest measured gap.
NUMBERED = {("images", "4x2"): 1, ("images_sgd", "4x2"): 2, ("language", "4x2"): 3,
            ("synthetic", "16x2"): 4, ("language", "16x2"): 5, ("synthetic", "64x2"): 6}
SAME_ACTIVATION_KIND = {"synthetic": "language", "language": "synthetic", "images": "images_sgd", "images_sgd": "images"}

SIZE_CONSTANTS = (4, 8, 16, 32, 64)  # tested values of s in q = N / (N + s)
STOP_POWERS = (2.0, 2.5, 3.0, 4.0)  # tested values of g for tanh and GELU; 4 is the formula of 025
SIZE_CONSTANT, STOP_POWER = 16, 2.5
MEASURED_BEST_COLOR, EARLIER_STOP_COLOR = "#1baf7a", "#4a3aa7"


# ---------------------------------------------------------------- the changed formulas

@dataclass(frozen=True)
class Approach:
    """The formula of 025, with a learning power that can follow the layer size and a gap that can end earlier."""

    size_constant: float | None = None  # s in q = N / (N + s); None keeps the square root
    stop_power: float | None = None  # g for tanh and GELU; None keeps p

    def learning_power(self, layer: Layer) -> float:
        return 0.5 if self.size_constant is None else layer.neurons / (layer.neurons + self.size_constant)

    def gap_power(self, layer: Layer) -> float:
        return self.stop_power if self.stop_power and is_smooth(layer) else layer.power

    def part_of_edge(self, layer: Layer) -> float:
        learning_power, gap_power = self.learning_power(layer), self.gap_power(layer)
        return (learning_power / gap_power) ** (1 / (gap_power - learning_power))

    def difference(self, layer: Layer) -> float:
        return self.part_of_edge(layer) * edge(layer)


def is_smooth(layer: Layer) -> bool:
    """tanh and GELU, against ReLU that has a corner."""
    return layer.power == 4


LAYER_SIZE, EARLIER_STOP, BOTH = Approach(SIZE_CONSTANT), Approach(None, STOP_POWER), Approach(SIZE_CONSTANT, STOP_POWER)
RULES = {"Formula of 025": best_difference, "Layer size": LAYER_SIZE.difference, "Earlier stop": EARLIER_STOP.difference,
         "Both": BOTH.difference, "Always 0.5": fixed_difference}


# ---------------------------------------------------------------- the measured gap

def measured_gap(layer: Layer, differences: np.ndarray) -> np.ndarray:
    """Learning in % of its highest value, minus forgetting in % of the formula at the edge: the two rows of dots of Figure 3 in 025."""
    places = np.log(differences)
    learned = 100 * np.interp(places, np.log(layer.differences), layer.learning) / layer.learning.max()
    forgotten = 100 * np.exp(np.interp(places, np.log(layer.differences), np.log(layer.forgetting)))
    return learned - forgotten / (layer.forgetting_at_one * edge(layer) ** layer.power)


def differences_up_to_the_edge(layer: Layer) -> np.ndarray:
    return np.linspace(0.002, 1, 3000) * edge(layer)


def widest_gap(layer: Layer) -> float:
    differences = differences_up_to_the_edge(layer)
    return float(differences[measured_gap(layer, differences).argmax()])


def part_of_widest_gap(layer: Layer, difference: float) -> float:
    """The measured gap at a difference, in % of the widest one."""
    return 100 * float(measured_gap(layer, np.array([difference]))[0] / measured_gap(layer, np.array([widest_gap(layer)]))[0])


def part_of_widest_gap_with_025(layer: Layer) -> float:
    return part_of_widest_gap(layer, best_difference(layer))


def gap_of_rule(layers: list[Layer], rule) -> list[float]:
    return [part_of_widest_gap(layer, rule(layer)) for layer in layers]


def mean_gap(layers: list[Layer], rule) -> float:
    """A layer below 0 counts as 0, so one failed layer does not decide."""
    return float(np.mean(np.clip(gap_of_rule(layers, rule), 0, None)))


def measured_learning_power(layer: Layer) -> float:
    """The power q for which h x d^q is closest to the measured learning, up to the most learning."""
    return min(np.arange(0.02, 1.501, 0.01), key=partial(distance_of_power, layer))


def distance_of_power(layer: Layer, power: float) -> float:
    """From the measured learning, in % of the highest learning."""
    used = (layer.differences >= LOWEST_DIFFERENCE) & (layer.differences <= layer.difference_with_most_learning)
    shape, learned = layer.differences[used] ** power, layer.learning[used]
    height = shape @ learned / (shape @ shape)
    return float(100 * np.sqrt(np.mean((height * shape - learned) ** 2)) / layer.learning.max())


def first_difference_with(layer: Layer, percent: float) -> float:
    """The smallest measured difference that reaches a part of the highest learning."""
    return float(layer.differences[np.argmax(100 * layer.learning / layer.learning.max() >= percent)])


def best_constants(layers: list[Layer]) -> Approach:
    """The tested constants with the widest mean gap on these layers. ReLU has only the size constant."""
    powers = STOP_POWERS if is_smooth(layers[0]) else (None,)
    return max((Approach(size, power) for size in SIZE_CONSTANTS for power in powers), key=partial(mean_gap_of_approach, layers))


def mean_gap_of_approach(layers: list[Layer], approach: Approach) -> float:
    return mean_gap(layers, approach.difference)


# ---------------------------------------------------------------- comparisons

def changes(layers: list[Layer], rule, numbers_of_rule) -> np.ndarray:
    """How much a rule changes every layer against the formula of 025, in points of %."""
    return np.array(numbers_of_rule(layers, rule)) - np.array(numbers_of_rule(layers, best_difference))


def likely_lead(layers: list[Layer], rule, other_rule) -> tuple[float, float, float]:
    """The lead in the mean gap, and the range of 95% of 5,000 repeats with the layers drawn again at random."""
    leads = np.clip(gap_of_rule(layers, rule), 0, None) - np.clip(gap_of_rule(layers, other_rule), 0, None)
    repeats = np.random.default_rng(0).choice(leads, (5000, len(leads))).mean(axis=1)
    return float(leads.mean()), *map(float, np.percentile(repeats, (2.5, 97.5)))


def power_at_moment(layer: Layer, moment: int) -> float:
    return measured_learning_power(replace(layer, learning=layer.learning_at_moments[moment]))


def layer_named(layers: list[Layer], key: tuple[str, str]) -> Layer:
    return next(layer for layer in layers if (layer.task, layer.name) == key)


def doubled(layers: list[Layer], task: str) -> list[Layer]:
    """The layers of a task that get as many neurons as they have."""
    return sorted((layer for layer in of_task(layers, task) if layer.added == layer.neurons), key=neurons_of)


def neurons_of(layer: Layer) -> int:
    return layer.neurons


# ---------------------------------------------------------------- charts

def legend_above(figure, axis, columns: int) -> None:
    figure.tight_layout()
    figure.legend(*axis.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=columns)


def chart_best_place(layers: list[Layer]) -> None:
    figure, axes = plt.subplots(len(SIZE_ROWS), len(TASKS), figsize=(11.5, 2.5 * len(SIZE_ROWS)), sharex=True, sharey=True)
    for row, (label, name) in zip(axes, SIZE_ROWS.items()):
        for axis, task in zip(row, TASKS):
            layer = layer_named(layers, (task, name))
            shown = layer.differences <= 1
            axis.plot(layer.differences[shown], 100 * layer.learning[shown] / layer.learning.max(), "o", ms=3.2, color=LEARNING_COLOR, label="learning, measured")
            axis.plot(layer.differences[shown], 100 * layer.forgetting[shown] / (layer.forgetting_at_one * edge(layer) ** layer.power), "o", ms=3.2,
                      color=FORGETTING_COLOR, label="forgetting, measured")
            axis.axvline(widest_gap(layer), color=MEASURED_BEST_COLOR, lw=3, label="best, calculated from the measurements")
            axis.axvline(best_difference(layer), color=MUTED, lw=1.5, ls="--", label="best, formula of 025")
            axis.axvline(BOTH.difference(layer), color=INK, lw=1.5, label="best, new formula")
            if (task, name) in NUMBERED:
                axis.text(0.97, 1.06, str(NUMBERED[task, name]), fontsize=10, fontweight="bold", color=INK, ha="right", transform=axis.transAxes,
                          bbox={"facecolor": "white", "edgecolor": INK, "boxstyle": "circle,pad=0.25", "lw": 0.8})
            axis.set(xlim=(-0.02, 1.04), ylim=(-15, 112))
        row[0].set_ylabel(f"{label}\n\n%")
    for axis, title in zip(axes[0], TASKS.values()):
        axis.set_title(title)
    for axis in axes[-1]:
        axis.set_xlabel("difference d")
    legend_above(figure, axes[0, 0], 5)
    save_chart(figure, PANELS_CHART)


def chart_two_reasons(layers: list[Layer]) -> None:
    figure, axes = plt.subplots(2, len(TASKS), figsize=(11.5, 5.8), sharey="row")
    parts = np.linspace(0.002, 1, 400)
    for (above, below), (task, title) in zip(axes.T, TASKS.items()):
        chosen = doubled(layers, task)
        sizes, places = [layer.neurons for layer in chosen], range(len(chosen))
        above.plot(places, [measured_learning_power(layer) for layer in chosen], "o", ms=5, color=LEARNING_COLOR, label="measured")
        above.plot(places, [LAYER_SIZE.learning_power(layer) for layer in chosen], color=INK, lw=1.5, label=f"N / (N + {SIZE_CONSTANT})")
        above.axhline(0.5, color=MUTED, lw=1.5, ls="--", label="square root, formula of 025")
        above.set_xticks(places, sizes, fontsize=7.5)
        above.set(title=title, xlabel="neurons in the layer, N", ylim=(0, 1.05))
        learned = np.array([[layer.learning_at(part * edge(layer)) for part in parts] for layer in of_task(layers, task)])
        below.fill_between(parts, *np.percentile(learned, (10, 90), axis=0), color=LEARNING_COLOR, alpha=0.18, lw=0, label="8 of 10 layers")
        below.plot(parts, np.median(learned, axis=0), color=LEARNING_COLOR, lw=2, label="middle layer, measured")
        below.plot(parts, 100 * np.sqrt(parts), color=MUTED, lw=1.5, ls="--", label="square root, formula of 025")
        below.set(xlabel="difference d / edge", ylim=(0, 105), xlim=(0, 1.02))
    axes[0, 0].set_ylabel("power q of the learning")
    axes[1, 0].set_ylabel("learning, % of the highest")
    axes[0, 0].legend(loc="upper left", fontsize=7.5)
    axes[1, 1].legend(loc="lower right", fontsize=7.5)
    figure.tight_layout()
    save_chart(figure, REASONS_CHART)


def chart_layer_sizes(layers: list[Layer]) -> None:
    figure, axes = plt.subplots(1, len(TASKS), figsize=(11.5, 3.1), sharey=True)
    for axis, (task, title) in zip(axes, TASKS.items()):
        chosen = doubled(layers, task)
        places = range(len(chosen))
        axis.plot(places, list(map(widest_gap, chosen)), "o", ms=6, color=MEASURED_BEST_COLOR, label="best, calculated from the measurements")
        axis.plot(places, list(map(best_difference, chosen)), color=MUTED, lw=1.5, ls="--", label="formula of 025")
        axis.plot(places, list(map(EARLIER_STOP.difference, chosen)), color=EARLIER_STOP_COLOR, lw=1.5, ls="-.", label="earlier stop")
        axis.plot(places, list(map(BOTH.difference, chosen)), color=INK, lw=1.8, label="both changes")
        axis.set_xticks(places, [layer.neurons for layer in chosen], fontsize=7.5)
        axis.set(title=title, xlabel="neurons in the layer, N", ylim=(0, 0.65))
    axes[0].set_ylabel("difference d")
    legend_above(figure, axes[0], 4)
    save_chart(figure, SIZES_CHART)


# ---------------------------------------------------------------- text

FORMULA_STEPS = rf"""**Step 1. Learning (new).** It rises with the difference d. How early it rises now depends on the size of the layer: a small layer has a small power q, so a small difference is already enough.

$$\text{{learning}}(d) = H \cdot \frac{{n}}{{N}} \cdot d^{{\,q}}, \qquad q = \frac{{N}}{{N + {SIZE_CONSTANT}}}$$

In Experiment 025 the power was 1/2 for every layer, which is the square root. Now only a layer of {SIZE_CONSTANT} neurons has it.

**Step 2. Forgetting and the edge.** The edge is the largest difference that makes sense: 1, or the difference where the whole signal is forgotten.

$$\text{{forgetting}}(d) = n \cdot c \cdot d^{{\,p}}, \qquad d_{{\text{{edge}}}} = \min\left(1,\ \left(\frac{{1}}{{n \cdot c}}\right)^{{1/p}}\right)$$

**Step 3. The gap (new).** We look only for the place of the widest gap, so both sides go from 0 to 1, and d is counted in parts of the edge. H and n / N drop out.

$$x = \frac{{d}}{{d_{{\text{{edge}}}}}}, \qquad \text{{gap}}(x) = x^{{\,q}} - x^{{\,g}}, \qquad g = \begin{{cases}} {STOP_POWER:g} & \text{{tanh and GELU}} \\ 3 & \text{{ReLU}} \end{{cases}}$$

In Experiment 025 the second part was the forgetting itself, with the power p: 4 for tanh and GELU, 3 for ReLU. With the smaller power {STOP_POWER:g} it starts to rise earlier, so it also stands for the learning that is lost before the edge.

**Step 4. The widest gap.** It is where both parts rise equally fast.

$$q\,x^{{\,q-1}} = g\,x^{{\,g-1}} \quad\Rightarrow\quad x = \left(\frac{{q}}{{g}}\right)^{{\frac{{1}}{{g-q}}}}$$

**Step 5. The best difference.** It has no d in it, because here d is the answer.

$$d_{{\text{{best}}}} = \left(\frac{{q}}{{g}}\right)^{{\frac{{1}}{{g-q}}}} \cdot d_{{\text{{edge}}}}$$"""


def rules_table(layers: list[Layer]) -> str:
    rows = []
    for name, rule in RULES.items():
        gaps, learned, change = gap_of_rule(layers, rule), learning_of_rule(layers, rule), changes(layers, rule, gap_of_rule)
        against = "" if rule is best_difference else f"{sum(change > 1)} / {sum(change < -1)}"
        rows.append(f"| {name} | **{mean_gap(layers, rule):.1f}%** | {worst_tenth(gaps):.0f}% | {against} | {middle(learned):.0f}% | {worst_tenth(learned):.0f}% "
                    f"| {min(learned):,.0f}% | {middle(forgetting_of_rule(layers, rule)):.1f}% |")
    return "\n".join(["| Formula | Gap, mean | Gap, worst tenth | Layers with a wider / narrower gap than 025 | Learning, middle layer | Learning, worst tenth | Learning, worst layer | Forgetting, middle layer |",
                      "| --- |" + " ---: |" * 7, *rows])


def tasks_table(layers: list[Layer]) -> str:
    rows = []
    for name, rule in {**RULES, "*Widest measured gap*": widest_gap}.items():
        cells = (f"{mean_gap(chosen, rule):.0f}% · {middle(learning_of_rule(chosen, rule)):.0f}%" for chosen in (of_task(layers, task) for task in TASKS))
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(["| Formula | " + " | ".join(TASKS.values()) + " |", "| --- |" + " ---: |" * len(TASKS), *rows])


def numbered_table(layers: list[Layer]) -> str:
    rows = []
    for key, number in NUMBERED.items():
        layer = layer_named(layers, key)
        cells = (f"{rule(layer):.2f} ({part_of_widest_gap(layer, rule(layer)):.0f}%)" for rule in (best_difference, EARLIER_STOP.difference, BOTH.difference))
        rows.append(f"| {number} | {TASKS[layer.task]}, {layer.neurons} neurons | {widest_gap(layer):.2f} | " + " | ".join(cells) + " |")
    return "\n".join(["| | Layer | Best, from the measurements | Formula of 025 | Earlier stop | Both |", "| --- | --- |" + " ---: |" * 4, *rows])


def constants_table(layers: list[Layer]) -> str:
    rows = []
    for size in (None, *SIZE_CONSTANTS):
        label = "square root" if size is None else f"s = {size}"
        rows.append(f"| {label} | " + " | ".join(f"{mean_gap(layers, Approach(size, power).difference):.1f}% ({learning_losses(layers, Approach(size, power))})"
                                                 for power in STOP_POWERS) + " |")
    return "\n".join(["| | " + " | ".join(f"g = {power:g}" for power in STOP_POWERS) + " |", "| --- |" + " ---: |" * len(STOP_POWERS), *rows])


def learning_losses(layers: list[Layer], approach: Approach) -> int:
    """Layers that learn at least 5 points less than with the formula of 025."""
    return int(sum(changes(layers, approach.difference, learning_of_rule) < -5))


def other_task_table(layers: list[Layer]) -> str:
    rows = []
    for task, other in SAME_ACTIVATION_KIND.items():
        chosen, approach = of_task(layers, task), best_constants(of_task(layers, other))
        power = f"g = {approach.stop_power:g}" if approach.stop_power else "g = 3"
        rows.append(f"| {TASKS[task]} | {TASKS[other]} | s = {approach.size_constant}, {power} | {mean_gap(chosen, best_difference):.1f}% | {mean_gap(chosen, approach.difference):.1f}% |")
    return "\n".join(["| Checked on | Constants chosen on | Chosen | Gap, formula of 025 | Gap, these constants |", "| --- | --- | ---: | ---: | ---: |", *rows])


def report(layers: list[Layer]) -> str:
    example = layer_named(layers, ("language", "4x2"))
    lead, lowest, highest = likely_lead(layers, BOTH.difference, best_difference)
    close, close_low, close_high = likely_lead(layers, BOTH.difference, EARLIER_STOP.difference)
    adam, made_up, text = (of_task(layers, task) for task in ("images", "synthetic", "language"))
    top_left = layer_named(layers, ("synthetic", "4x2"))
    numbered = [layer_named(layers, key) for key in NUMBERED]
    reach_80 = [first_difference_with(layer, 80) for layer in numbered[:3]]
    biggest = layer_named(layers, ("synthetic", "96x2"))
    learned_at = [middle(layer.learning_at(difference) for layer in layers) for difference in (0.01, 0.1, 0.5)]
    powers = [middle(power_at_moment(layer, moment) for layer in layers) for moment in (0, 4)]
    losing, learning_change = (changes(layers, BOTH.difference, numbers) for numbers in (gap_of_rule, learning_of_rule))
    return f"""# Experiment 026: a better place for the best difference

## Context

When neurons are added to a layer, each new neuron is a changed copy of an old one, and the size of the change is the **difference**, written **d**. Experiment 025 calculated the best difference with one short formula: the place where the gap between learning and forgetting is widest. It was good on average, but in some layers the line was clearly not in the best place. Here we look at why, and try three changes of the formula.

> [!NOTE] In short: the formula of 025 stops too late in small layers and in layers with tanh or GELU. With **both changes together** the measured gap is on average {mean_gap(layers, BOTH.difference):.1f}% of the widest one, instead of {mean_gap(layers, best_difference):.1f}%, and a typical layer learns as much as before. But most of this comes from the simplest change, stopping earlier with tanh and GELU ({mean_gap(layers, EARLIER_STOP.difference):.1f}%), and these layers cannot tell which of the two is really better. Images with Adam are still not solved.

## Setup

Nothing new was trained. We use the same {len(layers)} layers as Experiment 025, {len(adam)} for each of four tasks: made-up data (tanh), images trained with Adam and with SGD (ReLU), and text (GELU). Learning and forgetting were measured in each of them at 42 differences.

- **Learning:** how much the loss improves after adding the neurons, minus the same for exact copies. In % of the highest learning of the layer.
- **Forgetting:** how much adding the neurons changes the signal that the next layer gets, before any training.
- **The edge:** the largest difference that makes sense, 1 or less (explained in Experiment 025).
- **How we judge a difference:** the measured gap there, in % of the widest measured gap of the layer. 100% means that the formula found exactly the right place. The gap is the learning minus the forgetting, where 100% of forgetting is what the formula gives at the edge.

Learning depends strongly on the difference: in the middle of all {len(layers)} layers it is {learned_at[0]:.0f}% of its highest value at d = 0.01, {learned_at[1]:.0f}% at 0.1 and {learned_at[2]:.0f}% at 0.5.

## What went wrong?

For every layer we can find the best place from the measurements: the difference where the measured gap is widest. This needs many trainings, so it is not a rule to use, but it shows where a formula should land.

![Measured learning and forgetting in 12 layers, with the best place from the measurements and from the formulas](/assets/experiments/{PANELS_CHART})

> [!CAPTION] Figure 1. Layers of 4, 16 and 64 neurons (rows) that get as many new neurons as they have. Dots: measured. Green: the best place calculated from the measurements. Black: the best place from the new formula, with both changes explained below. Dashed: the same from the formula of 025; on images with 16 neurons it is hidden behind the black line, because both formulas give the same place. The numbers are the six layers where the formula of 025 was furthest from the widest gap.

In all six the formula of 025 stops too late. There are two reasons:

![The power of the learning against the layer size, and the learning up to the edge](/assets/experiments/{REASONS_CHART})

> [!CAPTION] Figure 2. Top: the power q for which $d^{{\\,q}}$ is closest to the measured learning, in layers that get as many neurons as they have. A small power means that a small difference is already enough. Bottom: the measured learning between 0 and the edge, in all {len(adam)} layers of each task.

1. **Small layers learn early (layers 1, 2 and 3).** They reach 80% of their highest learning already at d = {min(reach_80):.2f} to {max(reach_80):.2f}. The formula uses the square root for every layer, but the measured power grows with the size of the layer, in all four tasks. The black line is what the new formula uses. It is the same for all tasks, so it is not exact: the text layers are above it, and most layers with Adam below.
2. **With tanh and GELU the learning falls before the edge (layers 3, 4, 5 and 6).** It is typically highest at about {middle(layer.difference_with_most_learning / edge(layer) for layer in made_up + text):.2f} of the edge. The square root never falls, so the formula goes on for too long. With ReLU it is highest later, at {middle(layer.difference_with_most_learning / edge(layer) for layer in of_task(layers, 'images_sgd')):.2g} of the edge with SGD and at the edge itself with Adam.

Not every distance between the lines is a big mistake. Where the learning is almost flat, many places are nearly as good. In the top left layer the formula of 025 gives {best_difference(top_left):.2f} and the best place is {widest_gap(top_left):.2f}, but it still has {part_of_widest_gap(top_left, best_difference(top_left)):.0f}% of the widest gap. In layers 1 and 4 it has {part_of_widest_gap(numbered[0], best_difference(numbered[0])):.0f}%.

## Three changes of the formula

The new formula has five steps. Steps 1 and 3 are changed, the rest is the same as in Experiment 025.

{FORMULA_STEPS}

The letters:

- **N** is the number of neurons the layer had, and **n** the number of added ones. Both are known.
- **c** is the forgetting of one added neuron at d = 1. It is calculated from the weights, or measured once before any training.
- **p** is a constant of the activation: 4 for tanh and GELU, 3 for ReLU.
- **H** is the height of the learning. We do not need it, because it drops out in step 3.
- **{SIZE_CONSTANT} and {STOP_POWER:g}** are constants, the same for every layer. We chose them on these layers, see check 3.

We test each change alone and both together:

- **Layer size** uses only the new step 1.
- **Earlier stop** uses only the new step 3. The result is very simple: {EARLIER_STOP.part_of_edge(made_up[0]):.2f} of the edge instead of 0.55 for tanh and GELU.
- **Both** uses the two together.

**One example**, layer 3: a text layer of {example.neurons} neurons that gets {example.added} more, with n × c = {example.forgetting_at_one:.2f}.

$$q = \\frac{{{example.neurons}}}{{{example.neurons} + {SIZE_CONSTANT}}} = {BOTH.learning_power(example):.2f}, \\qquad d_{{\\text{{edge}}}} = \\min\\left(1,\\ \\left(\\frac{{1}}{{{example.forgetting_at_one:.2f}}}\\right)^{{1/4}}\\right) = {edge(example):.0f}$$

$$d_{{\\text{{best}}}} = \\left(\\frac{{{BOTH.learning_power(example):.2f}}}{{{STOP_POWER:g}}}\\right)^{{\\frac{{1}}{{{STOP_POWER:g} - {BOTH.learning_power(example):.2f}}}}} \\cdot {edge(example):.0f} = {BOTH.difference(example):.2f}$$

The formula of 025 gave {best_difference(example):.2f}. The measured gap is widest at {widest_gap(example):.2f}.

## Does it work?

### 1. Which change is the best?

{rules_table(layers)}

> [!CAPTION] Table 1. All {len(layers)} layers. The gap is in % of the widest measured gap of the layer; in its mean a layer below 0 counts as 0. A gap counts as wider or narrower when it changes by more than 1 point. One layer in ten is below the "worst tenth". Forgetting is in % of the signal.

**Answer: both together have the widest gap, but the earlier stop is almost as good and the safest.**

- **Both** is better than the formula of 025 by {lead:.1f} points. That is more than chance: when the layers are drawn again at random, the lead stays between {lowest:.1f} and {highest:.1f}.
- **Both against the earlier stop** is only {close:.1f} points, from {close_low:.1f} to {close_high:.1f}. So we cannot say which one is better.
- **The learning stays as good as it was.** {sum(learning_change > 1)} layers learn at least 1 point more with both changes and {sum(learning_change < -1)} learn less, but only {learning_losses(layers, BOTH)} lose 5 points or more ({learning_losses(layers, EARLIER_STOP)} with the earlier stop). The middle layer stays at {middle(learning_of_rule(layers, BOTH.difference)):.0f}%, and the forgetting falls from {middle(forgetting_of_rule(layers, best_difference)):.1f}% to {middle(forgetting_of_rule(layers, BOTH.difference)):.1f}%.
- **Layer size alone is not enough.** It makes big layers with tanh go even further, where they already went too far.

{tasks_table(layers)}

> [!CAPTION] Table 2. Every task by itself: the mean gap, then the learning in the middle layer. The last row is the measured best place, which needs trainings.

![The calculated and the measured best difference for every layer size](/assets/experiments/{SIZES_CHART})

> [!CAPTION] Figure 3. Layers that get as many neurons as they have, for all 12 sizes. Green: where the measured gap is widest. With ReLU the earlier stop is the same as the formula of 025.

- **Text gains the most.** The new line follows the dots almost everywhere.
- **Images gain in small layers,** where the old formula gave the same difference for every size.
- **Big layers on made-up data are the weak place.** There the best difference falls faster than any of the formulas. The biggest one, {biggest.neurons} neurons that get {biggest.added} more, still learns less than exact copies with both changes ({biggest.learning_at(BOTH.difference(biggest)):.0f}%, and {biggest.learning_at(best_difference(biggest)):.0f}% with the formula of 025). With the earlier stop it gets {biggest.learning_at(EARLIER_STOP.difference(biggest)):.0f}%.
- **Images with Adam still learn too little.** A typical layer gets {middle(learning_of_rule(adam, BOTH.difference)):.0f}%, and the widest measured gap itself gives only {middle(learning_of_rule(adam, widest_gap)):.0f}%. So a better place in the gap cannot solve this. It is the edge that must change.

### 2. Are the six layers better now?

{numbered_table(layers)}

> [!CAPTION] Table 3. The six numbered layers of Figure 1 and their best differences. In brackets is the measured gap in % of the widest one.

**Answer: yes, all six with both changes.** Layer 2 is only partly repaired: it learns so early that the best place is {widest_gap(layer_named(layers, ("images_sgd", "4x2"))):.2f}, and the new formula gives {BOTH.difference(layer_named(layers, ("images_sgd", "4x2"))):.2f}. In layer 6 the earlier stop alone is better than both. Over all layers, both changes make the gap narrower in {sum(losing < -1)}, by {-np.min(losing):.0f} points in the worst one.

### 3. Did we just choose lucky constants?

We tried {len(SIZE_CONSTANTS)} values of the size constant s in $q = N / (N + s)$, and {len(STOP_POWERS)} values of the power g for tanh and GELU.

{constants_table(layers)}

> [!CAPTION] Table 4. The mean gap for every pair of constants, and in brackets the number of layers that learn at least 5 points less than with the formula of 025. "Square root" with g = 4 is the formula of 025.

Many pairs are almost equally good. With s = 16 the gap is the same for g = 2 and g = 2.5, but g = 2 costs learning in {learning_losses(layers, Approach(16, 2.0))} layers and g = 2.5 in {learning_losses(layers, BOTH)}. So we took {STOP_POWER:g}.

A harder check: we choose the constants on one task and use them on another one with the same kind of activation.

{other_task_table(layers)}

> [!CAPTION] Table 5. The mean gap on a task that was not used to choose the constants.

**Answer: no, the changes also help on a task that was not used for choosing.** They do in all four cases, by {min(other_task_gains(layers)):.1f} to {max(other_task_gains(layers)):.1f} points. But the form of the changes came from looking at all of these layers, so only new layers can really prove it. The constants also belong to these training lengths: the measured power q was typically {powers[0]:.2f} after a fifth of the training and {powers[1]:.2f} at the end, so after a shorter training the best constant would be bigger.

## Summary

- **The formula of 025 made two mistakes:** small layers learn earlier than the square root says, and with tanh and GELU the learning falls before the edge.
- **Both changes together are the best formula so far:** {mean_gap(layers, BOTH.difference):.1f}% of the widest gap instead of {mean_gap(layers, best_difference):.1f}%, with about the same learning and less forgetting.
- **The earlier stop is the simplest change and almost as good:** {EARLIER_STOP.part_of_edge(made_up[0]):.2f} of the edge instead of 0.55 for tanh and GELU. It made the gap narrower in only {sum(changes(layers, EARLIER_STOP.difference, gap_of_rule) < -1)} of {len(layers)} layers.
- **Not solved:** images with Adam, which need another edge, and the biggest layers on made-up data.
- **What goes on:** both formulas, "both" and "earlier stop", should be compared on new layers that were not used here. Their differences can be written down before the first training.
"""


def other_task_gains(layers: list[Layer]) -> list[float]:
    return [mean_gap(of_task(layers, task), best_constants(of_task(layers, other)).difference) - mean_gap(of_task(layers, task), best_difference)
            for task, other in SAME_ACTIVATION_KIND.items()]


def check_claims(layers: list[Layer]) -> None:
    """Every claim of the text that is written in words and not filled in from the data."""
    means = {name: mean_gap(layers, rule) for name, rule in RULES.items()}
    assert max(means, key=means.get) == "Both" and len(layers) == 140 and all(len(of_task(layers, task)) == 35 for task in TASKS)
    assert likely_lead(layers, BOTH.difference, best_difference)[1] > 0 > likely_lead(layers, BOTH.difference, EARLIER_STOP.difference)[1]
    assert means["Earlier stop"] - means["Formula of 025"] > (means["Both"] - means["Formula of 025"]) / 2
    learned = {name: learning_of_rule(layers, rule) for name, rule in RULES.items()}
    assert middle(learned["Both"]) > middle(learned["Formula of 025"]) and worst_tenth(learned["Both"]) > worst_tenth(learned["Formula of 025"])
    assert middle(learned["Both"]) - middle(learned["Formula of 025"]) < 1
    for task in TASKS:  # the measured power grows with the layer size
        chosen = doubled(layers, task)
        assert [layer.neurons for layer in chosen] == [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96]
        assert np.corrcoef(range(12), [measured_learning_power(layer) for layer in chosen])[0, 1] > 0.9
    for task, earliest in (("synthetic", True), ("language", True), ("images", False), ("images_sgd", False)):
        assert (middle(layer.difference_with_most_learning / edge(layer) for layer in of_task(layers, task)) < 0.5) == earliest
    assert all(layer.difference_with_most_learning < edge(layer) for task in ("synthetic", "language") for layer in of_task(layers, task))
    assert middle(layer.difference_with_most_learning / edge(layer) for layer in of_task(layers, "images")) == 1
    power_over_line = {task: [measured_learning_power(layer) - LAYER_SIZE.learning_power(layer) for layer in doubled(layers, task)] for task in TASKS}
    assert min(power_over_line["language"]) > 0 and sum(value < 0 for value in power_over_line["images"]) >= 10
    shown = [layer_named(layers, (task, name)) for task in TASKS for name in SIZE_ROWS.values()]
    furthest = sorted(shown, key=part_of_widest_gap_with_025)[:len(NUMBERED)]
    assert {(layer.task, layer.name) for layer in furthest} == set(NUMBERED)
    assert all(abs(BOTH.difference(layer) - best_difference(layer)) < 1e-9 for layer in shown if layer.neurons == 16 and not is_smooth(layer))
    numbered = [layer_named(layers, key) for key in NUMBERED]
    assert all(part_of_widest_gap(layer, BOTH.difference(layer)) > part_of_widest_gap(layer, best_difference(layer)) for layer in numbered)
    assert all(best_difference(layer) > widest_gap(layer) for layer in numbered)
    assert part_of_widest_gap(numbered[5], EARLIER_STOP.difference(numbered[5])) > part_of_widest_gap(numbered[5], BOTH.difference(numbered[5]))
    assert round(part_of_widest_gap(numbered[0], best_difference(numbered[0]))) == round(part_of_widest_gap(numbered[3], best_difference(numbered[3])))
    big = [layer for layer in of_task(layers, "synthetic") if layer.neurons >= 24]
    assert all(LAYER_SIZE.difference(layer) > best_difference(layer) > widest_gap(layer) for layer in big if layer.added <= layer.neurons)
    biggest = layer_named(layers, ("synthetic", "96x2"))
    assert biggest.learning_at(BOTH.difference(biggest)) < 0 < biggest.learning_at(EARLIER_STOP.difference(biggest))
    gains = {task: mean_gap(of_task(layers, task), BOTH.difference) - mean_gap(of_task(layers, task), best_difference) for task in TASKS}
    assert max(gains, key=gains.get) == "language" and min(gains.values()) > 0
    assert all(EARLIER_STOP.difference(layer) == best_difference(layer) for task in ("images", "images_sgd") for layer in of_task(layers, task))
    assert abs(mean_gap(layers, Approach(16, 2.0).difference) - means["Both"]) < 0.15 and min(other_task_gains(layers)) > 0
    assert abs(mean_gap(layers, Approach(None, 4.0).difference) - means["Formula of 025"]) < 1e-9


def for_snapshot(layers: list[Layer]) -> dict:
    """What the report shows for every layer. The measured curves are in the snapshot of report 023."""
    return {"script": "documentation/website/scripts/generate_experiment_026_report.py", "size_constant": SIZE_CONSTANT, "stop_power": STOP_POWER,
            "layers": [{"task": layer.task, "layer": layer.name, "neurons": layer.neurons, "added": layer.added, "n_times_c": layer.forgetting_at_one,
                        "edge": edge(layer), "widest_measured_gap": widest_gap(layer), "measured_learning_power": float(measured_learning_power(layer)),
                        "rules": {name: {"difference": rule(layer), "gap_percent": part_of_widest_gap(layer, rule(layer)),
                                         "learning_percent": layer.learning_at(rule(layer)), "forgetting_percent": layer.forgetting_at(rule(layer))}
                                  for name, rule in RULES.items()}} for layer in layers]}


def main() -> None:
    layers = read_layers()
    check_claims(layers)
    chart_best_place(layers)
    chart_two_reasons(layers)
    chart_layer_sizes(layers)
    REPORT.write_text(report(layers), encoding="utf-8")
    SNAPSHOT.write_text(json.dumps(for_snapshot(layers)), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
