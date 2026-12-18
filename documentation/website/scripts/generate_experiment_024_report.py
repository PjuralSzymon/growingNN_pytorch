"""Build the Experiment 024 report: which simple formulas fit the learning, the forgetting and the LFI of many layers.

Reads the summary of exp024_4 and trains nothing. Rebuild that summary from the saved networks with

    python -m experiments.exp024_4_formula_settings --only-summary
    python documentation/website/scripts/generate_experiment_024_report.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ASSETS = ROOT / "documentation/website/app/public/assets/experiments"
NAME = "experiment-024-simple-formulas-on-many-layers"
REPORT = ROOT / f"documentation/website/content/experiments/{NAME}.md"
SNAPSHOT = ROOT / f"documentation/website/data/experiments/{NAME}.json"
RESULTS = ROOT / "experiments/output/exp024_4_formula_settings/summary.json"
EXAMPLE_CHART, SHAPES_CHART, ERRORS_CHART = "024-example.png", "024-learning-shapes.png", "024-learning-errors.png"
FORGETTING_CHART, LFI_CHART = "024-forgetting.png", "024-lfi.png"
SIZES_CHART, OTHER_SIZES_CHART, ADDED_CHART = "024-formulas-sizes.png", "024-formulas-other-sizes.png", "024-formulas-added.png"
CALCULATED_LFI_CHART = "024-calculated-lfi.png"

TASKS = {"synthetic": "Made-up data", "images": "Images, Adam", "images_sgd": "Images, SGD", "language": "Text"}
MAIN_LAYER, EXAMPLE = "8x2", "language/8x2"
SHAPES = {"logarithm_squared": "Smooth logarithm", "logarithm": "Logarithm", "power_free": "Free power",
          "power_0.50": "Square root", "power_mirror_of_forgetting": "Mirror of forgetting", "power_1.00": "Straight line"}
DRAWN_SHAPES = ("logarithm_squared", "power_free", "power_0.50")
HALF, WHOLE = "to_half_top|every_gap", "to_top|every_gap"
CHOSEN = f"logarithm_squared|{HALF}"
RULES = {"typical_of_task|none|typical_of_task": "Typical LFI of the task",
         f"{CHOSEN}|none|measured_jump_crossing": "Learning meets the loss jump",
         f"{CHOSEN}|calculated_fixed_power|mixed_crossing": "Learning meets forgetting",
         f"{CHOSEN}|calculated_fixed_power|mixed_top": "Learning minus forgetting is highest"}
TYPICAL, JUMP, CROSSING, HIGHEST = RULES
SIZE_ROWS = {f"{size} neurons": f"{size}x2" for size in (4, 16, 64)}
OTHER_SIZE_ROWS = {f"{size} neurons": f"{size}x2" for size in (2, 8, 32, 96)}
ADDED_ROWS = {"4 neurons added": "8x1.5", "16 neurons added": "8x3", "32 neurons added": "8x5"}
LETTER_TASKS = ("synthetic", "language")  # on images s is not one clear number
WORKED = 0.2  # the difference of the worked example

SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
TASK_COLORS = dict(zip(TASKS, SERIES))
SHAPE_STYLES = {"logarithm_squared": INK, "power_free": "#d03b3b", "power_0.50": "#6a4ce2"}
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
    "axes.grid": True, "axes.axisbelow": True, "font.size": 9, "legend.frameon": False,
})


# ---------------------------------------------------------------- numbers

def learning_shape(shape: str, record: dict, gaps: np.ndarray) -> np.ndarray:
    """A fitted learning formula, with the letters saved for one layer."""
    if shape == "logarithm":
        return record["scale"] * np.log10(1 + gaps / record["parameter"])
    if shape == "logarithm_squared":
        return record["scale"] * np.log10(1 + (gaps / record["parameter"]) ** 2)
    return record["scale"] * gaps ** record["parameter"]


def middle(values) -> float:
    return float(np.median(list(values)))


def errors_of_shape(cases: dict, shape: str, fitted: str, measure: str, task: str | None = None) -> list[float]:
    """In % of the highest learning, one for every layer (of *task*)."""
    return [100 * case["learning"][f"{shape}|{fitted}"][measure] for case in cases.values() if task in (None, case["task"])]


def forgetting_errors(cases: dict, form: str, task: str | None = None, factor: float | None = None) -> list[float]:
    return [100 * case["forgetting"][form]["error"] for case in cases.values()
            if form in case["forgetting"] and task in (None, case["task"]) and factor in (None, case["factor"])]


def times_off(cases: dict, rule: str, task: str | None = None) -> np.ndarray:
    """How many times the predicted LFI is above or below the measured one; infinite where a rule gives none."""
    return np.array([math.inf if case["top"][rule]["top"] is None else math.exp(case["top"][rule]["abs_log_ratio"])
                     for case in cases.values() if rule in case["top"] and task in (None, case["task"])])


def learning_kept(cases: dict, rule: str) -> float:
    return 100 * middle(case["top"][rule]["learning_kept"] for case in cases.values()
                        if rule in case["top"] and case["top"][rule]["top"] is not None)


def without_prediction(cases: dict, rule: str) -> int:
    return int(np.isinf(times_off(cases, rule)).sum())


def predictions_of_lfi(summary: dict) -> dict:
    """Every combination of a learning shape, a fit and a rule that predicts the LFI without the measured learning."""
    return {name: entry for name, entry in summary["settings"]["top"].items()
            if not name.startswith(("typical_of_task", "measured|")) and "measured_fitted_power" not in name}


def for_snapshot(value):
    """Numbers with 5 significant digits, and for every layer only the LFI rules the report shows."""
    if isinstance(value, dict):
        return {key: for_snapshot(part) for key, part in value.items()
                if key.count("|") < 3 or key in RULES}
    if isinstance(value, list):
        return [for_snapshot(part) for part in value]
    return float(f"{value:.5g}") if isinstance(value, float) else value


def place_of(gaps, gap: float) -> int:
    return int(np.abs(np.array(gaps) - gap).argmin())


def calculated_learning(calculated: dict, gaps: np.ndarray) -> np.ndarray:
    return calculated["a"] * np.log10(1 + (gaps / calculated["s"]) ** 2)


def formula_by_measured(case: dict, part_of_lfi: float) -> tuple[float, float | None]:
    """Calculated learning and forgetting divided by the measured ones, at the measured difference closest to a part of
    the measured LFI. No forgetting when C did not come from the weights."""
    calculated, measured = case["calculated"], case["calculated"]["measured"]
    place = place_of(measured["gaps"], part_of_lfi * measured["top_gap"])
    gap = measured["gaps"][place]
    learned = calculated_learning(calculated, gap) / measured["learning"][place]
    if not calculated["C_from_weights"]:
        return learned, None
    return learned, calculated["C"] * gap ** case["power"] / measured["forgetting"][place]


def calculated_lfi_off(cases: dict, task: str | None = None, guess: str = "top") -> float:
    """How many times the calculated LFI, or the typical LFI of the other layers, is typically off."""
    return middle(math.exp(abs(math.log(case["calculated"][guess] / case["calculated"]["measured"]["top_gap"])))
                  for case in cases.values() if task in (None, case["task"]))


def calculated_learning_kept(cases: dict, task: str | None = None) -> float:
    return 100 * middle(case["calculated"]["learning_kept"] for case in cases.values() if task in (None, case["task"]))


def calculated_learning_error(cases: dict, task: str | None = None) -> float:
    return 100 * middle(case["calculated"]["error"] for case in cases.values() if task in (None, case["task"]))


def shared_layers(cases: dict) -> dict:
    """The layers for which every rule could be tried: those with a calculated forgetting."""
    return {name: case for name, case in cases.items() if case["forgetting"]}


# ---------------------------------------------------------------- charts

def save_chart(figure, name: str) -> None:
    figure.savefig(ASSETS / name, dpi=200, bbox_inches="tight")
    plt.close(figure)


def legend_on_top(figure, axis, columns: int) -> None:
    handles, labels = axis.get_legend_handles_labels()
    figure.tight_layout()
    figure.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=columns)


def draw_learning(axis, case: dict, shapes) -> None:
    gaps, learning = np.array(case["measured"]["gaps"]), np.array(case["measured"]["learning"])
    lfi = case["top_gap"]
    shown = gaps <= lfi
    axis.plot(gaps[shown], learning[shown], "o", color=SERIES[0], markersize=4, label="measured learning (mean)")
    for shape in shapes:
        record, color = case["learning"][f"{shape}|{HALF}"], SHAPE_STYLES[shape]
        below, above = np.linspace(0, lfi / 2, 200), np.linspace(lfi / 2, lfi, 100)
        axis.plot(below, learning_shape(shape, record, below), color=color, label=SHAPES[shape].lower())
        axis.plot(above, learning_shape(shape, record, above), color=color, linestyle="--")
    axis.set_xlabel("difference d")


def draw_forgetting(axis, case: dict) -> None:
    measured, rule = case["measured_forgetting"], case["forgetting"]["calculated_fixed_power"]
    gaps, forgotten = np.array(measured["gaps"]), 100 * np.array(measured["forgetting"])
    shown, line = gaps <= case["top_gap"], np.linspace(0, case["top_gap"], 200)
    axis.plot(gaps[shown], forgotten[shown], "o", color=SERIES[1], markersize=4, label="measured forgetting (mean)")
    axis.plot(line, 100 * rule["coefficient"] * line ** rule["power"], color=INK, label="calculated from the weights")
    axis.set_xlabel("difference d")


def chart_example(case: dict) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    draw_forgetting(axes[0], case)
    axes[0].set(title="1. Forgetting", ylabel="forgetting, % of the signal")
    draw_learning(axes[1], case, ("logarithm_squared",))
    axes[1].set(title="2. Learning", ylabel="what the new neurons learn")
    gaps, end = np.array(case["measured"]["gaps"]), 1.8 * case["top_gap"]
    shown, line = gaps <= end, np.linspace(0, end, 300)
    axes[2].plot(line, learning_shape("logarithm_squared", case["learning"][CHOSEN], line), color=INK, label="learning formula")
    axes[2].plot(gaps[shown], np.array(case["measured"]["learning"])[shown], "o", color=SERIES[0], markersize=4, label="measured learning")
    axes[2].plot(gaps[shown], np.array(case["measured"]["loss_jump"])[shown], "o-", color=SERIES[3], markersize=4, label="measured loss jump")
    axes[2].axvline(case["top_gap"], color=MUTED, linestyle=":", label="measured LFI")
    axes[2].axvline(case["top"][JUMP]["top"], color=SERIES[3], linestyle="--", label="predicted LFI")
    axes[2].set(title="3. The LFI", xlabel="difference d", ylabel="units of the loss")
    for axis in axes:
        axis.legend(fontsize=7, loc="upper left")
        axis.margins(y=0.25)
    figure.tight_layout()
    save_chart(figure, EXAMPLE_CHART)


def chart_learning_shapes(cases: dict) -> None:
    figure, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    for axis, (task, title) in zip(axes, TASKS.items()):
        draw_learning(axis, cases[f"{task}/{MAIN_LAYER}"], DRAWN_SHAPES)
        axis.set_title(title)
    axes[0].set_ylabel("what the new neurons learn")
    legend_on_top(figure, axes[0], 4)
    save_chart(figure, SHAPES_CHART)


def chart_learning_errors(cases: dict) -> None:
    figure, axis = plt.subplots(figsize=(9, 3.4))
    for place, shape in enumerate(SHAPES):
        for offset, task in enumerate(TASKS):
            errors = errors_of_shape(cases, shape, HALF, "error", task)
            axis.plot(place + 0.17 * (offset - 1.5) + np.linspace(-0.05, 0.05, len(errors)), errors, "o", markersize=3.5,
                      color=TASK_COLORS[task], label=TASKS[task] if place == 0 else None)
        axis.hlines(middle(errors_of_shape(cases, shape, HALF, "error")), place - 0.4, place + 0.4, color=INK,
                    label="middle of all 40 layers" if place == 0 else None)
    axis.set_xticks(range(len(SHAPES)), SHAPES.values())
    axis.set_ylabel("distance from the measured\nlearning, % of the highest")
    axis.set_ylim(0)
    legend_on_top(figure, axis, 5)
    save_chart(figure, ERRORS_CHART)


def chart_forgetting(cases: dict) -> None:
    figure, axes = plt.subplots(1, 4, figsize=(11, 2.9))
    for axis, (task, title) in zip(axes, TASKS.items()):
        draw_forgetting(axis, cases[f"{task}/{MAIN_LAYER}"])
        axis.set_title(title)
    axes[0].set_ylabel("forgetting, % of the signal")
    legend_on_top(figure, axes[0], 2)
    save_chart(figure, FORGETTING_CHART)


def chart_lfi(cases: dict) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    for axis, rule in zip(axes, (TYPICAL, JUMP, CROSSING)):
        axis.plot([0, 2], [0, 2], color=MUTED, linestyle=":", label="exactly right")
        for task, title in TASKS.items():
            found = [(case["top_gap"], case["top"][rule]["top"]) for case in cases.values()
                     if case["task"] == task and case["top"][rule]["top"] is not None]
            axis.plot(*zip(*found), "o", markersize=4.5, alpha=0.8, color=TASK_COLORS[task], label=title)
        axis.set(title=RULES[rule], xlabel="measured LFI", xlim=(0, 1.6), ylim=(0, 2.05))
    axes[0].set_ylabel("predicted LFI")
    legend_on_top(figure, axes[0], 5)
    save_chart(figure, LFI_CHART)


def draw_both_formulas(axis, case: dict) -> None:
    """The calculated lines and the calculated LFI, with the measured values as dots. Everything is in % of the calculated
    value at the calculated LFI, so nothing measured moves the lines."""
    calculated, measured = case["calculated"], case["calculated"]["measured"]
    gaps, lfi, power = np.array(measured["gaps"]), calculated["top"], case["power"]
    end = min(gaps[-1], max(1.0, 2 * lfi))
    shown, line = gaps <= end + 1e-9, np.linspace(0, end, 500)
    highest, forgotten_at_lfi = calculated_learning(calculated, lfi) / 100, calculated["C"] * lfi**power / 100
    learning = np.array(measured["learning"])[shown] / highest
    axis.plot(gaps[shown], learning, "o", ms=2.8, color=SERIES[0], label="learning, measured")
    axis.plot(line, calculated_learning(calculated, line) / highest, lw=1.3, color=SERIES[0], label="learning, calculated")
    axis.plot(gaps[shown], np.array(measured["forgetting"])[shown] / forgotten_at_lfi, "o", ms=2.8, color=SERIES[1],
              label="forgetting, measured")
    axis.plot(line, calculated["C"] * line**power / forgotten_at_lfi, lw=1.3, color=SERIES[1], label="forgetting, calculated",
              ls="-" if calculated["C_from_weights"] else "--")
    axis.axvline(lfi, lw=1.2, ls=":", color=INK, label="LFI, calculated")
    axis.text(lfi + 0.02 * end, 0.04, f"LFI = {lfi:.2f}", fontsize=8, color=INK, transform=axis.get_xaxis_transform())
    axis.set_xlim(-0.02 * end, 1.02 * end)
    highest_shown = max(160, 1.08 * learning.max())  # every learning dot stays in the panel
    axis.set_ylim(max(-0.35 * highest_shown, min(-0.03 * highest_shown, 1.1 * learning.min())), highest_shown)


def chart_both_formulas(cases: dict, rows: dict, name: str) -> None:
    figure, axes = plt.subplots(len(rows), 4, figsize=(11.5, 2.6 * len(rows)))
    for row, (label, layer) in zip(axes, rows.items()):
        for axis, task in zip(row, TASKS):
            draw_both_formulas(axis, cases[f"{task}/{layer}"])
        row[0].set_ylabel(f"{label}\n\nin % of the calculated\nvalue at the LFI")
    for axis, title in zip(axes[0], TASKS.values()):
        axis.set_title(title)
    for axis in axes[-1]:
        axis.set_xlabel("difference d")
    legend_on_top(figure, axes[0, 0], 5)
    save_chart(figure, name)


def chart_calculated_lfi(cases: dict) -> None:
    figure, axis = plt.subplots(figsize=(4.6, 4))
    axis.plot([0, 1.6], [0, 1.6], color=MUTED, linestyle=":", label="exactly right")
    for task, title in TASKS.items():
        found = [case["calculated"] for case in cases.values() if case["task"] == task]
        axis.plot([layer["measured"]["top_gap"] for layer in found], [layer["top"] for layer in found], "o", markersize=5,
                  alpha=0.8, color=TASK_COLORS[task], label=title)
    axis.set(xlabel="measured LFI", ylabel="calculated LFI", xlim=(0, 1.6), ylim=(0, 1.6))
    axis.legend(fontsize=8)
    save_chart(figure, CALCULATED_LFI_CHART)


# ---------------------------------------------------------------- text

def learning_table(cases: dict) -> str:
    formulas = {"logarithm_squared": "`a × log10(1 + (d / s)²)`", "logarithm": "`a × log10(1 + d / s)`", "power_free": "`a × d^q`",
                "power_0.50": "`a × d^0.5`", "power_mirror_of_forgetting": "`a × d^(1/p)`", "power_1.00": "`a × d`"}
    measured = {"logarithm_squared": "a, s", "logarithm": "a, s", "power_free": "a, q"}
    rows = [f"| {name} | {formulas[shape]} | {measured.get(shape, 'a')} | "
            + " | ".join(f"{middle(errors_of_shape(cases, shape, HALF, 'error', task)):.1f}%" for task in TASKS)
            + f" | **{middle(errors_of_shape(cases, shape, HALF, 'error')):.1f}%**"
            f" | {middle(errors_of_shape(cases, shape, HALF, 'error_beyond')):.0f}% |" for shape, name in SHAPES.items()]
    return "\n".join(["| Shape | learning(d) | Measured letters | " + " | ".join(TASKS.values()) + " | All layers | Above half of the LFI |",
                      "| --- | --- | --- |" + " ---: |" * 6, *rows])


def lfi_table(cases: dict) -> str:
    rows = [f"| {name} | " + " | ".join(f"{np.median(times_off(cases, rule, task)):.2f}" for task in TASKS)
            + f" | **{np.median(times_off(cases, rule)):.2f}** | {learning_kept(cases, rule):.0f}% | {without_prediction(cases, rule)} |"
            for rule, name in RULES.items()]
    return "\n".join(["| How the LFI is predicted | " + " | ".join(TASKS.values()) + " | All layers | Learning there | No answer |",
                      "| --- |" + " ---: |" * 7, *rows])


def letters_table(cases: dict) -> str:
    rows = []
    for task in TASKS:
        for layer in ("4x2", "16x2", "64x2"):
            case = cases[f"{task}/{layer}"]
            calculated, fitted = case["calculated"], case["learning"][CHOSEN]
            rows.append(f"| {TASKS[task]} | {case['neurons']} | {calculated['measured']['loss_before']:.2f} | {calculated['a']:.2g} | {fitted['scale']:.2g} "
                        f"| {calculated['s']:.2g} | {fitted['parameter']:.2g} | {calculated['C']:.2g} | {calculated['k']:.2g} "
                        f"| {calculated['top']:.2f} | {calculated['measured']['top_gap']:g} |")
    return "\n".join(["| Task | Neurons | Loss before | a | a, fitted | s | s, fitted | C | k | LFI | LFI, measured |",
                      "| --- |" + " ---: |" * 10, *rows])


def plain_number(value: float) -> str:
    """Two digits, and very small or big numbers as 4.8 × 10^-15."""
    if 0.001 <= value < 1000:
        return f"{float(f'{value:.2g}'):g}"
    power = math.floor(math.log10(value))
    return f"{value / 10**power:.1f} × 10^{power}"


def constants_table(cases: dict) -> str:
    rows = []
    for task, title in TASKS.items():
        constants = cases[f"{task}/{MAIN_LAYER}"]["calculated"]["constants"]
        cells = [f"{plain_number(math.exp(constants[letter][0]))} × L^{constants[letter][1]:.2f} × n^{constants[letter][2]:.2f}" for letter in ("a", "s", "k")]
        rows.append(f"| {title} | " + " | ".join(f"`{cell}`" for cell in cells) + " |")
    return "\n".join(["| Task | a | s | k |", "| --- | --- | --- | --- |", *rows])


def lfi_of_tasks_table(cases: dict) -> str:
    rows = [f"| {name} | {calculated_learning_error(cases, task):.0f}% | {calculated_lfi_off(cases, task):.2f} "
            f"| {calculated_lfi_off(cases, task, 'typical_top_of_others'):.2f} | {calculated_learning_kept(cases, task):.1f}% |"
            for task, name in (*TASKS.items(), (None, "**All layers**"))]
    return "\n".join(["| Task | Learning, distance from the dots | LFI, times off | Typical LFI of the other layers, times off | Learning at the calculated LFI |",
                      "| --- | ---: | ---: | ---: | ---: |", *rows])


def closeness_table(cases: dict) -> str:
    rows = []
    for task, title in TASKS.items():
        of_task = [case for case in cases.values() if case["task"] == task]
        cells = []
        for which in (0, 1):
            for part in (0.5, 1.0):
                values = [formula_by_measured(case, part)[which] for case in of_task]
                cells.append(f"{middle(value for value in values if value is not None):.2f}")
        rows.append(f"| {title} | " + " | ".join(cells) + " |")
    return "\n".join(["| Task | Learning, at half of the LFI | Learning, at the LFI | Forgetting, at half of the LFI | Forgetting, at the LFI |",
                      "| --- | ---: | ---: | ---: | ---: |", *rows])


def chosen_formulas(cases: dict) -> str:
    example, calculated = cases[EXAMPLE], cases[EXAMPLE]["calculated"]
    a, s, C, k, p, measured = *(calculated[letter] for letter in "asCk"), example["power"], calculated["measured"]
    place = place_of(measured["gaps"], WORKED)
    heights = [formula_by_measured(case, 1.0)[0] for case in cases.values() if case["neurons"] > 2]
    learned, forgotten = measured["learning"][place], measured["forgetting"][place]
    too_high = {(task, part): 100 * middle(formula_by_measured(case, part)[1] for case in cases.values()
                                           if case["task"] == task and case["calculated"]["C_from_weights"]) - 100
                for task in LETTER_TASKS for part in (0.5, 1.0)}
    return f"""## The two chosen formulas

This part explains every letter of the two formulas and how to calculate it for a layer, **without training the grown layer**. Then it shows the calculated lines and the calculated LFI on all 40 layers.

### Learning

- `learning(d) = a × log10(1 + (d / s)²)`

It gives what the new neurons learn in the training after they are added, in the units of the loss.

- **d, the difference: chosen by us.** How much each copy is changed, as a part of the neuron's own size. 0.1 is a change of 10%.
- **s, the start: calculated with a rule.** The difference where the learning starts. Far below s the copies are too alike to learn: the learning is almost 0. At d = s it is 0.3 × a.
- **a, the growth: calculated with a rule.** Well above s, every 10 times bigger difference adds 2 × a to the learning. It belongs to the whole layer, not to one neuron.

There is no formula yet that gives a and s from the weights. But both follow the same simple rule from layer to layer:

- `letter = constant × L^power × n^power`

**L** is the loss of the network right before the neurons are added, and **n** is the number of added neurons. Both are known before the training. The constant and the two powers are numbers of the task. How to get them:

1. Take layers of the same task that were already grown and trained. We used the 35 layers of Experiment 023.
2. **Leave out every layer with the same number of neurons as the layer we calculate.** So its own dots, and its own networks, are never used.
3. Find the six numbers (a constant and two powers for a, and the same for s) for which the formula is closest to the measured learning of all these other layers together, up to half of their LFI.
4. Put L and n of our layer into the rule. This gives its a and s.

{constants_table(cases)}

> [!CAPTION] Table 4. The rules for a, s and k (explained below), as they were used for the layers of 8 neurons. For another layer size the numbers are a bit different, because other layers are left out. They belong to the training length of each task. On text and images some powers are very big, because the loss changes only a little from layer to layer there. Such a rule must not be used for a loss outside the range it comes from.

### Forgetting

- `forgetting(d) = C × d^p`

It gives how much adding the neurons changes the signal that the next layer gets, before any training. 0.01 means 1% of how much this signal normally varies.

- **d, the difference:** the same as above.
- **p, the power: a constant of the activation.** 4 for tanh and GELU, 3 for ReLU. A copy and its original are changed in opposite directions, so on a straight piece of the activation the changes cancel out. What is left comes from the bend of a smooth activation (power 4) or from the corner of ReLU (power 3).
- **C, the size of the forgetting: calculated from the weights.** It is what the formula would give for d = 1. It needs the weights of the layer and of the next layer, and some examples, but no training.

How to calculate C when every neuron gets one copy. First, for every neuron i and every example x:

- **w_i** are the weights of neuron i, **|w_i|** is their size, and **m** is how many there are.
- **o_i** are the weights with which the next layer reads neuron i.
- **a_i** is the sum that neuron i gets for this example: its weights times the inputs, plus its bias. This is not the a of the learning formula.
- **push_i** `= |w_i|² × |x|² / m` is how far a change of the neuron's own size moves this sum, squared, on average.
- **variation** is how much the signal to the next layer varies: the sum over the examples of its squared distance from its mean.

With **tanh or GELU**:

1. `bend_i = φ''(a_i) × push_i`. φ'' says how strongly the activation bends. For tanh it is `-2 × tanh(a_i) × (1 - tanh(a_i)²)`, for GELU `(2 - a_i²) × exp(-a_i² / 2) / √(2π)`.
2. `shift = sum over the examples of |sum over the neurons of o_i × bend_i|²`. This is what all neurons do together.
3. `spread = sum over the examples and the neurons of |o_i|² × bend_i² × (3 × m / (m + 2) - 1)`. This is what the random directions of the changes add.
4. `C = (shift + spread) / (4 × variation)`

With **ReLU** only the examples close to the corner count, those whose a_i is almost 0:

1. For every neuron, take the examples whose a_i is closer to 0 than 5% of its usual spread. Call this limit **r**.
2. `z_i = sum over these examples of push_i^1.5 / (2 × r)`
3. `C = 0.266 × sum over the neurons of |o_i|² × z_i / variation`

When only some neurons get a copy, only those are in the sums of bend_i and z_i. When a neuron gets 2, 3 or 4 copies, its changes cancel out better. Then 0.266 becomes 0.195, 0.168 or 0.155, and the 3 in `3 × m / (m + 2)` becomes 2, 1.67 or 1.5.

### The LFI

- `LFI = the d where learning(d) - k × forgetting(d) is highest`

Learning is in the units of the loss and forgetting is a part of the signal, so one more letter is needed to compare them:

- **k, the price: calculated with the same rule as a and s.** How much loss one unit of forgetting costs after the training. In each of the other layers, k is the price that puts the highest point exactly at its measured LFI. The rule is then fitted to these values, and L and n of our layer give its k.

The first k tried was one number for a whole task, and it did not work on text: there a bigger layer loses much less for the same forgetting.

### The letters in numbers

In the example, the text layer of 8 neurons that gets 8 more, everything is calculated before the training. With d = {WORKED:g}:

- `learning = {a:.4f} × log10(1 + ({WORKED:g} / {s:.4f})²) = {a * math.log10(1 + (WORKED / s) ** 2):.3f}`; measured: {learned:.3f}.
- `forgetting = {C:.3f} × {WORKED:g}^{p} = {C * WORKED ** p:.5f}`, which is {100 * C * WORKED ** p:.3f}% of the signal; measured: {100 * forgotten:.3f}%.
- With k = {k:.2f}, learning - k × forgetting is highest at **LFI = {calculated["top"]:.2f}**; measured: {measured["top_gap"]:g}.

{letters_table(cases)}

> [!CAPTION] Table 5. The calculated letters of three layer sizes that get as many new neurons as they have. "Fitted" is the value that fits the layer's own dots best, only to compare. On images a and s can be far from the fitted ones and the line still fits: there a smaller s with a smaller a gives almost the same line.

### The calculated lines on all 40 layers

**In these three figures every line and every LFI is calculated. The dots are measured, and no dot was used for the lines of its own panel.**

![Calculated lines and measured dots in layers of 4, 16 and 64 neurons](/assets/experiments/{SIZES_CHART})

> [!CAPTION] Figure 6. Layers of 4, 16 and 64 neurons (rows) that get as many new neurons as they have, for differences up to 1, or up to twice the LFI when it is bigger. Lines: calculated learning (blue) and forgetting (orange). Dotted line: the calculated LFI. Dots: measured, each the mean of 100 networks (30 for text). Everything is in % of the calculated value at the calculated LFI, so both lines pass through 100% there, and the dots only when the calculation is right. The panels have different vertical scales, so that every learning dot is shown. For learning, 0% is what exact copies reach.

![Calculated lines and measured dots in layers of 2, 8, 32 and 96 neurons](/assets/experiments/{OTHER_SIZES_CHART})

> [!CAPTION] Figure 7. The same for the other four sizes: 2, 8, 32 and 96 neurons. For 2 and 96 neurons on text the weights were not saved, so C comes from the rule and not from the weights (dashed orange line).

![Calculated lines and measured dots in a layer of 8 neurons that gets 4, 16 and 32 neurons](/assets/experiments/{ADDED_CHART})

> [!CAPTION] Figure 8. The same for a layer of 8 neurons that gets 4, 16 and 32 new neurons (rows). For text with 32 added neurons C comes from the rule (dashed orange line).

![The calculated and the measured LFI of all 40 layers](/assets/experiments/{CALCULATED_LFI_CHART})

> [!CAPTION] Figure 9. The calculated and the measured LFI. Each dot is one of the 40 layers. On the dotted line the calculation is exactly right.

{lfi_of_tasks_table(cases)}

> [!CAPTION] Table 6. How good the calculation is, typically (the middle layer). The distance of the learning is in % of the highest learning, up to half of the LFI. "Times off" is how many times the LFI is too big or too small; 1.00 is exactly right. The last column is how much a layer learns at the calculated LFI, in % of its highest learning.

{closeness_table(cases)}

> [!CAPTION] Table 7. The calculated value divided by the measured one, the middle of the 10 layers of each task (7 for the forgetting on text, where C comes from the weights). 1.00 is exactly right, 1.20 is 20% too high.

**What the figures show:**

- **The LFI can be calculated.** It was typically {calculated_lfi_off(cases):.2f} times off, and the typical LFI of the other layers {calculated_lfi_off(cases, guess="typical_top_of_others"):.2f} times. At the calculated LFI a layer typically got {calculated_learning_kept(cases):.1f}% of its highest learning. Images with SGD are the exception: {calculated_lfi_off(cases, "images_sgd"):.2f} times off, worse than the typical LFI.
- **Calculated learning is less exact than fitted learning:** {calculated_learning_error(cases):.0f}% off against {middle(errors_of_shape(cases, "logarithm_squared", HALF, "error")):.1f}% in Table 2. It is best on text, {calculated_learning_error(cases, "language"):.0f}%.
- **The shape is often right, but the height is not.** Without the layers of 2 neurons, the calculated learning at the LFI was between {min(heights):.1f} and {max(heights):.1f} times the measured one. So we can calculate where a layer learns the most better than how much it learns there.
- **It fails for layers of 2 neurons,** except on text. They are smaller than every layer the rules come from, and on images the calculated learning is many times too high.
- **Above the LFI the learning line keeps rising and the dots fall.** A logarithm never falls. The formula is for differences up to the LFI.
- **Forgetting from the weights follows the dots on images.** With tanh, and less with GELU, it gets too high for big differences: at the LFI typically {too_high["synthetic", 1.0]:.0f}% and {too_high["language", 1.0]:.0f}%.
- **C from the rule does not work.** In the three text layers where the weights were missing, the dashed line is far from the dots. C has to come from the weights.

> [!NOTE] The rule was chosen on these same layers. We compared loss and layer size as its inputs and several ways to get k, and kept the best. Each layer is calculated without its own data, but the choice of the rule is not tested on new layers yet, and the numbers may be a bit too good.
"""


def report(summary: dict) -> str:
    cases = summary["cases"]
    shared, example = shared_layers(cases), cases[EXAMPLE]
    letters, rule = example["learning"][CHOSEN], example["forgetting"]["calculated_fixed_power"]
    error = {shape: middle(errors_of_shape(cases, shape, HALF, "error")) for shape in SHAPES}
    beyond = {shape: middle(errors_of_shape(cases, shape, HALF, "error_beyond")) for shape in SHAPES}
    of_task = {(shape, task): middle(errors_of_shape(cases, shape, HALF, "error", task)) for shape in SHAPES for task in TASKS}
    whole = middle(errors_of_shape(cases, "logarithm_squared", WHOLE, "error"))
    more = {shape: 100 * value for shape, value in summary["learning_errors_with_more_networks"].items()}
    forgetting = {task: middle(forgetting_errors(cases, "calculated_fixed_power", task)) for task in TASKS}
    every = middle(forgetting_errors(cases, "calculated_fixed_power"))
    fewer, more_added = (forgetting_errors(cases, "per_added_neuron_fixed_power", factor=factor) for factor in (1.5, 3.0))
    off = {name: np.median(times_off(shared, name)) for name in RULES}
    combinations = len(predictions_of_lfi(summary))
    return f"""# Experiment 024: which simple formulas fit many layers?

## Context

When neurons are added to a layer, each new neuron is a slightly changed copy of an old one. The size of the change is the **difference**, written **d**. A bigger difference lets the new neurons learn more, but the layer also forgets more of what it knew. Experiment 023 proposed formulas for both. Other formulas were proposed too, some of them simpler. Here we put them next to each other on the same 40 layers and ask which one fits best.

> [!NOTE] In short: **learning** is best described by one logarithm that starts flat, typically {error["logarithm_squared"]:.1f}% off. **Forgetting** can be calculated from the weights, typically {every:.0f}% off. The **LFI** is the difference with the most learning. It can be calculated before the training with a rule taken from other layers, typically {calculated_lfi_off(cases):.2f} times off (Figures 6 to 9).

## Setup

In every run a small network with one hidden layer is trained, neurons are added to this layer, and the network trains again. This is done with 42 differences from 0 to 2.

| | |
| --- | --- |
| Tasks | made-up data (tanh), images trained with Adam and with SGD (ReLU), text (GELU) |
| Layers, for each task | 2, 4, 8, 16, 32, 64 and 96 neurons that get as many more; 8 neurons that get 4, 16 and 32 more |
| Networks | 10 for each layer, 400 together |
| Training after adding the neurons | 100, 550, 400 and 750 steps on the four tasks |

> [!CAPTION] Table 1. What was run. Every result is first a mean over the 10 networks of a layer, and then the middle value of the layers.

- **Learning:** what the new neurons learn. It is how much the loss improves after adding them, minus the same for exact copies (d = 0).
- **Forgetting:** how much adding the neurons changes the signal that the next layer gets, before any training, in % of how much this signal normally varies.
- **Loss jump:** how much higher the loss is right after adding the neurons, before any training.

> [!NOTE] These are not new measurements. They are the first 10 networks of every layer of Experiment 023, so this report compares formulas, but it does not confirm the results of Experiment 023 a second time. For text, the forgetting comes from 10 other networks of the same kind, and three text layers (2 neurons, 96 neurons, and 8 neurons that get 32) have no calculated forgetting.

## The formulas on one example

A text layer of 8 neurons that gets 8 more.

![Forgetting, learning and the LFI of the example layer](/assets/experiments/{EXAMPLE_CHART})

> [!CAPTION] Figure 1. The three steps on the example layer; each dot is the mean of 10 networks. Left: forgetting, with the line calculated from the weights. Middle: learning, with the formula fitted up to half of the LFI (solid) and continued above it (dashed). Right: the learning formula and the loss jump. Where they meet is the predicted LFI; the dotted line is the measured one.

1. **Forgetting:** `forgetting(d) = C × d^p`. **p** is a constant of the activation: 4 for tanh and GELU, 3 for ReLU. **C** is calculated from the weights of the layer, without any training. Here C = {rule["coefficient"]:.2f} and p = {rule["power"]:.0f}.
2. **Learning:** `learning(d) = a × log10(1 + (d / s)²)`. **s** is the difference where the learning starts, and **a** is how fast it grows after that. Both are measured: they are fitted to trainings with several differences. Here a = {letters["scale"]:.3f} and s = {letters["parameter"]:.3f}.
3. **LFI:** the difference with the most learning. The idea is that it is near the place where the loss jump gets as big as the learning. Here this gives {example["top"][JUMP]["top"]:.2f}, and {example["top_gap"]:.2f} was measured.

## Does it hold for all layers?

### 1. Which shape does the learning have?

We fitted six shapes to every layer, up to half of its LFI. Three of them have two letters to fit, and three have only one.

![Three learning shapes on four layers](/assets/experiments/{SHAPES_CHART})

> [!CAPTION] Figure 2. Layers of 8 neurons that get 8 more, from no difference to the LFI. Each dot is the mean of 10 networks. The lines are fitted up to half of the LFI (solid) and continued above it (dashed). The panels have different vertical scales.

![How far each learning shape is from the measured learning, for all 40 layers](/assets/experiments/{ERRORS_CHART})

> [!CAPTION] Figure 3. How far each shape is from the measured learning up to half of the LFI. Each dot is one layer, 10 for each task. Lower is better.

{learning_table(cases)}

> [!CAPTION] Table 2. The typical (middle) distance from the measured learning, in % of the highest learning of the layer. p is the power of the forgetting. The last column is the distance between half of the LFI and the LFI, where nothing was fitted.

**Answer: the smooth logarithm.** It was typically {error["logarithm_squared"]:.1f}% off.

- **On made-up data and text it is clearly the best:** {of_task["logarithm_squared", "synthetic"]:.1f}% and {of_task["logarithm_squared", "language"]:.1f}% off. It starts flat, and so does the learning there: a very small difference brings nothing.
- **On images the free power is better:** {of_task["power_free", "images"]:.1f}% and {of_task["power_free", "images_sgd"]:.1f}% against {of_task["logarithm_squared", "images"]:.1f}% and {of_task["logarithm_squared", "images_sgd"]:.1f}%. There even the smallest differences already bring learning.
- **One letter is not enough.** The best shape with one letter, the square root, was {error["power_0.50"]:.1f}% off.
- **A formula fitted to small differences cannot be continued to the LFI.** Between half of the LFI and the LFI the smooth logarithm was typically {beyond["logarithm_squared"]:.0f}% off and the free power {beyond["power_free"]:.0f}%. In Figure 2 the smooth logarithm ends too high on made-up data and text, where the learning flattens, and too low on images. To describe the learning up to the LFI, the formula must be fitted up to the LFI; then it is {whole:.1f}% off.
- **It is not luck of these 10 networks.** With all the networks of Experiment 023 (30 to 100 for each layer), the order of the three best shapes is the same: {more["logarithm_squared"]:.1f}, {more["power_free"]:.1f} and {more["logarithm"]:.1f}%.

### 2. Can the forgetting be calculated?

![Measured and calculated forgetting on four layers](/assets/experiments/{FORGETTING_CHART})

> [!CAPTION] Figure 4. Forgetting of layers of 8 neurons that get 8 more, up to the LFI. Each dot is the mean of 10 networks. The line is calculated from the weights; nothing is fitted. The panels have different vertical scales.

**Answer: yes on images and text, roughly on made-up data.** Up to the LFI, the calculated forgetting was typically {forgetting["images"]:.0f}% and {forgetting["images_sgd"]:.0f}% off on images, {forgetting["language"]:.0f}% on text and {forgetting["synthetic"]:.0f}% on made-up data. The formula is made for small differences. With tanh, the activation of the made-up data, a big difference makes the layer forget less than calculated.

**The simpler form works only when the layer gets at most as many neurons as it has.** It says that every added neuron brings the same forgetting, `n × c × d^p`, where n is the number of added neurons and c is the C of one neuron. For 8 neurons that get 4 more it was {min(fewer):.0f} to {max(fewer):.0f}% off. For 8 neurons that get 16 more it was {min(more_added):.0f} to {max(more_added):.0f}% off, because the changes of several copies of one neuron cancel each other out better.

### 3. Can the LFI be predicted?

We compare three rules with the simplest guess: the LFI of a layer is the typical (middle) LFI of the other layers of the same task. All three rules use the smooth logarithm fitted to the layer itself, so they need trainings too.

![Predicted and measured LFI](/assets/experiments/{LFI_CHART})

> [!CAPTION] Figure 5. The predicted and the measured LFI. Each dot is one of the {len(shared)} layers with a calculated forgetting. On the dotted line the prediction is exactly right. Layers where a rule gave no answer are left out.

{lfi_table(shared)}

> [!CAPTION] Table 3. How many times the predicted LFI is too big or too small, typically; 1.00 is exactly right. "Learning there" is how much a layer learns at the predicted LFI, in % of its highest learning. "No answer" counts the layers where the two lines never meet; they count as the worst. All for the same {len(shared)} layers.

**Answer: not better than the simplest guess.** The typical LFI of the task was {off[TYPICAL]:.2f} times off, and the best of the three rules, learning meets the loss jump, {off[JUMP]:.2f} times. The two rules that use the calculated forgetting were {off[CROSSING]:.2f} and {off[HIGHEST]:.2f} times off. They compare learning, which is in the units of the loss, with forgetting, which is a part of the signal. We also tried the rules with all the other learning shapes, {combinations} combinations together, and none of them beat the typical LFI over all layers either.

On single tasks it is less clear: on made-up data and on images with SGD the loss jump was closer than the typical LFI. But those are only 10 layers each.

**What was missing is the price of forgetting.** These rules count one unit of forgetting as one unit of loss. With a price k for it, the LFI can be calculated better than the simplest guess; the last part of this report shows how.

**A miss costs little.** The learning is flat around the LFI, so even at the predicted place a layer typically got {min(learning_kept(shared, name) for name in RULES):.0f} to {max(learning_kept(shared, name) for name in RULES):.0f}% of its highest learning.

## Summary

| What | Best simple formula | How well it fits |
| --- | --- | --- |
| Learning, fitted to the layer | `a × log10(1 + (d / s)²)`, up to half of the LFI | {error["logarithm_squared"]:.1f}% off; on images a free power `a × d^q` is better |
| Learning, calculated | the same, with a and s from the loss and the number of added neurons | {calculated_learning_error(cases):.0f}% off |
| Forgetting | `C × d^p`, with C from the weights | {every:.0f}% off; {forgetting["synthetic"]:.0f}% on made-up data |
| LFI, calculated | where `learning - k × forgetting` is highest | {calculated_lfi_off(cases):.2f} times off |

- **The formulas of Experiment 023 stay.** No simpler shape replaced them.
- **Only the forgetting comes from the weights alone.** The letters a, s and k of a new layer come from a rule, and the numbers of the rule come from trainings of other layers of the same task.
- **The open part:** getting a, s and k for a new task without any training, and checking the rule on layers it was not chosen on.

{chosen_formulas(cases)}"""


def check_claims(summary: dict) -> None:
    """The sentences of the report that are not numbers: stop when new results make one of them wrong."""
    cases, more = summary["cases"], summary["learning_errors_with_more_networks"]
    shared = shared_layers(cases)
    error = {(shape, task): middle(errors_of_shape(cases, shape, HALF, "error", task)) for shape in SHAPES for task in (None, *TASKS)}
    off = {name: np.median(times_off(shared, name)) for name in RULES}
    best_three = ["logarithm_squared", "power_free", "logarithm"]
    claims = {
        "40 layers of 10 networks": len(cases) == 40 and {case["networks"] for case in cases.values()} == {10},
        "37 layers with calculated forgetting": len(shared) == 37,
        "smooth logarithm is best": min(SHAPES, key=lambda shape: error[shape, None]) == "logarithm_squared",
        "and on made-up data and text": all(min(SHAPES, key=lambda shape: error[shape, task]) == "logarithm_squared" for task in ("synthetic", "language")),
        "free power is best on images": all(min(SHAPES, key=lambda shape: error[shape, task]) == "power_free" for task in ("images", "images_sgd")),
        "square root is the best with one letter": error["power_0.50", None] < min(error["power_mirror_of_forgetting", None], error["power_1.00", None]),
        "same order with more networks": sorted(SHAPES, key=lambda shape: error[shape, None])[:3] == best_three == sorted(SHAPES, key=more.get)[:3],
        "no combination beats the typical LFI": min(
            entry["median"] for entry in predictions_of_lfi(summary).values() if entry["median"] is not None)
            >= summary["settings"]["top"][TYPICAL]["median"],
        "loss jump is closer on two tasks": all(
            (np.median(times_off(shared, JUMP, task)) < np.median(times_off(shared, TYPICAL, task))) == (task in ("synthetic", "images_sgd"))
            for task in TASKS),
        "too high on made-up data and text, too low on images": all(
            (learning_shape("logarithm_squared", case["learning"][CHOSEN], np.array([case["top_gap"]]))[0] > case["top_learning"])
            == (task in ("synthetic", "language")) for task, case in ((task, cases[f"{task}/{MAIN_LAYER}"]) for task in TASKS)),
        "the calculated LFI beats the typical one, but not with SGD": all(
            (calculated_lfi_off(cases, task) < calculated_lfi_off(cases, task, "typical_top_of_others")) == (task != "images_sgd")
            for task in (None, *TASKS)),
        "calculated learning is best on text": min(TASKS, key=lambda task: calculated_learning_error(cases, task)) == "language",
        "2 neurons are the worst layer, except on text": all(
            (max((case for case in cases.values() if case["task"] == task), key=lambda case: case["calculated"]["error"])["neurons"] == 2)
            for task in ("synthetic", "images", "images_sgd")),
        "C of three text layers comes from the rule": [name for name, case in cases.items() if not case["calculated"]["C_from_weights"]]
            == ["language/2x2", "language/96x2", "language/8x5"],
        "typical LFI is not beaten": off[TYPICAL] <= off[JUMP] == min(off[JUMP], off[CROSSING], off[HIGHEST]),
    }
    wrong = [claim for claim, holds in claims.items() if not holds]
    if wrong:
        raise SystemExit(f"the results no longer say: {'; '.join(wrong)}")


def main() -> None:
    summary = json.loads(RESULTS.read_text(encoding="utf-8"))
    check_claims(summary)
    cases = summary["cases"]
    chart_example(cases[EXAMPLE])
    chart_learning_shapes(cases)
    chart_learning_errors(cases)
    chart_forgetting(cases)
    chart_lfi(shared_layers(cases))
    chart_both_formulas(cases, SIZE_ROWS, SIZES_CHART)
    chart_both_formulas(cases, OTHER_SIZE_ROWS, OTHER_SIZES_CHART)
    chart_both_formulas(cases, ADDED_ROWS, ADDED_CHART)
    chart_calculated_lfi(cases)
    REPORT.write_text(report(summary), encoding="utf-8")
    SNAPSHOT.write_text(json.dumps({"script": "experiments/exp024_4_formula_settings.py", **for_snapshot(summary)}), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
