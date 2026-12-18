"""Build the Experiment 022 report: the copy gap in layers of different size and growth.

Script exp024_2 grew one layer of small networks, of 2 to 96 neurons, by 1.25 to 5 times, with 42 copy gaps on four
tasks. It fitted the two formulas of report 021 to every layer, and predicted the letters of 14 layers before they
were trained. This generator only reads its summaries, and shows a run that is still going as partial. It adds the
third formula, for the LFS, the copy gap with the most learning: one more letter, the price of forgetting, is fitted
here to every layer.

    python documentation/website/scripts/generate_experiment_022_report.py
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
REPORT = ROOT / "documentation/website/content/experiments/experiment-022-copy-gap-layer-size-and-growth.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-022-copy-gap-layer-size-and-growth.json"
RUNS = ROOT / "experiments/output/exp024_2_layer_size_and_growth"
SIZE_SWITCH_CHART = "022-lfs-and-layer-size.png"
SIZE_RISE_CHART = "022-learning-and-forgetting-and-layer-size.png"
FACTOR_SWITCH_CHART = "022-lfs-and-growth-factor.png"
FACTOR_RISE_CHART = "022-learning-and-forgetting-and-growth-factor.png"
SIZE_FORGETTING_CHART = "022-forgetting-and-layer-size.png"
FACTOR_CHART = "022-growth-factor.png"
PREDICTION_CHART = "022-predicted-layer.png"
SWITCH_CHART = "022-lfs.png"

TASKS = {"synthetic": "Made-up data", "images": "Images, Adam", "images_sgd": "Images, SGD", "language": "Text"}
ACTIVATIONS = {"synthetic": "tanh", "images": "ReLU", "images_sgd": "ReLU", "language": "GELU"}
FORMULA_NAMES = {
    "logarithm": "**Logarithm:** fast at first, then slower and slower",
    "saturating_exponential": "**Ceiling:** fast at first, then flat",
    "power": "**Power:** like a square root",
    "linear": "**Straight line:** twice the copy gap, twice the learning"}
EXAMPLE = 0.1  # the copy gap of report 021
SHOWN_GAPS = 1.5  # where the chart of the LFS ends
SEARCHED_GAPS = np.geomspace(1e-6, 20, 40000)  # copy gaps on which a formula's top is looked for
DOUBLING, EXAMPLE_PAIR = "8x2", "16x3"  # the pair in the middle of all sizes and factors
NEW_LAYER_SIZES = (4, 16, 32, 64)

# Same palette as the other reports (checked with the dataviz validator); the numbers are also in tables.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6a4ce2")
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
LEARNING_COLOR, FORGETTING_COLOR = SERIES[0], SERIES[1]
TASK_COLORS = dict(zip(TASKS, SERIES))
SHOWN_SIZES = {4: "#9cc4f2", 16: "#2a78d6", 64: "#0d366b"}
SIZE_ROWS = {f"{size} neurons": f"{size}x2" for size in SHOWN_SIZES}  # rows of the charts drawn as in report 021
FACTOR_ROWS = {"factor 1.5": "8x1.5", "factor 3": "8x3", "factor 5": "8x5"}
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


def factor_of(layer_name: str) -> float:
    return float(layer_name.split("x")[1])


def extra_learning(layer: dict) -> np.ndarray:
    """The learning above that of exact copies."""
    return np.array(layer["learning"]) - layer["learning"][0]


def share_of_highest_learning(layer: dict) -> np.ndarray:
    """The learning for every copy gap as a part of the highest one, at the LFS; exact copies are 0."""
    return extra_learning(layer) / extra_learning(layer).max()


def place_of_switch(layer: dict) -> int:
    """The place of the LFS, the copy gap with the most learning, among the measured copy gaps."""
    return int(np.abs(np.array(layer["gaps"]) - layer["letters"]["best_gap"]).argmin())


def shares_of_value_at_switch(layer: dict) -> tuple[np.ndarray, np.ndarray]:
    """Learning above exact copies and forgetting for every copy gap, both in % of their value at the LFS."""
    switch, forgotten = place_of_switch(layer), np.array(layer["forgetting"])
    return 100 * extra_learning(layer) / extra_learning(layer)[switch], 100 * forgotten / forgotten[switch]


def share_at_gap(layer: dict, gap: float) -> float:
    return float(np.interp(gap, layer["gaps"], share_of_highest_learning(layer)))


def forgetting_at_gaps(layer: dict, gaps: np.ndarray) -> np.ndarray:
    """Between two measured gaps the forgetting follows a power, so it is a straight line between the logarithms."""
    measured, forgotten = np.array(layer["gaps"][1:]), np.maximum(layer["forgetting"][1:], 1e-30)
    return np.exp(np.interp(np.log(np.maximum(gaps, 1e-12)), np.log(measured), np.log(forgotten)))


def learning_formula(letters: dict, gaps: np.ndarray) -> np.ndarray:
    return letters["E"] + letters["G"] * np.log10(1 + gaps / letters["s"])


def forgetting_formula(letters: dict, gaps: np.ndarray) -> np.ndarray:
    return letters["C"] * gaps ** letters["p"]


def gaps_up_to_the_return(layer: dict) -> np.ndarray:
    """From no copy gap up to where the learning, after its top, falls back to that of exact copies."""
    learning = np.array(layer["learning"])
    top = int(learning.argmax())
    below = np.nonzero(learning[top:] < learning[0])[0]
    last = top + below[0] if len(below) else len(learning) - 1
    return np.arange(len(learning)) <= last


def price_of_forgetting(layer: dict, forgetting: np.ndarray) -> float:
    """beta of  learning = E + G log10(1 + d / s) - beta forgetting. E, G and s of the layer stay; beta is fitted by
    least squares on the copy gaps up to the return."""
    used = gaps_up_to_the_return(layer)
    rest = np.array(layer["learning"])[used] - learning_formula(layer["letters"], np.array(layer["gaps"])[used])
    return float(-np.sum(rest * forgetting[used]) / np.sum(forgetting[used] ** 2))


def price_of_layer(layer: dict) -> float:
    """beta with the forgetting formula, as in the third formula."""
    return price_of_forgetting(layer, forgetting_formula(layer["letters"], np.array(layer["gaps"])))


def calculated_switch(letters: dict, price: float) -> float:
    """The third formula: the top of the learning, where LFS^(p - 1) (s + LFS) = G / (ln 10 p beta C). The left side
    only grows, so the top is found on a grid."""
    left = SEARCHED_GAPS ** (letters["p"] - 1) * (letters["s"] + SEARCHED_GAPS)
    return float(np.interp(letters["G"] / (np.log(10) * letters["p"] * price * letters["C"]), left, SEARCHED_GAPS))


def switch_with_measured_forgetting(layer: dict) -> float:
    """The top of the learning when the measured forgetting takes the place of its formula."""
    price = price_of_forgetting(layer, np.array(layer["forgetting"]))
    gaps = SEARCHED_GAPS[SEARCHED_GAPS <= layer["gaps"][-1]]
    return float(gaps[(learning_formula(layer["letters"], gaps) - price * forgetting_at_gaps(layer, gaps)).argmax()])


def learning_lost_at(layer: dict, gap: float) -> float:
    """How much less the layer learns at *gap* than at its LFS, as a part of its highest learning."""
    return 1 - share_at_gap(layer, min(gap, layer["gaps"][-1]))


def power_around_the_switch(layer: dict) -> float:
    """How fast the measured forgetting grows from half the LFS to twice the LFS: the slope between the logarithms."""
    gaps, switch = np.array(layer["gaps"]), layer["letters"]["best_gap"]
    near = (gaps >= switch / 2) & (gaps <= 2 * switch)
    return float(np.polyfit(np.log(gaps[near]), np.log(np.array(layer["forgetting"])[near]), 1)[0])


def shares_at_example(layer: dict) -> tuple[float, float]:
    """Learning and forgetting at the copy gap of report 021, in % of their value at the LFS."""
    learned, forgotten = shares_of_value_at_switch(layer)
    example = int(np.abs(np.array(layer["gaps"]) - EXAMPLE).argmin())
    return float(learned[example]), float(forgotten[example])


def switch_of(layer: dict) -> float:
    return float(layer["gaps"][place_of_switch(layer)])


def switches_of_task(summary: dict) -> dict:
    """For every layer: the measured and the calculated LFS, and the LFS with the measured forgetting."""
    return {name: {"measured": layer["letters"]["best_gap"], "calculated": calculated_switch(layer["letters"], price_of_layer(layer)),
                   "with_measured_forgetting": switch_with_measured_forgetting(layer), "price": price_of_layer(layer)}
            for name, layer in summary["layers"].items()}


def calculated_effect_of_factor(factor: float) -> float:
    """C of a growth as a part of C of growth factor 2, when the changes of different neurons are independent. With k copies
    it is (1 + 2 / (k - 1)) / 3; a factor between two whole numbers mixes neurons with k and with k + 1 copies."""
    copies, part_with_one_more = int(factor), factor - int(factor)
    effects = [0.0 if k == 1 else (1 + 2 / (k - 1)) / 3 for k in (copies, copies + 1)]
    return (1 - part_with_one_more) * effects[0] + part_with_one_more * effects[1]


def measured_effect_of_factor(layers: dict, name: str) -> float:
    return layers[name]["letters"]["C"] / layers[f"{size_of(name)}x2"]["letters"]["C"]


def errors_of_prediction(summary: dict, kind: str, measure: str) -> list[float]:
    """In % for every pair; *kind* is predicted, simplest_guess or own_fit."""
    return [100 * errors[kind][measure] for errors in summary["errors_of_predictions"].values()]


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
    return figure, axes


def panels_for_layers(rows: dict):
    """One row of four task panels for every layer in *rows*, named on the left."""
    figure, axes = four_panels(rows=len(rows), height=2.6)
    for axis in axes[-1]:
        axis.set_xlabel("copy gap d")
    for axis, label in zip(axes[:, 0], rows):
        axis.set_ylabel(f"{label}\n\nmean, in % of\nthe value at the LFS")
    return figure, axes


def mark_switch(axis, switch: float, end: float) -> None:
    """The LFS as a dashed line, with its value at the bottom of the panel; *end* is where the panel ends."""
    axis.axvline(switch, lw=1.2, ls="--", color=MUTED)
    axis.text(switch + 0.02 * end, 0.04, f"LFS = {switch:g}", fontsize=8, color=INK, transform=axis.get_xaxis_transform())


def chart_switch_of_layers(summaries: dict, rows: dict, name: str) -> None:
    """Figure 2 of report 021 for every layer in *rows*: learning and forgetting up to past the LFS."""
    figure, axes = panels_for_layers(rows)
    for row, layer_name in enumerate(rows.values()):
        for axis, summary in zip(axes[row], summaries.values()):
            layer = summary["layers"][layer_name]
            gaps, (learned, forgotten) = np.array(layer["gaps"]), shares_of_value_at_switch(layer)
            switch = gaps[place_of_switch(layer)]
            end = min(gaps[-1], max(1.0, 2 * switch))
            shown = gaps <= end + 1e-9
            axis.plot(gaps[shown], learned[shown], "o-", ms=2.5, lw=1.1, color=LEARNING_COLOR, label="learning")
            axis.plot(gaps[shown], forgotten[shown], "o-", ms=2.5, lw=1.1, color=FORGETTING_COLOR, label="forgetting")
            mark_switch(axis, switch, end)
            axis.set_xlim(-0.02 * end, 1.02 * end)
            axis.set_ylim(max(-60, min(-5, 1.1 * learned[shown].min())), 160)
    save_chart_with_legend_on_top(figure, axes[0, 0], name)


def chart_rise_of_layers(summaries: dict, rows: dict, name: str) -> None:
    """Figure 3 of report 021 for every layer in *rows*: learning and forgetting from no copy gap to the LFS, with the
    copy gap of report 021 as a dotted line."""
    figure, axes = panels_for_layers(rows)
    for row, layer_name in enumerate(rows.values()):
        for axis, summary in zip(axes[row], summaries.values()):
            layer = summary["layers"][layer_name]
            gaps, (learned, forgotten) = np.array(layer["gaps"]), shares_of_value_at_switch(layer)
            switch = place_of_switch(layer)
            axis.plot(gaps[:switch + 1], learned[:switch + 1], "o-", ms=2.5, lw=1.1, color=LEARNING_COLOR, label="learning")
            axis.plot(gaps[:switch + 1], forgotten[:switch + 1], "o-", ms=2.5, lw=1.1, color=FORGETTING_COLOR, label="forgetting")
            axis.axvline(EXAMPLE, lw=1, ls=":", color=INK, label=f"copy gap {EXAMPLE:g}")
            axis.set_xlim(-0.02 * gaps[switch], 1.02 * gaps[switch])
            axis.set_ylim(-5, 105)
    save_chart_with_legend_on_top(figure, axes[0, 0], name)


def chart_forgetting_and_layer_size(summaries: dict) -> None:
    figure, axes = four_panels()
    for axis, summary in zip(axes[0], summaries.values()):
        for size, color in SHOWN_SIZES.items():
            layer = summary["layers"][f"{size}x2"]
            gaps = np.array(layer["gaps"])
            shown = gaps <= 0.4
            line = np.linspace(0, min(0.4, layer["letters"]["best_gap"]), 200)
            axis.plot(gaps[shown], 100 * np.array(layer["forgetting"])[shown], "o", ms=3.5, color=color, label=f"{size} neurons")
            axis.plot(line, 100 * forgetting_formula(layer["letters"], line), lw=1.2, color=color)
        axis.set_xlim(-0.01, 0.41)
        axis.set_xlabel("copy gap d")
    axes[0, 0].set_ylabel("mean forgetting,\nin % of the layer's signal")
    save_chart_with_legend_on_top(figure, axes[0, 0], SIZE_FORGETTING_CHART, title="size of the layer before neurons are added")


def chart_growth_factor(summaries: dict) -> None:
    figure, (learning_axis, forgetting_axis) = plt.subplots(1, 2, figsize=(9, 3.8))
    for task, summary in summaries.items():
        layers = summary["layers"]
        names = [name for name in summary["steps"]["factor"] if name in layers]
        factors = [factor_of(name) for name in names]
        best = [extra_learning(layers[name]).max() / extra_learning(layers[DOUBLING]).max() for name in names]
        learning_axis.plot(factors, best, "o-", ms=5, lw=1.2, color=TASK_COLORS[task], label=TASKS[task])
        forgetting_axis.plot(factors, [measured_effect_of_factor(layers, name) for name in names], "o-", ms=5, lw=1.2,
                             color=TASK_COLORS[task], label=TASKS[task])
    learning_axis.plot([1, 5], [0, 4], lw=1.2, ls=":", color=INK)
    learning_axis.text(3.45, 3.3, "every new neuron\nbrings the same", fontsize=8, color=INK, ha="right")
    line = [1, *np.arange(2, 5.01, 0.5)]
    forgetting_axis.plot(line, [calculated_effect_of_factor(factor) for factor in line], lw=1.5, ls="--", color=INK)
    forgetting_axis.annotate("calculated on paper", (4.5, calculated_effect_of_factor(4.5)), xytext=(3.5, 0.27), fontsize=8,
                             color=INK, arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8})
    learning_axis.set_title("Learning at the LFS", fontsize=10)
    forgetting_axis.set_title("Forgetting at the same copy gap", fontsize=10)
    for axis in (learning_axis, forgetting_axis):
        axis.axhline(1, lw=0.8, color=MUTED)
        axis.set_xlabel("growth factor")
        axis.set_xlim(0.9, 5.1)
        axis.set_ylim(0)
    learning_axis.set_ylabel("mean, factor 2 = 1")
    save_chart_with_legend_on_top(figure, learning_axis, FACTOR_CHART)


def chart_predicted_layer(summaries: dict) -> None:
    figure, axes = four_panels(rows=2, height=2.7)
    for column, summary in enumerate(summaries.values()):
        layer = summary["layers"][EXAMPLE_PAIR]
        gaps, best = np.array(layer["gaps"]), layer["letters"]["best_gap"]
        shown, line = gaps <= best, np.union1d(np.linspace(0, best, 300), np.geomspace(1e-6, best, 300))
        guesses = ((summary["predictions"]["pairs"][EXAMPLE_PAIR], "-", INK, "predicted before the training"),
                   (summary["predictions"]["simplest_guess"], ":", MUTED, "8 neurons, factor 2"))
        for row, measure, formula, scale, color in ((0, "learning", learning_formula, 1, LEARNING_COLOR),
                                                    (1, "forgetting", forgetting_formula, 100, FORGETTING_COLOR)):
            axis = axes[row, column]
            axis.plot(gaps[shown], scale * np.array(layer[measure])[shown], "o", ms=3.5, color=color, label=f"measured {measure}")
            for letters, style, line_color, label in guesses:
                axis.plot(line, scale * formula(letters, line), lw=1.5, ls=style, color=line_color, label=label)
        axes[1, column].set_xlabel("copy gap d")
        axes[1, column].set_ylim(0, 115 * max(np.array(layer["forgetting"])[shown]))
    axes[0, 0].set_ylabel("mean learning\n(improvement of the loss)")
    axes[1, 0].set_ylabel("mean forgetting,\nin % of the layer's signal")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    more_handles, more_labels = axes[1, 0].get_legend_handles_labels()
    ASSETS.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.legend([handles[0], more_handles[0], *handles[1:]], [labels[0], more_labels[0], *labels[1:]], loc="lower center",
                  ncols=4, bbox_to_anchor=(0.5, 1.0))
    figure.savefig(ASSETS / PREDICTION_CHART, dpi=170, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def chart_switch(summaries: dict) -> None:
    """Learning of three layers with growth factor 2 up to SHOWN_GAPS, with the learning formula that subtracts the price of
    forgetting; the measured LFS is a big dot, the calculated one a cross."""
    figure, axes = four_panels()
    line = np.linspace(0, SHOWN_GAPS, 600)
    for axis, summary in zip(axes[0], summaries.values()):
        top = 0.0
        for size, color in SHOWN_SIZES.items():
            layer = summary["layers"][f"{size}x2"]
            letters, gaps = layer["letters"], np.array(layer["gaps"])
            exact, highest = layer["learning"][0], max(layer["learning"])
            price, shown = price_of_layer(layer), gaps <= SHOWN_GAPS
            calculated = calculated_switch(letters, price)
            formula = learning_formula(letters, line) - price * forgetting_formula(letters, line)
            at_calculated = learning_formula(letters, calculated) - price * forgetting_formula(letters, calculated)
            axis.plot(gaps[shown], 100 * (np.array(layer["learning"])[shown] - exact) / (highest - exact), "o", ms=2.5,
                      color=color, label=f"{size} neurons")
            axis.plot(line, 100 * (formula - exact) / (highest - exact), lw=1.2, color=color)
            axis.plot(letters["best_gap"], 100, "o", ms=8, color=color)
            axis.plot(calculated, 100 * (at_calculated - exact) / (highest - exact), "x", ms=9, mew=2.2, color=color)
            top = max(top, 100 * (formula.max() - exact) / (highest - exact))
        axis.set_xlim(-0.02, SHOWN_GAPS + 0.02)
        axis.set_ylim(-60, max(110, top + 8))
        axis.set_xlabel("copy gap d")
    axes[0, 0].set_ylabel("mean learning,\nin % of the highest learning")
    save_chart_with_legend_on_top(figure, axes[0, 0], SWITCH_CHART, title="size of the layer before neurons are added")


# ---------------------------------------------------------------- tables

def formulas_table(summaries: dict) -> str:
    rows = ["| Formula and its shape | " + " | ".join(TASKS.values()) + " | Worst layer |", "| --- |" + " ---: |" * (len(TASKS) + 1)]
    errors = {name: [[layer["errors"]["learning"][name] for layer in summary["layers"].values()] for summary in summaries.values()]
              for name in FORMULA_NAMES}
    typical = {name: [float(np.median(of_task)) for of_task in of_tasks] for name, of_tasks in errors.items()}
    worst = {name: max(max(of_task) for of_task in of_tasks) for name, of_tasks in errors.items()}
    columns = {name: [*typical[name], worst[name]] for name in FORMULA_NAMES}
    smallest = [min(round(values[place], 3) for values in columns.values()) for place in range(len(TASKS) + 1)]
    for name, shape in FORMULA_NAMES.items():
        cells = [f"**{value:.1%}**" if round(value, 3) == least else f"{value:.1%}" for value, least in zip(columns[name], smallest)]
        rows.append(f"| {shape} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def sizes_table(summaries: dict) -> str:
    rows = ["| Task | Neurons | Learning at d = 0.1 | LFS | s | C |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for task, summary in summaries.items():
        for size in SHOWN_SIZES:
            layer = summary["layers"][f"{size}x2"]
            letters = layer["letters"]
            rows.append(f"| {TASKS[task]} | {size} | {share_at_gap(layer, EXAMPLE):.0%} | {letters['best_gap']:g} | "
                        f"{plain(letters['s'])} | {plain(letters['C'])} |")
    return "\n".join(rows)


def switch_table(switches: dict, summaries: dict) -> str:
    rows = ["| Task | Measured LFS | Calculated ÷ measured | Learning lost | With the measured forgetting |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for task, of_task in switches.items():
        measured = [switch["measured"] for switch in of_task.values()]
        ratios = [switch["calculated"] / switch["measured"] for switch in of_task.values()]
        lost = [learning_lost_at(summaries[task]["layers"][name], switch["calculated"]) for name, switch in of_task.items()]
        measured_forgetting = [switch["with_measured_forgetting"] / switch["measured"] for switch in of_task.values()]
        rows.append(f"| {TASKS[task]} | {span(measured, 'g')} | **{np.median(ratios):.2f}** ({span(ratios, '.2f')}) | "
                    f"{100 * np.median(lost):.0f}% | {np.median(measured_forgetting):.2f} |")
    return "\n".join(rows)


def predictions_table(summaries: dict) -> str:
    rows = ["| Task | Learning: predicted | Learning: simplest guess | Forgetting: predicted | Forgetting: simplest guess |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for task, summary in summaries.items():
        cells = [f"{np.median(errors_of_prediction(summary, kind, measure)):.0f}%"
                 for measure in ("learning", "forgetting") for kind in ("predicted", "simplest_guess")]
        rows.append(f"| {TASKS[task]} | **{cells[0]}** | {cells[1]} | **{cells[2]}** | {cells[3]} |")
    return "\n".join(rows)


# ---------------------------------------------------------------- text

def check_claims(summaries: dict) -> None:
    """Statements of the text that are written by hand; an error when the results do not support one."""
    for task, summary in summaries.items():
        layers = summary["layers"]
        assert summary["status"] != "running" and len(layers) == 35, "the run has ended and has every layer"
        assert all(layer["letters"] for layer in layers.values()), "the learning rises clearly in every layer"
        powers = [layer["letters"]["p"] for layer in layers.values()]
        assert max(abs(power - (3 if ACTIVATIONS[task] == "ReLU" else 4)) for power in powers) < 0.15, "p stays"
        for layer in layers.values():
            assert min(layer["errors"]["forgetting"], key=layer["errors"]["forgetting"].get) in ("power", "fourth_power")
        at_example = [share_at_gap(layers[f"{size}x2"], EXAMPLE) for size in SHOWN_SIZES]
        assert at_example[0] > 0.75 and at_example == sorted(at_example, reverse=True) or task == "synthetic"
        assert task == "synthetic" or at_example[-1] < 0.3, "0.1 is too small for 64 neurons"
        starts = [layers[f"{size}x2"]["letters"]["s"] for size in SHOWN_SIZES]
        scales = [layers[f"{size}x2"]["letters"]["C"] for size in SHOWN_SIZES]
        assert starts == sorted(starts) and scales == sorted(scales), "s and C grow with the size"
        best = [extra_learning(layers[name]).max() for name in summary["steps"]["factor"]]
        assert best == sorted(best), "more copies, more learning above exact copies"
        exact = [layers[name]["learning"][0] for name in summary["steps"]["factor"]]
        assert exact[-1] == min(exact) and exact[-1] < 0, "exact copies end worse with more copies"
        assert all(predicted < guessed for predicted, guessed in zip(
            errors_of_prediction(summary, "predicted", "forgetting"), errors_of_prediction(summary, "simplest_guess", "forgetting")))
        first_pair = min(path.stat().st_mtime for name in summary["steps"]["pair"] for path in (RUNS / "runs" / task / name).glob("*.json"))
        assert (RUNS / f"predictions_{task}.json").stat().st_mtime < first_pair, "predicted before the first pair was saved"
        if ACTIVATIONS[task] == "ReLU":
            assert max(max(layer["learning"]) for name, layer in layers.items() if size_of(name) > 4) < 0.02, "tiny on images"
        else:
            errors = {name: wrong["predicted"]["forgetting"] for name, wrong in summary["errors_of_predictions"].items()}
            assert task == "synthetic" or size_of(max(errors, key=errors.get)) == 64, "the worst prediction of forgetting"
    switches = {task: switches_of_task(summary) for task, summary in summaries.items()}
    for task, of_task in switches.items():
        assert all(switch["price"] > 0 for switch in of_task.values()), "forgetting takes learning away in every layer"
        ratio = np.median([switch["calculated"] / switch["measured"] for switch in of_task.values()])
        with_measured = np.median([switch["with_measured_forgetting"] / switch["measured"] for switch in of_task.values()])
        if ACTIVATIONS[task] == "ReLU":
            assert 0.9 < ratio < 1.1, "on images the calculated LFS is the measured one"
        else:
            assert ratio > 1.3, "on made-up data and text it comes out too big"
            assert (task == "synthetic") == (0.9 < with_measured < 1.1), "the measured forgetting helps only made-up data"
    for summary in summaries.values():
        assert all(learned > forgotten for learned, forgotten in map(shares_at_example, summary["layers"].values())), \
            "at 0.1 the part of the learning is bigger than that of the forgetting in every layer"
    size_moves = {task: switch_of(summary["layers"]["64x2"]) / switch_of(summary["layers"]["4x2"]) for task, summary in summaries.items()}
    assert size_moves["synthetic"] < 1 < size_moves["images"], "the LFS moves differently with the size on different tasks"
    factor_moves = {task: switch_of(summary["layers"]["8x5"]) / switch_of(summary["layers"]["8x1.5"]) for task, summary in summaries.items()}
    assert all(move > 1.4 for task, move in factor_moves.items() if task != "language") and 1 < factor_moves["language"] < 1.2, \
        "with more new neurons the LFS moves to bigger copy gaps, only a little on text"
    powers = [power_around_the_switch(layer) for layer in summaries["synthetic"]["layers"].values()]
    assert 2.7 < np.median(powers) < 3.3, "on made-up data the forgetting grows like d^3 around the LFS"
    text = summaries["language"]["layers"]
    assert text["32x2"]["learning"][0] < max(text["32x2"]["learning"]) < text["32x2"]["learning_without_growth"]
    for name, layer in text.items():
        behind = max(layer["learning"]) < layer["learning_without_growth"]
        assert behind == (size_of(name) >= 32), "on text, layers from 32 neurons learn less than without growth"


def partial_line(summaries: dict) -> str:
    if all(summary["status"] != "running" for summary in summaries.values()):
        return ""
    done, planned = (sum(summary[key] for summary in summaries.values()) for key in ("networks", "networks_planned"))
    return f"\nPartial: {done} of {planned} networks, updated {max(summary['updated_at'] for summary in summaries.values())}.\n"


def report(summaries: dict) -> str:
    layers = {(task, name): layer for task, summary in summaries.items() for name, layer in summary["layers"].items()}
    every_layer, names = list(layers.values()), list(summaries["language"]["layers"])
    pairs = summaries["language"]["steps"]["pair"]
    powers = {activation: [layer["letters"]["p"] for (task, _), layer in layers.items() if ACTIVATIONS[task] == activation]
              for activation in ("ReLU", "tanh", "GELU")}
    logarithm = [100 * layer["errors"]["learning"]["logarithm"] for layer in every_layer]
    typical_logarithm = [100 * float(np.median([layer["errors"]["learning"]["logarithm"] for layer in summary["layers"].values()]))
                         for summary in summaries.values()]
    forgetting_errors = [100 * float(np.median([layer["errors"]["forgetting"]["power"] for layer in summary["layers"].values()]))
                         for summary in summaries.values()]
    real_tasks = [task for task in TASKS if task != "synthetic"]
    small, big = ([100 * share_at_gap(layers[task, name], EXAMPLE) for task in real_tasks] for name in ("4x2", "64x2"))
    growth_of_C = {task: layers[task, "64x2"]["letters"]["C"] / layers[task, "4x2"]["letters"]["C"] for task in TASKS}
    five_times = [extra_learning(layers[task, "8x5"]).max() / extra_learning(layers[task, DOUBLING]).max() for task in TASKS]
    without_growth = layers["language", "32x2"]["learning_without_growth"]
    sgd_total = [max(layers["images_sgd", name]["learning"]) / max(layers["images_sgd", DOUBLING]["learning"])
                 for name in ("8x2.5", "8x3", "8x3.5", "8x4", "8x4.5", "8x5")]
    factor_misses = [abs(measured_effect_of_factor(summaries[task]["layers"], name) - calculated_effect_of_factor(factor_of(name)))
                     for task in TASKS for name in names if factor_of(name) != 2 and (task != "language" or size_of(name) <= 8)]
    big_text = [measured_effect_of_factor(summaries["language"]["layers"], name) for name in pairs
                if size_of(name) >= 32 and factor_of(name) >= 3]
    text_errors = {size: [100 * errors["predicted"]["learning"] for name, errors in
                          summaries["language"]["errors_of_predictions"].items() if size_of(name) == size] for size in NEW_LAYER_SIZES}
    text_forgetting = errors_of_prediction(summaries["language"], "predicted", "forgetting")
    tiny_learning = 0.02  # checked in check_claims
    better = sum(predicted < guessed for summary in summaries.values() for predicted, guessed in zip(
        errors_of_prediction(summary, "predicted", "learning"), errors_of_prediction(summary, "simplest_guess", "learning")))
    size_switches = {task: [switch_of(layers[task, name]) for name in ("4x2", "64x2")] for task in TASKS}
    factor_switches = {task: [switch_of(layers[task, name]) for name in ("8x1.5", "8x5")] for task in TASKS}
    size_forgetting = max(shares_at_example(layers[task, name])[1] for task in TASKS for name in SIZE_ROWS.values())
    factor_learning = [shares_at_example(layers[task, name])[0] for task in TASKS for name in FACTOR_ROWS.values()]
    factor_forgetting = max(shares_at_example(layers[task, name])[1] for task in TASKS for name in FACTOR_ROWS.values())
    switches = {task: switches_of_task(summary) for task, summary in summaries.items()}
    ratios = {task: float(np.median([switch["calculated"] / switch["measured"] for switch in of_task.values()]))
              for task, of_task in switches.items()}
    lost = {task: 100 * float(np.median([learning_lost_at(summaries[task]["layers"][name], switch["calculated"])
                                         for name, switch in of_task.items()])) for task, of_task in switches.items()}
    with_measured = {task: float(np.median([switch["with_measured_forgetting"] / switch["measured"] for switch in of_task.values()]))
                     for task, of_task in switches.items()}
    price_changes = [max(switch["price"] for switch in of_task.values()) / min(switch["price"] for switch in of_task.values())
                     for of_task in switches.values()]
    made_up_power = float(np.median([power_around_the_switch(layer) for layer in summaries["synthetic"]["layers"].values()]))
    networks = {task: (layers[task, DOUBLING]["networks"], layers[task, EXAMPLE_PAIR]["networks"]) for task in TASKS}
    steps = {task: layers[task, DOUBLING]["steps"][-1] for task in TASKS}
    return f"""# Experiment 022: the copy gap in layers of different size and growth
{partial_line(summaries)}
## Context

A layer grows when neurons are added to it, and each new neuron is a copy of one old neuron. Experiment 021 added a copy of every neuron to one small layer and found two formulas: how the difference between the copies, the **copy gap**, affects what the network learns and what it forgets. A real law should also work for other layers. So here we change the layer: how big it is, and how many neurons are added to it.

> [!NOTE] In short: the same formulas fit every layer we tried, but a bigger layer needs a bigger copy gap, so no single copy gap is good for all of them. A third formula gives the LFS, the copy gap where learning stops rising: **on images it typically lands on the measured LFS, but on made-up data and text it comes out {ratios['synthetic']:.1f} and {ratios['language']:.1f} times too big.** Figure 8 shows this.

## Setup

In every run the same thing happens: a small network with one hidden layer is trained, neurons are added to this layer, and the network trains again. The **growth factor** says how many: with factor 2 the layer gets as many new neurons as it has, so every neuron gets one copy, as in Experiment 021. With factor 3 every neuron gets two copies. With factor 1.5 only half of the neurons get a copy.

| Step | Question | Layers |
| --- | --- | --- |
| 1. Size | What does a bigger layer change? | {len(summaries['language']['steps']['size'])} sizes, from 2 to 96 neurons, all with factor 2 |
| 2. Growth factor | What do more new neurons change? | {len(summaries['language']['steps']['factor'])} factors, from 1.25 to 5, on a layer of 8 neurons |
| 3. Both together | Can we predict a layer we have not measured? | {len(pairs)} pairs of a size and a factor |

> [!CAPTION] Table 1. The three steps. Together they have {len(names)} layers, and each one is measured with {len(every_layer[0]['gaps'])} copy gaps from 0 to 2.

We change one thing and measure two:

- **Copy gap (d):** how much each copy is changed, as a part of the neuron's own size. The changes of the copies of one neuron cancel each other out. With two copies it is the same as in Experiment 021.
- **Learning:** the loss right before the growth minus the loss after the training that follows. 0 means that this training brought nothing.
- **Forgetting:** how much the growth changed the signal that the next layer gets from this layer, before any training. We give it in % of how much this signal normally varies from example to example. So we look only at the layer, not at the answers of the whole network as in Experiment 021.

The four tasks are those of Experiment 021: **made-up data** (tanh), **images** trained with Adam and with SGD (ReLU), and **text** (GELU). The training after the growth is {steps['synthetic']}, {steps['images']}, {steps['images_sgd']} and {steps['language']} steps. Only the made-up data is harder than before, so that big layers also have something left to learn.

**Every dot and every result is a mean value** of {networks['images'][0]} networks for steps 1 and 2 and {networks['images'][1]} for step 3, because the run reached its time limit there. For text it is {networks['language'][0]} networks everywhere. Each network starts from other random weights.

## How does the layer change learning and forgetting?

### 1. Do the two formulas still fit?

We fitted the formulas of Experiment 021 to every layer, from no copy gap to the LFS, the copy gap with the most learning.

- `learning = E + G × log10(1 + d / s)`
- `forgetting = C × d^p`

The letters mean:

- **E** is the learning of exact copies, where the curve begins.
- **G** is the growth: above s, every 10 times bigger copy gap adds this much learning.
- **s** is the start: the copy gap where the learning begins to rise.
- **C** is the size of the forgetting: a bigger C makes the whole curve higher.
- **p** is the power: how suddenly the forgetting grows.

**Answer: yes.** For forgetting, the power p does not depend on the layer at all: it was {span(powers['ReLU'], '.1f')} with ReLU, {span(powers['tanh'], '.1f')} with tanh and {span(powers['GELU'], '.1f')} with GELU, for every size and every factor. The formula was typically {span(forgetting_errors[1:])}% off, and {forgetting_errors[0]:.0f}% on made-up data, where it is too high close to the LFS.

For learning, the logarithm was typically {span(typical_logarithm)}% off, and never more than {max(logarithm):.0f}%:

{formulas_table(summaries)}

> [!CAPTION] Table 2. How far each learning formula is from a mean it has not seen, as a part of the highest learning. For every task it is the typical (middle) value of {len(names)} layers. Smaller is better; the best one in each column is bold.

The logarithm is the safest formula, not the closest one everywhere: the ceiling is closer on made-up data and text, and the power on images.

### 2. What does the size of the layer change?

Here every layer gets as many new neurons as it has (factor 2), and only its size is different. Figures 1 and 2 are drawn like Figures 2 and 3 of Experiment 021, for three of the 12 sizes.

![Learning and forgetting past the LFS in layers of 4, 16 and 64 neurons](/assets/experiments/{SIZE_SWITCH_CHART})

> [!CAPTION] Figure 1. Learning and forgetting in layers of 4, 16 and 64 neurons (rows), for copy gaps up to 1, or up to twice the LFS when it is bigger. Each dot is the mean of {networks['images'][0]} networks ({networks['language'][0]} for text); for forgetting also of 8 random changes. Both are in % of their value at the LFS (dashed line), so both lines pass through 100% there. For learning, 0% is what exact copies reach.

**Answer: the picture of Experiment 021 repeats in every layer.** Learning rises, stops at the LFS and falls, while forgetting shoots up right after the LFS. The LFS moves with the size, but not in the same direction on every task: from 4 to 64 neurons it went from {size_switches['synthetic'][0]:g} to {size_switches['synthetic'][1]:g} on made-up data, from {size_switches['images'][0]:g} to {size_switches['images'][1]:g} on images with Adam, from {size_switches['images_sgd'][0]:g} to {size_switches['images_sgd'][1]:g} with SGD, and from {size_switches['language'][0]:g} to {size_switches['language'][1]:g} on text.

![Learning and forgetting from no copy gap to the LFS in layers of 4, 16 and 64 neurons](/assets/experiments/{SIZE_RISE_CHART})

> [!CAPTION] Figure 2. The same layers from no copy gap to the LFS. The lines only connect the dots. 100% is the mean at the LFS; for learning, 0% is what exact copies reach. The dotted line is the copy gap of {EXAMPLE:g} used in Experiment 021.

**Answer: learning comes first and forgetting later in every layer, but a bigger layer needs a bigger copy gap.** At the copy gap of {EXAMPLE:g}, the part of the learning was bigger than the part of the forgetting in all {len(every_layer)} layers ({len(names)} on each task). In these three sizes the forgetting there was at most {size_forgetting:.1f}% of its value at the LFS. But learning rises more slowly in bigger layers: on images and text, {EXAMPLE:g} gives a layer of 4 neurons {span(small)}% of its highest learning, but a layer of 64 neurons only {span(big)}%. On made-up data the difference is small.

![Forgetting for every copy gap in layers of 4, 16 and 64 neurons](/assets/experiments/{SIZE_FORGETTING_CHART})

> [!CAPTION] Figure 3. Forgetting of the same layers in % of the layer's signal, with the formula fitted to each, up to its LFS (lines). Each dot is the mean of the same networks, and of 8 random changes for each network. The panels have different vertical scales.

**Answer for forgetting: a bigger layer also forgets more, but how much more depends on the task.** From 4 to 64 neurons, C becomes {growth_of_C['synthetic']:.0f} times bigger on made-up data and {growth_of_C['language']:.0f} times on text, but only {growth_of_C['images']:.0f} times on images with Adam and {growth_of_C['images_sgd']:.1f} times with SGD. We do not know yet what decides this.

{sizes_table(summaries)}

> [!CAPTION] Table 3. Three of the 12 sizes, all with factor 2. "Learning at d = 0.1" is a part of the highest learning of that layer.

> [!NOTE] On text, growing did not pay off for layers of 32 neurons and more. After the same training they were behind a network that did not grow at all, at every copy gap. With 32 neurons and factor 2, the highest learning was {max(layers['language', '32x2']['learning']):.3f}, and {without_growth:.3f} without growing. Exact copies forget nothing, and they were even further behind ({layers['language', '32x2']['learning'][0]:.3f}). So this comes from the growing itself, not from the copy gap.

### 3. What does the growth factor change?

Here the layer always has 8 neurons, and the growth factor goes from 1.25 to 5. Figures 4 and 5 show three of the 10 factors in the same way as Figures 1 and 2.

![Learning and forgetting past the LFS in a layer of 8 neurons with growth factor 1.5, 3 and 5](/assets/experiments/{FACTOR_SWITCH_CHART})

> [!CAPTION] Figure 4. Learning and forgetting in a layer of 8 neurons with growth factor 1.5, 3 and 5 (rows), for copy gaps up to 1, or up to twice the LFS when it is bigger. Each dot is the mean of {networks['images'][0]} networks ({networks['language'][0]} for text); for forgetting also of 8 random changes. Both are in % of their value at the LFS (dashed line). For learning, 0% is what exact copies reach.

**Answer: the same picture for every growth factor.** With more new neurons the LFS moves to bigger copy gaps: from factor 1.5 to 5 it went from {factor_switches['synthetic'][0]:g} to {factor_switches['synthetic'][1]:g} on made-up data, from {factor_switches['images'][0]:g} to {factor_switches['images'][1]:g} on images with Adam and from {factor_switches['images_sgd'][0]:g} to {factor_switches['images_sgd'][1]:g} with SGD, but only from {factor_switches['language'][0]:g} to {factor_switches['language'][1]:g} on text.

![Learning and forgetting from no copy gap to the LFS in a layer of 8 neurons with growth factor 1.5, 3 and 5](/assets/experiments/{FACTOR_RISE_CHART})

> [!CAPTION] Figure 5. The same layers from no copy gap to the LFS. 100% is the mean at the LFS; for learning, 0% is what exact copies reach. The dotted line is the copy gap of {EXAMPLE:g}.

**Answer: learning comes first here too.** At the copy gap of {EXAMPLE:g} these layers have {span(factor_learning)}% of their highest learning, and at most {factor_forgetting:.1f}% of the forgetting at the LFS.

![Learning and forgetting for every growth factor](/assets/experiments/{FACTOR_CHART})

> [!CAPTION] Figure 6. Learning and forgetting for every growth factor, compared with factor 2, which is 1. Each dot is the mean of {networks['images'][0]} networks ({networks['language'][0]} for text). Left: the highest learning minus the learning of exact copies. Right: the letter C.

**Answer for forgetting: the same thing on every task.** Up to factor 2, more and more neurons get a copy, so the forgetting grows. Above 2 it falls, because the changes of many copies average out better. A short calculation on paper gives the same curve, the dashed line in Figure 6:

- up to factor 2: `C = C of factor 2 × (factor - 1)`
- for factors 2, 3, 4 and 5: `C = C of factor 2 × (1 + 2 / (factor - 1)) / 3`

It was at most {max(factor_misses):.2f} away from the measured values, for all sizes on three tasks and for small layers on text. In big text layers the factor matters less: with 32 and 64 neurons, factor 3 and more still gave {span(big_text, '.2f')} of the forgetting of factor 2.

**Answer for learning: more copies learn more, but each new neuron brings less.** Factor 5 adds 4 times as many neurons as factor 2, and brings {span(five_times, '.1f')} times the learning.

More copies also have a price. Exact copies end worse the more of them there are: on text {layers['language', DOUBLING]['learning'][0]:.3f} with factor 2 and {layers['language', '8x5']['learning'][0]:.3f} with factor 5. On images with SGD this takes away the whole gain: the final learning above factor 2 was only {span(sgd_total, '.1f')} times that of factor 2.

### 4. Can we predict a layer we have not measured?

We tried a simple rule: the size and the factor work on their own. So the letters of 16 neurons with factor 3 come from 16 neurons with factor 2 and 8 neurons with factor 3:

- `letter(16, 3) = letter(16, 2) × letter(8, 3) / letter(8, 2)`, for G, s and C
- E and p are added and subtracted in the same way, because E can be negative.

The predictions were saved before the first of these {len(pairs)} layers was trained. We compare them with the simplest guess: every layer works like 8 neurons with factor 2.

![Predicted and measured learning and forgetting of a layer of 16 neurons with factor 3](/assets/experiments/{PREDICTION_CHART})

> [!CAPTION] Figure 7. One of the {len(pairs)} predicted layers: 16 neurons with factor 3, the one in the middle of our sizes and factors. Each dot is the mean of {networks['images'][1]} networks ({networks['language'][1]} for text). The black line was drawn only from other layers.

{predictions_table(summaries)}

> [!CAPTION] Table 4. How far the predictions are from the measured means. It is the typical (middle) value of the {len(pairs)} layers: for learning in % of the highest learning, for forgetting in % of the measured value.

**Answer: forgetting yes, learning only partly.** For forgetting the prediction was closer than the simplest guess in all {len(pairs) * len(TASKS)} cases. The worst one was {max(text_forgetting):.0f}% off, on text with 64 neurons. For learning it was closer in {better} of {len(pairs) * len(TASKS)}, but only on made-up data was it really good. On text it gets worse the bigger the layer is: {span(text_errors[4])}% off for 4 neurons and {span(text_errors[64])}% for 64. On images the learning itself is tiny in layers of more than 4 neurons, less than {tiny_learning:.2f}, so it is hard to predict.

### 5. Can we calculate the LFS?

In Experiment 021 the LFS was the copy gap where learning stops rising: above it, learning falls while forgetting grows faster and faster. The two formulas cannot give it on their own, because the logarithm keeps rising forever. So we add what the forgetting takes away:

- `learning = E + G × log10(1 + d / s) - β × forgetting`

**β** is the price of forgetting: how much learning one unit of forgetting takes away. Far below the LFS the forgetting is tiny, so this is the formula of step 1, and E, G and s stay as they were. Only β is new. It is fitted to each layer, on all copy gaps up to where the learning falls back to that of exact copies.

The LFS is the top of this curve: the copy gap where a bit more copy gap takes away as much through forgetting as it adds through the logarithm. With `forgetting = C × d^p` this gives the third formula:

- `LFS^(p - 1) × (s + LFS) = G / (2.3 × p × β × C)`

When s is much smaller than the LFS, this is simply `LFS = (G / (2.3 × p × β × C))^(1/p)`.

![Learning with the price of forgetting in layers of 4, 16 and 64 neurons](/assets/experiments/{SWITCH_CHART})

> [!CAPTION] Figure 8. Learning for copy gaps up to {SHOWN_GAPS:g} in layers of 4, 16 and 64 neurons, all with factor 2, with the learning formula that subtracts the price of forgetting (lines). Each small dot is the mean of {networks['images'][0]} networks ({networks['language'][0]} for text). The big dot is the measured LFS, and the cross is the LFS calculated with the third formula. 0% is what exact copies reach. Where the top is flat, a cross far from the big dot still learns almost as much (Table 5).

{switch_table(switches, summaries)}

> [!CAPTION] Table 5. The LFS of all {len(names)} layers of each task. "Calculated ÷ measured" is the typical (middle) value, with the lowest and the highest. "Learning lost" is how much less a layer learns at the calculated LFS than at the measured one, in % of its highest learning, typically. The last column calculates the LFS with the measured forgetting instead of its formula.

**Answer: on images yes, on made-up data and text the LFS comes out too big.** On both image tasks the calculated LFS was typically the measured one ({ratios['images']:.2f} and {ratios['images_sgd']:.2f} times). On made-up data it was typically {ratios['synthetic']:.1f} times too big, but the top of the learning is flat, so the layer learns only {lost['synthetic']:.0f}% less there. On text it was {ratios['language']:.1f} times too big, and the layer learns {lost['language']:.0f}% less.

The two misses have different reasons:

- **On made-up data the forgetting formula grows too fast above the LFS.** There the measured forgetting grows like d^{made_up_power:.1f}, not d^4. With the measured forgetting instead of its formula, the calculated LFS was typically {with_measured['synthetic']:.2f} times the measured one.
- **On text the learning falls earlier than the forgetting explains.** Even with the measured forgetting, the LFS comes out {with_measured['language']:.1f} times too big. Something else than forgetting makes big copy gaps learn less there.

β is not the same in all layers: within one task it differed {span(price_changes)} times between the layers. So the LFS can be calculated for a layer whose learning was measured, but not yet predicted for a new one.

## Summary

- **The formulas hold** for layers of 2 to 96 neurons that grow 1.25 to 5 times. The power p did not depend on the layer: about 3 on the tasks with ReLU, and 4 on those with tanh and GELU.
- **A bigger layer needs a bigger copy gap.** The 0.1 of Experiment 021 was good for 4 neurons, and too small for 64.
- **The growth factor changes forgetting in the same way on every task,** and a calculation on paper explains it.
- **Forgetting can be predicted** for a layer we have not measured. Learning can be predicted well only on made-up data.
- **The LFS can be calculated from the formulas on images,** with one more letter: β, the price of forgetting. On made-up data and text it comes out {ratios['synthetic']:.1f} and {ratios['language']:.1f} times too big. β differs between layers, so the LFS of a new layer cannot be predicted yet.

The three formulas, for a layer whose copies differ by the copy gap d:

- `forgetting = C × d^p`
- `learning = E + G × log10(1 + d / s) - β × forgetting`
- `LFS^(p - 1) × (s + LFS) = G / (2.3 × p × β × C)`
"""


def rounded(value: object) -> object:
    """Five significant digits are enough for the snapshot."""
    if isinstance(value, dict):
        return {key: rounded(part) for key, part in value.items()}
    if isinstance(value, list):
        return [rounded(part) for part in value]
    return float(f"{value:.5g}") if isinstance(value, float) else value


def main() -> None:
    summaries = {task: read_json(RUNS / f"summary_{task}.json") for task in TASKS}
    if not partial_line(summaries):
        check_claims(summaries)
    chart_switch_of_layers(summaries, SIZE_ROWS, SIZE_SWITCH_CHART)
    chart_rise_of_layers(summaries, SIZE_ROWS, SIZE_RISE_CHART)
    chart_switch_of_layers(summaries, FACTOR_ROWS, FACTOR_SWITCH_CHART)
    chart_rise_of_layers(summaries, FACTOR_ROWS, FACTOR_RISE_CHART)
    chart_forgetting_and_layer_size(summaries)
    chart_growth_factor(summaries)
    chart_predicted_layer(summaries)
    chart_switch(summaries)
    REPORT.write_text(report(summaries), encoding="utf-8")
    SNAPSHOT.write_text(json.dumps({"script": "experiments/exp024_2_layer_size_and_growth.py",
                                    "results": RUNS.relative_to(ROOT).as_posix(), "tasks": rounded(summaries)}), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
