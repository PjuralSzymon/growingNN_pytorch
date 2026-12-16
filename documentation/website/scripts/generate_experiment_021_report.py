"""Build the Experiment 021 report: how changing copied neurons affects learning and forgetting.

Script exp024_1 doubled a layer of small networks with many sizes of difference between the copies, made in
three ways, on four tasks. Its long stage gives the number of training steps for every task. Its fixed stage
trains that long with 69 differences, and gives the relations between the difference, the improvement of the
loss and the forgetting.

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
TRAINING_CHART = "021-improvement-during-training.png"
LEARNING_CHART = "021-improvement-for-every-difference.png"
RISE_CHART = "021-rise-of-the-improvement.png"
FORGETTING_CHART = "021-forgetting.png"
BOTH_CHART = "021-learning-and-forgetting.png"
WAYS_CHART = "021-three-ways.png"

TASKS = {"synthetic": "Made-up data", "images": "Images, Adam", "images_sgd": "Images, SGD", "language": "Text"}
ACTIVATIONS = {"synthetic": "tanh", "images": "ReLU", "images_sgd": "ReLU", "language": "GELU"}
WAYS = {"opposite": "Opposite changes", "one_sided": "One copy changed", "outgoing": "Outgoing weights changed"}
WAYS_THAT_FORGET = ("opposite", "one_sided")
FORMULA_NAMES = {
    "s_curve": "**S-curve:** starts slowly, then grows fast, then flat",
    "saturating_exponential": "**Ceiling:** grows fast from the start, then flat",
    "logarithm": "**Logarithm:** fast at first, then slower and slower, but never flat",
    "power": "**Power:** like a square root",
    "linear": "**Straight line:** twice the difference, twice the learning"}
FORMULA = "s_curve"  # the one the text explains
EXAMPLE = 0.1  # the difference used in examples and tables
SHOWN_RISE, CLOSE_LOOK = 0.3, 0.01  # where the chart of the rise and its close look end
STEEP_TASKS = ("images", "images_sgd")

# Same palette as the other reports (checked with the dataviz validator); the numbers are also in tables.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6a4ce2")
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
WAY_COLOR = dict(zip(WAYS, SERIES))
LEARNING_COLOR, FORGETTING_COLOR = SERIES[0], SERIES[1]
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


def formula_function(name: str, parameters: list[float], differences: np.ndarray) -> np.ndarray:
    """The extra improvement a formula gives; the same formulas as in the experiment."""
    if name == "s_curve":
        most, half, steepness = parameters
        return most / (1 + (half / differences) ** steepness)
    raise ValueError(name)


def times_less_forgotten(result: dict) -> float:
    """How many times less is forgotten with d = 0.001 than with d = 0.01."""
    forgetting = result["forgetting"]
    return forgetting[position_of(result, 1e-2)] / forgetting[position_of(result, 1e-3)]


def rise_on_one_network(result: dict) -> str:
    """Where single networks reach half of their best extra improvement: the middle 80% of them."""
    low, high = np.nanpercentile(result["difference_for_half_per_seed"], [10, 90])
    return f"{plain(low)} to {plain(high)}"


def networks_where_outgoing_is_better(case: dict) -> int:
    """In how many networks changed outgoing weights learned more than opposite changes, each at its best difference."""
    outgoing, opposite = (np.array(case[way]["improvement_per_seed"])[:, position_of(case[way], case[way]["best_difference"])]
                          for way in ("outgoing", "opposite"))
    return int((outgoing > opposite).sum())


def networks_that_learn_before_they_forget(result: dict) -> int:
    """In how many networks the part of the learning at d = 0.1 is bigger than the part of the forgetting, both
    as a share of the network's own value at the best difference of the task."""
    example, best = position_of(result, EXAMPLE), position_of(result, result["best_difference"])
    learned, forgotten = np.array(result["improvement_per_seed"]), np.array(result["forgetting_per_seed"])
    learned = learned - learned[:, :1]  # exact copies are 0%
    assert (learned[:, best] > 0).all()
    return int((learned[:, example] / learned[:, best] > forgotten[:, example] / forgotten[:, best]).sum())


def error_of_learning_from_forgetting(result: dict) -> float:
    """The typical error of the linking formula from d = 0.001 to the best difference, as a share of the best
    extra improvement: the forgetting gives d, and the S-curve gives the learning. Nothing is fitted again."""
    differences, extra = differences_of(result), np.array(result["extra_improvement"])
    used = (differences >= 0.001) & (differences <= result["best_difference"])
    calculated_difference = (np.array(result["forgetting"])[used] / result["relation"]["C"]) ** (1 / result["relation"]["p"])
    calculated = formula_function(FORMULA, result["learning_formulas"][FORMULA]["parameters"], calculated_difference)
    return float(np.sqrt(np.mean((calculated - extra[used]) ** 2)) / extra.max())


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

def save_chart(figure, name: str) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(ASSETS / name, dpi=170, facecolor="white")
    plt.close(figure)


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
        axis.set_xlabel("difference d")
    return figure, axes


def chart_improvement_during_training(long: dict, fixed: dict) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(9, 6.2))
    for axis, (task, name) in zip(axes.flat, TASKS.items()):
        result, steps = long["cases"][task]["opposite"], fixed["cases"][task]["opposite"]["steps"][-1]
        improvement, best = np.array(result["improvement"]), final_improvement(result).max()
        axis.axvline(steps, lw=1.2, ls="--", color=INK)
        axis.text(steps + 0.012 * result["steps"][-1], 1.12 * best, f"{steps} steps", fontsize=8, color=INK, va="center")
        for difference, (color, label) in SHOWN_DIFFERENCES.items():
            axis.plot(result["steps"], improvement[:, position_of(result, difference)], lw=2, color=color, label=label)
        axis.set_title(name, fontsize=10)
        axis.set_xlim(0, result["steps"][-1])
        axis.set_ylim(-0.1 * best, 1.2 * best)
    for axis in axes[1]:
        axis.set_xlabel("training steps after the doubling")
    for axis in axes[:, 0]:
        axis.set_ylabel("learning\n(improvement of the loss)")
    save_chart_with_legend_on_top(figure, axes[0, 0], TRAINING_CHART, title="difference d")


def chart_improvement_for_every_difference(fixed: dict) -> None:
    figure, axes = four_panels()
    for axis, task in zip(axes[0], TASKS):
        result = fixed["cases"][task]["opposite"]
        shown = differences_of(result) <= 1
        improvement = np.array(result["improvement"])[shown]
        axis.plot(differences_of(result)[shown], improvement, "o-", ms=3, lw=1.2, color=LEARNING_COLOR)
        axis.axhline(improvement[0], lw=1.2, ls=":", color=INK)
        axis.axvline(result["best_difference"], lw=1.2, ls="--", color=MUTED)
        axis.text(result["best_difference"] + 0.02, improvement[0] + 0.06 * np.ptp(improvement),
                  f"best: d = {result['best_difference']:g}", fontsize=8, color=INK)
    axes[0, 0].set_ylabel("learning\n(improvement of the loss)")
    save_chart(figure, LEARNING_CHART)


def draw_rise(axis, result: dict, end: float, size: float) -> None:
    """The measured learning and the formula from d = 0 to *end*."""
    differences, improvement = differences_of(result), np.array(result["improvement"])
    shown = differences <= end
    line = np.linspace(end / 2_000, min(end, result["best_difference"]), 2_000)
    formula = formula_function(FORMULA, result["learning_formulas"][FORMULA]["parameters"], line)
    axis.plot(differences[shown], improvement[shown], "o", ms=size, color=LEARNING_COLOR, label="measured")
    axis.plot(line, improvement[0] + formula, lw=1.5, color=SERIES[1], label="S-curve formula")
    axis.set_xlim(-0.02 * end, 1.02 * end)
    axis.set_xticks(np.linspace(0, end, 3), [f"{tick:g}" for tick in np.linspace(0, end, 3)])


def chart_rise(fixed: dict) -> None:
    figure, axes = four_panels(height=3.6)
    for axis, task in zip(axes[0], TASKS):
        result = fixed["cases"][task]["opposite"]
        draw_rise(axis, result, SHOWN_RISE, 3.5)
        if task in STEEP_TASKS:  # their rise is so close to 0 that it looks like a vertical line
            close_look = axis.inset_axes([0.4, 0.14, 0.56, 0.42])
            draw_rise(close_look, result, CLOSE_LOOK, 2.5)
            close_look.set_yticks([])
            close_look.tick_params(labelsize=7)
            close_look.set_title(f"close look: d up to {CLOSE_LOOK:g}", fontsize=8)
    axes[0, 0].set_ylabel("learning\n(improvement of the loss)")
    save_chart_with_legend_on_top(figure, axes[0, 0], RISE_CHART)


def chart_both(fixed: dict) -> None:
    figure, axes = four_panels()
    for axis, task in zip(axes[0], TASKS):
        result = fixed["cases"][task]["opposite"]
        differences, best = differences_of(result), position_of(result, result["best_difference"])
        for values, color, label in ((result["extra_improvement"], LEARNING_COLOR, "learning"),
                                     (result["forgetting"], FORGETTING_COLOR, "forgetting")):
            axis.plot(differences[:best + 1], 100 * np.array(values)[:best + 1] / values[best], "o-", ms=3, lw=1.2,
                      color=color, label=label)
    axes[0, 0].set_ylabel("% of the value\nat the best difference")
    save_chart_with_legend_on_top(figure, axes[0, 0], BOTH_CHART)


def chart_ways(fixed: dict, measure: str, label: str, name: str) -> None:
    """*measure* against the difference, up to d = 1, for the three ways of changing the copies."""
    figure, axes = four_panels()
    for axis, task in zip(axes[0], TASKS):
        for way, way_label in WAYS.items():
            result = fixed["cases"][task][way]
            shown = differences_of(result) <= 1
            axis.plot(differences_of(result)[shown], np.array(result[measure])[shown], "o-", ms=3, lw=1.2,
                      color=WAY_COLOR[way], label=way_label.lower())
        if measure == "improvement":
            axis.set_ylim(bottom=max(axis.get_ylim()[0], -0.6 * max(fixed["cases"][task]["opposite"]["improvement"])))
    axes[0, 0].set_ylabel(label)
    save_chart_with_legend_on_top(figure, axes[0, 0], name)


# ---------------------------------------------------------------- tables

def steps_table(long: dict, fixed: dict) -> str:
    rows = ["| Task | Training steps from now on | Learning by then | Learning after the long training |",
            "| --- | ---: | ---: | ---: |"]
    for task, name in TASKS.items():
        result, steps = long["cases"][task]["opposite"], fixed["cases"][task]["opposite"]["steps"][-1]
        best_over_time = np.array(result["improvement"]).max(1)
        rows.append(f"| {name} | **{steps}** | {np.interp(steps, result['steps'], best_over_time):.2f} | {best_over_time[-1]:.2f} |")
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
    rows = ["| Task | E | M | h | s | h on single networks |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for task, name in TASKS.items():
        result = fixed["cases"][task]["opposite"]
        most, half, steepness = result["learning_formulas"][FORMULA]["parameters"]
        rows.append(f"| {name} | {result['improvement'][0]:.3f} | {most:.3f} | {plain(half)} | {steepness:.1f} | "
                    f"{rise_on_one_network(result)} |")
    return "\n".join(rows)


def ways_table(fixed: dict) -> str:
    ways = ("one_sided", "opposite", "outgoing")
    rows = ["| Task | " + " | ".join(WAYS[way] for way in ways) + " |", "| --- | ---: | ---: | ---: |"]
    for task, name in TASKS.items():
        results = [fixed["cases"][task][way] for way in ways]
        rows.append(f"| {name} | " + " | ".join(f"{max(result['improvement']):.3f}, at d = {result['best_difference']:g}"
                                                for result in results) + " |")
    return "\n".join(rows)


# ---------------------------------------------------------------- text

def check_claims(long: dict, fixed: dict) -> None:
    """Statements of the text that are written by hand; an error when the results do not support one."""
    assert long["status"] == fixed["status"] == "complete"
    for task in TASKS:
        result = long["cases"][task]["opposite"]
        assert result["distance_of_equal_copies_at_the_end"] == 0, "exact copies stay exact copies"
        assert final_improvement(result)[0] < 0.15 * final_improvement(result).max(), "exact copies hardly improve"
        results = {way: fixed["cases"][task][way] for way in WAYS}
        for way, result in results.items():
            extra = np.array(result["extra_improvement"])
            assert 0.1 < result["best_difference"] < 1, "the improvement rises and then falls"
            assert extra[position_of(result, 3)] < 0.8 * extra.max(), "a very big difference is worse in every way"
        opposite = results["opposite"]
        extra, forgetting = np.array(opposite["extra_improvement"]), np.array(opposite["forgetting"])
        best = position_of(opposite, opposite["best_difference"])
        assert extra[position_of(opposite, 0.1)] > 0.55 * extra[best], "d = 0.1 has most of the learning"
        assert forgetting[position_of(opposite, 0.1)] < 0.06 * forgetting[best], "and little of the forgetting"
        assert 0.2 < opposite["best_difference"] < 0.4 and extra[position_of(opposite, 0.3)] > 0.9 * extra.max(), \
            "the best difference is around 0.3, on a flat top"
        learning_errors = {name: fit["error_on_left_out_points"] for name, fit in opposite["learning_formulas"].items()}
        assert max(learning_errors, key=learning_errors.get) == "linear", "the straight line is the worst formula"
        assert abs(opposite["improvement"][0]) < 0.15 * extra.max(), "exact copies bring almost nothing"
        assert networks_that_learn_before_they_forget(opposite) == opposite["seeds"], "true for every single network"
        assert max(np.abs(results["outgoing"]["forgetting"])) < 1e-12, "changed outgoing weights forget nothing"
        assert task == "synthetic" or networks_where_outgoing_is_better(results) >= 0.8 * opposite["seeds"], "clearly better"
        for way in WAYS_THAT_FORGET:
            errors = {name: fit["error_on_left_out_points"] for name, fit in results[way]["forgetting_formulas"].items()}
            assert min(errors, key=errors.get) in ("square", "fourth_power", "power"), "a power fits best"
            assert errors["exponential"] > 5 * errors["power"], "an exponential does not fit"
    for task in ("synthetic", "language"):
        result = fixed["cases"][task]["opposite"]
        assert result["best_learning_formula"] == "s_curve", "the S-curve fits best"
        assert result["extra_improvement"][position_of(result, 0.01)] < 0.15 * max(result["extra_improvement"])
    assert [fixed["cases"][task]["opposite"]["best_learning_formula"] for task in TASKS].count("s_curve") == 3
    assert fixed["cases"]["images"]["opposite"]["best_learning_formula"] == "logarithm"
    assert fixed["cases"]["language"]["opposite"]["improvement"][0] < 0, "exact copies end a little worse on text"
    for task in ("images", "images_sgd"):
        result = fixed["cases"][task]["opposite"]
        errors = {name: fit["error_on_left_out_points"] for name, fit in result["learning_formulas"].items()}
        assert sorted(errors, key=errors.get)[:2] in (["logarithm", "s_curve"], ["s_curve", "logarithm"]), "these two fit best"
        assert result["extra_improvement"][position_of(result, 0.01)] > 0.5 * max(result["extra_improvement"])


def report(long: dict, fixed: dict) -> str:
    first = {task: long["cases"][task]["opposite"] for task in TASKS}
    second = {task: fixed["cases"][task]["opposite"] for task in TASKS}
    first_networks, networks = (sum(result["seeds"] for result in part.values()) for part in (first, second))
    differences, text = len(second["language"]["differences"]), second["language"]
    wide = [(final_improvement(result)[position_of(result, 1e-6):position_of(result, 0.56) + 1]
             / final_improvement(result).max()).min() for result in first.values()]
    shares = {task: np.array(result["extra_improvement"]) / max(result["extra_improvement"]) for task, result in second.items()}
    at_a_hundredth = {task: 100 * shares[task][position_of(second[task], 0.01)] for task in TASKS}
    errors = {task: {name: 100 * fit["error_on_left_out_points"] for name, fit in result["learning_formulas"].items()}
              for task, result in second.items()}
    most, half, steepness = text["learning_formulas"][FORMULA]["parameters"]
    scale, power = text["relation"]["C"], text["relation"]["p"]
    middle = len(text["steps"]) // 2
    at_example = [position_of(text, EXAMPLE), position_of(text, text["best_difference"])]
    cheaper = [fixed["cases"][task]["one_sided"]["forgetting"][at_example[0]] / second[task]["forgetting"][at_example[0]]
               for task in TASKS]
    one_copy = [times_less_forgotten(fixed["cases"][task]["one_sided"]) for task in TASKS]
    smooth = [times_less_forgotten(second[task]) for task in ("synthetic", "language")]
    relu = [times_less_forgotten(second[task]) for task in ("images", "images_sgd")]
    learned_at_example = [100 * shares[task][position_of(second[task], EXAMPLE)] for task in TASKS]
    forgotten_at_example = [100 * result["forgetting"][position_of(result, EXAMPLE)]
                            / result["forgetting"][position_of(result, result["best_difference"])] for result in second.values()]
    power_to_measured = scale * differences_of(text) ** power / np.maximum(text["forgetting"], 1e-300)
    trusted = (differences_of(text) >= 0.01) & (differences_of(text) <= text["best_difference"])
    power_error = np.abs(power_to_measured[trusted] - 1).max()
    assert power_error < 0.3 and power_to_measured[position_of(text, 1)] > 2, "the power holds up to the best difference only"
    forgetting_limits = (f"From d = 0.01 to the best difference it is at most {power_error:.0%} off. After that the real curve "
                         f"bends, and at d = 1 the formula gives more than twice the measured forgetting.")
    better_networks = {task: networks_where_outgoing_is_better(fixed["cases"][task]) for task in TASKS}
    relation_errors = [100 * error_of_learning_from_forgetting(result) for result in second.values()]
    return f"""# Experiment 021: how changing copied neurons affects learning and forgetting

## Context

Doubling a layer makes two copies of every neuron. Experiment 020 showed that exact copies learn nothing new: they get the same correction in every training step, so they stay the same forever. With a small difference between the copies, the same doubling did help. This is where we start: how does the size of that difference affect what the network learns, and how does it affect what it forgets?

> [!NOTE] In short: with no difference the network learns almost nothing from the doubling. When the difference grows, the learning first grows with it, reaches its best at a difference of about 0.3, and then falls. Forgetting also grows, but much later. So there is a good range in between (Figure 5 shows it in one picture): a difference of 0.1 already gives {span(learned_at_example)}% of the best learning with very little forgetting.

## Setup

In every run the same thing happens: a small network with one hidden layer of 4 neurons is trained, the layer is doubled to 8 neurons, and the network trains again. There are no other actions. The only thing that changes between the runs is the **difference d**: how much the copies are changed, as a part of the neuron's own size. With d = 0.1 the change is 10% of the neuron. There are three ways to make it:

- **Opposite changes:** a random change is added to one copy and taken away from the other. Growingnn does it this way, so all results are about this way unless the text says otherwise.
- **One copy changed:** one copy stays as it was, and the other gets the whole change.
- **Outgoing weights changed:** both copies stay exactly as the neuron was. What changes is how strongly the next layer listens to them: a bit more to one copy, and as much less to the other.

Two things are measured:

- **Learning:** how much the loss improved since the doubling, which is the loss right before the doubling minus the loss now. 0 means that the doubling brought nothing.
- **Forgetting:** how far the answers of the network are from its old answers, right after the doubling and before any training. 0 means exactly the same answers.

There are four tasks:

- **Made-up data:** copy the numbers that a bigger random network gives (tanh, trained with Adam).
- **Images, Adam** and **Images, SGD:** say which of 10 kinds of clothes is in a Fashion-MNIST picture (ReLU). The same data, trained with two different optimizers.
- **Text:** guess the next token of a TinyStories text from the two tokens before it (GELU, trained with Adam).

The experiment has two parts:

| | Part 1 | Part 2 |
| --- | --- | --- |
| Question | How long should the network train after the doubling? | How does the difference affect learning and forgetting? |
| Small networks | {first['synthetic']['seeds']} for each task, {first['language']['seeds']} for text: {first_networks} in total | {second['images']['seeds']} for each image task, {text['seeds']} for the others: {networks} in total |
| Differences | {len(first['language']['differences'])}, from 0 to 3.2 | {differences}, from 0 to 3, most of them below 0.1 |
| Training after the doubling | 3,000 to 9,000 steps | {min(fixed_steps_of(second))} to {max(fixed_steps_of(second))} steps |

> [!CAPTION] Table 1. The two parts. The networks have the same size in both. Each one starts from other random weights, and every number in this report is a mean over the networks of a task.

## How long should the network train after the doubling?

**Background.** In part 1 we took each of the {first_networks} small networks and doubled it {len(first['language']['differences'])} times, every time with another difference. Then all of them trained for a long time, and we kept measuring how much the loss had improved since the doubling.

![The improvement of the loss during the training after the doubling](/assets/experiments/{TRAINING_CHART})

> [!CAPTION] Figure 1. How the loss improves after the doubling. Each line is one difference, averaged over the {first['synthetic']['seeds']} networks of the task ({first['language']['seeds']} for text). Only 5 of the {len(first['language']['differences'])} tested differences are drawn. Higher is better. The dashed line is the amount of training we use in the rest of the report. With d = 3.2 the loss first gets much worse than before the doubling; that part of the orange line is below the picture.

**Answer: short enough to still see the differences.** After a long training almost every difference ends at the same place: from d = 0.000001 to 0.56, every one reached at least {100 * min(wide):.0f}% of the best improvement. A bigger difference does not make the network better in the end, it makes the improvement start earlier. Only exact copies (gray) never start. So the difference matters when the training after an action is limited, as it always is in growingnn.

From now on every task therefore trains for one fixed number of steps. We take the moment when the best difference has brought a third of the improvement it brings in the end, rounded to 50 steps.

{steps_table(long, fixed)}

> [!CAPTION] Table 2. The training after the doubling that is used from here on, and the learning with the best difference at that moment and at the end of the long training.

## How does the difference affect learning?

**Background.** In part 2 we trained {networks} other small networks of the same size, doubled each of them with {differences} differences, and trained every one for the number of steps in Table 2. This gives {networks * differences:,} trainings. After each one we measured the learning: how much the loss had improved since the doubling. Most of the differences are close to 0, because that is where the learning starts.

![The improvement of the loss for every difference](/assets/experiments/{LEARNING_CHART})

> [!CAPTION] Figure 2. Learning for every difference up to d = 1, where the change is as big as the neuron itself. Each dot is one difference, averaged over the networks of the task: {second['images']['seeds']} for images, {text['seeds']} for the others. The dotted line is what exact copies reach (d = 0). The dashed line is the best difference.

**Answer: learning first grows with the difference, and then falls.** With d = 0 the doubling brings almost nothing; on text the loss was even a little worse than before it. The best difference is around 0.3 on every task. The top is flat, so a bit more or less changes little. With a much bigger change the network learns less, and for d above 1 it falls further.

Now the first part, where learning grows:

![The rising part of the improvement](/assets/experiments/{RISE_CHART})

> [!CAPTION] Figure 3. The rising part of Figure 2, with the S-curve formula that is explained below. Each dot is again the mean of all networks for one difference. For images most of the rise is so close to 0 that it looks like a vertical line, so the small picture inside stretches the part up to d = {CLOSE_LOOK:g}.

There are two kinds of rise:

- **Made-up data and text** follow a smooth S-curve: almost nothing happens at first, then the learning grows quickly, then it slows down. At d = 0.01 they have only {span([at_a_hundredth[task] for task in ('synthetic', 'language')])}% of the best learning.
- **Images** start much earlier. At d = 0.01 they already have {span([at_a_hundredth[task] for task in ('images', 'images_sgd')])}% of the best learning, and then grow slowly. Single image networks start to learn at very different differences (last column of Table 5), so their average is a wide, slow rise.

Which formula describes this rise? We tried five. Each one was fitted to all differences but one, and then had to predict the one left out.

{errors_table(fixed)}

> [!CAPTION] Table 3. How far each formula is from a difference it has not seen, as a part of the best learning. Smaller is better; the best one for each task is bold.

**The S-curve is the best formula on three of the four tasks.** For made-up data and text it is almost exact, with an error of only {span([errors[task]['s_curve'] for task in ('synthetic', 'language')], '.1f')}%. For images with Adam the logarithm, which was our first guess, is a bit better ({errors['images']['logarithm']:.1f}% against {errors['images']['s_curve']:.1f}%). The straight line is the worst one on every task, so learning does not simply grow in step with the difference. This is the S-curve:

- `learning = E + M / (1 + (h / d)^s)`

| Letter | What it means |
| --- | --- |
| d | the difference between the copies, chosen by us |
| E | the learning of exact copies |
| M | the most that a difference can add to it |
| h | the difference that gives half of M |
| s | how sudden the rise is: above 1 it starts slowly, like an S; below 1, as for images, it starts at once and then slows down |

> [!CAPTION] Table 4. The letters of the learning formula.

{learning_table(fixed)}

> [!CAPTION] Table 5. The measured letters for every task. The last column shows how much single networks differ: 80% of them reach half of their learning in this range.

For text this gives `learning = {text['improvement'][0]:.3f} + {most:.3f} / (1 + ({plain(half)} / d)^{steepness:.1f})`.

**The shape holds, but its place depends on the training.** With more training a smaller difference is enough. For text, the difference needed for half of the best learning was {half_difference_after(text, middle) / half_difference_after(text, -1):.0f} times smaller after {text['steps'][-1]} steps than after {text['steps'][middle]}.

## How does the difference affect forgetting?

**Background.** We took the same {networks} small networks and the same {differences} differences, and measured right after the doubling, before any training. Each difference was tried with 16 random changes, in all three ways. We compared the answers on validation data with the answers of the small network.

![Forgetting for every difference](/assets/experiments/{FORGETTING_CHART})

> [!CAPTION] Figure 4. Forgetting right after the doubling. Each dot is one difference, averaged over the networks of the task and 16 random changes. 0 means that the network still gives its old answers. The panels have different vertical scales, because the tasks measure the distance between answers differently.

**Answer: forgetting starts very slowly and then grows faster and faster.** It looks like an exponential, but it is a power of the difference:

- `forgetting = C × d^p`

C sets the height of the curve, and p says how fast it grows. For text, with opposite changes, this gives `forgetting = {scale:.1f} × d^{power:.1f}`. {forgetting_limits}

How do we know that it is a power? An exponential would forget about 10 times less with a 10 times smaller change. But from d = 0.01 to d = 0.001 we measured:

- about {span([round(value, -1) for value in one_copy])} times less when one copy is changed, which is d²;
- about {span([round(value, -3) for value in smooth], ',.0f')} times less with opposite changes for tanh and GELU, which is d⁴;
- about {span([round(value, -2) for value in relu], ',.0f')} times less with opposite changes for ReLU, which is close to d³.

Opposite changes forget much less than changing one copy, because the two errors mostly cancel: {span(cheaper)} times less at d = 0.1.

## How are learning and forgetting related?

**Background.** We now have learning and forgetting for the same networks and the same differences. No new trainings were needed. To put both in one picture, each is shown as a part of its value at the best difference.

![Learning and forgetting in one picture](/assets/experiments/{BOTH_CHART})

> [!CAPTION] Figure 5. Learning and forgetting from d = 0 to the best difference of each task. Each dot is a mean for one difference: over {second['images']['seeds']} networks for images and {text['seeds']} for the others, and for forgetting also over 16 random changes. The lines only connect the dots. 100% is the mean at the best difference, where the learning is highest. For learning, 0% is what exact copies reach.

**Answer: learning comes first and forgetting comes later.** At d = 0.1 the network already has {span(learned_at_example)}% of the best learning, and only {span(forgotten_at_example)}% of the forgetting. Going from 0.1 to the best difference adds only the last {span([100 - share for share in reversed(learned_at_example)])}% of the learning, but almost all of the forgetting. This is true for single networks too, not only for the means: at d = 0.1 every one of the {networks} networks had a bigger part of its learning than of its forgetting.

Both formulas contain d, so learning can be calculated from forgetting alone. This is the formula that links them, with the same letters as above:

- `learning = E + M / (1 + (C × h^p / forgetting)^(s / p))`

For text this gives `learning = {text['improvement'][0]:.3f} + {most:.3f} / (1 + ({plain(scale * half**power)} / forgetting)^{steepness / power:.2f})`. On the four tasks the calculated learning was typically {span(relation_errors)}% of the best learning away from the measured one. This works up to the best difference, and only for changes that make the network forget.

## Does it matter how the copies are changed?

**Background.** The same networks were also doubled in the other two ways, with the same differences and the same training. This is {networks * differences * 3:,} trainings in all.

![Learning for the three ways of changing the copies](/assets/experiments/{WAYS_CHART})

> [!CAPTION] Figure 6. Learning for the three ways of changing the copies. Each dot is one difference, averaged over the networks of the task. Where a line leaves the picture at the bottom, the loss is much worse than before the doubling.

{ways_table(fixed)}

> [!CAPTION] Table 6. The best learning of each way, and the difference that gave it.

**Answer: yes. Changing the outgoing weights is the best way.** It forgets nothing, because the sum of the outgoing weights stays the same, and on images and text it also learned clearly more: when each way used its best difference, it was better than opposite changes in {better_networks['images']} and {better_networks['images_sgd']} of the {second['images']['seeds']} image networks, and in {better_networks['language']} of the {text['seeds']} text networks. On made-up data the two learned about the same ({better_networks['synthetic']} of {second['synthetic']['seeds']}). The two copies still get different corrections from the first step, because the next layer listens to them differently.

It also answers why a big difference is bad. This way forgets nothing, and its learning still falls when the difference gets too big. So forgetting is only one part of the reason. We did not test what the other part is.

## What was already known

We compared the results with the papers we found.

- **Identical copies stay identical** in any training with SGD ([Chen et al., 2023](https://arxiv.org/abs/2306.04251)).
- **Opposite changes** are the best small way to split a neuron in two ([Liu et al., 2019](https://arxiv.org/abs/1910.02366)).
- **A smaller difference delays the learning.** The delay grows like a logarithm, which was found in 1996 for networks whose neurons start almost alike (Biehl, Riegler and Wöhler, quoted by [Worschech and Rosenow, 2024](https://arxiv.org/abs/2410.09005)).
- **Changing the outgoing weights** comes from LEMON, a method for growing networks without losing anything ([Wang et al., 2023](https://arxiv.org/abs/2310.07999)).

In these papers we did not find how learning after a fixed training, or forgetting, depends on the size of the difference, or a formula that links the two.

## Summary

- **No difference, no learning.** Exact copies brought almost nothing on any task.
- **Learning grows with the difference, is best around 0.3, and then falls.** The rise follows an S-curve almost exactly for made-up data and text. For images it starts much earlier and is wider, and the formulas are less exact.
- **Forgetting grows as a power of the difference.** It stays close to 0 for a long time and then grows quickly.
- **In between there is a good range.** A difference of 0.1, which is about what growingnn uses, gives {span(learned_at_example)}% of the best learning with little forgetting.
- **Changing the outgoing weights is better still:** it forgot nothing, and learned more on images and text. Growingnn does not do this yet.
- **Only small networks with one hidden layer were tested.** Bigger networks are the next step.
"""


def fixed_steps_of(results: dict) -> list[int]:
    return [result["steps"][-1] for result in results.values()]


def without_single_networks(result: dict) -> dict:
    return {key: value for key, value in result.items() if not key.endswith("_per_seed")}


def main() -> None:
    long, fixed = read_json(RUNS / "summary.json"), read_json(RUNS / "summary_fixed_steps.json")
    check_claims(long, fixed)
    chart_improvement_during_training(long, fixed)
    chart_improvement_for_every_difference(fixed)
    chart_rise(fixed)
    chart_ways(fixed, "forgetting", "forgetting", FORGETTING_CHART)
    chart_both(fixed)
    chart_ways(fixed, "improvement", "learning\n(improvement of the loss)", WAYS_CHART)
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
