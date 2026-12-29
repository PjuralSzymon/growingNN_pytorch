"""The report of Experiment 046: how to add neurons, our way next to the published ways.

    python documentation/website/scripts/generate_experiment_046_report.py              the charts and the page, from the snapshot
    python documentation/website/scripts/generate_experiment_046_report.py --collect    read the result files again first

--collect reads the summaries that the experiment writes: ``summary.json`` of every round of the single growth, of every round of the
part that grows several times and of all its rounds together, and, for the figure that shows what we count, the saved networks of one
kind of growth. Rewrite the summaries first with ``--only-summary`` of the two experiment scripts and ``--round all`` of the growing one.
A run that is not finished gives a partial report. Nothing is trained, and no module of the experiment is imported. The text is in
experiment_046_report.md, where every [[name]] is filled in from here.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment-046-ways-to-add-neurons"
REPORT = ROOT / f"documentation/website/content/experiments/{NAME}.md"
SNAPSHOT = ROOT / f"documentation/website/data/experiments/{NAME}.json"
CHARTS = ROOT / "documentation/website/app/public/assets/experiments"
TEXT = Path(__file__).with_name("experiment_046_report.md")
RESULTS = ROOT / "experiments/output/exp046_fair_comparison_of_the_ways"
SINGLE = {name: RESULTS / f"round{name}/main" for name in ("1", "2", "3", "4", "5", "6", "7")}  # the rounds that grow one layer once
LITTLE_OUTPUT = RESULTS / "round10/main"  # one growth with random neurons that the next layer hears a little; round 9 of the report
ALL_ROUNDS, PLAIN_SGD = "all", "3"  # of growing several times: the rounds 1 and 2 on the same networks together, and the round with plain SGD
WITH_A_NAME = "7"  # of growing several times: Firefly, NORTH* and the old way of growingnn, with the same rate only
ADJUSTED, FIVE_GROWTHS, QUIET = "4", "5", "6"  # of growing several times: our adjusted way, the same ways with five growths instead of three, its quieter versions
PUBLISHED_WITH_ADJUSTED, ADJUSTED_WITH_QUIET = "1+4", "4+6"  # rounds that grew the same networks, with their ways side by side in one summary
GROWING = {"1": RESULTS / "growing_several_times/round1", "2": RESULTS / "growing_several_times/round2", ALL_ROUNDS: RESULTS / "growing_several_times/all_rounds",
           PLAIN_SGD: RESULTS / "growing_several_times/round3", ADJUSTED: RESULTS / "growing_several_times/round4",
           FIVE_GROWTHS: RESULTS / "growing_several_times/round5", QUIET: RESULTS / "growing_several_times/round6",
           PUBLISHED_WITH_ADJUSTED: RESULTS / "growing_several_times/rounds_1_and_4", ADJUSTED_WITH_QUIET: RESULTS / "growing_several_times/rounds_4_and_6",
           WITH_A_NAME: RESULTS / "growing_several_times/round7"}

TUNING_SEEDS = (5, 6)  # as in the grades of the experiment
FULL_RATE = "1.0"  # the learning rate after the growth is the one before it, as growingnn trains by default
EXAMPLE = {"round": "6", "dataset": "mnist", "depth": 1, "width": 8, "new": 8, "rate": FULL_RATE}  # the kind of growth of the figure that shows what we count
DATASETS = {"made_up": "Made-up numbers", "mnist": "MNIST", "fashion_mnist": "Fashion-MNIST", "cifar10": "CIFAR-10", "text": "Text",
            "mnist_sgd": "MNIST with SGD", "fashion_mnist_sgd": "Fashion-MNIST with SGD", "mnist_plain_sgd": "MNIST with plain SGD",
            "fashion_mnist_plain_sgd": "Fashion-MNIST with plain SGD", "made_up_plain_sgd": "Made-up numbers with plain SGD", "text_plain_sgd": "Text with plain SGD"}
WITH_SGD = ("mnist_sgd", "fashion_mnist_sgd", "mnist_plain_sgd", "fashion_mnist_plain_sgd", "made_up_plain_sgd", "text_plain_sgd")
OURS, WITHOUT, NEVER_GROWS, BIG = "ours", "without new neurons", "never_grows", "big_from_the_start"
OUTPUT_0, INPUT_0, BOTH_KINDS, GRADMAX, GRADMAX_THEN_RANDOM = "random_without_output", "random_without_input", "both_kinds", "gradmax", "gradmax_then_random"
ONE_END_AT_ZERO = "one_end_at_zero"  # not trained: the numbers of OUTPUT_0 where the task trains with Adam and of INPUT_0 where it trains with SGD
GRADMAX_THEN_INPUT_0 = "gradmax_then_random_without_input"  # from round 7 on
OURS_ADJUSTED = "ours_adjusted"  # not trained: for Adam and for SGD the way that the tuning seeds of growing round 4 chose
INPUT_0_WITH_ROOM, BOTH_KINDS_WITH_ROOM = "input_0_where_there_is_room", "both_kinds_where_there_is_room"
INPUT_0_QUIET_WITH_ROOM, BOTH_KINDS_QUIET_WITH_ROOM = "input_0_quiet_where_there_is_room", "both_kinds_quiet_where_there_is_room"
FIREFLY, NORTH_SELECT, NORTH_WEIGHT, OLD_WAY, OLD_WAY_OF_MAIN = "firefly", "north_select", "north_weight", "quasi_identity", "quasi_identity_of_main"
NEEDS_DATA = (GRADMAX, GRADMAX_THEN_RANDOM, GRADMAX_THEN_INPUT_0, FIREFLY, NORTH_SELECT)

INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
LEARNING_COLOR, FORGETTING_COLOR = "#2a78d6", "#eb6834"  # as in report 022
WAYS = {  # how the report calls every way, and its colour in every figure
    "ours": ("Our copies", "#c2317a"),
    "copies_with_a_fixed_difference": ("Copies, d = 0.3", "#e8a3c6"),
    "random_without_output": ("Random, output 0", "#1b8a7a"),
    "random_without_input": ("Random, input 0", "#7446c9"),
    ONE_END_AT_ZERO: ("One end at zero", "#0d6b3c"),
    OURS_ADJUSTED: ("Our adjusted way", "#0a4fa3"),
    INPUT_0_WITH_ROOM: ("Input 0 where there is room", "#5a8fd6"),
    BOTH_KINDS_WITH_ROOM: ("Half and half where there is room", "#9bbce8"),
    INPUT_0_QUIET_WITH_ROOM: ("Input 0 where there is room, shorter weights", "#3d6fb0"),
    BOTH_KINDS_QUIET_WITH_ROOM: ("Half and half where there is room, shorter weights", "#7f9fd0"),
    "both_kinds": ("Half and half", "#1f3a6e"),
    "both_kinds_quiet": ("Half and half, quiet", "#8fa6d6"),
    "gradmax": ("GradMax", "#c98a00"),
    "gradmax_then_random": ("GradMax, then random", "#e3bd55"),
    GRADMAX_THEN_INPUT_0: ("GradMax, then input 0", "#8a6a00"),
    "opposite_pairs": ("Opposite pairs", "#8c5a2b"),
    "net2net_with_noise": ("Net2Net, little noise", "#3d9be9"),
    "net2net": ("Net2Net, exact copies", "#a32020"),
    "random": ("Random neurons", "#9a9a94"),
    "random_with_output_x0.03": ("Random, output 0.03", "#4fa596"), "random_with_output_x0.1": ("Random, output 0.1", "#7fbfb3"), "random_with_output_x0.3": ("Random, output 0.3", "#b0d8d0"),
    "new_directions": ("New directions, output 0", "#7ac4b8"),
    "half_active": ("Half active, output 0", "#5aa89b"),
    "half_active_x2": ("Half active, twice as long, output 0", "#5aa89b"),
    "random_where_the_layer_listens": ("Where the layer listens, output 0", "#5aa89b"),
    "mirror": ("Mirror of an old neuron, output 0", "#5aa89b"),
    "mirror_0.3": ("Mirror with d = 0.3, output 0", "#5aa89b"),
    "mix_of_the_old_ones": ("Mix of the old neurons, output 0", "#5aa89b"),
    "random_without_input_orthogonal": ("Random, input 0, outputs at right angles", "#a58be0"),
    FIREFLY: ("Firefly", "#e4572e"),
    NORTH_SELECT: ("NORTH-Select", "#7a9a01"),
    NORTH_WEIGHT: ("NORTH-Weight", "#b9c75f"),
    OLD_WAY: ("Old way: quasi-identity", "#6d1f4a"),
    OLD_WAY_OF_MAIN: ("Quasi-identity without a difference", "#b08aa0"),
    NEVER_GROWS: ("Never grows", INK),
    BIG: ("Big from the start", MUTED),
}
PUBLISHED = ("net2net", "net2net_with_noise", "random", "random_without_output", "opposite_pairs", "gradmax")
WIDTH = 6.8  # inches, of a chart with one picture
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "grid.color": GRID, "axes.grid": True, "axes.axisbelow": True, "font.size": 10, "legend.frameon": False, "mathtext.fontset": "cm"})


# ---------------------------------------------------------------- the snapshot

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def summary_or_none(folder: Path) -> dict | None:
    path = folder / "summary.json"
    if not path.is_file():
        return None
    summary = read_json(path)
    return summary if summary.get("networks") else None


def example_of_the_grades(folder: Path) -> dict | None:
    """The kind of growth EXAMPLE: the validation loss at every record, in % of the loss before, of the network without new neurons
    and of every way, as the mean over the networks. The networks that did not choose the rates, or all while there are no others."""
    paths = sorted((folder / "runs" / EXAMPLE["dataset"] / f"{EXAMPLE['depth']}x{EXAMPLE['width']}").glob("seed*.json"))
    saved = [read_json(path) for path in paths]
    networks = [network for network in saved if network["seed"] not in TUNING_SEEDS] or saved
    if not networks:
        return None
    without, ways = [], []
    for network in networks:
        record = network["unchanged"][EXAMPLE["rate"]]
        before = record["loss"][0][0]
        case = next(case for case in network["cases"] if case["layer"] == 1 and case["n"] == EXAMPLE["new"])
        without.append(100 * np.array(record["loss"])[:, 0] / before)
        ways.append(100 * np.array(case["after"][EXAMPLE["rate"]]["loss"]) / before)
    names = networks[0]["cases"][0]["ways"]
    return {"networks": len(networks), "seeds": [network["seed"] for network in networks], "steps": networks[0]["unchanged"][EXAMPLE["rate"]]["steps"],
            "without": np.mean(without, 0).tolist(), "ways": {name: np.mean(ways, 0)[:, place].tolist() for place, name in enumerate(names)}}


def collect() -> None:
    snapshot = {"collected_at": datetime.now().isoformat(timespec="minutes"), "single": {name: summary_or_none(folder) for name, folder in SINGLE.items()},
                "growing": {name: summary_or_none(folder) for name, folder in GROWING.items()}, "example": example_of_the_grades(SINGLE[EXAMPLE["round"]]),
                "little_output": summary_or_none(LITTLE_OUTPUT)}
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    print(f"wrote {SNAPSHOT.relative_to(ROOT)}")


# ---------------------------------------------------------------- names of the ways

def kind_and_length_of(way: str) -> tuple[str, float]:
    """("random_without_output", 0.5) for random_without_output_x0.5: the kind of neuron and how many times as long its weights are."""
    kind, _, times = way.partition("_x")
    return kind, float(times) if times else 1.0


def difference_and_share_of(way: str) -> tuple[float, float]:
    """Of a way of round 2 that is called relative_<d> or relative_<d>_with_output_<s>."""
    parts = way.split("_")
    return float(parts[1]), float(parts[4]) if len(parts) > 2 else 0.0


def is_relative(way: str) -> bool:
    return way.startswith("relative_")


def label_of(way: str) -> str:
    if way in WAYS:
        return WAYS[way][0]
    if is_relative(way):
        difference, share = difference_and_share_of(way)
        text = "exact twin" if difference == 0 else f"relative, d = {'∞' if math.isinf(difference) else f'{difference:g}'}"
        return text.capitalize() + (f", {100 * share:g}% of the output" if share else ", output 0")
    kind, times = kind_and_length_of(way)
    return f"{WAYS[kind][0]}, {times:g} × as long"


def color_of(way: str) -> str:
    if way in WAYS:
        return WAYS[way][1]
    return LEARNING_COLOR if is_relative(way) else WAYS[kind_and_length_of(way)[0]][1]


# ---------------------------------------------------------------- reading the summaries

def table_of(summary: dict, rate: str | None) -> dict:
    """way -> grade -> {mean, by_dataset}. *rate* None: every way with its best rate; else all ways with this rate. For the single
    growth and for growing several times."""
    if rate is not None:
        return summary["by_rate"][rate]["table"]
    return summary["tuned"]["table"] if "tuned" in summary else summary["table"]


def comparisons_of(summary: dict, rate: str | None, reference: str) -> dict:
    """way -> grade -> {verdict, lead_by_dataset}: every other way against the way *reference*."""
    one = summary["by_rate"][rate] if rate is not None else summary.get("tuned", summary)
    return one["against_ours"] if reference == OURS else one["against"][reference]


def datasets_of(summary: dict) -> list[str]:
    return [name for name in DATASETS if name in summary["datasets"]]


def of_dataset(table: dict, way: str, grade: str, dataset: str) -> float | None:
    return table[way][grade]["by_dataset"].get(dataset)


def mean_of(table: dict, way: str, grade: str, datasets: list[str] | None = None) -> float | None:
    """The mean over the datasets: all of the table, or only *datasets*."""
    if datasets is None:
        return table[way][grade]["mean"]
    values = [of_dataset(table, way, grade, dataset) for dataset in datasets]
    return None if any(value is None for value in values) else float(np.mean(values))


def number(value: float | None, digits: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "–"
    text = f"{value:.{digits}f}"
    return text.replace("-", "−") if float(text) else text.replace("-", "")


def signed(value: float | None, digits: int = 2) -> str:
    return ("+" if value is not None and round(value, digits) > 0 else "") + number(value, digits)


# ---------------------------------------------------------------- the charts

def save_chart(figure, name: str) -> None:
    figure.savefig(CHARTS / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def line_of_no_new_neurons(axis, label_at: float | None = None, label: str = "no new neurons") -> None:
    axis.axhline(0, color=INK, lw=1.6, zorder=2)
    if label_at is not None:
        axis.annotate(label, (label_at, 0), xytext=(0, 3), textcoords="offset points", color=INK, fontsize=8.5, va="bottom")


def bars_of_the_ways(axis, table: dict, ways: list[str], grade: str, datasets: list[str] | None = None, color: str | None = None) -> None:
    """One horizontal bar for every way, with its number behind the bar. A way that needs examples of the dataset is hatched."""
    values = [mean_of(table, way, grade, datasets) for way in ways]
    span = max(abs(value) for value in values) or 1
    for row, (way, value) in enumerate(zip(ways, values)):
        axis.barh(row, value, height=0.62, color=color or color_of(way), hatch="////" if way in NEEDS_DATA else None, edgecolor="white", linewidth=0)
        axis.text(max(value, 0) + 0.02 * span, row, number(value), va="center", ha="left", color=INK, fontsize=9,
                  bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2}, zorder=5)
    axis.axvline(0, color=INK, lw=1.6)
    axis.set_yticks(range(len(ways)), [label_of(way) for way in ways])
    axis.set_ylim(len(ways) - 0.5, -0.5)
    axis.set_xlim(min(0, min(values)) - 0.16 * span, max(values) + 0.16 * span)
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.grid(False, axis="y")


def sorted_by(table: dict, ways: list[str], grade: str, datasets: list[str] | None = None) -> list[str]:
    """The ways from the highest to the lowest value."""
    return [way for _, way in sorted((-mean_of(table, way, grade, datasets), way) for way in ways)]


def from_the_best(summary: dict, ways: list[str], grade: str = "learning") -> list[str]:
    """The ways from the best to the worst mean of *grade*, with the same learning rate after a growth: in every table of ways the
    best one stands first."""
    return sorted_by(table_of(summary, FULL_RATE), ways, grade)


def learning_of_the_big_network(summary: dict, datasets: list[str]) -> float:
    """Growing several times: how much lower the network that is big from the start ends than the one that never grows."""
    references = summary["references"]
    return float(np.mean([references[NEVER_GROWS]["by_dataset"][name] - references[BIG]["by_dataset"][name] for name in datasets]))


WAYS_OF_THE_ANSWER = (ONE_END_AT_ZERO, OURS, GRADMAX, GRADMAX_THEN_RANDOM, "opposite_pairs", "net2net_with_noise")  # the rule, our copies, the published ways
TITLES_OF_THE_TWO_RATES = {FULL_RATE: "The same learning rate after a growth\n(what growingnn does by default)", None: "Every way with its own best learning rate\n(chosen on two other seeds)"}


def bars_with_both_rates(summary: dict, ways: list[str], grade: str, datasets: list[str], label: str, name: str, big: float | None = None) -> None:
    """Two pictures of bars: all ways with the rate of before, and every way with its best rate. *ways* are in the order of the
    first picture. *big*: where the network that is big from the start stands, drawn as a dashed line."""
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH * 1.55, 0.42 * len(ways) + 2.0), sharey=True)
    for axis, (rate, title) in zip(axes, TITLES_OF_THE_TWO_RATES.items()):
        bars_of_the_ways(axis, table_of(summary, rate), ways, grade, datasets)
        if big is not None:
            axis.axvline(big, color=color_of(BIG), lw=2, ls=(0, (4, 2)), zorder=1)
            axis.text(big, len(ways) - 0.2, "big from the start  ", color=color_of(BIG), ha="right", va="center", fontsize=8.5)
            axis.set_xlim(axis.get_xlim()[0], max(axis.get_xlim()[1], 1.06 * big))
            axis.set_ylim(len(ways) + 0.2, -0.5)
        axis.set_title(title, fontsize=10)
    figure.supxlabel(label, fontsize=9.5)
    figure.tight_layout()
    save_chart(figure, name)


VERSIONS = {  # our way after every round that changed it, on the networks that grow several times
    OURS: "Round 1: our copies,\nas growingnn makes them today",
    OUTPUT_0: "Round 2: no copies any more,\nrandom neurons with output 0",
    INPUT_0: "Round 4: random, input 0",
    BOTH_KINDS: "Round 5: half and half",
    ONE_END_AT_ZERO: "Round 5: the rule\n\"One end at zero\"",
    OURS_ADJUSTED: "Round 8: our adjusted way",
}
REFERENCES_OF_THE_VERSIONS = (GRADMAX, GRADMAX_THEN_RANDOM)


def chart_of_the_versions(results: dict) -> None:
    """Growing several times, with the rate of before: our way after every round that changed it, next to the two kinds of GradMax."""
    summary = results["growing"][PUBLISHED_WITH_ADJUSTED]
    table, datasets = table_of(summary, FULL_RATE), datasets_of(summary)
    ways = [way for way in VERSIONS if way in table]
    figure, axis = plt.subplots(figsize=(WIDTH * 1.15, 0.62 * len(ways) + 1.6))
    bars_of_the_ways(axis, table, ways, "learning", datasets)
    axis.set_yticks(range(len(ways)), [VERSIONS[way] for way in ways])
    for row, reference in enumerate(reversed(REFERENCES_OF_THE_VERSIONS)):  # the labels stand in the empty rows below the bars, left of their lines
        value = mean_of(table, reference, "learning", datasets)
        axis.axvline(value, color=color_of(reference), lw=2, ls=(0, (4, 2)), zorder=1)
        axis.annotate(f"{label_of(reference)}: {number(value)}", (value, len(ways) - 0.05 + 0.36 * row), xytext=(-6, 0), textcoords="offset points", ha="right", va="center",
                      color=INK, fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=4)
    axis.set_ylim(len(ways) + 0.6, -0.5)
    axis.set_xlabel("how much lower the loss ends than without growing, in % of the loss\nafter the first generation (0 = the network never grows)", fontsize=9.5)
    figure.tight_layout()
    save_chart(figure, "046-our-way-round-by-round.png")


def chart_what_we_count(results: dict) -> None:
    """One example: the loss of a network with and without new neurons while both train on, with the grades marked."""
    example = results["example"]
    steps, without, ours = np.array(example["steps"]), np.array(example["without"]), np.array(example["ways"][OURS])
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH * 1.35, 3.6), gridspec_kw={"width_ratios": [1, 1.25]})
    first = steps <= 200
    for axis, shown, title in zip(axes, (first, steps >= 0), ("The first 200 steps", "The whole training after the growth")):
        axis.plot(steps[shown], without[shown], "-o", ms=3.5, lw=2, color=INK, label="without new neurons: our zero")
        axis.plot(steps[shown], ours[shown], "-o", ms=3.5, lw=2, color=color_of(OURS), label=f"with new neurons ({label_of(OURS).lower()})")
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("training steps after the neurons are added")
    axes[0].set_ylabel("validation loss in % of the loss before")
    worst = int(np.argmax(np.where(steps > 0, ours - without, -np.inf)))
    axes[0].annotate("", (steps[worst], ours[worst]), (steps[worst], without[worst]), arrowprops={"arrowstyle": "<->", "color": FORGETTING_COLOR, "lw": 2})
    axes[0].annotate(f"dip: {ours[worst] - without[worst]:.1f}%", (steps[worst], (ours[worst] + without[worst]) / 2), xytext=(8, 0), textcoords="offset points",
                     color=FORGETTING_COLOR, va="center")
    axes[0].annotate(f"jump at adding: {ours[0] - 100:+.1f}%", (0, ours[0]), xytext=(34, 14), textcoords="offset points", color=FORGETTING_COLOR,
                     arrowprops={"arrowstyle": "->", "color": FORGETTING_COLOR, "lw": 1.4})
    axes[1].annotate("", (steps[-1], ours[-1]), (steps[-1], without[-1]), arrowprops={"arrowstyle": "<->", "color": LEARNING_COLOR, "lw": 2}, annotation_clip=False)
    axes[1].annotate(f"learning:\n{without[-1] - ours[-1]:.1f}%", (steps[-1], (ours[-1] + without[-1]) / 2), xytext=(-8, 0), textcoords="offset points", color=LEARNING_COLOR,
                     ha="right", va="center")
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.15, 1.3), ncol=2)
    save_chart(figure, "046-what-we-count.png")


WAYS_OF_THE_CURVES = (OURS, OUTPUT_0, "opposite_pairs", GRADMAX, "net2net_with_noise", "net2net")  # random neurons are off every scale
LOWEST_OF_THE_CURVES = 1.5  # times the highest gain: a picture of the curves shows no more below zero than this


def chart_gain_while_training(results: dict) -> None:
    """Round 1, for every dataset: how much lower (above 0) or higher (below 0) the loss of every way is than without new neurons,
    from the first step after the growth to the last. All with the learning rate of before. The steps are on a scale that gives the
    first ones as much room as the last ones."""
    summary = results["single"]["1"]
    datasets = datasets_of(summary)
    figure, axes = plt.subplots(1, len(datasets), figsize=(WIDTH * 0.5 * len(datasets) + 1.0, 3.6), squeeze=False)
    for axis, dataset in zip(axes[0], datasets):
        curves = summary["by_rate"][FULL_RATE]["curves"][dataset]
        steps = np.array(curves["steps"])
        gains = {way: -np.array(curves["extra"][way]) for way in WAYS_OF_THE_CURVES}
        line_of_no_new_neurons(axis)
        for way, gain in gains.items():
            axis.plot(steps, gain, "-", lw=1.8, color=color_of(way), label=label_of(way))
        highest = max(gain.max() for gain in gains.values())
        lowest = min(gain.min() for gain in gains.values())
        axis.set_ylim(max(1.1 * lowest, -LOWEST_OF_THE_CURVES * highest), 1.15 * highest)
        axis.set_xscale("symlog", linthresh=1)
        axis.set_xlim(0, steps[-1])
        axis.set_xticks([0, 1, 10, 100, 1000])
        axis.set_xticks([], minor=True)
        axis.set_xticklabels(["0", "1", "10", "100", "1,000"])
        axis.set_title(DATASETS[dataset], fontsize=10.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.08), fontsize=9)
    figure.supxlabel("training steps after the neurons are added (the first steps are drawn wider)", fontsize=10)
    figure.supylabel("loss below (+) or above (−)\nno new neurons, in % of the loss before", fontsize=10)
    figure.tight_layout()
    save_chart(figure, "046-gain-while-training.png")


def lowest_of_the_curves(results: dict, dataset: str) -> float:
    """Round 1 with the rate of before: how far above the network without new neurons the loss of the worst way of the figure
    gets in this dataset, in % of the loss before."""
    curves = results["single"]["1"]["by_rate"][FULL_RATE]["curves"][dataset]
    return max(max(curves["extra"][way]) for way in WAYS_OF_THE_CURVES)


WAYS_OF_ROUND_1 = (OURS, "copies_with_a_fixed_difference", OUTPUT_0, "opposite_pairs", GRADMAX, "net2net_with_noise", "random", "net2net")


def chart_of_round_1(results: dict) -> None:
    """Round 1, one growth: learning at the end of every way, the mean of the datasets."""
    summary = results["single"]["1"]
    ways = sorted_by(table_of(summary, FULL_RATE), [way for way in WAYS_OF_ROUND_1 if way in summary["ways"]], "learning")
    bars_with_both_rates(summary, ways, "learning", datasets_of(summary), "learning at the end, in % of the loss before (0 = the same network without new neurons)",
                         "046-learning-in-round-1.png")


def relatives_of(table: dict, share: float) -> list[tuple[float, str]]:
    """The relatives with this part of the output of their parent, by their difference."""
    found = [(difference_and_share_of(way)[0], way) for way in table if is_relative(way) and difference_and_share_of(way)[1] == share]
    return sorted(found)


def chart_relatives(results: dict) -> None:
    """Round 2: learning and forgetting against the difference of a relative, one picture for every dataset, as in report 022."""
    summary = results["single"]["2"]
    table, datasets = table_of(summary, None), datasets_of(summary)
    without_output = relatives_of(table, 0.0)
    places = {difference: place for place, (difference, _) in enumerate(without_output)}
    with_output = relatives_of(table, max(difference_and_share_of(way)[1] for way in table if is_relative(way)))
    columns = min(3, len(datasets) + 1)
    rows = math.ceil((len(datasets) + 1) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(WIDTH * 0.62 * columns + 0.8, 3.1 * rows), squeeze=False)
    for axis, dataset in zip(axes.flat, datasets):
        line_of_no_new_neurons(axis)
        for way, style in ((OURS, (0, (4, 2))), (OUTPUT_0, (0, (1, 1.5)))):
            axis.axhline(of_dataset(table, way, "learning", dataset), color=color_of(way), lw=1.8, ls=style)
        axis.plot([places[difference] for difference, _ in without_output], [of_dataset(table, way, "learning", dataset) for _, way in without_output], "-o", ms=6, lw=1.6,
                  color=LEARNING_COLOR)
        axis.plot([places[difference] for difference, _ in without_output], [of_dataset(table, way, "change", dataset) for _, way in without_output], "o", ms=6, color=FORGETTING_COLOR)
        axis.plot([places[difference] for difference, _ in with_output], [of_dataset(table, way, "learning", dataset) for _, way in with_output], "--s", ms=6, lw=1.4,
                  color=LEARNING_COLOR, mfc="white")
        axis.plot([places[difference] for difference, _ in with_output], [of_dataset(table, way, "change", dataset) for _, way in with_output], "s", ms=6, color=FORGETTING_COLOR,
                  mfc="white")
        axis.set_xticks(range(len(places)), ["0" if difference == 0 else "∞" if math.isinf(difference) else f"{difference:g}" for difference in places])
        axis.set_title(DATASETS[dataset], fontsize=11)
        axis.grid(False, axis="x")
    for axis in axes.flat[len(datasets):]:
        axis.axis("off")
    share = difference_and_share_of(with_output[0][1])[1]
    handles = [plt.Line2D([], [], color=INK, lw=1.6, label="0 = no new neurons"),
               plt.Line2D([], [], marker="o", color=LEARNING_COLOR, lw=1.6, label="learning, relatives with output 0"),
               plt.Line2D([], [], marker="o", ls="", color=FORGETTING_COLOR, label="forgetting, relatives with output 0"),
               plt.Line2D([], [], marker="s", mfc="white", ls="--", color=LEARNING_COLOR, lw=1.4, label=f"learning, relatives with {100 * share:g}% of the output"),
               plt.Line2D([], [], marker="s", mfc="white", ls="", color=FORGETTING_COLOR, label=f"forgetting, relatives with {100 * share:g}% of the output"),
               plt.Line2D([], [], color=color_of(OURS), lw=1.8, ls=(0, (4, 2)), label=f"learning, {label_of(OURS).lower()}"),
               plt.Line2D([], [], color=color_of(OUTPUT_0), lw=1.8, ls=(0, (1, 1.5)), label=f"learning, {label_of(OUTPUT_0).lower()}")]
    axes.flat[len(datasets)].legend(handles=handles, loc="center", fontsize=9)
    figure.supxlabel("difference d of a relative from its parent (0: an exact twin, ∞: a random direction)", fontsize=10)
    figure.supylabel("% of the loss before", fontsize=10)
    figure.tight_layout()
    save_chart(figure, "046-learning-and-forgetting-of-relatives.png")


EXPLORATIONS = ("3", "4", "5")  # the rounds on the two tuning seeds
SHADES_OF_THE_RATES = {"1.0": "#0d3b78", "0.3": "#2a78d6", "0.1": "#9cc4f2"}


def ways_by_length(results: dict, kind: str) -> dict[float, tuple[str, str]]:
    """Times as long -> (round, way) for one kind of neuron, from the explorations. The first round that has a way counts."""
    found = {}
    for name in EXPLORATIONS:
        summary = results["single"][name]
        for way in summary["ways"] if summary else []:
            this_kind, times = kind_and_length_of(way)
            if this_kind == kind:
                found.setdefault(times, (name, way))
    return dict(sorted(found.items()))


def of_the_explorations(results: dict, place: tuple[str, str], rate: str, grade: str, datasets: list[str]) -> float | None:
    """*place*: (round, way). The mean of *datasets*; None when the round does not have all of them."""
    name, way = place
    return mean_of(table_of(results["single"][name], rate), way, grade, datasets)


def groups_of_the_explorations(results: dict) -> dict[str, list[str]]:
    """The datasets that all explorations have, by their optimizer."""
    shared = [dataset for dataset in DATASETS if all(dataset in results["single"][name]["datasets"] for name in EXPLORATIONS)]
    return {"Adam": [dataset for dataset in shared if dataset not in WITH_SGD], "SGD": [dataset for dataset in shared if dataset in WITH_SGD]}


def chart_of_the_lengths(results: dict) -> None:
    """Rounds 3 to 5: learning and dip against the length of the weights of the end that is not 0."""
    kinds = {OUTPUT_0: "Output 0: how long are the incoming weights?", INPUT_0: "Input 0: how long are the outgoing weights?"}
    groups = groups_of_the_explorations(results)
    figure, axes = plt.subplots(len(groups), len(kinds), figsize=(WIDTH * 1.4, 3.3 * len(groups)), squeeze=False)
    for row, (optimizer, datasets) in enumerate(groups.items()):
        for column, (kind, title) in enumerate(kinds.items()):
            axis, ways = axes[row, column], ways_by_length(results, kind)
            lengths = list(ways)
            line_of_no_new_neurons(axis)
            for rate, shade in SHADES_OF_THE_RATES.items():
                axis.plot(lengths, [of_the_explorations(results, ways[length], rate, "learning", datasets) for length in lengths], "-o", ms=5, lw=1.8, color=shade)
            axis.plot(lengths, [of_the_explorations(results, ways[length], FULL_RATE, "dip", datasets) for length in lengths], "--s", ms=5, lw=1.5, color=FORGETTING_COLOR,
                      mfc="white")
            highest = max(of_the_explorations(results, ways[length], rate, "learning", datasets) for length in lengths for rate in SHADES_OF_THE_RATES)
            axis.set_ylim(-0.12 * highest, 1.25 * highest)
            axis.set_xscale("log")
            axis.set_xticks(lengths, [f"{length:g}" for length in lengths])
            axis.minorticks_off()
            axis.set_title(f"{title}\n{optimizer}: {', '.join(DATASETS[dataset] for dataset in datasets)}", fontsize=9.5)
    handles = [plt.Line2D([], [], marker="o", color=shade, lw=1.8, label=f"learning, rate {float(rate):g} × the one before") for rate, shade in SHADES_OF_THE_RATES.items()]
    handles += [plt.Line2D([], [], marker="s", mfc="white", ls="--", color=FORGETTING_COLOR, lw=1.5, label="dip during the training, rate 1 ×"),
                plt.Line2D([], [], color=INK, lw=1.6, label="0 = no new neurons")]
    figure.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0 + 0.11 / len(groups)))
    figure.supxlabel("length of the weights, in lengths of the weights of an old neuron", fontsize=10)
    figure.supylabel("% of the loss before", fontsize=10)
    figure.tight_layout()
    save_chart(figure, "046-length-of-the-weights.png")


WAYS_OF_THE_LAST_ROUND = (OURS, OUTPUT_0, INPUT_0, BOTH_KINDS, GRADMAX, GRADMAX_THEN_RANDOM, "opposite_pairs", "net2net_with_noise")  # one end at zero is one of two lines


def chart_by_rate_and_dataset(results: dict) -> None:
    """Round 6: learning at the end with every learning rate after the growth, one picture for every dataset."""
    summary = results["single"]["6"]
    datasets, rates = datasets_of(summary), summary["rates"]
    ways = [way for way in WAYS_OF_THE_LAST_ROUND if way in summary["ways"]]
    columns = 3 if len(datasets) > 4 else 2
    rows = math.ceil(len(datasets) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(WIDTH * 0.56 * columns + 0.8, 3.0 * rows), squeeze=False)
    for axis, dataset in zip(axes.flat, datasets):
        line_of_no_new_neurons(axis)
        for way in ways:
            values = [of_dataset(table_of(summary, rate), way, "learning", dataset) for rate in rates]
            axis.plot(range(len(rates)), values, marker="o", ms=4.5, lw=1.8, color=color_of(way), ls=(0, (4, 2)) if way in NEEDS_DATA else "-", label=label_of(way))
        axis.set_xticks(range(len(rates)), [f"{float(rate):g} ×" for rate in rates])
        axis.set_title(DATASETS[dataset], fontsize=10.5)
        axis.grid(False, axis="x")
    for axis in axes.flat[len(datasets):]:
        axis.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0 + 0.11 / rows))
    figure.supxlabel("learning rate after the growth, in rates of the training before", fontsize=10)
    figure.supylabel("learning at the end, in % of the loss before (0 = no new neurons)", fontsize=10)
    figure.tight_layout()
    save_chart(figure, "046-learning-by-rate-and-dataset.png")


WAYS_OF_THE_HISTORY = (OURS, OUTPUT_0, INPUT_0, GRADMAX, GRADMAX_THEN_RANDOM)


def chart_growing_history(summary: dict | None, name: str, ways: tuple[str, ...] = WAYS_OF_THE_HISTORY) -> None:
    """The loss through all generations in % of the loss after the first generation, one picture for every dataset."""
    if summary is None:
        return
    chart_of_histories({dataset: summary["history"][dataset] for dataset in datasets_of(summary)}, name, ways, "validation loss in % of the loss after the first generation")


def chart_of_histories(histories: dict[str, dict], name: str, ways: tuple[str, ...], label_of_the_loss: str, other_names: dict[str, str] | None = None,
                       references: tuple[str, ...] = (NEVER_GROWS, BIG)) -> None:
    """One picture for every dataset: the loss of every way through all generations. The gray lines are the ends of the generations.
    A picture starts a little above the loss after the first generation, which all ways share. *other_names*: ways that are not
    called by their usual name in this picture. *references*: which of the two networks that do not grow are drawn."""
    other_names = other_names or {}
    datasets = list(histories)
    columns = 3 if len(datasets) > 4 else 2
    rows = math.ceil(len(datasets) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(WIDTH * 0.6 * columns + 0.6, 3.5 * rows), squeeze=False)
    for axis, dataset in zip(axes.flat, datasets):
        history = histories[dataset]
        steps, ends = np.array(history["steps"]), history["ends_of_generations"]
        for way in references:
            axis.plot(steps, history["loss"][way], lw=2, color=color_of(way), ls="-" if way == NEVER_GROWS else (0, (4, 2)), label=label_of(way))
        for way in ways:
            if way in history["loss"]:
                axis.plot(steps, history["loss"][way], lw=2.4 if way == OURS else 1.6, color=color_of(way), label=other_names.get(way, label_of(way)), zorder=4 if way == OURS else 3)
        for end in ends[:-1]:
            axis.axvline(end, color="#c8c8c8", lw=0.9, zorder=0)
        axis.set_xlim(0, ends[-1])
        axis.set_xticks([0, *ends])
        axis.grid(False, axis="x")
        lowest = min(min(history["loss"][way]) for way in (*references, *ways) if way in history["loss"])
        after_the_first_generation = history["loss"][NEVER_GROWS][history["steps"].index(ends[0])]
        axis.set_ylim(0.9 * lowest, 1.12 * after_the_first_generation)
        top = axis.secondary_xaxis("top")
        top.set_xticks([(start + end) / 2 for start, end in zip([0, *ends[:-1]], ends)], [f"{4 * 2**generation}" for generation in range(len(ends))])
        top.tick_params(length=0, labelsize=8)
        axis.set_title(f"{DATASETS[dataset]}\nneurons in every hidden layer:", fontsize=10, pad=16)
    for axis in axes.flat[len(datasets):]:
        axis.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0 + (0.06 * math.ceil(len(labels) / 4) + 0.03) / rows))
    figure.supxlabel("training steps (at a gray line all hidden layers double)", fontsize=10)
    figure.supylabel(label_of_the_loss, fontsize=10)
    figure.tight_layout()
    save_chart(figure, name)


# ---------------------------------------------------------------- the loss as it is

NET2NET = "net2net_with_noise"
# first the ways that need examples, then those that need none, then growingnn before and today
WAYS_OF_THE_PLAIN_RESULT = (GRADMAX, FIREFLY, NORTH_SELECT, NET2NET, NORTH_WEIGHT, OUTPUT_0, OLD_WAY, OURS)
OTHER_WAYS_OF_THE_PLAIN_RESULT = tuple(way for way in WAYS_OF_THE_PLAIN_RESULT if way != OURS)
ROUNDS_OF_THE_PLAIN_RESULT = ("1", PLAIN_SGD, WITH_A_NAME)  # growing rounds on the same networks: 1 and 3 trained the first ways, 7 the ways with a name
NAMES_IN_THE_PLAIN_RESULT = {OUTPUT_0: "RandomInit"}  # what Maile et al. (2022) call "Random, output 0"
COLUMNS_OF_THE_PLAIN_RESULT = (NEVER_GROWS, *WAYS_OF_THE_PLAIN_RESULT, BIG)
NETWORKS_OF_A_DATASET = 9  # three seeds for networks with 1, 2 and 4 hidden layers
SOURCES = {GRADMAX: "GradMax (Evci et al., 2022)", FIREFLY: "Firefly (Wu et al., 2020)", NORTH_SELECT: "NORTH* (Maile et al., 2022)", NET2NET: "Net2Net (Chen et al., 2015)",
           NORTH_WEIGHT: "NORTH* (Maile et al., 2022)", OUTPUT_0: "the baseline of NORTH* (Maile et al., 2022)", OLD_WAY: "growingnn until 21 December 2026",
           OURS: "growingnn today"}
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth")


def plain_label_of(way: str) -> str:
    return NAMES_IN_THE_PLAIN_RESULT.get(way, label_of(way))


def plain_name_of(way: str) -> str:
    """How a way of the plain result is called in the middle of a sentence."""
    return NAMES_IN_THE_PLAIN_RESULT.get(way, IN_A_SENTENCE[way])


def rounds_with_the_same_rate(results: dict) -> list[dict]:
    """The finished growing rounds of the plain result, each with the same learning rate after every growth."""
    return [results["growing"][name]["by_rate"][FULL_RATE] for name in ROUNDS_OF_THE_PLAIN_RESULT if results["growing"].get(name)]


def with_all_ways(found: dict, names: dict) -> dict:
    """The datasets, in the order of the report, in which every way of the plain result is there."""
    return {dataset: found[dataset] for dataset in DATASETS if dataset in found and all(way in names[dataset] for way in WAYS_OF_THE_PLAIN_RESULT)}


def side_by_side(results: dict, key: str) -> dict[str, dict]:
    """dataset -> name -> the value of *key* in the rounds of the plain result, their ways side by side. A name that two rounds
    have (our copies, the network that never grows) is taken from the first round."""
    found = {}
    for one in rounds_with_the_same_rate(results):
        for dataset, of_dataset in one[key].items():
            found[dataset] = of_dataset | found.get(dataset, {})
    return with_all_ways(found, found)


def losses_of_the_plain_result(results: dict) -> dict[str, dict[str, list[float]]]:
    """dataset -> name -> the validation loss at the end of every network, as it is."""
    return side_by_side(results, "loss_itself")


def spikes_of_the_plain_result(results: dict) -> dict[str, dict[str, dict[str, float]]]:
    """dataset -> name -> {at_adding, highest}: what the loss does at a growth, in % of the loss right before it."""
    return side_by_side(results, "spikes")


def histories_of_the_plain_result(results: dict) -> dict[str, dict]:
    """dataset -> the validation loss as it is at every record, with the lines of all rounds of the plain result."""
    found = {}
    for one in rounds_with_the_same_rate(results):
        for dataset, history in one["history_of_the_loss_itself"].items():
            earlier = found.get(dataset, history)
            found[dataset] = earlier | {"loss": history["loss"] | earlier["loss"]}
    return with_all_ways(found, {dataset: history["loss"] for dataset, history in found.items()})


def mean_loss_of(losses: dict, name: str, dataset: str | None = None) -> float:
    """The mean loss at the end of one way in one dataset, or, without a dataset, the mean of the datasets."""
    if dataset is not None:
        return float(np.mean(losses[dataset][name]))
    return float(np.mean([np.mean(of_one[name]) for of_one in losses.values()]))


def mean_spike_of(spikes: dict, name: str, kind: str, dataset: str | None = None) -> float:
    """One way in one dataset, or, without a dataset, the mean of the datasets."""
    if dataset is not None:
        return spikes[dataset][name][kind]
    return float(np.mean([of_one[name][kind] for of_one in spikes.values()]))


STYLES_OF_THE_LINES = {NEVER_GROWS: "-", BIG: (0, (4, 2)), OURS: (0, (1, 1))}
LABELS_OF_THE_LINES = {OURS: "Level of our copies"}


def panels_with_bars(values_of: dict[str | None, dict[str, float]], names: tuple[str, ...], digits: int, label: str, file: str,
                     lines: dict[str | None, dict[str, float]] | None = None) -> None:
    """One picture for every dataset and one for the mean of the datasets (the key None): a bar for every name, with its number
    above it, the lowest of the ways bold. *lines*: values that are drawn as lines across a picture."""
    panels, columns = list(values_of), 4
    rows = math.ceil(len(panels) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(WIDTH * 1.75, 3.4 * rows), squeeze=False)
    for axis, dataset in zip(axes.flat, panels):
        values = values_of[dataset]
        highest = max([*values.values(), *(lines[dataset].values() if lines else ())])
        lowest = min(values[name] for name in names if name in WAYS_OF_THE_PLAIN_RESULT)
        for name, value in (lines[dataset] if lines else {}).items():
            axis.axhline(value, color=color_of(name), lw=1.8, ls=STYLES_OF_THE_LINES[name], label=LABELS_OF_THE_LINES.get(name, plain_label_of(name)), zorder=4 if name == OURS else 2)
        for place, name in enumerate(names):
            axis.bar(place, values[name], width=0.78, color=color_of(name), hatch="////" if name in NEEDS_DATA else None, edgecolor="white", linewidth=0,
                     label=plain_label_of(name), zorder=3)
            axis.text(place, values[name] + 0.015 * highest, f"{values[name]:.{digits}f}", ha="center", va="bottom", rotation=90, fontsize=7.5, color=INK,
                      fontweight="bold" if values[name] == lowest else "normal", bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6}, zorder=5)
        axis.set_xticks([])
        axis.set_ylim(0, 1.22 * highest)
        axis.grid(False, axis="x")
        axis.set_title(DATASETS[dataset] if dataset else "Mean of the datasets", fontsize=10, fontweight="normal" if dataset else "bold")
    for axis in axes.flat[len(panels):]:
        axis.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0 + 0.2 / rows))
    figure.supylabel(label, fontsize=10)
    figure.tight_layout()
    save_chart(figure, file)


def best_first(names: tuple[str, ...], mean_of_a_name: dict[str, float]) -> list[str]:
    """*names* from the lowest mean to the highest: in every table and picture of the plain result the best stands first."""
    return sorted(names, key=mean_of_a_name.get)


def by_their_loss(losses: dict, names: tuple[str, ...] = WAYS_OF_THE_PLAIN_RESULT) -> list[str]:
    """*names* from the lowest to the highest loss at the end, the mean of the datasets."""
    return best_first(names, {name: mean_loss_of(losses, name) for name in names})


def by_their_spike(spikes: dict, names: tuple[str, ...] = WAYS_OF_THE_PLAIN_RESULT) -> list[str]:
    """*names* from the lowest to the highest spike, the mean of the datasets."""
    return best_first(names, {name: mean_spike_of(spikes, name, "highest") for name in names})


def chart_of_the_loss_at_the_end(results: dict) -> None:
    """One picture for every dataset and one for the mean of the datasets: the validation loss at the end of every way, as it is."""
    losses = losses_of_the_plain_result(results)
    values = {dataset: {way: mean_loss_of(losses, way, dataset) for way in WAYS_OF_THE_PLAIN_RESULT} for dataset in [*losses, None]}
    lines = {dataset: {name: mean_loss_of(losses, name, dataset) for name in (NEVER_GROWS, BIG, OURS)} for dataset in [*losses, None]}
    panels_with_bars(values, tuple(by_their_loss(losses)), 3, "validation loss at the end (lower is better)", "046-the-loss-at-the-end.png", lines)


# the old way rises so far right when it adds neurons that every other line and bar would be flat next to it: it is in the tables and in
# the text, not in the pictures of the loss while growing and of the spikes
DRAWN_WHILE_GROWING = tuple(way for way in WAYS_OF_THE_PLAIN_RESULT if way != OLD_WAY)


def chart_of_the_loss_while_growing(results: dict) -> None:
    chart_of_histories(histories_of_the_plain_result(results), "046-the-loss-while-growing.png", DRAWN_WHILE_GROWING, "validation loss", NAMES_IN_THE_PLAIN_RESULT, (BIG,))


LINES_OF_THE_SPIKES = (NEVER_GROWS, *WAYS_OF_THE_PLAIN_RESULT)


def chart_of_the_spikes(results: dict) -> None:
    """One picture for every dataset and one for the mean of the datasets: how high the loss goes in the first steps after a growth."""
    spikes = spikes_of_the_plain_result(results)
    values = {dataset: {name: mean_spike_of(spikes, name, "highest", dataset) for name in DRAWN_WHILE_GROWING} for dataset in [*spikes, None]}
    panels_with_bars(values, tuple(by_their_spike(spikes, DRAWN_WHILE_GROWING)), 0, "highest loss in the first 100 steps after a growth,\nin % above the loss right before it (0 = no spike)",
                     "046-the-spikes-after-a-growth.png")


NEMENYI_AT_5_PERCENT = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}  # q of Demsar (2006), by the number of ways
FRIEDMAN_AT_5_PERCENT = {8: 14.067}  # by the number of ways: the chi-square limit with one degree of freedom less


def ranks_in_every_row(values: np.ndarray) -> np.ndarray:
    """1 for the lowest value of a row, up to the number of columns for the highest. Equal values share the mean of their ranks."""
    lower = (values[:, None, :] < values[:, :, None]).sum(2)
    equal = (values[:, None, :] == values[:, :, None]).sum(2)
    return 1 + lower + (equal - 1) / 2


def ranks_in_every_network(losses: dict) -> np.ndarray:
    """(networks, ways): the rank of every way of the plain result in every network, 1 for the lowest loss at the end."""
    return ranks_in_every_row(np.concatenate([np.array([losses[dataset][way] for way in WAYS_OF_THE_PLAIN_RESULT]).T for dataset in losses]))


def ranks_in_every_dataset(losses: dict) -> np.ndarray:
    """(datasets, ways): the rank of every way in every dataset by its mean loss at the end."""
    return ranks_in_every_row(np.array([[mean_loss_of(losses, way, dataset) for way in WAYS_OF_THE_PLAIN_RESULT] for dataset in losses]))


def ranks_of_the_spikes_in_every_network(spikes: dict) -> np.ndarray:
    """(networks, ways): the rank of every way in every network by its spike after a growth, the mean of the growths of the
    network; 1 for the lowest spike."""
    return ranks_in_every_row(np.concatenate([np.array([spikes[dataset][way]["highest_of_networks"] for way in WAYS_OF_THE_PLAIN_RESULT]).T for dataset in spikes]))


def ranks_of_the_spikes_in_every_dataset(spikes: dict) -> np.ndarray:
    """(datasets, ways): the rank of every way in every dataset by its mean spike."""
    return ranks_in_every_row(np.array([[mean_spike_of(spikes, way, "highest", dataset) for way in WAYS_OF_THE_PLAIN_RESULT] for dataset in spikes]))


def critical_difference(ranks: np.ndarray) -> float:
    """How far the mean ranks of two ways must be apart to count as different: the Nemenyi test at 5% (Demsar, 2006)."""
    blocks, ways = ranks.shape
    return NEMENYI_AT_5_PERCENT[ways] * math.sqrt(ways * (ways + 1) / (6 * blocks))


def friedman_statistic(ranks: np.ndarray) -> float:
    """The chi-square of the Friedman test: are the mean ranks of the ways further apart than chance would make them?"""
    blocks, ways = ranks.shape
    return 12 * blocks / (ways * (ways + 1)) * (float((ranks.mean(0) ** 2).sum()) - ways * (ways + 1) ** 2 / 4)


def mean_ranks_of(ranks: np.ndarray) -> dict[str, float]:
    return dict(zip(WAYS_OF_THE_PLAIN_RESULT, ranks.mean(0).tolist()))


def groups_within(sorted_ranks: list[float], distance: float) -> list[tuple[int, int]]:
    """The runs of neighbours, in the order of their ranks, whose first and last are no further apart than *distance*. A run that
    lies inside another one is left out."""
    groups, last = [], -1
    for first in range(len(sorted_ranks)):
        end = max(place for place in range(first, len(sorted_ranks)) if sorted_ranks[place] - sorted_ranks[first] <= distance)
        if end > first and end > last:
            groups.append((first, end))
            last = end
    return groups


def diagram_of_the_ranks(axis, ranks: np.ndarray, title: str) -> None:
    """A critical difference diagram: every way at its mean rank on one line, the best on the left. A thick bar joins ways whose
    mean ranks are closer than the critical difference."""
    of_ways, distance = mean_ranks_of(ranks), critical_difference(ranks)
    order = sorted(of_ways, key=of_ways.get)
    ways, half = len(order), math.ceil(len(order) / 2)
    axis.plot([1, ways], [0, 0], color=INK, lw=1.4)
    for tick in range(1, ways + 1):
        axis.plot([tick, tick], [0, 0.07], color=INK, lw=1.2)
        axis.text(tick, 0.12, str(tick), ha="center", va="bottom", fontsize=9, color=INK)
    for level, (first, last) in enumerate(groups_within([of_ways[way] for way in order], distance)):
        axis.plot([of_ways[order[first]] - 0.05, of_ways[order[last]] + 0.05], [-0.22 - 0.16 * level] * 2, color=INK, lw=4, solid_capstyle="butt", zorder=4)
    sides = [(order[:half], 1 - 0.35, "right"), (order[half:][::-1], ways + 0.35, "left")]  # the best on the left from the top down, the worst on the right
    for names, edge, alignment in sides:
        for level, way in enumerate(names):
            height = -1.0 - 0.42 * level
            axis.plot([of_ways[way], of_ways[way], edge], [0, height, height], color=color_of(way), lw=1.6 if way != OURS else 2.6)
            axis.text(edge + (-0.08 if alignment == "right" else 0.08), height, f"{plain_label_of(way)} ({of_ways[way]:.2f})", ha=alignment, va="center", fontsize=9.5,
                      color=INK, fontweight="bold" if way == OURS else "normal")
    axis.plot([1, 1 + distance], [0.62, 0.62], color=INK, lw=2)
    for end in (1, 1 + distance):
        axis.plot([end, end], [0.55, 0.69], color=INK, lw=2)
    axis.text(1 + distance + 0.12, 0.62, f"critical difference: {distance:.2f}", ha="left", va="center", fontsize=9, color=INK)
    axis.set_title(title, fontsize=10, loc="left")
    axis.set_xlim(1 - 3.4, ways + 3.4)
    axis.set_ylim(-1.0 - 0.42 * half, 1.0)
    axis.axis("off")


def two_diagrams_of_the_ranks(of_networks: np.ndarray, of_datasets: np.ndarray, what_is_first: tuple[str, str], file: str) -> None:
    """Two critical difference diagrams, one above the other: the ways ranked in every network, and ranked in every dataset.
    *what_is_first*: what the rank 1 means in a network and in a dataset."""
    figure, axes = plt.subplots(2, 1, figsize=(WIDTH * 1.45, 6.4))
    diagram_of_the_ranks(axes[0], of_networks, f"Mean rank over the {len(of_networks)} networks (1 = {what_is_first[0]})")
    diagram_of_the_ranks(axes[1], of_datasets, f"Mean rank over the {len(of_datasets)} datasets (1 = {what_is_first[1]})")
    figure.tight_layout()
    save_chart(figure, file)


def chart_of_the_critical_difference(results: dict) -> None:
    """The critical difference diagrams of the loss at the end."""
    losses = losses_of_the_plain_result(results)
    two_diagrams_of_the_ranks(ranks_in_every_network(losses), ranks_in_every_dataset(losses),
                              ("the lowest loss at the end of a network", "the lowest mean loss in a dataset"), "046-critical-difference.png")


def chart_of_the_critical_difference_of_the_spikes(results: dict) -> None:
    """The critical difference diagrams of the spikes after a growth, with all ways: a rank has no scale that one way could flatten."""
    spikes = spikes_of_the_plain_result(results)
    two_diagrams_of_the_ranks(ranks_of_the_spikes_in_every_network(spikes), ranks_of_the_spikes_in_every_dataset(spikes),
                              ("the lowest spike of a network", "the lowest mean spike in a dataset"), "046-critical-difference-of-the-spikes.png")


def apart_from_our_copies(ranks: np.ndarray) -> tuple[list[str], list[str], list[str]]:
    """The ways whose mean rank is better than that of our copies by more than the critical difference, those within it, and those
    that are worse by more than it; each from the best rank to the worst."""
    of_ways, distance = mean_ranks_of(ranks), critical_difference(ranks)
    others = sorted(OTHER_WAYS_OF_THE_PLAIN_RESULT, key=of_ways.get)
    return ([way for way in others if of_ways[OURS] - of_ways[way] > distance], [way for way in others if abs(of_ways[OURS] - of_ways[way]) <= distance],
            [way for way in others if of_ways[way] - of_ways[OURS] > distance])


def pairs_that_are_apart(ranks: np.ndarray) -> list[str]:
    """ "A ahead of B" for every two ways whose mean ranks are further apart than the critical difference."""
    of_ways, distance = mean_ranks_of(ranks), critical_difference(ranks)
    order = sorted(of_ways, key=of_ways.get)
    return [f"{plain_name_of(better)} ahead of {plain_name_of(worse)}" for place, better in enumerate(order) for worse in order[place + 1:] if of_ways[worse] - of_ways[better] > distance]


def facts_of_two_rank_tables(of_networks: np.ndarray, of_datasets: np.ndarray, name: str) -> dict[str, str]:
    """What the text says about two critical difference diagrams; every fact starts with *name*."""
    ahead, level, behind = apart_from_our_copies(of_networks)
    ahead_by_dataset, level_by_dataset, behind_by_dataset = apart_from_our_copies(of_datasets)
    order = sorted(mean_ranks_of(of_networks), key=mean_ranks_of(of_networks).get)
    return {
        f"{name}_of_networks": f"{critical_difference(of_networks):.2f}", f"{name}_of_datasets": f"{critical_difference(of_datasets):.2f}",
        f"{name}_rank_of_ours": f"{mean_ranks_of(of_networks)[OURS]:.2f}", f"{name}_rank_of_ours_by_dataset": f"{mean_ranks_of(of_datasets)[OURS]:.2f}",
        f"{name}_ahead_of_ours": in_a_list([plain_name_of(way) for way in ahead]), f"{name}_level_with_ours": in_a_list([plain_name_of(way) for way in level]),
        f"{name}_behind_ours": in_a_list([plain_name_of(way) for way in behind]),
        f"{name}_ahead_of_ours_by_dataset": in_a_list([plain_name_of(way) for way in ahead_by_dataset]),
        f"{name}_behind_ours_by_dataset": in_a_list([plain_name_of(way) for way in behind_by_dataset]),
        f"{name}_pairs_by_dataset": in_a_list(pairs_that_are_apart(of_datasets)),
        f"{name}_order": ", ".join(f"{plain_name_of(way)} {mean_ranks_of(of_networks)[way]:.2f}" for way in order),
        f"{name}_friedman_of_networks": f"{friedman_statistic(of_networks):.0f}", f"{name}_friedman_of_datasets": f"{friedman_statistic(of_datasets):.0f}",
    }


def facts_of_the_critical_difference(losses: dict) -> dict[str, str]:
    found = facts_of_two_rank_tables(ranks_in_every_network(losses), ranks_in_every_dataset(losses), "cd")
    unused = ("cd_ahead_of_ours_by_dataset", "cd_behind_ours_by_dataset", "cd_order")  # over the datasets no way is apart from our copies, which a check holds
    return {name: value for name, value in found.items() if name not in unused} | {"cd_friedman_limit": f"{FRIEDMAN_AT_5_PERCENT[len(WAYS_OF_THE_PLAIN_RESULT)]:.1f}"}


def table_of_the_loss_itself(losses: dict) -> str:
    """One row for every dataset and one for the mean of the datasets: the validation loss at the end. Bold: the lowest of the ways."""
    columns = by_their_loss(losses, COLUMNS_OF_THE_PLAIN_RESULT)
    lines = ["| Dataset | " + " | ".join(plain_label_of(name) for name in columns) + " |", "| --- |" + " ---: |" * len(columns)]
    for dataset in [*losses, None]:
        values = {name: mean_loss_of(losses, name, dataset) for name in columns}
        lowest = min(WAYS_OF_THE_PLAIN_RESULT, key=values.get)
        cells = [f"**{values[name]:.3f}**" if name == lowest else f"{values[name]:.3f}" for name in columns]
        lines.append(f"| {DATASETS[dataset] if dataset else '**Mean of the datasets**'} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_of_the_spikes(spikes: dict) -> str:
    """One row for every dataset and one for the mean: the highest loss in the first steps after a growth. Last row: the rise at the
    moment of adding. Bold: the lowest of the ways."""
    columns = by_their_spike(spikes, LINES_OF_THE_SPIKES)
    lines = ["| Dataset | " + " | ".join(plain_label_of(name) for name in columns) + " |", "| --- |" + " ---: |" * len(columns)]
    for dataset in [*spikes, None]:
        values = {name: mean_spike_of(spikes, name, "highest", dataset) for name in columns}
        lowest = min(WAYS_OF_THE_PLAIN_RESULT, key=values.get)
        cells = [f"**{values[name]:.1f}**" if name == lowest else f"{values[name]:.1f}" for name in columns]
        lines.append(f"| {DATASETS[dataset] if dataset else '**Mean of the datasets**'} | " + " | ".join(cells) + " |")
    lines.append("| *Right when the neurons are added, mean of the datasets* | " + " | ".join(signed(mean_spike_of(spikes, name, "at_adding"), 1) for name in columns) + " |")
    return "\n".join(lines)


def datasets_where_lower(losses: dict, way: str, other: str) -> list[str]:
    """The datasets in which the mean loss at the end of *way* is lower than that of *other*."""
    return [dataset for dataset in losses if mean_loss_of(losses, way, dataset) < mean_loss_of(losses, other, dataset)]


def leads_over_our_copies(results: dict, way: str) -> dict[str, list[float]]:
    """dataset -> how much lower *way* ends than our copies of the same round, with the range of 95% of it."""
    found = {}
    for one in rounds_with_the_same_rate(results):
        if way in one["against_ours"]:
            found = one["against_ours"][way]["end"]["lead_by_dataset"] | found
    return found


def datasets_where_clearly_lower(results: dict, losses: dict, way: str, other: str) -> list[str]:
    """The datasets of the plain result in which *way* ends clearly lower than *other*: the whole range of 95% of the difference
    between their networks is on that side. One of the two is our copies, which the summaries compare every way with."""
    assert OURS in (way, other)
    leads = leads_over_our_copies(results, other if way == OURS else way)
    return [dataset for dataset in losses if (leads[dataset][2] < 0 if way == OURS else leads[dataset][1] > 0)]


def in_how_many(datasets: list[str], total: int) -> str:
    """ "all seven datasets" or "six of the seven datasets"."""
    return f"all {COUNTS[total]} datasets" if len(datasets) == total else f"{count_of(datasets)} of the {COUNTS[total]} datasets"


def below_in_percent(losses: dict, way: str, other: str) -> float:
    """How many % the loss at the end of *way* is below that of *other*, the mean of the datasets."""
    return float(np.mean([100 * (1 - mean_loss_of(losses, way, dataset) / mean_loss_of(losses, other, dataset)) for dataset in losses]))


def table_of_our_copies_against(results: dict, losses: dict) -> str:
    """One row for every other way: where our copies end lower and higher than it, and by how much on average."""
    lines = ["| Our copies against | Needs examples | Its loss at the end | Our copies end lower in | Clearly lower in | Clearly higher in | Loss of our copies, in % of its loss |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for way in by_their_loss(losses, OTHER_WAYS_OF_THE_PLAIN_RESULT):
        lower, total = datasets_where_lower(losses, OURS, way), len(losses)
        lines.append(f"| {plain_label_of(way)} | {'**yes**' if way in NEEDS_DATA else 'no'} | {mean_loss_of(losses, way):.3f} | {len(lower)} of {total} | "
                     f"{len(datasets_where_clearly_lower(results, losses, OURS, way))} | {len(datasets_where_clearly_lower(results, losses, way, OURS))} | "
                     f"{signed(-below_in_percent(losses, OURS, way), 0)}% |")
    return "\n".join(lines)


def table_of_the_essence(losses: dict, spikes: dict) -> str:
    """One row for every way of the plain result: where it comes from, what it needs, and its three numbers."""
    lines = ["| Way | Where it comes from | Needs examples | Loss at the end | Loss right when the neurons are added | Highest loss in the first 100 steps after a growth |",
             "| --- | --- | --- | ---: | ---: | ---: |"]
    lowest = {"end": min(WAYS_OF_THE_PLAIN_RESULT, key={way: mean_loss_of(losses, way) for way in WAYS_OF_THE_PLAIN_RESULT}.get),
              "highest": min(WAYS_OF_THE_PLAIN_RESULT, key={way: mean_spike_of(spikes, way, "highest") for way in WAYS_OF_THE_PLAIN_RESULT}.get)}
    for way in by_their_loss(losses):
        end, spike = f"{mean_loss_of(losses, way):.3f}", f"+{mean_spike_of(spikes, way, 'highest'):.0f}%"
        lines.append(f"| {'**Our copies**' if way == OURS else plain_label_of(way)} | {SOURCES[way]} | {'**yes**' if way in NEEDS_DATA else 'no'} | "
                     f"{f'**{end}**' if way == lowest['end'] else end} | {signed(mean_spike_of(spikes, way, 'at_adding'), 1)}% | {f'**{spike}**' if way == lowest['highest'] else spike} |")
    return "\n".join(lines)


def names_of(datasets: list[str]) -> str:
    return ", ".join(DATASETS[dataset] for dataset in datasets) if datasets else "none"


def in_a_list(names: list[str]) -> str:
    """ "A", "A and B" or "A, B and C"."""
    return "none" if not names else names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def our_copies_against_in_words(results: dict, losses: dict, other: str) -> str:
    """ "lower in all seven datasets, clearly in six, 15% lower on average", or the same with "higher" where the other way leads."""
    total, lower = len(losses), datasets_where_lower(losses, OURS, other)
    percent = below_in_percent(losses, OURS, other)
    mostly_lower = 2 * len(lower) >= total
    on_average = f"{'' if mostly_lower == (percent > 0) else 'but '}{abs(percent):.0f}% {'lower' if percent > 0 else 'higher'} on average"
    if mostly_lower:
        return f"lower in {in_how_many(lower, total)}, clearly in {count_of(datasets_where_clearly_lower(results, losses, OURS, other))}, {on_average}"
    higher = [dataset for dataset in losses if dataset not in lower]
    return f"higher in {in_how_many(higher, total)}, clearly in {count_of(datasets_where_clearly_lower(results, losses, other, OURS))}, {on_average}"


def facts_of_the_plain_result(results: dict) -> dict[str, str]:
    losses = losses_of_the_plain_result(results)
    total, order = len(losses), by_their_loss(losses)
    accuracy = table_of(growing_of_round_8(results), FULL_RATE)
    ahead, behind = order[:order.index(OURS)], order[order.index(OURS) + 1:]
    main = side_by_side(results, "loss_itself")
    return {
        "plain_table": table_of_the_loss_itself(losses), "plain_against_table": table_of_our_copies_against(results, losses),
        "plain_datasets": COUNTS[total], "plain_networks": str(total * NETWORKS_OF_A_DATASET), "plain_ways": COUNTS[len(WAYS_OF_THE_PLAIN_RESULT)],
        "plain_place_of_ours": ORDINALS[order.index(OURS)],
        "plain_ahead_of_ours": in_a_list([plain_name_of(way) for way in ahead]), "plain_behind_ours": in_a_list([plain_name_of(way) for way in behind]),
        "plain_order": ", ".join(f"{plain_name_of(way)} {mean_loss_of(losses, way):.3f}" for way in order),
        "plain_against_gradmax": our_copies_against_in_words(results, losses, GRADMAX), "plain_against_firefly": our_copies_against_in_words(results, losses, FIREFLY),
        "plain_against_north_select": our_copies_against_in_words(results, losses, NORTH_SELECT), "plain_against_north_weight": our_copies_against_in_words(results, losses, NORTH_WEIGHT),
        "plain_against_net2net": our_copies_against_in_words(results, losses, NET2NET), "plain_against_random_init": our_copies_against_in_words(results, losses, OUTPUT_0),
        "plain_against_the_old_way": our_copies_against_in_words(results, losses, OLD_WAY),
        "plain_old_way_of_main": f"{float(np.mean([np.mean(main[dataset][OLD_WAY_OF_MAIN]) for dataset in losses])):.3f}", "plain_never_grows": f"{mean_loss_of(losses, NEVER_GROWS):.3f}",
        **facts_of_the_worst_network_of_firefly(losses), **facts_of_the_critical_difference(losses),
        "round8_accuracy_of_output_0_over_ours": number(mean_of(accuracy, OUTPUT_0, "accuracy") - mean_of(accuracy, OURS, "accuracy"), 1),
    } | facts_of_the_spikes(results, losses)


FIREFLY_WITH_ONE_BAD_NETWORK = "mnist_plain_sgd"


def facts_of_the_worst_network_of_firefly(losses: dict) -> dict[str, str]:
    """On MNIST with plain SGD one network of Firefly ends far above its others: its loss, and the mean of the others."""
    ends = sorted(losses[FIREFLY_WITH_ONE_BAD_NETWORK][FIREFLY])
    return {"plain_firefly_worst_network": f"{ends[-1]:.2f}", "plain_firefly_without_it": f"{float(np.mean(ends[:-1])):.3f}",
            "plain_firefly_with_it": f"{float(np.mean(ends)):.3f}"}


KEEPS_THE_ANSWERS = 0.05  # % of the loss: a smaller change right at adding is no change


def facts_of_the_spikes(results: dict, losses: dict) -> dict[str, str]:
    spikes = spikes_of_the_plain_result(results)
    order = by_their_spike(spikes)
    at_adding = {way: mean_spike_of(spikes, way, "at_adding") for way in WAYS_OF_THE_PLAIN_RESULT}
    of_networks = ranks_of_the_spikes_in_every_network(spikes)
    places = {"loss": by_their_loss(losses).index(OLD_WAY), "spike": by_their_spike(spikes).index(OLD_WAY)}
    old_way_lower = int(sum(sum(1 for old, ours in zip(losses[dataset][OLD_WAY], losses[dataset][OURS]) if old < ours) for dataset in losses))
    return facts_of_two_rank_tables(of_networks, ranks_of_the_spikes_in_every_dataset(spikes), "cd_spike") | {
        "old_way_place_by_loss": ORDINALS[places["loss"]], "old_way_place_by_spike": ORDINALS[places["spike"]],
        "old_way_forgets_times": f"{at_adding[OLD_WAY] / at_adding[OURS]:.0f}",
        "plain_three_best": in_a_list([f"{plain_name_of(way)} {mean_loss_of(losses, way):.3f}" for way in by_their_loss(losses)[:3]]),
        "old_way_lower_than_ours_in_networks": str(old_way_lower),
        "spikes_table": table_of_the_spikes(spikes), "essence_table": table_of_the_essence(losses, spikes),
        "spike_order": ", ".join(f"{plain_name_of(way)} {mean_spike_of(spikes, way, 'highest'):.0f}%" for way in order),
        "spike_lowest": plain_name_of(order[0]), "spike_highest": plain_name_of(order[-1]), "spike_place_of_ours": ORDINALS[order.index(OURS)],
        "spike_of_ours": number(mean_spike_of(spikes, OURS, "highest"), 0), "spike_of_never_grows": number(mean_spike_of(spikes, NEVER_GROWS, "highest"), 0),
        "spike_of_the_old_way": number(mean_spike_of(spikes, OLD_WAY, "highest"), 0),
        "spike_keep_the_answers": in_a_list([plain_name_of(way) for way in WAYS_OF_THE_PLAIN_RESULT if abs(at_adding[way]) < KEEPS_THE_ANSWERS]),
        "spike_change_the_answers": in_a_list([f"{plain_name_of(way)} ({signed(at_adding[way], 1)}%)" for way in WAYS_OF_THE_PLAIN_RESULT if abs(at_adding[way]) >= KEEPS_THE_ANSWERS]),
    }


def check_the_plain_result(results: dict) -> None:
    """What the top of the report says about the ways with a name: every dataset has its nine networks for every way, no training
    of these ways failed, and our copies of the round with the new ways end as those of the rounds before."""
    losses = losses_of_the_plain_result(results)
    assert len(losses) == 7, f"the plain result has {len(losses)} datasets"
    for dataset, of_dataset in losses.items():
        assert all(len(of_dataset[name]) == NETWORKS_OF_A_DATASET for name in COLUMNS_OF_THE_PLAIN_RESULT), dataset
    for name in ROUNDS_OF_THE_PLAIN_RESULT:
        failed = results["growing"][name]["not_a_number"]
        assert not any(failed.get(way, {}).get(FULL_RATE) for way in WAYS_OF_THE_PLAIN_RESULT), "a training of the plain result failed"
    again = with_the_same_rate(results, WITH_A_NAME)["loss_itself"]
    for dataset in losses:
        assert abs(np.mean(again[dataset][OURS]) / mean_loss_of(losses, OURS, dataset) - 1) < 0.03, f"our copies of round 7 end elsewhere in {dataset}"
    assert verdict_of(growing_of_round_8(results), FULL_RATE, OURS, OUTPUT_0, "accuracy") == "better", "output 0 is not better than our copies on accuracy"
    # sentences of the text that are not filled in from the numbers
    spikes, main = spikes_of_the_plain_result(results), side_by_side(results, "loss_itself")
    of_main = float(np.mean([np.mean(main[dataset][OLD_WAY_OF_MAIN]) for dataset in losses]))
    assert 0.9 * mean_loss_of(losses, NEVER_GROWS) < of_main < mean_loss_of(losses, NEVER_GROWS), "the quasi-identity without a difference does not end near the network that never grows"
    assert by_their_spike(spikes)[-1] == OLD_WAY and mean_loss_of(losses, OLD_WAY) < mean_loss_of(losses, OURS), "the old way: the highest spike and a lower loss than our copies"
    assert mean_spike_of(spikes, OLD_WAY, "at_adding") > 50 * mean_spike_of(spikes, OURS, "at_adding") > 0, "the old way does not change the loss far more than our copies when it adds"
    ends = sorted(losses[FIREFLY_WITH_ONE_BAD_NETWORK][FIREFLY])
    assert ends[-1] > 3 * ends[-2], "no network of Firefly ends far above its others on MNIST with plain SGD"
    assert len(datasets_where_lower(losses, OLD_WAY, OURS)) > len(losses) / 2, "the old way does not end lower than our copies in most datasets"
    # the ranks are taken network by network, so the networks of the rounds must stand in the same order: our copies of both rounds agree one by one
    for dataset in losses:
        assert np.allclose(again[dataset][OURS], losses[dataset][OURS], rtol=0.02), f"the networks of the rounds are not in the same order in {dataset}"
    limit = FRIEDMAN_AT_5_PERCENT[len(WAYS_OF_THE_PLAIN_RESULT)]
    assert friedman_statistic(ranks_in_every_network(losses)) > limit and friedman_statistic(ranks_in_every_dataset(losses)) > limit, "the Friedman test finds no difference"
    assert not any(apart_from_our_copies(ranks_in_every_dataset(losses))[place] for place in (0, 2)), "over the datasets our copies are apart from a way"
    of_spikes = (ranks_of_the_spikes_in_every_network(spikes), ranks_of_the_spikes_in_every_dataset(spikes))
    assert all(friedman_statistic(ranks) > limit for ranks in of_spikes), "the Friedman test finds no difference between the spikes"
    assert sum(len(of_dataset[OURS]["highest_of_networks"]) for of_dataset in spikes.values()) == len(losses) * NETWORKS_OF_A_DATASET, "the spikes of the networks"
    assert by_their_spike(spikes)[-1] == OLD_WAY and by_their_loss(losses).index(OLD_WAY) < len(WAYS_OF_THE_PLAIN_RESULT) / 2, "the old way: last by the spike, in the better half by the loss"
    # the recommendation: the three best ways have outgoing weights of 0 and are not told apart; NORTH-Weight has the lowest spikes
    best = by_their_loss(losses)[:3]
    assert set(best) == {NORTH_SELECT, OUTPUT_0, NORTH_WEIGHT}, f"the three lowest losses are those of {best}"
    for ranks in (ranks_in_every_network(losses), ranks_in_every_dataset(losses)):
        of_ways = mean_ranks_of(ranks)
        assert max(of_ways[way] for way in best) - min(of_ways[way] for way in best) <= critical_difference(ranks), "the three best ways are told apart by their ranks"
    assert by_their_spike(spikes)[0] == NORTH_WEIGHT, "NORTH-Weight does not have the lowest mean spike"
    assert min(mean_ranks_of(of_spikes[0]), key=mean_ranks_of(of_spikes[0]).get) == NORTH_WEIGHT, "NORTH-Weight does not have the lowest rank of the spikes"


def with_the_same_rate(results: dict, name: str) -> dict:
    """One growing round with the same learning rate after every growth."""
    return results["growing"][name]["by_rate"][FULL_RATE]


# ---------------------------------------------------------------- tables of the text

def place_among(mean: float, means: list[float | None]) -> int:
    """Where a reference with *mean* stands among ways that are ordered from the highest mean to the lowest: before the first way
    with a lower mean, or after all of them."""
    lower = [place for place, of_way in enumerate(means) if of_way is not None and of_way < mean]
    return lower[0] if lower else len(means)


def table_by_dataset(table: dict, datasets: list[str], ways: list[str], grade: str, digits: int = 2, references: dict | None = None) -> str:
    """One row for every way, one column for every dataset and the mean of these datasets. *references*: more rows, name -> the values
    by dataset; each stands where its mean puts it among the ways, which come from the highest mean to the lowest."""
    rows = []  # the mean of a row, and the row
    for way in ways:
        cells = " | ".join(number(of_dataset(table, way, grade, name), digits) for name in datasets)
        rows.append((mean_of(table, way, grade, datasets), f"| {label_of(way)} | {cells} | **{number(mean_of(table, way, grade, datasets), digits)}** |"))
    for name, values in (references or {}).items():
        cells, mean = " | ".join(number(values[dataset], digits) for dataset in datasets), float(np.mean([values[dataset] for dataset in datasets]))
        rows.insert(place_among(mean, [of_row for of_row, _ in rows]), (mean, f"| *{label_of(name)}* | {cells} | **{number(mean, digits)}** |"))
    return "\n".join([f"| Way | {' | '.join(DATASETS[name] for name in datasets)} | **Mean** |", "| --- |" + " ---: |" * (len(datasets) + 1), *(row for _, row in rows)])


def table_by_rate(summary: dict, ways: list[str], datasets: list[str], grade: str = "learning", digits: int = 1) -> str:
    """One row for every way; for every dataset one cell with the three rates, the highest rate first."""
    rates = summary["rates"]
    lines = [f"| Way | {' | '.join(DATASETS[name] for name in datasets)} |", "| --- |" + " --- |" * len(datasets)]
    for way in ways:
        cells = [" / ".join(number(of_dataset(table_of(summary, rate), way, grade, dataset), digits) for rate in rates) for dataset in datasets]
        lines.append(f"| {label_of(way)} | {' | '.join(cells)} |")
    return "\n".join(lines)


def table_of_grades(table: dict, ways: list[str], grades: dict[str, tuple[str, int]], datasets: list[str] | None = None) -> str:
    """One row for every way, one column for every grade of *grades* (its title and its digits)."""
    lines = [f"| Way | {' | '.join(title for title, _ in grades.values())} |", "| --- |" + " ---: |" * len(grades)]
    for way in ways:
        lines.append(f"| {label_of(way)} | {' | '.join(number(mean_of(table, way, grade, datasets), digits) for grade, (_, digits) in grades.items())} |")
    return "\n".join(lines)


VERDICTS = {"better": "**better**", "worse": "worse", "no": "="}
COUNTS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def verdict_of(summary: dict, rate: str | None, reference: str, way: str, grade: str) -> str:
    """better, worse or no (no clear difference): the way against the reference by the rule that was fixed before the run."""
    return comparisons_of(summary, rate, reference)[way][grade]["verdict"].split()[0]


def table_of_verdicts(summary: dict, ways: list[str], references: list[str], grade: str, rates: dict[str | None, str]) -> str:
    """One row for every way; for every reference one column for every rate of *rates* (the rate and its title)."""
    titles = [f"{title}, against {label_of(reference)}" for reference in references for title in rates.values()]
    lines = [f"| Way | {' | '.join(titles)} |", "| --- |" + " :---: |" * len(titles)]
    for way in ways:
        cells = ["–" if way == reference else VERDICTS[verdict_of(summary, rate, reference, way, grade)] for reference in references for rate in rates]
        lines.append(f"| {label_of(way)} | {' | '.join(cells)} |")
    return "\n".join(lines)


RATES_IN_ROWS = {FULL_RATE: "The same rate as before the growth", "0.3": "0.3 times the rate", "0.1": "0.1 times the rate", None: "Every way with its best rate"}


def mean_lead_of(summary: dict, rate: str | None, reference: str, way: str, grade: str) -> float:
    """How far the way is ahead of the reference (below 0: behind) in this grade, the mean of the datasets."""
    leads = comparisons_of(summary, rate, reference)[way][grade]["lead_by_dataset"]
    return float(np.mean([leads[name][0] for name in datasets_of(summary)]))


def has_tuning_seeds(summary: dict) -> bool:
    """A best rate of every way exists only where networks of the tuning seeds are trained."""
    return bool(summary.get("on_the_tuning_seeds", {}).get(FULL_RATE))


def table_of_one_way_against(summary: dict, way: str, references: list[str], grade: str) -> str:
    """One row for every learning rate after a growth, one column for every reference: the verdict of the rule for the way, and
    behind it how far the way is ahead (+) or behind (−), the mean of the datasets. The row of the best rates needs the tuning seeds."""
    lines = [f"| Learning rate after a growth | {' | '.join('against ' + IN_A_SENTENCE[reference] for reference in references)} |", "| --- |" + " :---: |" * len(references)]
    for rate, title in RATES_IN_ROWS.items():
        if rate is None and not has_tuning_seeds(summary):
            continue
        cells = [f"{VERDICTS[verdict_of(summary, rate, reference, way, grade)]} ({signed(mean_lead_of(summary, rate, reference, way, grade), 1)})" for reference in references]
        lines.append(f"| {title} | {' | '.join(cells)} |")
    return "\n".join(lines)


def cell_of_a_lead(lead: list[float]) -> str:
    """The lead in one dataset: bold where its whole range is ahead, in brackets where its whole range is behind."""
    text = signed(lead[0], 1)
    return f"**{text}**" if lead[1] > 0 else f"({text})" if lead[2] < 0 else text


def table_of_leads(summary: dict, rate: str | None, way: str, references: list[str], grade: str) -> str:
    """One row for every dataset, one column for every reference: how far the way is ahead of it there."""
    lines = [f"| Dataset | {' | '.join('ahead of ' + IN_A_SENTENCE[reference] for reference in references)} |", "| --- |" + " ---: |" * len(references)]
    for dataset in datasets_of(summary):
        cells = [cell_of_a_lead(comparisons_of(summary, rate, reference)[way][grade]["lead_by_dataset"][dataset]) for reference in references]
        lines.append(f"| {DATASETS[dataset]} | {' | '.join(cells)} |")
    means = [signed(mean_lead_of(summary, rate, reference, way, grade), 1) for reference in references]
    lines.append(f"| Mean | {' | '.join(means)} |")
    return "\n".join(lines)


def table_by_way(table: dict, datasets: list[str], ways: list[str], grade: str, digits: int = 1, references: dict | None = None) -> str:
    """One row for every dataset and one for their mean, one column for every way. *references*: more columns, name -> the values by
    dataset."""
    columns = [(mean_of(table, way, grade, datasets), label_of(way), {dataset: of_dataset(table, way, grade, dataset) for dataset in datasets}) for way in ways]
    for name, values in (references or {}).items():  # a reference stands where its mean puts it among the ways, which come from the highest mean to the lowest
        mean = float(np.mean([values[dataset] for dataset in datasets]))
        columns.insert(place_among(mean, [of_column for of_column, _, _ in columns]), (mean, f"*{label_of(name)}*", values))
    lines = [f"| Dataset | {' | '.join(title for _, title, _ in columns)} |", "| --- |" + " ---: |" * len(columns)]
    for dataset in datasets:
        lines.append(f"| {DATASETS[dataset]} | {' | '.join(number(values[dataset], digits) for _, _, values in columns)} |")
    lines.append(f"| **Mean** | {' | '.join(f'**{number(mean, digits)}**' for mean, _, _ in columns)} |")
    return "\n".join(lines)


HIDDEN_LAYERS = {"1": "1 hidden layer", "2": "2 hidden layers", "4": "4 hidden layers"}


def table_by_depth(summary: dict, rate: str, ways: list[str], grade: str, digits: int = 1) -> str:
    """One row for every number of hidden layers, one column for every way: the mean of the datasets. Bold: the largest of the row.
    Without the table of every depth in the summary (a summary of before it was added): one line that says so."""
    by_depth = summary["by_rate"][rate].get("by_depth")
    if not by_depth:
        return "*The table by the number of hidden layers is not in this summary yet.*"
    lines = [f"| Hidden layers | {' | '.join(label_of(way) for way in ways)} |", "| --- |" + " ---: |" * len(ways)]
    for depth, table in by_depth.items():
        values = [table[way][grade]["mean"] for way in ways]
        cells = [f"**{number(value, digits)}**" if value == max(values) else number(value, digits) for value in values]
        lines.append(f"| {HIDDEN_LAYERS[depth]} | {' | '.join(cells)} |")
    return "\n".join(lines)


def datasets_where(summary: dict, rate: str | None, reference: str, way: str, grade: str) -> tuple[list[str], list[str]]:
    """The datasets where the whole range of the lead of the way over the reference is on the better side, and where on the worse."""
    leads = comparisons_of(summary, rate, reference)[way][grade]["lead_by_dataset"]
    better = [dataset for dataset in datasets_of(summary) if leads[dataset][1] > 0]
    worse = [dataset for dataset in datasets_of(summary) if leads[dataset][2] < 0]
    return better, worse


IN_A_SENTENCE = {  # how a way is called in the middle of a sentence
    OURS_ADJUSTED: "our adjusted way", INPUT_0_WITH_ROOM: '"Input 0 where there is room"', BOTH_KINDS_WITH_ROOM: '"Half and half where there is room"',
    INPUT_0_QUIET_WITH_ROOM: '"Input 0 where there is room" with shorter weights', BOTH_KINDS_QUIET_WITH_ROOM: '"Half and half where there is room" with shorter weights',
    BIG: "the network that is big from the start", OURS: "our copies", GRADMAX: "GradMax", GRADMAX_THEN_RANDOM: '"GradMax, then random"', GRADMAX_THEN_INPUT_0: '"GradMax, then input 0"',
    OUTPUT_0: "random neurons with output 0", INPUT_0: "random neurons with input 0", ONE_END_AT_ZERO: '"One end at zero"',
    "opposite_pairs": "opposite pairs", "net2net_with_noise": "Net2Net with a little noise", "net2net": "exact copies", BOTH_KINDS: '"Half and half"',
    FIREFLY: "Firefly", NORTH_SELECT: "NORTH-Select", NORTH_WEIGHT: "NORTH-Weight", OLD_WAY: "the old way", OLD_WAY_OF_MAIN: "the quasi-identity without a difference"}
VERDICTS_IN_A_SENTENCE = {"better": "**better** than", "worse": "worse than", "no": "not clearly different from"}


def count_of(datasets: list[str]) -> str:
    return COUNTS[len(datasets)] if datasets else "none"


def against_in_words(summary: dict, rate: str | None, way: str, reference: str, grade: str) -> str:
    """ "**better** than GradMax (ahead in four of five datasets, behind in none)": the way against the reference, by the rule."""
    better, worse = datasets_where(summary, rate, reference, way, grade)
    return (f"{VERDICTS_IN_A_SENTENCE[verdict_of(summary, rate, reference, way, grade)]} {IN_A_SENTENCE[reference]} "
            f"(ahead in {count_of(better)} of {COUNTS[len(datasets_of(summary))]} datasets, behind in {count_of(worse)})")


def note_on_ends_that_are_not_a_number(summary: dict | None) -> str:
    """One sentence on the ways whose loss was not a number at the end of some networks, with the rate of before."""
    counts = {} if summary is None else {way: by_rate[FULL_RATE] for way, by_rate in summary.get("not_a_number", {}).items() if by_rate.get(FULL_RATE)}
    if not counts:
        return ""
    parts = ", ".join(f'"{label_of(way)}" in {count}' for way, count in counts.items())
    return (f" With the same rate the training left the range of the numbers of the computer in some of the {summary['networks_in_the_tables']} networks: {parts}. "
            "Such a network counts as one that has learned nothing.")


def table_of_failures(summary: dict, ways: list[str]) -> str:
    """One row for every way, one column for every rate: in how many networks of the tables its loss was not a number at the end."""
    counts, rates = summary.get("not_a_number", {}), summary["rates"]
    lines = [f"| Way | {' | '.join(RATES_IN_ROWS[rate] for rate in rates)} |", "| --- |" + " ---: |" * len(rates)]
    for way in ways:
        lines.append(f"| {label_of(way)} | {' | '.join(str(counts.get(way, {}).get(rate, 0)) for rate in rates)} |")
    return "\n".join(lines)


def failures_in_a_sentence(summary: dict, ways: tuple[str, ...]) -> str:
    """ "GradMax in 2 of 81 networks, ...; our copies and our adjusted way in none": how often the training of a way ended with a loss
    that is not a number, with the same rate."""
    counts = {way: summary.get("not_a_number", {}).get(way, {}).get(FULL_RATE, 0) for way in ways}
    failed = [f"{IN_A_SENTENCE[way]} in {count}" for way, count in counts.items() if count]
    never = [IN_A_SENTENCE[way] for way, count in counts.items() if not count]
    if not failed:
        return f"no way in any of the {summary['networks_in_the_tables']} networks"
    in_none = "" if not never else f"; {never[0]} in none" if len(never) == 1 else f"; {', '.join(never[:-1])} and {never[-1]} in none"
    return f"{', '.join(failed)} of the {summary['networks_in_the_tables']} networks{in_none}"


def datasets_of_the_failures(summary: dict) -> str:
    """One sentence that says in which datasets a training ended with a loss that is not a number."""
    where = summary.get("datasets_with_ends_that_are_not_a_number")
    if where is None:
        return ""
    return "No training failed." if not where else f"All of them were in: {', '.join(DATASETS[dataset] for dataset in where)}."


def partial_line(summary: dict | None, what: str) -> str:
    """One line in front of a section whose run is not finished."""
    if summary is None:
        return f"> **Pending:** {what} has no finished network yet.\n\n"
    if summary["status"] == "running":
        return f"> **Partial:** {summary['done']} of {summary['total']} networks of {what} are finished, updated {summary['updated_at'].replace('T', ' ')}.\n\n"
    return ""


COUNT_OF_THE_DATASETS = re.compile(r" \(ahead in [a-z]+ of [a-z]+ datasets, behind in [a-z]+\)")
SHORT = "_short"  # [[name_short]] in the text: the verdict of [[name]] without the count of the datasets, which the tables have


def filled(text: str, values: dict[str, str]) -> str:
    unused = [name for name in values if f"[[{name}]]" not in text and f"[[{name}{SHORT}]]" not in text]
    assert not unused, f"the text does not use {unused}"
    for name, value in values.items():
        text = text.replace(f"[[{name}{SHORT}]]", COUNT_OF_THE_DATASETS.sub("", value)).replace(f"[[{name}]]", value)
    assert "[[" not in text, text[text.index("[["):][:60]
    return text


# ---------------------------------------------------------------- the drawing of the two ends

def drawing_of_a_new_neuron(axis, title: str, way: str, incoming: str | None, outgoing: str | None, parent: bool) -> None:
    """One picture: three inputs, an old and a new neuron, two readers. *incoming*, *outgoing*: what the weights of the new neuron
    are, None for 0 (a dotted line). *parent*: the new neuron is drawn next to the old one that it copies."""
    inputs, readers, old, new = [(0, 0.15), (0, 0.5), (0, 0.85)], [(2, 0.3), (2, 0.7)], (1, 0.78), (1, 0.24)
    for start in inputs:
        axis.plot(*zip(start, old), color="#c9c8c4", lw=1.2, zorder=1)
        axis.plot(*zip(start, new), color=color_of(way) if incoming else "#9a9a94", lw=2.2 if incoming else 1.3, ls="-" if incoming else (0, (1, 2.5)), zorder=2)
    for end in readers:
        axis.plot(*zip(old, end), color="#c9c8c4", lw=1.2, zorder=1)
        axis.plot(*zip(new, end), color=color_of(way) if outgoing else "#9a9a94", lw=2.2 if outgoing else 1.3, ls="-" if outgoing else (0, (1, 2.5)), zorder=2)
    for place in inputs + readers:
        axis.scatter(*place, s=70, color="white", edgecolor=MUTED, zorder=3)
    axis.scatter(*old, s=260, color="#e4e3df", edgecolor=MUTED, zorder=3)
    axis.scatter(*new, s=260, color=color_of(way), edgecolor=INK, zorder=3)
    axis.text(1, 0.93, "old neuron", ha="center", va="bottom", fontsize=8, color=MUTED)
    axis.text(1, 0.09, "new neuron", ha="center", va="top", fontsize=8, color=INK)
    if parent:
        axis.annotate("", new, old, arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1, "shrinkA": 9, "shrinkB": 9})
    axis.text(0.5, -0.12, f"incoming:\n{incoming or '0'}", ha="center", va="top", fontsize=8.5, color=INK)
    axis.text(1.5, -0.12, f"outgoing:\n{outgoing or '0'}", ha="center", va="top", fontsize=8.5, color=INK)
    axis.set_title(title, fontsize=10)
    axis.set_xlim(-0.2, 2.2)
    axis.set_ylim(-0.45, 1.05)
    axis.axis("off")


def chart_of_the_two_ends() -> None:
    pictures = [(OURS, "a copy,\nchanged by d", "shared with\nthe old one", True), (OUTPUT_0, "random", None, False),
                (INPUT_0, None, "random", False), (GRADMAX, None, "from the gradient\n(needs examples)", False)]
    figure, axes = plt.subplots(1, len(pictures), figsize=(WIDTH * 1.6, 2.9))
    for axis, (way, incoming, outgoing, parent) in zip(axes, pictures):
        drawing_of_a_new_neuron(axis, label_of(way), way, incoming, outgoing, parent)
    figure.tight_layout()
    save_chart(figure, "046-the-two-ends.png")


# ---------------------------------------------------------------- the numbers of the text

SHOWN_IN_ROUND_1 = (OUTPUT_0, "copies_with_a_fixed_difference", OURS, "net2net_with_noise", "opposite_pairs", GRADMAX, "net2net", "random")
SHOWN_IN_ROUND_3 = (OUTPUT_0, "half_active", "random_where_the_layer_listens", "mirror", "mix_of_the_old_ones", "random_without_output_x0.5", "random_without_output_x2",
                    "random_without_output_x4", OURS)
SHOWN_IN_ROUND_4 = (OUTPUT_0, "random_without_output_x0.25", INPUT_0, "random_without_input_x0.3", GRADMAX, GRADMAX_THEN_RANDOM, OURS)
SHOWN_IN_ROUND_5 = (OUTPUT_0, INPUT_0, BOTH_KINDS, "both_kinds_quiet", "random_without_input_orthogonal", OURS)
SHOWN_IN_ROUND_6 = (ONE_END_AT_ZERO, OUTPUT_0, INPUT_0, BOTH_KINDS, OURS, GRADMAX, GRADMAX_THEN_RANDOM, "opposite_pairs", "net2net_with_noise")
SHOWN_IN_GROWING = (ONE_END_AT_ZERO, OUTPUT_0, INPUT_0, BOTH_KINDS, OURS, "copies_with_a_fixed_difference", GRADMAX, GRADMAX_THEN_RANDOM, "opposite_pairs", "net2net_with_noise")
SHOWN_IN_ROUND_7 = (ONE_END_AT_ZERO, OUTPUT_0, INPUT_0, BOTH_KINDS, OURS, GRADMAX, GRADMAX_THEN_RANDOM, GRADMAX_THEN_INPUT_0, "opposite_pairs", "net2net_with_noise")
REFERENCES_OF_THE_VERDICTS = (GRADMAX, GRADMAX_THEN_RANDOM, OURS)
REFERENCES_OF_ROUND_7 = (GRADMAX, GRADMAX_THEN_RANDOM, GRADMAX_THEN_INPUT_0, OURS)
RATES_OF_THE_VERDICTS = {FULL_RATE: "1 × rate", None: "best rate"}
NOTHING_YET = "*No network of this part is finished yet.*"


def by_three_rates(summary: dict, way: str, grade: str, datasets: list[str], digits: int = 2) -> str:
    return " / ".join(number(mean_of(table_of(summary, rate), way, grade, datasets), digits) for rate in summary["rates"])


def seeds_of(summary: dict) -> str:
    """One sentence on which seeds the table uses."""
    if "because no other seed is finished yet" in summary["seeds_of_the_tables"]:
        only_tuning = summary["seeds_of_the_tables"].split("; ")[1].split(":")[0].split(", ")
        return ("The seeds that did not choose the rates; for " + ", ".join(DATASETS[name] for name in only_tuning)
                + " the two tuning seeds, because no other seed of them is finished.")
    return f"The {summary['networks_in_the_tables']} networks of the seeds that did not choose the rates."


def curve_of_the_relatives(table: dict, datasets: list[str]) -> str:
    """The learning of the relatives with output 0 from the smallest to the largest difference, in words."""
    parts = []
    for difference, way in relatives_of(table, 0.0):
        name = "exact twins" if difference == 0 else "a random direction" if math.isinf(difference) else f"d = {difference:g}"
        parts.append(f"{number(mean_of(table, way, 'learning', datasets))}% for {name}")
    return ", ".join(parts)


def relatives_with_output(table: dict, datasets: list[str]) -> str:
    """Learning and forgetting of the relatives that take a part of the output of their parent, next to those with output 0."""
    share = max(difference_and_share_of(way)[1] for way in table if is_relative(way))
    without = dict(relatives_of(table, 0.0))
    parts = [f"d = {difference:g}: {number(mean_of(table, way, 'learning', datasets))}% against {number(mean_of(table, without[difference], 'learning', datasets))}% with output 0, "
             f"with a forgetting of {number(mean_of(table, way, 'change', datasets))}%" for difference, way in relatives_of(table, share)]
    return "; ".join(parts)


def best_length_at_every_rate(results: dict, kind: str, datasets: list[str]) -> str:
    """For 1, 0.3 and 0.1 times the rate: the length with which this kind of neuron learned the most."""
    ways = ways_by_length(results, kind)
    found = []
    for rate in SHADES_OF_THE_RATES:
        found.append(max((of_the_explorations(results, place, rate, "learning", datasets), length) for length, place in ways.items())[1])
    return f"{found[0]:g}, {found[1]:g} and {found[2]:g}"


def table_of_jump_and_dip(summary: dict, ways: list[str]) -> str:
    """With the rate of before: the jump at the moment of adding (the mean of the datasets) and the dip in every dataset."""
    table, datasets = table_of(summary, FULL_RATE), datasets_of(summary)
    lines = [f"| Way | Jump at adding | {' | '.join('Dip, ' + DATASETS[name] for name in datasets)} |", "| --- |" + " ---: |" * (len(datasets) + 1)]
    for way in ways:
        lines.append(f"| {label_of(way)} | {number(mean_of(table, way, 'jump'))} | {' | '.join(number(of_dataset(table, way, 'dip', name), 1) for name in datasets)} |")
    return "\n".join(lines)


def table_of_cost(summary: dict, ways: list[str]) -> str:
    table, lines = table_of(summary, FULL_RATE), ["| Way | Needs | Time to add the neurons | New neurons unused at the end |", "| --- | --- | ---: | ---: |"]
    needs = {OURS: "the weights and the recorded loss"}
    for way in ways:
        need = "examples, a run forward and backward" if way in NEEDS_DATA else needs.get(way, "nothing")
        lines.append(f"| {label_of(way)} | {need} | {number(1000 * mean_of(table, way, 'seconds'), 1)} | {number(mean_of(table, way, 'unused'), 1)}% |")
    return "\n".join(lines)


def growing_references(summary: dict, datasets: list[str]) -> dict:
    """The network that is big from the start as a row of the table of learning: how much lower it ends than the one that never grows."""
    references = summary["references"]
    return {BIG: {name: references[NEVER_GROWS]["by_dataset"][name] - references[BIG]["by_dataset"][name] for name in datasets}}


def table_of_accuracy(summary: dict, ways: list[str]) -> str:
    """Growing several times, with the same rate after every growth: the validation accuracy at the end in %, for the datasets that
    have classes. A way is the accuracy of the network that never grows plus the points it is ahead of it."""
    references, table = summary["references"], table_of(summary, FULL_RATE)
    datasets = [name for name in datasets_of(summary) if references[NEVER_GROWS]["accuracy_by_dataset"][name] is not None]
    lines = [f"| Way | {' | '.join(DATASETS[name] for name in datasets)} |", "| --- |" + " ---: |" * len(datasets)]
    lines.append(f"| *{label_of(BIG)}* | {' | '.join(number(references[BIG]['accuracy_by_dataset'][name], 1) for name in datasets)} |")
    for way in ways:
        cells = [number(references[NEVER_GROWS]["accuracy_by_dataset"][name] + of_dataset(table, way, "accuracy", name), 1) for name in datasets]
        lines.append(f"| {label_of(way)} | {' | '.join(cells)} |")
    lines.append(f"| *{label_of(NEVER_GROWS)}* | {' | '.join(number(references[NEVER_GROWS]['accuracy_by_dataset'][name], 1) for name in datasets)} |")
    return "\n".join(lines)


HIDDEN_LAYERS = {"1": "1 hidden layer", "2": "2 hidden layers", "4": "4 hidden layers"}


def rises_without_new_neurons(summary: dict) -> dict[str, float]:
    """For 1, 2 and 4 hidden layers: how far the loss of the network without new neurons rises above its start while it trains on with
    the rate of before, in % of the loss before, the mean of the datasets."""
    before = summary["before"]
    depths = [depth for depth in HIDDEN_LAYERS if any(depth in before[name]["highest_loss_without_new_neurons"] for name in datasets_of(summary))]
    return {depth: float(np.mean([before[name]["highest_loss_without_new_neurons"][depth][FULL_RATE] for name in datasets_of(summary)
                                  if depth in before[name]["highest_loss_without_new_neurons"]])) for depth in depths}


def table_by_hidden_layers(summary: dict, ways: list[str]) -> str:
    """With the rate of before: learning at the end in the networks with 1, 2 and 4 hidden layers, the mean of the datasets. The last
    row is the network without new neurons: how far its loss rises above its start while it trains on. Far above 0, the training
    itself is not stable with this rate, and what is compared with it is noise."""
    groups, rises = summary["by_rate"][FULL_RATE]["groups"]["hidden layers of the network"], rises_without_new_neurons(summary)
    depths = [depth for depth in HIDDEN_LAYERS if depth in groups]
    lines = [f"| Way | {' | '.join(HIDDEN_LAYERS[depth] for depth in depths)} |", "| --- |" + " ---: |" * len(depths)]
    for way in ways:
        lines.append(f"| {label_of(way)} | {' | '.join(number(mean_of(groups[depth], way, 'learning')) for depth in depths)} |")
    lines.append(f"| *Without new neurons: how far its loss rises on the way* | {' | '.join(number(rises[depth], 1) for depth in depths)} |")
    return "\n".join(lines)


NUMBERS_OF_NEW_NEURONS = {"0.25": "N/4 new neurons", "1": "N new neurons", "4": "4N new neurons"}  # for a layer of N neurons


def table_by_new_neurons(summary: dict, ways: list[str]) -> str:
    """With the rate of before: learning at the end for every number of new neurons, the mean of the datasets."""
    groups = summary["by_rate"][FULL_RATE]["groups"]["new neurons for every old one"]
    lines = [f"| Way | {' | '.join(NUMBERS_OF_NEW_NEURONS.values())} |", "| --- |" + " ---: |" * len(NUMBERS_OF_NEW_NEURONS)]
    for way in ways:
        lines.append(f"| {label_of(way)} | {' | '.join(number(mean_of(groups[growth], way, 'learning')) for growth in NUMBERS_OF_NEW_NEURONS)} |")
    return "\n".join(lines)


def shown(summary: dict | None, ways: tuple[str, ...]) -> list[str]:
    return [way for way in ways if summary is not None and way in summary["ways"]]


def facts_of_the_single_growth(results: dict) -> dict[str, str]:
    single = results["single"]
    one, two, three, four, five, six = (single[name] for name in ("1", "2", "3", "4", "5", "6"))
    adam, sgd = groups_of_the_explorations(results).values()
    explored = adam + sgd
    full_1, tuned_2, full_4, full_6 = table_of(one, FULL_RATE), table_of(two, None), table_of(four, FULL_RATE), table_of(six, FULL_RATE)
    return {
        "example_networks": "one network" if results["example"]["networks"] == 1 else f"the mean of {results['example']['networks']} networks",
        "partial_round_1": partial_line(one, "round 1"), "partial_round_2": partial_line(two, "round 2"), "partial_round_6": partial_line(six, "round 6"),
        "round1_datasets": COUNTS[len(datasets_of(one))], "round1_dataset_names": ", ".join(DATASETS[name] for name in datasets_of(one)),
        "round1_networks": str(one["networks_in_the_tables"]), "round1_random": number(mean_of(table_of(one, FULL_RATE), "random", "learning")),
        "round1_jump_of_random_in_figure": f"{mean_of(table_of(one, FULL_RATE), 'random', 'jump'):,.0f}",
        "round1_random_with_the_lowest_rate": number(-mean_of(table_of(one, one["rates"][-1]), "random", "learning")),
        "round1_seeds": seeds_of(one),
        "table_round_1": table_by_dataset(full_1, datasets_of(one), sorted_by(full_1, shown(one, SHOWN_IN_ROUND_1), "learning"), "learning"),
        "table_round_1_dips": table_of_jump_and_dip(one, [way for way in sorted_by(full_1, shown(one, SHOWN_IN_ROUND_1), "learning") if way != "random"]),
        "round1_lowest_made_up": number(lowest_of_the_curves(results, "made_up"), 0),
        "round2_networks": str(two["networks_in_the_tables"]), "round2_dataset_names": ", ".join(DATASETS[name] for name in datasets_of(two)),
        "round2_curve": curve_of_the_relatives(tuned_2, ["made_up"]), "round2_with_output": relatives_with_output(tuned_2, ["made_up"]),
        "table_round_3": table_by_rate(three, from_the_best(three, list(SHOWN_IN_ROUND_3)), datasets_of(three)), "round3_networks": str(three["networks"]),
        "round3_longer": (f"{by_three_rates(three, 'random_without_output_x2', 'learning', explored)} and {by_three_rates(three, 'random_without_output_x4', 'learning', explored)}"
                          f" against {by_three_rates(three, OUTPUT_0, 'learning', explored)}, the mean of the three datasets with the three rates"),
        "round3_largest_lead": number(largest_lead_of_an_idea(three)),
        "table_round_4": table_by_rate(four, from_the_best(four, list(SHOWN_IN_ROUND_4)), datasets_of(four)), "round4_networks": str(four["networks"]),
        "round4_dips_by_length": " / ".join(number(of_the_explorations(results, place, FULL_RATE, "dip", adam), 1) for place in ways_by_length(results, INPUT_0).values()),
        "round4_learning_by_length": " / ".join(number(of_the_explorations(results, place, FULL_RATE, "learning", adam), 1) for place in ways_by_length(results, INPUT_0).values()),
        "round4_learning_by_length_slow": " / ".join(number(of_the_explorations(results, place, four["rates"][-1], "learning", adam), 1)
                                                     for place in ways_by_length(results, INPUT_0).values()),
        "round4_lengths": ", ".join(f"{length:g}" for length in ways_by_length(results, INPUT_0)),
        "round4_highest_dip": number(max(of_the_explorations(results, place, FULL_RATE, "dip", datasets) for kind in (OUTPUT_0, INPUT_0)
                                         for place in ways_by_length(results, kind).values() for datasets in (adam, sgd)), 0),
        "round4_adam_output": number(mean_of(full_4, OUTPUT_0, "learning", adam)), "round4_adam_input": number(mean_of(full_4, INPUT_0, "learning", adam)),
        "round4_adam_dip": number(mean_of(full_4, INPUT_0, "dip", adam), 1), "round4_adam_dip_of_output": number(mean_of(full_4, OUTPUT_0, "dip", adam), 1),
        "round4_sgd_input": by_three_rates(four, INPUT_0, "learning", sgd), "round4_sgd_output": by_three_rates(four, OUTPUT_0, "learning", sgd),
        "round4_sgd_gradmax": by_three_rates(four, GRADMAX, "learning", sgd), "round4_sgd_gradmax_then_random": by_three_rates(four, GRADMAX_THEN_RANDOM, "learning", sgd),
        "round4_best_lengths": best_length_at_every_rate(results, INPUT_0, adam),
        "table_round_5": table_by_rate(five, from_the_best(five, list(SHOWN_IN_ROUND_5)), datasets_of(five)),
        "round5_half": "; ".join(f"{DATASETS[name]} {by_three_rates(five, BOTH_KINDS, 'learning', [name], 1)}" for name in datasets_of(five)),
        "round5_orthogonal": (f"{by_three_rates(five, 'random_without_input_orthogonal', 'learning', explored)} against "
                              f"{by_three_rates(five, INPUT_0, 'learning', explored)}"),
        "round5_short_with_sgd": f"{by_three_rates(five, 'random_without_input_x0.1', 'learning', sgd)} against {by_three_rates(five, INPUT_0, 'learning', sgd)}",
        "round6_networks": str(six["networks_in_the_tables"]), "round6_seeds": seeds_of(six),
        "table_round_6": table_by_dataset(full_6, datasets_of(six), from_the_best(six, shown(six, SHOWN_IN_ROUND_6)), "learning"),
        "table_round_6_verdicts": table_of_verdicts(six, from_the_best(six, shown(six, SHOWN_IN_ROUND_6)), list(REFERENCES_OF_THE_VERDICTS), "learning", RATES_OF_THE_VERDICTS),
        "table_round_6_by_new_neurons": table_by_new_neurons(six, from_the_best(six, shown(six, SHOWN_IN_ROUND_6))),
        "gradmax_unused": number(mean_of(full_6, GRADMAX, "unused"), 0),
        "table_cost": table_of_cost(six, [way for way in from_the_best(six, shown(six, SHOWN_IN_ROUND_6)) if way != ONE_END_AT_ZERO]),
    }


def facts_of_growing(results: dict) -> dict[str, str]:
    growing = results["growing"][PUBLISHED_WITH_ADJUSTED]
    datasets, full = datasets_of(growing), table_of(growing, FULL_RATE)
    return {
        "growing_datasets": COUNTS[len(datasets)], "growing_networks_in_tables": str(growing["networks_in_the_tables"]),
        "partial_growing": partial_line(results["growing"]["1"], "growing several times"), "growing_seeds": seeds_of(growing), "growing_not_a_number": note_on_ends_that_are_not_a_number(growing),
        "table_growing": table_by_dataset(full, datasets, from_the_best(growing, shown(growing, SHOWN_IN_GROWING)), "learning", references=growing_references(growing, datasets)),
        "table_growing_verdicts": table_of_verdicts(growing, from_the_best(growing, shown(growing, SHOWN_IN_GROWING)), list(REFERENCES_OF_THE_VERDICTS), "end", RATES_OF_THE_VERDICTS),
        "table_growing_accuracy": table_of_accuracy(growing, from_the_best(growing, [way for way in WAYS_OF_THE_ANSWER if way in full], "accuracy")),
    }


def facts_of_plain_sgd(results: dict) -> dict[str, str]:
    single, growing = results["single"]["7"], results["growing"][PLAIN_SGD]
    ways = shown(single or growing, SHOWN_IN_ROUND_7)
    return {
        "partial_round_7": partial_line(single, "round 7, one growth") + partial_line(growing, "round 7, growing several times"),
        "table_round_7_by_rate": NOTHING_YET if single is None else table_by_rate(single, from_the_best(single, ways), datasets_of(single)),
        "table_round_7_by_hidden_layers": NOTHING_YET if single is None else table_by_hidden_layers(single, from_the_best(single, ways)),
        "table_round_7_growing_by_rate": NOTHING_YET if growing is None else table_by_rate(growing, from_the_best(growing, ways), datasets_of(growing)),
        "table_round_7_verdicts": NOTHING_YET if single is None else table_of_verdicts(single, from_the_best(single, ways), list(REFERENCES_OF_ROUND_7), "learning", {FULL_RATE: "1 × rate"}),
        "table_round_7_growing_verdicts": NOTHING_YET if growing is None else table_of_verdicts(growing, from_the_best(growing, ways), list(REFERENCES_OF_ROUND_7), "end", {FULL_RATE: "1 × rate"}),
        "round7_networks": "–" if single is None else str(single["networks_in_the_tables"]),
        "round7_growing_networks": "–" if growing is None else str(growing["networks_in_the_tables"]), "round7_not_a_number": note_on_ends_that_are_not_a_number(growing),
        "table_round_7_growing_accuracy": NOTHING_YET if growing is None else table_of_accuracy(
            growing, from_the_best(growing, [way for way in WAYS_OF_THE_ANSWER_OF_ROUND_7 if way in growing["ways"]], "accuracy")),
    }


NETWORKS_OF_FIVE_GROWTHS = 60  # four datasets, 1, 2 and 4 hidden layers, five seeds


def facts_of_five_growths(results: dict) -> dict[str, str]:
    """Growing five times with the ways of round 8: its tables, and the numbers and verdicts that its answer names."""
    growing, three = results["growing"].get(FIVE_GROWTHS), growing_of_round_8(results)
    references = (*KINDS_OF_GRADMAX.items(), ("ours", OURS), ("output_0", OUTPUT_0))
    names = ("table_five_growths", "table_five_growths_against", "table_five_growths_accuracy", "five_growths_networks", "five_growths_datasets", "five_growths_seeds", "five_growths_means",
             "five_growths_big", "three_growths_means", "three_growths_big", "five_growths_all_networks", "five_growths_failures", "five_growths_where_it_failed", "five_growths_at_a_third",
             "five_growths_lowest_rate", "five_growths_best_at_the_lowest_rate", "five_growths_lowest_against_gradmax_then_random", "five_growths_lowest_against_gradmax_then_input_0",
             "five_growths_lowest_against_ours", "five_growths_best_rate", "five_growths_best_against_gradmax_then_random", "five_growths_best_against_ours",
             "five_growths_big_on_fashion_mnist", "five_growths_fashion_mnist", *(f"five_growths_adjusted_against_{name}" for name, _ in references))
    if growing is None or OURS_ADJUSTED not in growing["ways"]:
        return {name: NOTHING_YET for name in names} | {"partial_five_growths": partial_line(None, "growing five times")}
    full, datasets = table_of(growing, FULL_RATE), datasets_of(growing)
    answer = tuple(way for way in WAYS_OF_THE_ANSWER_OF_ROUND_8 if way in full)
    found = {
        "partial_five_growths": partial_line(growing, "growing five times"), "five_growths_networks": str(growing["networks_in_the_tables"]),
        "five_growths_datasets": ", ".join(DATASETS[name] for name in datasets), "five_growths_seeds": seeds_of(growing),
        "table_five_growths": table_by_way(full, datasets, from_the_best(growing, [way for way in SHOWN_IN_ROUND_8 if way in full]), "learning", references=growing_references(growing, datasets)),
        "table_five_growths_against": table_of_one_way_against(growing, OURS_ADJUSTED, from_the_best(growing, list(REFERENCES_OF_ROUND_8)), "end"),
        "table_five_growths_accuracy": table_of_accuracy(growing, from_the_best(growing, list(answer), "accuracy")),
        "five_growths_means": means_in_a_sentence(full, answer, "learning"), "five_growths_big": number(learning_of_the_big_network(growing, datasets)),
        "three_growths_means": means_in_a_sentence(table_of(three, FULL_RATE), answer, "learning", datasets), "three_growths_big": number(learning_of_the_big_network(three, datasets)),
        "five_growths_all_networks": (f"All {growing['networks']} networks of this part were trained" if growing["networks"] == NETWORKS_OF_FIVE_GROWTHS else
                                      f"In the time we had, {growing['networks']} of its {NETWORKS_OF_FIVE_GROWTHS} networks were trained, among them all {growing['networks_in_the_tables']} of the judged seeds"),
        "five_growths_failures": failures_in_a_sentence(growing, answer),
        "five_growths_where_it_failed": datasets_of_the_failures(growing),
        "five_growths_at_a_third": means_in_a_sentence(table_of(growing, "0.3"), answer, "learning"),
        "five_growths_lowest_rate": means_in_a_sentence(table_of(growing, growing["rates"][-1]), answer, "learning"),
        "five_growths_best_at_the_lowest_rate": best_in_a_sentence(table_of(growing, growing["rates"][-1]), [way for way in SHOWN_IN_ROUND_8 if way in full]),
        "five_growths_lowest_against_gradmax_then_random": against_in_words(growing, growing["rates"][-1], OURS_ADJUSTED, GRADMAX_THEN_RANDOM, "end"),
        "five_growths_lowest_against_gradmax_then_input_0": against_in_words(growing, growing["rates"][-1], OURS_ADJUSTED, GRADMAX_THEN_INPUT_0, "end"),
        "five_growths_lowest_against_ours": against_in_words(growing, growing["rates"][-1], OURS_ADJUSTED, OURS, "end"),
        "five_growths_best_rate": means_in_a_sentence(table_of(growing, None), answer, "learning"),
        "five_growths_best_against_gradmax_then_random": against_in_words(growing, None, OURS_ADJUSTED, GRADMAX_THEN_RANDOM, "end"),
        "five_growths_best_against_ours": against_in_words(growing, None, OURS_ADJUSTED, OURS, "end"),
        "five_growths_big_on_fashion_mnist": number(learning_of_the_big_network(growing, ["fashion_mnist"])),
        "five_growths_fashion_mnist": means_in_a_sentence(full, answer, "learning", ["fashion_mnist"]),
    }
    for name, reference in references:
        found[f"five_growths_adjusted_against_{name}"] = against_in_words(growing, FULL_RATE, OURS_ADJUSTED, reference, "end")
    return found


WAYS_OF_THE_ANSWER_OF_ROUND_7 = (OURS, OUTPUT_0, INPUT_0, GRADMAX_THEN_RANDOM, GRADMAX_THEN_INPUT_0, GRADMAX)
KINDS_OF_GRADMAX = {"gradmax": GRADMAX, "gradmax_then_random": GRADMAX_THEN_RANDOM, "gradmax_then_input_0": GRADMAX_THEN_INPUT_0}
ONLY_TWO_DATASETS = " With only two datasets a way is better when it leads in at least one and is behind in none."


def by_rate_in_a_sentence(summary: dict, way: str, grade: str) -> str:
    """ "26.2 / 0.3 / −0.8": the mean of the way with every rate, the highest rate first."""
    return " / ".join(number(mean_of(table_of(summary, rate), way, grade), 1) for rate in summary["rates"])


def facts_of_the_answer_of_plain_sgd(results: dict) -> dict[str, str]:
    """Round 7: the numbers and the verdicts that its answer names."""
    single, growing = results["single"]["7"], results["growing"][PLAIN_SGD]
    full, full_growing, lowest = table_of(single, FULL_RATE), table_of(growing, FULL_RATE), growing["rates"][-1]
    rises = rises_without_new_neurons(single)
    found = {
        "round7_datasets": " and ".join(DATASETS[name].removesuffix(" with plain SGD") for name in datasets_of(growing)) if len(datasets_of(growing)) == 2
        else ", ".join(DATASETS[name].removesuffix(" with plain SGD") for name in datasets_of(growing)),
        "round7_rule_note": ONLY_TWO_DATASETS if len(datasets_of(growing)) == 2 else "",
        "round7_growing_ours": number(mean_of(full_growing, OURS, "learning")), "round7_growing_gradmax": number(mean_of(full_growing, GRADMAX, "learning")),
        "round7_growing_output_0": number(mean_of(full_growing, OUTPUT_0, "learning")), "round7_growing_input_0": number(mean_of(full_growing, INPUT_0, "learning")),
        "round7_growing_means": means_in_a_sentence(full_growing, WAYS_OF_THE_ANSWER_OF_ROUND_7, "learning"),
        "round7_growing_means_lowest_rate": means_in_a_sentence(table_of(growing, lowest), WAYS_OF_THE_ANSWER_OF_ROUND_7, "learning"),
        "round7_lowest_rate": f"{float(lowest):g}",
        "round7_growing_best_rate": means_in_a_sentence(table_of(growing, None), WAYS_OF_THE_ANSWER_OF_ROUND_7, "learning"),
        "round7_growing_one_end_against_ours": against_in_words(growing, FULL_RATE, ONE_END_AT_ZERO, OURS, "end"),
        "round7_growing_output_0_against_ours": against_in_words(growing, FULL_RATE, OUTPUT_0, OURS, "end"),
        "round7_single_means": means_in_a_sentence(full, WAYS_OF_THE_ANSWER_OF_ROUND_7, "learning"),
        "round7_ours_by_rate": by_rate_in_a_sentence(single, OURS, "learning"), "round7_input_0_by_rate": by_rate_in_a_sentence(single, INPUT_0, "learning"),
        "round7_one_end_against_ours": against_in_words(single, FULL_RATE, ONE_END_AT_ZERO, OURS, "learning"),
        "round7_rise_of_one_layer": number(rises["1"], 1), "round7_rise_of_two_layers": number(rises["2"], 1), "round7_rise_of_four_layers": number(rises["4"], 1),
    }
    for name, reference in KINDS_OF_GRADMAX.items():
        found[f"round7_growing_ours_against_{name}"] = against_in_words(growing, FULL_RATE, OURS, reference, "end")
        found[f"round7_growing_best_ours_against_{name}"] = against_in_words(growing, None, OURS, reference, "end")
        found[f"round7_ours_against_{name}"] = against_in_words(single, FULL_RATE, OURS, reference, "learning")
        found[f"round7_one_end_against_{name}"] = against_in_words(single, FULL_RATE, ONE_END_AT_ZERO, reference, "learning")
    return found


def means_in_a_sentence(table: dict, ways: tuple[str, ...], grade: str, datasets: list[str] | None = None) -> str:
    """ "our copies 38.26%, GradMax 31.54%": the mean of every way, in the order given."""
    return ", ".join(f"{IN_A_SENTENCE[way]} {number(mean_of(table, way, grade, datasets))}%" for way in ways)


def dips_in_a_sentence(table: dict, way: str, datasets: list[str]) -> str:
    return " / ".join(number(of_dataset(table, way, "dip", name), 1) for name in datasets)


WAYS_OF_THE_ANSWERS = (ONE_END_AT_ZERO, OURS, GRADMAX_THEN_RANDOM, GRADMAX)  # the ways that the answers name, with their best rate


def facts_of_the_answers(results: dict) -> dict[str, str]:
    """The numbers and the verdicts that the answers of the text name. The sentences around them are written by hand, and
    check_claims holds them to the results."""
    one, six, growing = results["single"]["1"], results["single"]["6"], results["growing"][PUBLISHED_WITH_ADJUSTED]
    full_1, full_6, full_growing = table_of(one, FULL_RATE), table_of(six, FULL_RATE), table_of(growing, FULL_RATE)
    real_of_round_1 = [name for name in datasets_of(one) if name != "made_up"]
    with_adam, with_sgd = [name for name in datasets_of(six) if name not in WITH_SGD], [name for name in datasets_of(six) if name in WITH_SGD]
    return {
        "round1_ours": number(mean_of(full_1, OURS, "learning")), "round1_gradmax": number(mean_of(full_1, GRADMAX, "learning")),
        "round1_pairs": number(mean_of(full_1, "opposite_pairs", "learning")), "round1_noise": number(mean_of(full_1, "net2net_with_noise", "learning")),
        "round1_output_0": number(mean_of(full_1, OUTPUT_0, "learning")), "round1_exact": number(mean_of(full_1, "net2net", "learning")),
        "round1_ours_against_gradmax": against_in_words(one, FULL_RATE, OURS, GRADMAX, "learning"),
        "round1_noise_against_ours": against_in_words(one, FULL_RATE, "net2net_with_noise", OURS, "learning"),
        "round1_pairs_against_ours": against_in_words(one, FULL_RATE, "opposite_pairs", OURS, "learning"),
        "round1_output_0_against_ours": against_in_words(one, FULL_RATE, OUTPUT_0, OURS, "learning"),
        "round1_output_0_against_gradmax": against_in_words(one, FULL_RATE, OUTPUT_0, GRADMAX, "learning"),
        "round1_best_rate": means_in_a_sentence(table_of(one, None), (OUTPUT_0, OURS, GRADMAX), "learning"),
        "round1_dip_of_exact": number(of_dataset(full_1, "net2net", "dip", "made_up"), 0), "round1_dip_of_gradmax": number(of_dataset(full_1, GRADMAX, "dip", "made_up"), 0),
        "round1_dip_of_pairs": number(of_dataset(full_1, "opposite_pairs", "dip", "made_up"), 0),
        "round1_real_datasets": ", ".join(DATASETS[name] for name in real_of_round_1),
        "round1_dips_of_output_0": dips_in_a_sentence(full_1, OUTPUT_0, real_of_round_1), "round1_dips_of_ours": dips_in_a_sentence(full_1, OURS, real_of_round_1),
        "round1_dips_of_gradmax": dips_in_a_sentence(full_1, GRADMAX, real_of_round_1), "round1_dips_of_exact": dips_in_a_sentence(full_1, "net2net", real_of_round_1),
        "round1_jump_of_ours": number(mean_of(full_1, OURS, "jump")), "round1_jump_of_random": number(mean_of(full_1, "random", "jump"), 0),
        "growing_fixed_difference": number(mean_of(full_growing, "copies_with_a_fixed_difference", "learning")), "growing_output_0": number(mean_of(full_growing, OUTPUT_0, "learning")),
        "round6_datasets": COUNTS[len(datasets_of(six))],
        "round6_one_end": number(mean_of(full_6, ONE_END_AT_ZERO, "learning")), "round6_ours": number(mean_of(full_6, OURS, "learning")),
        "round6_gradmax": number(mean_of(full_6, GRADMAX, "learning")), "round6_gradmax_then_random": number(mean_of(full_6, GRADMAX_THEN_RANDOM, "learning")),
        "round6_one_end_against_gradmax": against_in_words(six, FULL_RATE, ONE_END_AT_ZERO, GRADMAX, "learning"),
        "round6_one_end_against_gradmax_then_random": against_in_words(six, FULL_RATE, ONE_END_AT_ZERO, GRADMAX_THEN_RANDOM, "learning"),
        "round6_one_end_against_ours": against_in_words(six, FULL_RATE, ONE_END_AT_ZERO, OURS, "learning"),
        "round6_ours_against_gradmax": against_in_words(six, FULL_RATE, OURS, GRADMAX, "learning"),
        "round6_ours_against_gradmax_then_random": against_in_words(six, FULL_RATE, OURS, GRADMAX_THEN_RANDOM, "learning"),
        "round6_adam_output_0": number(mean_of(full_6, OUTPUT_0, "learning", with_adam)), "round6_adam_input_0": number(mean_of(full_6, INPUT_0, "learning", with_adam)),
        "round6_sgd_output_0": number(mean_of(full_6, OUTPUT_0, "learning", with_sgd)), "round6_sgd_input_0": number(mean_of(full_6, INPUT_0, "learning", with_sgd)),
        "round6_best_rate": means_in_a_sentence(table_of(six, None), WAYS_OF_THE_ANSWERS, "learning"),
        "round6_best_one_end_against_gradmax": against_in_words(six, None, ONE_END_AT_ZERO, GRADMAX, "learning"),
        "round6_best_one_end_against_gradmax_then_random": against_in_words(six, None, ONE_END_AT_ZERO, GRADMAX_THEN_RANDOM, "learning"),
        "round6_best_one_end_against_ours": against_in_words(six, None, ONE_END_AT_ZERO, OURS, "learning"),
        "growing_ours": number(mean_of(full_growing, OURS, "learning")), "growing_gradmax": number(mean_of(full_growing, GRADMAX, "learning")),
        "growing_gradmax_then_random": number(mean_of(full_growing, GRADMAX_THEN_RANDOM, "learning")),
        "growing_one_end": number(mean_of(full_growing, ONE_END_AT_ZERO, "learning")),
        "growing_big": number(learning_of_the_big_network(growing, datasets_of(growing))),
        "growing_ours_against_gradmax": against_in_words(growing, FULL_RATE, OURS, GRADMAX, "end"),
        "growing_ours_against_gradmax_then_random": against_in_words(growing, FULL_RATE, OURS, GRADMAX_THEN_RANDOM, "end"),
        "growing_one_end_against_gradmax": against_in_words(growing, FULL_RATE, ONE_END_AT_ZERO, GRADMAX, "end"),
        "growing_one_end_against_gradmax_then_random": against_in_words(growing, FULL_RATE, ONE_END_AT_ZERO, GRADMAX_THEN_RANDOM, "end"),
        "growing_one_end_against_ours": against_in_words(growing, FULL_RATE, ONE_END_AT_ZERO, OURS, "end"),
        "growing_best_rate": means_in_a_sentence(table_of(growing, None), WAYS_OF_THE_ANSWERS, "learning"),
        "growing_best_ours_against_gradmax": against_in_words(growing, None, OURS, GRADMAX, "end"),
        "growing_best_one_end_against_gradmax": against_in_words(growing, None, ONE_END_AT_ZERO, GRADMAX, "end"),
        "growing_best_one_end_against_gradmax_then_random": against_in_words(growing, None, ONE_END_AT_ZERO, GRADMAX_THEN_RANDOM, "end"),
    }




# ---------------------------------------------------------------- round 8: our adjusted way

KINDS_OF_ONE_END = (OUTPUT_0, INPUT_0, BOTH_KINDS)
PLACES = {"first layer": "First layer", "later layer": "Later layers"}
OPTIMIZERS = ("Adam", "SGD with momentum", "plain SGD")
WITHOUT_ROOM = ("made_up", "made_up_plain_sgd")  # 8 inputs for 8 neurons: no layer of these networks has room
CANDIDATES = (OUTPUT_0, INPUT_0_WITH_ROOM, BOTH_KINDS_WITH_ROOM, INPUT_0_QUIET_WITH_ROOM, BOTH_KINDS_QUIET_WITH_ROOM)  # of our adjusted way
KINDS_OF_OPTIMIZER = {"adam": "Adam", "sgd": "SGD, with and without momentum"}  # the choice of our adjusted way knows these two
REFERENCES_OF_ROUND_8 = (GRADMAX, GRADMAX_THEN_RANDOM, GRADMAX_THEN_INPUT_0, OURS, OUTPUT_0)
SHOWN_IN_ROUND_8 = (OURS_ADJUSTED, INPUT_0_WITH_ROOM, BOTH_KINDS_WITH_ROOM, OUTPUT_0, OURS, GRADMAX_THEN_RANDOM, GRADMAX_THEN_INPUT_0, GRADMAX)
WAYS_OF_THE_ANSWER_OF_ROUND_8 = (OURS_ADJUSTED, OUTPUT_0, OURS, GRADMAX_THEN_RANDOM, GRADMAX_THEN_INPUT_0, GRADMAX)
WAYS_OF_THE_HISTORY_OF_ROUND_8 = (OURS_ADJUSTED, OURS, GRADMAX_THEN_RANDOM, GRADMAX)


def optimizer_of(dataset: str) -> str:
    return "plain SGD" if dataset.endswith("_plain_sgd") else "SGD with momentum" if dataset.endswith("_sgd") else "Adam"


def kind_of_optimizer(dataset: str) -> str:
    return "sgd" if dataset.endswith("_sgd") else "adam"


def growing_of_round_8(results: dict) -> dict | None:
    """Growing three times with the ways of round 8. Where our adjusted way is one of the ways with shorter weights, which another
    round trained on the same networks, it is the summary of both rounds side by side."""
    alone, with_quiet = results["growing"].get(ADJUSTED), results["growing"].get(ADJUSTED_WITH_QUIET)
    if alone is not None and OURS_ADJUSTED in alone["ways"]:
        return alone
    return with_quiet if with_quiet is not None and OURS_ADJUSTED in with_quiet["ways"] else alone


def learning_by_place(results: dict) -> dict[tuple[str, str], dict[str, float]]:
    """(optimizer, place of the layer that grows) -> kind of neuron -> learning with the rate of before, in the rounds 6 and 7. Only
    the datasets whose first layer has room."""
    found = {}
    for name in ("6", "7"):
        summary = results["single"][name]
        groups = summary["by_rate"][FULL_RATE]["groups"]["place of the layer"]
        for optimizer in OPTIMIZERS:
            datasets = [dataset for dataset in datasets_of(summary) if optimizer_of(dataset) == optimizer and dataset not in WITHOUT_ROOM]
            for place in PLACES:
                if datasets:
                    found[optimizer, place] = {way: mean_of(groups[place], way, "learning", datasets) for way in KINDS_OF_ONE_END}
    return found


def table_by_place(results: dict) -> str:
    found = learning_by_place(results)
    lines = [f"| Kind of new neuron | {' | '.join(f'{PLACES[place]}, {optimizer}' for optimizer, place in found)} |", "| --- |" + " ---: |" * len(found)]
    means = {way: float(np.mean([one[way] for one in found.values()])) for way in KINDS_OF_ONE_END}
    for way in sorted(KINDS_OF_ONE_END, key=means.get, reverse=True):  # the kind with the highest mean of the row first
        lines.append(f"| {label_of(way)} | {' | '.join(number(one[way]) for one in found.values())} |")
    return "\n".join(lines)


def datasets_by_place(results: dict) -> str:
    """Which datasets the table by place uses, in words."""
    names = [DATASETS[dataset] for name in ("6", "7") for dataset in datasets_of(results["single"][name]) if dataset not in WITHOUT_ROOM]
    return ", ".join(names[:-1]) + " and " + names[-1]


def input_against_output(results: dict, place: str) -> str:
    """ "Adam 14.23% against 31.01%, ...": input 0 against output 0 for a growth of this place, for every optimizer."""
    found = learning_by_place(results)
    return ", ".join(f"{optimizer} {number(found[optimizer, place][INPUT_0])}% against {number(found[optimizer, place][OUTPUT_0])}%" for optimizer in OPTIMIZERS if (optimizer, place) in found)


def learning_on_the_tuning_seeds(summary: dict, way: str, kind: str) -> float | None:
    """With the same rate, the mean of the datasets of this kind of optimizer, on the two seeds that choose."""
    table = summary["on_the_tuning_seeds"][FULL_RATE]
    if way not in table:
        return None
    by_dataset = table[way]["learning"]["by_dataset"]
    return float(np.mean([value for dataset, value in by_dataset.items() if kind_of_optimizer(dataset) == kind]))


def table_of_the_choice(summary: dict) -> str:
    """The candidates of our adjusted way on the two tuning seeds, for each kind of optimizer. Bold: the highest, which was chosen."""
    values = {kind: {way: learning_on_the_tuning_seeds(summary, way, kind) for way in CANDIDATES} for kind in KINDS_OF_OPTIMIZER}
    lines = [f"| Candidate | {' | '.join(KINDS_OF_OPTIMIZER.values())} |", "| --- |" + " ---: |" * len(KINDS_OF_OPTIMIZER)]
    means = {way: float(np.mean([values[kind][way] for kind in KINDS_OF_OPTIMIZER if values[kind][way] is not None])) for way in CANDIDATES}
    for way in sorted(CANDIDATES, key=means.get, reverse=True):  # the candidate with the highest mean of the row first
        cells = []
        for kind in KINDS_OF_OPTIMIZER:
            best = max(value for value in values[kind].values() if value is not None)
            cells.append("–" if values[kind][way] is None else f"**{number(values[kind][way])}**" if values[kind][way] == best else number(values[kind][way]))
        lines.append(f"| {label_of(way)} | {' | '.join(cells)} |")
    return "\n".join(lines)


def shorter_weights_on_the_tuning_seeds(summary: dict) -> str:
    """ "−0.42 points with Adam and +0.13 with SGD for ...": what the shorter weights changed for the two new ways, on the tuning seeds."""
    parts = []
    for way, quiet in ((INPUT_0_WITH_ROOM, INPUT_0_QUIET_WITH_ROOM), (BOTH_KINDS_WITH_ROOM, BOTH_KINDS_QUIET_WITH_ROOM)):
        if learning_on_the_tuning_seeds(summary, quiet, "adam") is None:
            return "nothing that is measured yet"
        changes = [signed(learning_on_the_tuning_seeds(summary, quiet, kind) - learning_on_the_tuning_seeds(summary, way, kind)) for kind in KINDS_OF_OPTIMIZER]
        parts.append(f"{changes[0]} points with Adam and {changes[1]} with SGD for {IN_A_SENTENCE[way]}")
    return " and ".join(parts)


def best_in_a_sentence(table: dict, ways: list[str]) -> str:
    """ '"Input 0 where there is room" (32.34%)': the way with the highest learning of a table."""
    best = sorted_by(table, ways, "learning")[0]
    return f"{IN_A_SENTENCE[best]} ({number(mean_of(table, best, 'learning'))}%)"


WAYS_OF_THE_SITUATIONS = (OURS_ADJUSTED, OUTPUT_0, OURS, GRADMAX_THEN_RANDOM, GRADMAX)


def row_of_a_situation(name: str, table: dict, ways_of_the_round: list[str], columns: list[str], datasets: list[str] | None = None) -> str:
    """One row of table_of_situations: learning of the five main ways, in the order of *columns* (bold: the highest of them), and the
    way of the round that learned the most, with its learning."""
    values = [mean_of(table, way, "learning", datasets) for way in columns]
    cells = [f"**{number(value, 1)}**" if value == max(values) else number(value, 1) for value in values]
    best = sorted_by(table, ways_of_the_round, "learning", datasets)[0]
    return f"| {name} | {' | '.join(cells)} | {label_of(best)} ({number(mean_of(table, best, 'learning', datasets), 1)}) |"


def table_of_situations(growing: dict) -> str:
    """Where each way is ahead when a network grows three times: one row for every learning rate after a growth, for every number
    of hidden layers and for the datasets where the order is another one. The last column: the highest of all ways of round 8."""
    ways = [way for way in SHOWN_IN_ROUND_8 if way in table_of(growing, FULL_RATE)]
    columns = from_the_best(growing, list(WAYS_OF_THE_SITUATIONS))  # by the first row: the same rate, all datasets
    lines = [f"| Situation | {' | '.join(label_of(way) for way in columns)} | Highest of all ways of round 8 |", "| --- |" + " ---: |" * len(columns) + " --- |"]
    for rate in growing["rates"]:
        lines.append(row_of_a_situation(RATES_IN_ROWS[rate], table_of(growing, rate), ways, columns))
    lines.append(row_of_a_situation(RATES_IN_ROWS[None], table_of(growing, None), ways, columns))
    for depth, table in growing["by_rate"][FULL_RATE]["by_depth"].items():
        lines.append(row_of_a_situation(f"The same rate, {HIDDEN_LAYERS[depth]}", table, ways, columns))
    full = table_of(growing, FULL_RATE)
    for dataset in ("made_up_plain_sgd", "text_plain_sgd"):
        lines.append(row_of_a_situation(f"The same rate, {DATASETS[dataset]}", full, ways, columns, [dataset]))
    return "\n".join(lines)


def leads_in_a_sentence(table: dict, way: str, reference: str, datasets: list[str]) -> str:
    """ "+0.68 points on Fashion-MNIST with plain SGD, ...": how much more a way learned than a reference, dataset by dataset."""
    return ", ".join(f"{signed(of_dataset(table, way, 'learning', dataset) - of_dataset(table, reference, 'learning', dataset))} on {DATASETS[dataset]}" for dataset in datasets)


def by_depth_in_a_sentence(summary: dict, way: str, reference: str) -> str:
    """ "37.6% against 34.7% with 1 hidden layer, ...": learning of a way against that of a reference, for every number of hidden
    layers, with the same rate."""
    by_depth = summary["by_rate"][FULL_RATE]["by_depth"]
    return ", ".join(f"{number(table[way]['learning']['mean'], 1)}% against {number(table[reference]['learning']['mean'], 1)}% with {HIDDEN_LAYERS[depth]}" for depth, table in by_depth.items())


def check_round_8(results: dict) -> None:
    """What the answers of round 8 and of the whole report say in words."""
    growing = growing_of_round_8(results)
    full, lowest, by_depth = table_of(growing, FULL_RATE), table_of(growing, growing["rates"][-1]), growing["by_rate"][FULL_RATE]["by_depth"]
    for rate in (FULL_RATE, None):
        for reference in KINDS_OF_GRADMAX.values():
            assert verdict_of(growing, rate, reference, OURS_ADJUSTED, "end") == "better", f"our adjusted way is not better than {reference} with the rate {rate}"
        for reference in (OURS, OUTPUT_0):
            assert verdict_of(growing, rate, reference, OURS_ADJUSTED, "end") == "no", f"our adjusted way is clearly different from {reference} with the rate {rate}"
    assert mean_of(full, OUTPUT_0, "learning") > mean_of(full, OURS_ADJUSTED, "learning") > mean_of(full, OURS, "learning") > max(mean_of(full, reference, "learning") for reference in KINDS_OF_GRADMAX.values())
    with_sgd = [dataset for dataset in datasets_of(growing) if kind_of_optimizer(dataset) == "sgd" and dataset not in WITHOUT_ROOM]
    ahead = [dataset for dataset in with_sgd if of_dataset(full, OURS_ADJUSTED, "learning", dataset) > of_dataset(full, OUTPUT_0, "learning", dataset)]
    assert sorted(set(with_sgd) - set(ahead)) == ["text_plain_sgd"], "with SGD our adjusted way is not ahead of output 0 everywhere but on the text"
    assert mean_of(full, OURS, "learning", ["made_up_plain_sgd"]) > mean_of(full, OURS_ADJUSTED, "learning", ["made_up_plain_sgd"]), "our copies do not lead on the made-up numbers with plain SGD"
    assert mean_of(lowest, OURS_ADJUSTED, "learning") > mean_of(lowest, OURS, "learning") + 5, "with the lowest rate our adjusted way is not far ahead of our copies"
    assert sorted_by(lowest, [way for way in SHOWN_IN_ROUND_8 if way in lowest], "learning")[0] != OURS_ADJUSTED, "with the lowest rate our adjusted way leads, the text says that another way does"
    leads = [by_depth[depth][OURS_ADJUSTED]["learning"]["mean"] - by_depth[depth][GRADMAX_THEN_RANDOM]["learning"]["mean"] for depth in ("1", "2", "4")]
    assert leads[2] > leads[1] > leads[0] > 0, "the lead of our adjusted way over GradMax, then random does not grow with the number of hidden layers"
    counts = growing.get("not_a_number", {})
    assert not counts.get(OURS, {}).get(FULL_RATE, 0), "our copies ended as not a number in a network of round 8"
    assert all(counts.get(reference, {}).get(FULL_RATE, 0) > counts.get(OURS_ADJUSTED, {}).get(FULL_RATE, 0) for reference in KINDS_OF_GRADMAX.values()), "a kind of GradMax failed no more often than our adjusted way"
    assert learning_of_the_big_network(growing, datasets_of(growing)) > mean_of(full, OURS_ADJUSTED, "learning"), "our adjusted way ends lower than big from the start"


# ---------------------------------------------------------------- round 9: a little forgetting on purpose

OUTPUT_LENGTHS = {OUTPUT_0: 0.0, "random_with_output_x0.03": 0.03, "random_with_output_x0.1": 0.1, "random_with_output_x0.3": 0.3, "random": 1.0}  # s of every way
UNIT_OF_THE_SHAPE = "random_with_output_x0.1"  # the calculated shape s² gives ratios; the pictures and tables set it to the measured value of this way
SHARES_OF_NEW_NEURONS = {"0.25": "N/4", "1": "N", "4": "4N"}
RATE_COLORS = {FULL_RATE: "#0a4fa3", "0.3": LEARNING_COLOR, "0.1": "#9bbce8"}
NAMES_OF_THE_RATES = {FULL_RATE: "the same rate", "0.3": "0.3 times the rate", "0.1": "0.1 times the rate"}
RATES_IN_TITLES = {FULL_RATE: "1 ×", "0.3": "0.3 ×", "0.1": "0.1 ×"}


def name_of_an_output(way: str) -> str:
    length = OUTPUT_LENGTHS[way]
    return "s = 0 (Random, output 0)" if length == 0 else "s = 1 (Random neurons)" if length == 1 else f"s = {length:g}"


def datasets_of_a_kind(summary: dict, kind: str) -> list[str]:
    return [dataset for dataset in datasets_of(summary) if kind_of_optimizer(dataset) == kind]


def learning_of_a_kind(summary: dict, rate: str, way: str, kind: str) -> float:
    return mean_of(table_of(summary, rate), way, "learning", datasets_of_a_kind(summary, kind))


def best_output(summary: dict, rate: str, kind: str) -> str:
    """The way of OUTPUT_LENGTHS that learned the most with this rate, the mean of the datasets of this kind of optimizer."""
    learned = {way: learning_of_a_kind(summary, rate, way, kind) for way in OUTPUT_LENGTHS}
    return max(learned, key=learned.get)


def table_of_little_outputs(summary: dict) -> str:
    """Learning at the end for every length of the outgoing weights, for each kind of optimizer and each rate. Bold: the highest of
    a column among the random neurons. Below them our copies and random neurons with input 0."""
    columns = [(kind, rate) for kind in KINDS_OF_OPTIMIZER for rate in summary["rates"]]
    titles = [f"{'Adam' if kind == 'adam' else 'SGD'}, {RATES_IN_TITLES[rate]}" for kind, rate in columns]
    lines = [f"| Outgoing weights of a new neuron | {' | '.join(titles)} |", "| --- |" + " ---: |" * len(columns)]
    best = {column: best_output(summary, column[1], column[0]) for column in columns}
    for way in OUTPUT_LENGTHS:
        cells = [f"**{number(learning_of_a_kind(summary, rate, way, kind))}**" if best[kind, rate] == way else number(learning_of_a_kind(summary, rate, way, kind)) for kind, rate in columns]
        lines.append(f"| {name_of_an_output(way)} | {' | '.join(cells)} |")
    for way in (OURS, INPUT_0):
        lines.append(f"| *{label_of(way)}* | {' | '.join(number(learning_of_a_kind(summary, rate, way, kind)) for kind, rate in columns)} |")
    return "\n".join(lines)


def jump_of(summary: dict, way: str, share: str | None = None) -> float:
    """The loss right after adding, above the loss before, in % of it: the mean of the datasets. *share*: only the growths with so
    many new neurons for every old one."""
    if share is None:
        return mean_of(table_of(summary, FULL_RATE), way, "jump")
    return summary["by_rate"][FULL_RATE]["groups"]["new neurons for every old one"][share][way]["jump"]["mean"]


def table_of_forgetting_by_output(summary: dict) -> str:
    """The forgetting at the moment of adding for every length of the outgoing weights and every number of new neurons, and how it
    stands against the forgetting of s = 0.1: measured, and calculated as s² / 0.1²."""
    unit = jump_of(summary, UNIT_OF_THE_SHAPE)
    lines = [f"| Outgoing weights | {' | '.join(f'{share} new neurons' for share in SHARES_OF_NEW_NEURONS.values())} | All | Against s = 0.1, measured | Against s = 0.1, calculated |",
             "| --- |" + " ---: |" * (len(SHARES_OF_NEW_NEURONS) + 3)]
    for way, length in OUTPUT_LENGTHS.items():
        if length == 0:
            continue
        cells = [number(jump_of(summary, way, share)) for share in SHARES_OF_NEW_NEURONS] + [number(jump_of(summary, way)), number(jump_of(summary, way) / unit), f"{(length / OUTPUT_LENGTHS[UNIT_OF_THE_SHAPE]) ** 2:g}"]
        lines.append(f"| {name_of_an_output(way)} | {' | '.join(cells)} |")
    return "\n".join(lines)


def chart_of_little_outputs(results: dict) -> None:
    """Round 9: learning (top) and forgetting at the moment of adding (bottom) against the length of the outgoing weights of random
    new neurons, with Adam (left) and with SGD (right). The forgetting has its own zoom: s = 1 is far above the picture."""
    summary = results.get("little_output")
    if summary is None:
        return
    ways, places = list(OUTPUT_LENGTHS), range(len(OUTPUT_LENGTHS))
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH * 1.25, 6.4), sharex=True)
    for column, (kind, title) in enumerate((("adam", "Adam"), ("sgd", "SGD, with and without momentum"))):
        datasets = datasets_of_a_kind(summary, kind)
        top, bottom = axes[0][column], axes[1][column]
        for rate in summary["rates"]:
            top.plot(places, [learning_of_a_kind(summary, rate, way, kind) for way in ways], color=RATE_COLORS[rate], lw=2, marker="o", label=NAMES_OF_THE_RATES[rate])
        line_of_no_new_neurons(top)
        top.set_title(f"{title}, {COUNTS[len(datasets)]} datasets", fontsize=10)
        measured = [mean_of(table_of(summary, FULL_RATE), way, "jump", datasets) for way in ways]
        unit = measured[ways.index(UNIT_OF_THE_SHAPE)]
        calculated = [unit * (OUTPUT_LENGTHS[way] / OUTPUT_LENGTHS[UNIT_OF_THE_SHAPE]) ** 2 for way in ways]
        shown = len(ways) - 1  # s = 1 is far above the picture
        bottom.plot(places[:shown], calculated[:shown], color=INK, lw=1.6, marker="o", ms=3.5, label="calculated: s²")
        bottom.plot(places[:shown], measured[:shown], color=FORGETTING_COLOR, lw=0, marker="s", ms=7, label="measured")
        bottom.set_ylim(min(0.0, min(measured[:shown])) - 0.05 * max(measured[:shown]), 1.25 * max(measured[:shown]))
        bottom.annotate(f"s = 1: {measured[-1]:,.0f}%\n(above the picture)", (places[-1], 0.5 * bottom.get_ylim()[1]), ha="center", va="center", fontsize=8.5, color=FORGETTING_COLOR)
        bottom.set_xticks(list(places), [f"{OUTPUT_LENGTHS[way]:g}" for way in ways])
        bottom.set_xlabel("s: length of the outgoing weights of a new neuron,\nin lengths of an old one (0 = Random, output 0)", fontsize=9)
    axes[0][0].set_ylabel("learning at the end, in % of the loss before\n(0 = the same network without new neurons)", fontsize=9)
    axes[1][0].set_ylabel("forgetting at the moment of adding,\nin % of the loss before", fontsize=9)
    axes[0][0].legend(fontsize=8.5, loc="lower left")
    axes[1][0].legend(fontsize=8.5, loc="upper left")
    figure.tight_layout()
    save_chart(figure, "046-a-little-output.png")


def best_outputs_in_a_sentence(summary: dict, kind: str) -> str:
    """ "s = 0 with the same rate (10.2%), s = 0.1 with 0.3 times the rate (8.1% against 7.9% for s = 0), ...": the length that learned
    the most with every rate, next to s = 0."""
    parts = []
    for rate in summary["rates"]:
        best = best_output(summary, rate, kind)
        learned = f"{number(learning_of_a_kind(summary, rate, best, kind))}%"
        against = "" if best == OUTPUT_0 else f" against {number(learning_of_a_kind(summary, rate, OUTPUT_0, kind))}% for s = 0"
        parts.append(f"s = {OUTPUT_LENGTHS[best]:g} with {NAMES_OF_THE_RATES[rate]} ({learned}{against})")
    return ", ".join(parts)


def datasets_where_a_little_output_leads(summary: dict, rate: str, way: str, kind: str) -> str:
    """ "ahead in two of four datasets, behind in none": the way against s = 0 in the datasets of one kind of optimizer."""
    better, worse = datasets_where(summary, rate, OUTPUT_0, way, "learning")
    datasets = datasets_of_a_kind(summary, kind)
    return f"clearly ahead in {count_of([name for name in better if name in datasets])} of {COUNTS[len(datasets)]} datasets, clearly behind in {count_of([name for name in worse if name in datasets])}"


def jump_of_a_kind(summary: dict, way: str, kind: str) -> float:
    return mean_of(table_of(summary, FULL_RATE), way, "jump", datasets_of_a_kind(summary, kind))


def by_output_in_a_sentence(summary: dict, kind: str, minus_forgetting: bool) -> str:
    """ "13.8% for s = 0, 13.9% for s = 0.03, ...": learning with the same rate for every length, or learning minus the forgetting at
    the moment of adding."""
    parts = []
    for way, length in OUTPUT_LENGTHS.items():
        value = learning_of_a_kind(summary, FULL_RATE, way, kind) - (jump_of_a_kind(summary, way, kind) if minus_forgetting else 0.0)
        parts.append(f"{number(value, 1)}% for s = {length:g}")
    return ", ".join(parts)


def shape_by_kind_in_a_sentence(summary: dict) -> str:
    """ "with Adam 304% measured against 269% calculated, with SGD 88% against 57%": the forgetting at s = 0.3, where the calculated
    shape is set to the measured value at s = 0.1 of the same kind of optimizer."""
    parts = []
    for kind, name in (("adam", "Adam"), ("sgd", "SGD")):
        measured, unit = jump_of_a_kind(summary, "random_with_output_x0.3", kind), jump_of_a_kind(summary, UNIT_OF_THE_SHAPE, kind)
        parts.append(f"with {name} {number(measured, 0)}% measured against {number(9 * unit, 0)}% calculated")
    return ", ".join(parts)


def check_little_outputs(summary: dict | None) -> None:
    """What the answer of round 9 says in words."""
    if summary is None:
        return
    unit = jump_of(summary, UNIT_OF_THE_SHAPE)
    assert 6.5 < jump_of(summary, "random_with_output_x0.3") / unit < 12 and 0.06 < jump_of(summary, "random_with_output_x0.03") / unit < 0.12, "the forgetting does not rise with the square of s"
    assert jump_of(summary, "random") / unit < 100, "at s = 1 the forgetting is not below the calculated shape"
    by_share = [jump_of(summary, UNIT_OF_THE_SHAPE, share) for share in SHARES_OF_NEW_NEURONS]
    assert by_share[0] < by_share[1] < by_share[2] and 2.5 < by_share[2] / by_share[1] < 5.5, "the forgetting does not rise with the number of new neurons as calculated"
    measured_against_calculated = (jump_of(summary, "random_with_output_x0.3") / unit / 9, jump_of(summary, "random_with_output_x0.03") / unit / 0.09, by_share[2] / by_share[1] / 4, by_share[0] / by_share[1] / 0.25)
    assert all(0.7 < ratio < 1.3 for ratio in measured_against_calculated), "a measured ratio of the forgetting is more than 30% away from the calculated one"
    gain_with_sgd = learning_of_a_kind(summary, FULL_RATE, "random_with_output_x0.3", "sgd") - learning_of_a_kind(summary, FULL_RATE, OUTPUT_0, "sgd")
    assert 0.25 < gain_with_sgd < 0.75, "with SGD the gain of s = 0.3 at the end is not about half a point"
    for kind in KINDS_OF_OPTIMIZER:
        silent = learning_of_a_kind(summary, FULL_RATE, OUTPUT_0, kind)
        for way, length in OUTPUT_LENGTHS.items():
            if length >= 0.1:
                assert learning_of_a_kind(summary, FULL_RATE, way, kind) - jump_of_a_kind(summary, way, kind) < silent, f"with {kind}, learning minus forgetting of {way} is above that of output 0"
    assert learning_of_a_kind(summary, FULL_RATE, "random_with_output_x0.3", "sgd") > learning_of_a_kind(summary, FULL_RATE, OUTPUT_0, "sgd"), "with SGD a little output does not learn more at the end"
    assert learning_of_a_kind(summary, FULL_RATE, "random_with_output_x0.3", "adam") < learning_of_a_kind(summary, FULL_RATE, OUTPUT_0, "adam") + 0.5, "with Adam a little output learns clearly more at the end"
    assert all(learning_of_a_kind(summary, FULL_RATE, "random", kind) < learning_of_a_kind(summary, FULL_RATE, OUTPUT_0, kind) for kind in KINDS_OF_OPTIMIZER), "random neurons at full length learn more than with output 0"


def facts_of_little_outputs(results: dict) -> dict[str, str]:
    summary = results.get("little_output")
    names = ("little_learning_with_adam", "little_learning_with_sgd", "little_minus_forgetting_with_adam", "little_minus_forgetting_with_sgd", "little_shape_by_kind","table_little_outputs", "table_forgetting_by_output", "little_networks", "little_seeds", "little_datasets", "little_best_with_adam", "little_best_with_sgd",
             "little_jumps", "little_ratio_of_0_3", "little_ratio_of_0_03", "little_ratio_of_1", "little_by_share", "little_sgd_0_3_against_0", "little_input_0_with_sgd")
    if summary is None:
        return {name: NOTHING_YET for name in names}
    unit = jump_of(summary, UNIT_OF_THE_SHAPE)
    by_share = [jump_of(summary, UNIT_OF_THE_SHAPE, share) for share in SHARES_OF_NEW_NEURONS]
    return {
        "table_little_outputs": table_of_little_outputs(summary), "table_forgetting_by_output": table_of_forgetting_by_output(summary),
        "little_networks": str(summary["networks_in_the_tables"]), "little_seeds": seeds_of(summary), "little_datasets": COUNTS[len(datasets_of(summary))],
        "little_best_with_adam": best_outputs_in_a_sentence(summary, "adam"), "little_best_with_sgd": best_outputs_in_a_sentence(summary, "sgd"),
        "little_jumps": ", ".join(f"{number(jump_of(summary, way))}% for s = {length:g}" for way, length in OUTPUT_LENGTHS.items() if length),
        "little_ratio_of_0_3": number(jump_of(summary, "random_with_output_x0.3") / unit, 1), "little_ratio_of_0_03": number(jump_of(summary, "random_with_output_x0.03") / unit, 2),
        "little_ratio_of_1": f"{jump_of(summary, 'random') / unit:,.0f}",
        "little_by_share": " : ".join(number(value / by_share[1], 2) for value in by_share),
        "little_sgd_0_3_against_0": datasets_where_a_little_output_leads(summary, FULL_RATE, "random_with_output_x0.3", "sgd"),
        "little_input_0_with_sgd": number(learning_of_a_kind(summary, FULL_RATE, INPUT_0, "sgd")),
        "little_shape_by_kind": shape_by_kind_in_a_sentence(summary),
        "little_learning_with_adam": by_output_in_a_sentence(summary, "adam", False), "little_learning_with_sgd": by_output_in_a_sentence(summary, "sgd", False),
        "little_minus_forgetting_with_adam": by_output_in_a_sentence(summary, "adam", True), "little_minus_forgetting_with_sgd": by_output_in_a_sentence(summary, "sgd", True),
    }


def chosen_ways(summary: dict) -> dict[str, str]:
    """Kind of optimizer -> the way that our adjusted way repeats there."""
    chosen = summary["our_adjusted_way"]
    assert chosen["sgd"] == chosen["plain_sgd"], "the choice knows one way for SGD with and without momentum"
    return {"adam": chosen["adam"], "sgd": chosen["sgd"]}


def facts_of_round_8(results: dict) -> dict[str, str]:
    """Round 8: the look by layer, the choice of our adjusted way, and growing three times with it."""
    growing = growing_of_round_8(results)
    full, datasets, chosen = table_of(growing, FULL_RATE), datasets_of(growing), chosen_ways(growing)
    ways = [way for way in SHOWN_IN_ROUND_8 if way in full]
    found = {
        "table_by_place": table_by_place(results), "datasets_by_place": datasets_by_place(results),
        "first_layer_input_against_output": input_against_output(results, "first layer"), "later_layers_input_against_output": input_against_output(results, "later layer"),
        "table_of_the_choice": table_of_the_choice(results["growing"].get(ADJUSTED_WITH_QUIET) or growing),
        "shorter_weights_on_the_tuning_seeds": shorter_weights_on_the_tuning_seeds(results["growing"].get(ADJUSTED_WITH_QUIET) or growing),
        "chosen_with_adam": label_of(chosen["adam"]), "chosen_with_sgd": label_of(chosen["sgd"]),
        "partial_round_8": partial_line(results["growing"][ADJUSTED], "round 8, growing three times"),
        "round8_datasets": COUNTS[len(datasets)], "round8_networks": str(growing["networks_in_the_tables"]), "round8_seeds": seeds_of(growing),
        "round8_failures": failures_in_a_sentence(growing, WAYS_OF_THE_ANSWER_OF_ROUND_8),
        "round8_lead_over_output_0": signed(mean_lead_of(growing, FULL_RATE, OUTPUT_0, OURS_ADJUSTED, "end")),
        "round8_sgd_against_output_0": leads_in_a_sentence(full, OURS_ADJUSTED, OUTPUT_0, [dataset for dataset in datasets if kind_of_optimizer(dataset) == "sgd" and dataset not in WITHOUT_ROOM]),
        "round8_choice_on_the_tuning_seeds": signed(learning_on_the_tuning_seeds(growing, chosen["sgd"], "sgd") - learning_on_the_tuning_seeds(growing, OUTPUT_0, "sgd")),
        "round8_at_a_third": means_in_a_sentence(table_of(growing, "0.3"), (OURS_ADJUSTED, OURS), "learning"),
        "table_of_situations": table_of_situations(growing),
        "round8_best_at_the_lowest_rate": best_in_a_sentence(table_of(growing, growing["rates"][-1]), ways),
        "round8_made_up_with_plain_sgd": means_in_a_sentence(full, (OURS, OURS_ADJUSTED), "learning", ["made_up_plain_sgd"]),
        "round8_by_depth": by_depth_in_a_sentence(growing, OURS_ADJUSTED, GRADMAX_THEN_RANDOM),
        "round8_by_depth_of_ours": by_depth_in_a_sentence(growing, OURS_ADJUSTED, OURS),
        "table_round_8": table_by_way(full, datasets, from_the_best(growing, ways), "learning", references=growing_references(growing, datasets)),
        "table_round_8_against": table_of_one_way_against(growing, OURS_ADJUSTED, from_the_best(growing, list(REFERENCES_OF_ROUND_8)), "end"),
        "table_round_8_leads": table_of_leads(growing, FULL_RATE, OURS_ADJUSTED, from_the_best(growing, list(REFERENCES_OF_ROUND_8)), "end"),
        "table_round_8_accuracy": table_of_accuracy(growing, from_the_best(growing, [way for way in WAYS_OF_THE_ANSWER_OF_ROUND_8 if way in full], "accuracy")),
        "table_round_8_by_depth": table_by_depth(growing, FULL_RATE, from_the_best(growing, ways), "learning"),
        "table_round_8_failures": table_of_failures(growing, from_the_best(growing, ways)), "round8_where_it_failed": datasets_of_the_failures(growing),
        "round8_means": means_in_a_sentence(full, WAYS_OF_THE_ANSWER_OF_ROUND_8, "learning"),
        "round8_best_rate": means_in_a_sentence(table_of(growing, None), WAYS_OF_THE_ANSWER_OF_ROUND_8, "learning"),
        "round8_lowest_rate": means_in_a_sentence(table_of(growing, growing["rates"][-1]), WAYS_OF_THE_ANSWER_OF_ROUND_8, "learning"),
        "round8_adjusted": number(mean_of(full, OURS_ADJUSTED, "learning")), "round8_ours": number(mean_of(full, OURS, "learning")),
        "round8_gradmax": number(mean_of(full, GRADMAX, "learning")), "round8_gradmax_then_random": number(mean_of(full, GRADMAX_THEN_RANDOM, "learning")),
        "round8_gradmax_then_input_0": number(mean_of(full, GRADMAX_THEN_INPUT_0, "learning")), "round8_output_0": number(mean_of(full, OUTPUT_0, "learning")),
        "round8_big": number(learning_of_the_big_network(growing, datasets)),
    }
    for name, reference in (*KINDS_OF_GRADMAX.items(), ("ours", OURS), ("output_0", OUTPUT_0)):
        found[f"round8_adjusted_against_{name}"] = against_in_words(growing, FULL_RATE, OURS_ADJUSTED, reference, "end")
        found[f"round8_best_adjusted_against_{name}"] = against_in_words(growing, None, OURS_ADJUSTED, reference, "end")
    for name, reference in KINDS_OF_GRADMAX.items():
        found[f"round8_ours_against_{name}"] = against_in_words(growing, FULL_RATE, OURS, reference, "end")
    return found


def facts_of_one_growth_with_our_adjusted_way(results: dict) -> dict[str, str]:
    """One growth. With Adam our adjusted way is "Random, output 0", which round 6 trained: its numbers on the datasets with Adam.
    With SGD it has shorter weights, which no round of the single growth trained on the judged seeds: no numbers."""
    summary = results["single"]["6"]
    full, with_adam = table_of(summary, FULL_RATE), [dataset for dataset in datasets_of(summary) if kind_of_optimizer(dataset) == "adam"]
    assert chosen_ways(growing_of_round_8(results))["adam"] == OUTPUT_0, "the text on one growth says that our adjusted way is Random, output 0 with Adam"
    ways = (OUTPUT_0, OURS, GRADMAX_THEN_RANDOM, GRADMAX)
    assert sorted_by(full, list(ways), "learning", with_adam)[0] == OUTPUT_0, "Random, output 0 does not learn the most in one growth with Adam"
    return {"one_growth_with_adam": means_in_a_sentence(full, ways, "learning", with_adam), "one_growth_datasets_with_adam": COUNTS[len(with_adam)]}


def facts(results: dict) -> dict[str, str]:
    return (facts_of_the_single_growth(results) | facts_of_growing(results) | facts_of_plain_sgd(results) | facts_of_the_answers(results)
            | facts_of_the_answer_of_plain_sgd(results) | facts_of_round_8(results) | facts_of_one_growth_with_our_adjusted_way(results) | facts_of_five_growths(results)
            | facts_of_little_outputs(results) | facts_of_the_plain_result(results))


IDEAS_OF_ROUND_3 = ("half_active", "random_where_the_layer_listens", "mirror", "mirror_0.3", "mix_of_the_old_ones")  # where a new neuron looks, from the weights
OTHER_KINDS = (OUTPUT_0, GRADMAX, GRADMAX_THEN_RANDOM, OURS)  # what "Random, input 0" is compared with in round 4


def lead_of(summary: dict, rate: str | None, way: str, reference: str, grade: str, datasets: list[str] | None = None) -> float:
    """How much higher the way is than the reference in this grade, the mean of the datasets."""
    table = table_of(summary, rate)
    return mean_of(table, way, grade, datasets) - mean_of(table, reference, grade, datasets)


def largest_lead_of_an_idea(three: dict) -> float:
    """Round 3: the largest lead over a plain random direction of an idea that is better by the rule, over all rates."""
    return max(lead_of(three, rate, idea, OUTPUT_0, "learning") for rate in three["rates"] for idea in IDEAS_OF_ROUND_3
               if verdict_of(three, rate, OUTPUT_0, idea, "learning") == "better")


def check_round_2(two: dict) -> None:
    table = table_of(two, None)
    without_output = relatives_of(table, 0.0)
    for dataset in datasets_of(two):
        assert all(abs(of_dataset(table, way, "change", dataset)) < 1e-6 for _, way in without_output), f"a relative with output 0 forgets in {dataset}"
    learning = {difference: mean_of(table, way, "learning", ["made_up"]) for difference, way in without_output}
    assert learning[0.0] == min(learning.values()), "exact twins do not learn the least"
    assert all(abs(learning[difference] - learning[math.inf]) < 0.5 for difference in learning if difference >= 1), "learning does not level off from d = 1"
    assert learning[0.0] < learning[0.1] < learning[0.3] < learning[1.0], "learning does not rise with the difference"
    share = max(difference_and_share_of(way)[1] for way in table if is_relative(way))
    for difference, way in relatives_of(table, share):
        assert mean_of(table, way, "learning", ["made_up"]) < learning[difference] and mean_of(table, way, "change", ["made_up"]) > 0, "a part of the output is a gain"


def check_round_3(three: dict) -> None:
    for idea in IDEAS_OF_ROUND_3:
        assert verdict_of(three, FULL_RATE, OUTPUT_0, idea, "learning") != "better", f"{idea} is better than a random direction with the full rate"
    assert largest_lead_of_an_idea(three) < 0.25
    for rate in three["rates"]:
        for longer in ("random_without_output_x2", "random_without_output_x4"):
            assert verdict_of(three, rate, OUTPUT_0, longer, "learning") == "worse", f"{longer} is not worse with the rate {rate}"


def check_rounds_4_and_5(results: dict) -> None:
    four, five = results["single"]["4"], results["single"]["5"]
    adam, sgd = groups_of_the_explorations(results).values()
    slowest = four["rates"][-1]
    for other in (INPUT_0, GRADMAX, GRADMAX_THEN_RANDOM, OURS):
        assert lead_of(four, FULL_RATE, OUTPUT_0, other, "learning", adam) > 0, f"with Adam and the full rate, output 0 is not ahead of {other}"
    for other in OTHER_KINDS:
        assert all(lead_of(four, rate, INPUT_0, other, "learning", sgd) > 0 for rate in four["rates"]), f"with SGD, input 0 is not ahead of {other} with every rate"
        assert lead_of(four, slowest, INPUT_0, other, "learning", adam) > 0, f"with Adam and the lowest rate, input 0 is not ahead of {other}"
    lengths = ways_by_length(results, INPUT_0)
    dips = [of_the_explorations(results, place, FULL_RATE, "dip", adam) for place in lengths.values()]
    learning_with_the_lowest_rate = [of_the_explorations(results, place, slowest, "learning", adam) for place in lengths.values()]
    learning_with_the_full_rate = [of_the_explorations(results, place, FULL_RATE, "learning", adam) for place in lengths.values()]
    assert dips == sorted(dips) and learning_with_the_lowest_rate == sorted(learning_with_the_lowest_rate), "dip or learning does not rise with the length"
    assert learning_with_the_full_rate[0] > learning_with_the_full_rate[-1], "with the full rate the longest end does not learn less than the shortest"
    for rate in five["rates"]:
        table = table_of(five, rate)
        for dataset in datasets_of(five):
            kinds = sorted(of_dataset(table, way, "learning", dataset) for way in (OUTPUT_0, INPUT_0))
            assert kinds[0] <= of_dataset(table, BOTH_KINDS, "learning", dataset) <= kinds[1], f"half and half is not between the kinds in {dataset} with the rate {rate}"
        assert abs(lead_of(five, rate, "random_without_input_orthogonal", INPUT_0, "learning")) < 0.5
        assert lead_of(five, rate, "random_without_input_x0.1", INPUT_0, "learning", sgd) < 0, "short outgoing weights are not behind with SGD"


def check_random_neurons_of_round_1(one: dict) -> None:
    """The caption of Figure 7: random neurons end above zero with the same rate and below zero with the lowest one."""
    assert mean_of(table_of(one, FULL_RATE), "random", "learning") > 0 > mean_of(table_of(one, one["rates"][-1]), "random", "learning")
    assert mean_of(table_of(one, FULL_RATE), "random", "jump") > 100


def check_round_1(one: dict) -> None:
    full, best, datasets = table_of(one, FULL_RATE), table_of(one, None), datasets_of(one)
    ways = shown(one, SHOWN_IN_ROUND_1)
    order = sorted_by(full, ways, "learning")
    assert order[0] == OUTPUT_0, f"{order[0]} learned the most in round 1"
    assert order.index(OURS) < len(order) / 2, "our copies are not in the upper half"
    assert verdict_of(one, FULL_RATE, OURS, OUTPUT_0, "learning") == "better", "output 0 is not clearly ahead of our copies"
    assert all(mean_of(full, OURS, "learning") > mean_of(full, way, "learning") for way in (GRADMAX, "opposite_pairs", "net2net_with_noise", "net2net"))
    assert mean_of(full, "net2net", "learning") < 0, "exact copies do not end below zero"
    assert all(mean_of(best, way, "learning") < mean_of(full, way, "learning") for way in (OUTPUT_0, OURS, GRADMAX)), "a best rate is not smaller"
    for way in ways:
        for dataset in datasets:
            assert of_dataset(full, way, "dip", dataset) > 0, f"{way} does not dip in {dataset}"
    real = [name for name in datasets if name != "made_up"]
    assert all(of_dataset(full, way, "dip", name) < 10 for way in (OUTPUT_0, GRADMAX, "net2net", OURS) for name in real), "a dip on real data is not small"
    assert all(abs(of_dataset(full, OURS, "dip", name) - of_dataset(full, "net2net", "dip", name)) < 1 for name in real), "our copies do not dip as exact copies"
    assert abs(of_dataset(full, OURS, "dip", "made_up") / of_dataset(full, "net2net", "dip", "made_up") - 1) < 0.05
    for way in ways:  # what should not jump: rounding only, and the little noise of Net2Net below a hundredth of a percent
        if way not in (OURS, "copies_with_a_fixed_difference", "random"):
            assert all(abs(of_dataset(full, way, "jump", name)) < (0.01 if way == "net2net_with_noise" else 1e-4) for name in datasets), f"{way} jumps"


def check_round_6(six: dict) -> None:
    full, datasets = table_of(six, FULL_RATE), datasets_of(six)
    assert sorted_by(full, shown(six, SHOWN_IN_ROUND_6), "learning")[0] == ONE_END_AT_ZERO, "One end at zero did not learn the most in round 6"
    with_adam, with_sgd = [name for name in datasets if name not in WITH_SGD], [name for name in datasets if name in WITH_SGD]
    assert mean_of(full, OUTPUT_0, "learning", with_adam) > mean_of(full, INPUT_0, "learning", with_adam), "with Adam output 0 is not ahead"
    assert mean_of(full, INPUT_0, "learning", with_sgd) > mean_of(full, OUTPUT_0, "learning", with_sgd), "with SGD input 0 is not ahead"
    assert all(mean_of(full, OURS, "learning") > mean_of(full, way, "learning") for way in ("net2net_with_noise",)), "our copies are not ahead of Net2Net with noise"
    for other in (GRADMAX, GRADMAX_THEN_RANDOM, OURS):
        assert lead_of(six, None, ONE_END_AT_ZERO, other, "learning") > 0, f"with the best rates One end at zero is behind {other}"


def check_growing(growing: dict) -> None:
    full, datasets = table_of(growing, FULL_RATE), datasets_of(growing)
    assert verdict_of(growing, FULL_RATE, GRADMAX, OURS, "end") == "better", "our copies are not better than GradMax when growing several times"
    for way in (OUTPUT_0, ONE_END_AT_ZERO):
        assert mean_of(full, way, "learning") > mean_of(full, OURS, "learning") > mean_of(full, GRADMAX, "learning"), f"{way} does not end lower than our copies and GradMax"
    assert mean_of(full, OURS, "learning") > mean_of(full, GRADMAX_THEN_RANDOM, "learning") > mean_of(full, GRADMAX, "learning")
    assert all(learning_of_the_big_network(growing, datasets) > mean_of(full, way, "learning") for way in shown(growing, SHOWN_IN_GROWING)), "a way ends lower than big from the start"


def check_round_7(single: dict, growing: dict) -> None:
    """Plain SGD: what the answer of round 7 says in words."""
    full = table_of(growing, FULL_RATE)
    assert verdict_of(growing, FULL_RATE, GRADMAX, OURS, "end") == "better", "with plain SGD our copies are not better than GradMax when growing several times"
    assert verdict_of(growing, FULL_RATE, GRADMAX_THEN_RANDOM, OURS, "end") == "no", "with plain SGD our copies are clearly different from GradMax, then random"
    assert all(mean_of(full, OURS, "learning") > mean_of(full, reference, "learning") for reference in KINDS_OF_GRADMAX.values()), "a kind of GradMax ends lower than our copies"
    assert mean_of(full, OUTPUT_0, "learning") > mean_of(full, INPUT_0, "learning"), "with plain SGD input 0 ends lower than output 0 when growing several times"
    lowest = table_of(growing, growing["rates"][-1])
    for way in (OURS, OUTPUT_0):
        assert mean_of(lowest, way, "learning") < min(mean_of(lowest, other, "learning") for other in (INPUT_0, *KINDS_OF_GRADMAX.values())), f"with the lowest rate {way} is not behind"
    assert mean_of(table_of(single, single["rates"][-1]), OURS, "learning") < 1.5, "with the lowest rate our copies learned more than a little in one growth"
    rises = rises_without_new_neurons(single)
    assert rises["4"] > 2 * max(rises["1"], rises["2"]), "the networks with four hidden layers are not less stable than the others"


def check_output_0_against_ours(results: dict) -> None:
    """ "Random neurons with output 0 learned more than our copies in every round", with the rate of before."""
    for name, summary in results["single"].items():
        if summary is not None and name != "7":
            assert lead_of(summary, FULL_RATE, OUTPUT_0, OURS, "learning") > 0, f"in round {name} our copies learned more than output 0"


def check_five_growths(growing: dict | None) -> None:
    """What the answer of growing five times says in words."""
    if growing is None or OURS_ADJUSTED not in growing.get("ways", []):
        return
    full, third, lowest_rate = table_of(growing, FULL_RATE), table_of(growing, "0.3"), growing["rates"][-1]
    for reference in (*KINDS_OF_GRADMAX.values(), OURS, OUTPUT_0):
        assert verdict_of(growing, FULL_RATE, reference, OURS_ADJUSTED, "end") == "no", f"after five growths our adjusted way is clearly different from {reference} with the same rate"
    assert all(mean_of(full, OURS_ADJUSTED, "learning") > mean_of(full, reference, "learning") for reference in KINDS_OF_GRADMAX.values()), "after five growths a kind of GradMax ends lower in the mean"
    assert abs(mean_of(full, OURS_ADJUSTED, "learning") - mean_of(full, OURS, "learning")) < 3 and abs(mean_of(full, OURS_ADJUSTED, "learning") - mean_of(full, OUTPUT_0, "learning")) < 3
    for reference in (GRADMAX_THEN_RANDOM, GRADMAX_THEN_INPUT_0):
        assert verdict_of(growing, lowest_rate, reference, OURS_ADJUSTED, "end") == "worse", f"with the lowest rate our adjusted way is not worse than {reference} after five growths"
    assert verdict_of(growing, lowest_rate, OURS, OURS_ADJUSTED, "end") == "better", "with the lowest rate our adjusted way is not better than our copies after five growths"
    for way in (OURS_ADJUSTED, OUTPUT_0, *KINDS_OF_GRADMAX.values()):
        assert mean_of(third, way, "learning") > mean_of(full, way, "learning"), f"{way} does not end lower with a third of the rate after five growths"
    assert mean_of(third, OURS, "learning") < mean_of(full, OURS, "learning"), "our copies end lower with a third of the rate after five growths"
    counts = growing.get("not_a_number", {})
    assert not counts.get(OURS, {}).get(FULL_RATE, 0) and not counts.get(OURS_ADJUSTED, {}).get(FULL_RATE, 0) and all(counts.get(reference, {}).get(FULL_RATE, 0) for reference in KINDS_OF_GRADMAX.values())
    assert verdict_of(growing, None, OURS, OURS_ADJUSTED, "end") == "better", "with the best rates our adjusted way is not better than our copies after five growths"
    assert all(verdict_of(growing, None, reference, OURS_ADJUSTED, "end") == "no" for reference in KINDS_OF_GRADMAX.values()), "with the best rates our adjusted way differs clearly from a kind of GradMax"
    big = learning_of_the_big_network(growing, ["fashion_mnist"])
    assert all(big < mean_of(full, way, "learning", ["fashion_mnist"]) for way in WAYS_OF_THE_ANSWER_OF_ROUND_8), "on Fashion-MNIST the big network ends lower than a way that grows"


def check_copies_are_never_better(results: dict) -> None:
    """ "The copies were never better, by our rule, than random neurons with one end at 0": in one growth (learning) and when a
    network grows several times (the loss at the end), with the same rate and with the best rate of every way."""
    summaries = [(f"round {name}", summary, "learning") for name, summary in results["single"].items()]
    summaries += [(f"growing {name}", results["growing"].get(name), "end") for name in (PUBLISHED_WITH_ADJUSTED, PLAIN_SGD, FIVE_GROWTHS)]
    summaries.append(("round 8", growing_of_round_8(results), "end"))
    for name, summary, grade in summaries:
        if summary is None or not summary.get("networks"):
            continue
        for rate in (FULL_RATE, None):
            for way in (OUTPUT_0, ONE_END_AT_ZERO, OURS_ADJUSTED):
                if way in table_of(summary, rate):
                    assert verdict_of(summary, rate, OURS, way, grade) != "worse", f"in {name} our copies are better than {way} with the rate {rate}"


def check_claims(results: dict) -> None:
    """What the text says in words. A new snapshot that no longer supports a sentence stops the generator here."""
    check_round_1(results["single"]["1"])
    check_random_neurons_of_round_1(results["single"]["1"])
    check_round_2(results["single"]["2"])
    check_round_3(results["single"]["3"])
    check_rounds_4_and_5(results)
    check_round_6(results["single"]["6"])
    check_growing(results["growing"][PUBLISHED_WITH_ADJUSTED])
    check_round_7(results["single"]["7"], results["growing"][PLAIN_SGD])
    check_output_0_against_ours(results)
    check_copies_are_never_better(results)
    check_round_8(results)
    check_five_growths(results["growing"].get(FIVE_GROWTHS))
    check_little_outputs(results.get("little_output"))
    check_the_plain_result(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collect", action="store_true", help="read the result files again and rewrite the snapshot")
    if parser.parse_args().collect:
        collect()
    results = read_json(SNAPSHOT)
    check_claims(results)
    chart_of_the_loss_at_the_end(results)
    chart_of_the_critical_difference(results)
    chart_of_the_loss_while_growing(results)
    chart_of_the_spikes(results)
    chart_of_the_critical_difference_of_the_spikes(results)
    chart_of_the_two_ends()
    chart_what_we_count(results)
    chart_of_round_1(results)
    chart_gain_while_training(results)
    chart_relatives(results)
    chart_of_the_lengths(results)
    chart_by_rate_and_dataset(results)
    chart_growing_history(results["growing"][PUBLISHED_WITH_ADJUSTED], "046-growing-several-times.png")
    chart_growing_history(growing_of_round_8(results), "046-growing-with-our-adjusted-way.png", WAYS_OF_THE_HISTORY_OF_ROUND_8)
    chart_growing_history(results["growing"].get(FIVE_GROWTHS), "046-growing-five-times.png", WAYS_OF_THE_HISTORY_OF_ROUND_8)
    chart_of_little_outputs(results)
    chart_of_the_versions(results)
    REPORT.write_text(filled(TEXT.read_text(encoding="utf-8"), facts(results)), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
