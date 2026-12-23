"""The report of Experiment 026: the forgetting of new neurons calculated from the weights of the network, and what was tried on the way.

    python documentation/website/scripts/generate_experiment_026_report.py                     the charts and the page, from the snapshot
    python documentation/website/scripts/generate_experiment_026_report.py --collect FOLDER    read the result files again first

FOLDER is ``experiments/output/exp038_forgetting_at_the_layer`` of the branch work/forgetting-at-the-layer. The scripts of Experiment 038 that
wrote it are on that branch. The measured learning and forgetting of the 12 layers come from the snapshot of report 022.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import generate_experiment_022_report as report_022  # its saved measurements of the 12 layers, and how it draws and scores them

ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment-026-forgetting-from-the-weights"
REPORT = ROOT / f"documentation/website/content/experiments/{NAME}.md"
SNAPSHOT = ROOT / f"documentation/website/data/experiments/{NAME}.json"
CHARTS = ROOT / "documentation/website/app/public/assets/experiments"
TEXT = Path(__file__).with_name("experiment_026_report.md")

CHOSEN, WHOLE_NETWORK, NOTHING = "D/4 loss/lnK", "whole network", "nothing measured"
VERSIONS = {  # as the table and the chart call them
    CHOSEN: (r"$\frac{D}{4} \cdot \frac{\text{loss}}{\ln K}$", "new formula"), "small run": ("Small run", "small run"), "D/4": (r"$\frac{D}{4}$", "D / 4"),
    "5/3 loss C^2": (r"$\frac{5}{3} \cdot \text{loss} \cdot C^2$", "5/3 loss C²"), "C^2": ("$C^2$", "C²"), NOTHING: ("Nothing measured", "nothing measured"), WHOLE_NETWORK: ("The whole network on examples (in growingnn now)", "whole network")}
EXAMPLE = ("language", "16x2", 900)  # task, layer, seed
LEARNING_CONSTANT = 150  # report 022

FINAL = "final formula"
NOT_A_VERSION = ("nothing measured", "measured at the", "today's Change")  # references in the result files that are no version of the idea
SEVERAL_VERSIONS = ("layer_output", "activation", "statistics", "weights")
IDEAS = {  # result file, name there (None: the best version of the file), name in the chart, what is looked at, needs examples
    "whole": ("ways", "answers_of_the_whole_network", "whole network", "The answers of the whole network (Experiment 022)", True),
    "layer_output": ("layer_output", None, "growing layer, before activation", "How far the copies move the output of the growing layer, before its activation", True),
    "activation": ("activation", None, "growing layer, after activation", "The output of the growing layer after its activation", True),
    "statistics": ("statistics", "statistics per neuron", "running averages", "Middle and spread of every neuron, kept from the training", True),
    "random": ("structure", "layers_before_and_unit_of_random_inputs", "whole network, random inputs", "The small run, and the whole network once on random inputs", False),
    "small_run": ("structure", "layers_before_and_loss", "small run", "The growing layer and the next one, on 100 random inputs", False),
    "weights": ("weights", "quadratic map, added as changes", "only the weights", "Only the weights of the growing layer and the next one, without the bend of the activation", False),
    "nothing": ("ways", "nothing_measured", "nothing measured", "Nothing: the same forgetting for every network", False)}
STRENGTHS = {
    "5/3 loss Change^2": r"$\frac{5}{3} \cdot \text{loss} \cdot C^2$", "2 loss Change^2": r"$2 \cdot \text{loss} \cdot C^2$", "3 loss Change^2": r"$3 \cdot \text{loss} \cdot C^2$",
    "loss Change^2": r"$\text{loss} \cdot C^2$", "k loss Change^2 n/N": r"$k \cdot \text{loss} \cdot C^2 \cdot n / N$", "k loss^2 Change^2": r"$k \cdot \text{loss}^2 \cdot C^2$",
    "k sqrt(loss) Change^2": r"$k \cdot \sqrt{\text{loss}} \cdot C^2$", "k loss Change^3": r"$k \cdot \text{loss} \cdot C^3$", "k loss Change": r"$k \cdot \text{loss} \cdot C$",
    "k Change^2": r"$k \cdot C^2$", "Change^2": "$C^2$", "k loss": r"$k \cdot \text{loss}$", "k": "$k$"}
FROM_THE_WEIGHTS = {
    "through all layers": "Followed through all later layers", "both": "Followed only to the next layer", "full, next activation": "The same, but the neurons move independently",
    "one mean neuron": "One mean neuron for the whole layer", "no reader": "Without the weights of the next layer",
    "no layer before": "Without the weights of the layer before", "small run on random inputs": "Small run (no calculation, for comparison)"}

INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
BEFORE_COLOR, NOW_COLOR, PART_COLOR, NOTHING_COLOR = "#8a8983", "#4a3aa7", "#c5bfea", "#c6c5bf"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "grid.color": GRID, "axes.grid": True, "axes.axisbelow": True, "font.size": 9, "legend.frameon": False,
    "mathtext.fontset": "cm",
})


# ---------------------------------------------------------------- the snapshot

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rounded(value):
    if isinstance(value, float):
        return float(f"{value:.6g}")
    if isinstance(value, dict):
        return {key: rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rounded(item) for item in value]
    return value


def named(ways: list[dict], name: str) -> dict:
    return next(way for way in ways if way["name"] == name)


def scored_ways(node) -> list[dict]:
    """Every way with a score in a result file."""
    if isinstance(node, dict) and "score_small" in node:
        return [node]
    children = node.values() if isinstance(node, dict) else node if isinstance(node, list) else ()
    return [way for child in children for way in scored_ways(child)]


def collected_idea(folder: Path, file: str, name: str | None) -> dict:
    """The scores with the fitted number that is best for the small networks. Without a name: the version with the best mean score."""
    ways = read_json(folder / file / "summary.json")["ways"]
    way = named(ways, name) if name else max(ways, key=mean_with_one_number)
    tried = [way for way in ways if not any(name in way["name"] for name in NOT_A_VERSION)]
    return {"version": way["name"], "versions": len(tried), "small": way["score_small"], "deeper": way["score_deeper_with_that_constant"]}


def mean_with_one_number(way: dict) -> float:
    return way["score_both_with_one_constant"]


def collect(folder: Path) -> None:
    summaries = {part: read_json(folder / part / "summary.json") for part in ("forgetting_without_a_factor", "strengths", "change_from_the_weights", "look_ahead")}
    assert all(summaries[part]["status"] == "complete" for part in ("forgetting_without_a_factor", "strengths", "change_from_the_weights"))
    snapshot = {
        "versions": summaries["forgetting_without_a_factor"]["versions"], "networks": summaries["forgetting_without_a_factor"]["networks"],
        "ideas": {key: collected_idea(folder, file, name) for key, (file, name, *_) in IDEAS.items()},
        "look_ahead": {way["name"]: way["score_both_with_one_constant"] for way in scored_ways(summaries["look_ahead"]) if " only | " in way["name"]},
        "strengths": [{key: strength[key] for key in ("name", "factor", "factor_was_chosen", "small", "deeper")} for strength in summaries["strengths"]["strengths"]],
        "from_the_weights": [{"name": way["name"], "small": way["small_with_5/3"], "deeper": way["deeper_with_5/3"]} for way in summaries["change_from_the_weights"]["results"]]}
    SNAPSHOT.write_text(json.dumps(rounded(snapshot), indent=1), encoding="utf-8")
    print(f"wrote {SNAPSHOT.relative_to(ROOT)}")


# ---------------------------------------------------------------- what the text and the charts need

def strength_of_forgetting(change: float, loss: float, outputs: int) -> float:
    """F = D / 4 x loss / ln K, with D in percent^2."""
    return change / 4 * loss / math.log(outputs)


def best_difference(added: int, neurons: int, change: float, outputs: int) -> float:
    return (added * math.log(outputs) / (LEARNING_CONSTANT * neurons * change)) ** 0.25


@dataclass(frozen=True, eq=False)
class ShownLayer:
    """One of the 12 layers of the main charts: what report 022 measured in it, and D. The networks of these measurements were not saved, so D is
    the mean of other trained networks of the same kind."""

    measured: report_022.Layer
    change: float
    outputs: int
    networks_with_the_change: int

    @property
    def strength_of_forgetting(self) -> float:
        return strength_of_forgetting(self.change, self.measured.loss_before, self.outputs)

    @property
    def best_place(self) -> float:
        """With the new formula. The layers are doubled, so n = N."""
        return best_difference(1, 1, self.change, self.outputs)

    @property
    def best_place_before(self) -> float:
        """With the formula of report 022, which needs the whole network."""
        return report_022.difference_before_training(self.measured)

    @property
    def times_the_measured_forgetting(self) -> float:
        return self.strength_of_forgetting / self.measured.strength_of_forgetting()

    def score(self, difference: float) -> float:
        """At the end of the training, as the charts show it."""
        return float(report_022.score(self.measured, difference, -1))


def scores_of_the_final_formula(results: dict) -> dict[str, float]:
    """The mean over the layers of each group, as the other ideas have it."""
    chosen, found = named(results["versions"], CHOSEN), {}
    for group in ("small", "deeper"):
        counts = {kind: chosen[f"{kind}_{group}_layers"] for kind in ("regression", "classification")}
        found[group] = sum(count * chosen[f"{kind}_{group}"] for kind, count in counts.items()) / sum(counts.values())
    return found


def layers_that_do_not_pay(layers: dict[tuple[str, int], ShownLayer]) -> list[tuple[str, int]]:
    """Those that end worse than without new neurons, also at the best measured difference."""
    return [key for key, layer in layers.items()
            if np.interp(report_022.measured_best(layer.measured), layer.measured.differences, layer.measured.learning_against_no_new_neurons()) < 0]


def deeper_regression(results: dict) -> list[dict]:
    return [network for network in results["networks"] if network["set"] == "deeper" and not network["new"] and kind_of_data(network["task"]) == "numbers"]


def shown_layers(results: dict) -> dict[tuple[str, int], ShownLayer]:
    """The 12 layers by their task and number of neurons."""
    layers, found = report_022.read_results().layers, {}
    for neurons in report_022.SHOWN_SIZES:
        for task in report_022.TASKS:
            networks = [network for network in results["networks"] if (network["set"], network["task"], network["layer"]) == ("small", task, f"{neurons}x2")]
            change = 1e4 * float(np.mean([network["change"] for network in networks]))
            found[task, neurons] = ShownLayer(report_022.named(layers, task, neurons, neurons), change, networks[0]["outputs"], len(networks))
    return found


def kind_of_data(task: str) -> str:
    if task.startswith("synthetic"):
        return "numbers"
    return "pictures" if task.startswith("images") else "text"


# ---------------------------------------------------------------- the charts

def save_chart(figure, name: str) -> None:
    figure.savefig(CHARTS / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def grid_of_the_shown_layers(height: float, **shared) -> tuple:
    """One row for every number of neurons, one column for every task, and the picture of every layer."""
    figure, axes = plt.subplots(len(report_022.SHOWN_SIZES), len(report_022.TASKS), figsize=(11.5, height), **shared)
    pictures = {(task, neurons): axis for neurons, row in zip(report_022.SHOWN_SIZES, axes) for task, axis in zip(report_022.TASKS, row)}
    plt.setp(axes[-1], xlabel="difference d")
    return figure, axes, pictures


def titled(axis, task: str, neurons: int, text: str) -> None:
    """The numbers of the picture, and in the first row also the task of the column."""
    axis.set_title(f"{report_022.TASKS[task]}\n{text}" if neurons == report_022.SHOWN_SIZES[0] else text, fontsize=9, color=INK)


def draw_dots(axis, layer: report_022.Layer, largest: float, size: float) -> None:
    """Learning is counted against the same network without new neurons, the black line."""
    shown = (layer.differences > 0) & (layer.differences <= largest)
    axis.axhline(0, color=INK, lw=0.9, zorder=1)
    axis.plot(layer.differences[shown], layer.learning_against_no_new_neurons()[shown], "o", ms=size, color=report_022.LEARNING_COLOR, label="learning, measured")
    axis.plot(layer.differences[shown], layer.forgetting[shown], "o", ms=size, color=report_022.FORGETTING_COLOR, label="forgetting, measured")


def limits(layer: report_022.Layer) -> tuple[float, float]:
    """All dots of the learning that rises, and the start of the forgetting."""
    learning = layer.learning_against_no_new_neurons()
    lowest, highest = min(0.0, learning[:learning.argmax() + 1].min()), max(learning.max(), 0.0)
    room = 0.12 * (highest - lowest)
    return lowest - room, highest + 1.8 * room


def chart_new_lines(layers: dict[tuple[str, int], ShownLayer]) -> None:
    """The measured learning and forgetting of the 12 layers with the learning function of report 022 and the new forgetting."""
    figure, axes, pictures = grid_of_the_shown_layers(8.6, sharex=True)
    whole_axis = np.linspace(0, 1, 300)
    for (task, neurons), axis in pictures.items():
        layer = layers[task, neurons]
        learning, exact_copies = layer.measured.learning_against_no_new_neurons(), layer.measured.learning_against_no_new_neurons()[0]
        draw_dots(axis, layer.measured, 1.0, 3.6)
        fit = report_022.learning_fit(layer.measured)
        rising = np.linspace(fit.second, layer.measured.differences[learning.argmax()], 300)
        axis.plot(rising, exact_copies + fit.strength * report_022.logarithm(rising, fit.second), color=INK, lw=1.8, label="learning, the function of report 022")
        axis.plot(whole_axis, layer.measured.strength_of_forgetting() * whole_axis**4, color=INK, lw=1.3, ls=(0, (4, 2)), label="forgetting of report 022, whole network")
        axis.plot(whole_axis, layer.strength_of_forgetting * whole_axis**4, color=NOW_COLOR, lw=2.2, label="new forgetting, from the weights")
        axis.set(xlim=(-0.02, 1.02), ylim=limits(layer.measured))
        titled(axis, task, neurons, f"$F$ = {report_022.number(layer.measured.strength_of_forgetting(), 2)} before, {report_022.number(layer.strength_of_forgetting, 2)} now")
    for neurons, row in zip(report_022.SHOWN_SIZES, axes):
        row[0].set_ylabel(f"{neurons} neurons\n\n{report_022.BOTH_FUNCTIONS}")
    report_022.legend_above(figure, axes[0, 0], 3)
    save_chart(figure, "026-new-lines-in-12-layers.png")


def chart_three_best_places(layers: dict[tuple[str, int], ShownLayer]) -> None:
    """The same 12 layers with the best difference from the measurements and from both formulas."""
    figure, axes, pictures = grid_of_the_shown_layers(8.6, sharex=True)
    for (task, neurons), axis in pictures.items():
        layer = layers[task, neurons]
        measured = report_022.measured_best(layer.measured)
        axis.axvline(measured, color=report_022.MEASURED_BEST_COLOR, lw=4.5, zorder=1, label="best place, from the measurements")
        axis.axvline(layer.best_place_before, color=INK, lw=1.5, ls=(0, (4, 2)), zorder=1.2, label="formula before, with the whole network")
        axis.axvline(layer.best_place, color=NOW_COLOR, lw=2.2, zorder=1.1, label="new formula, from the weights")
        draw_dots(axis, layer.measured, 0.8, 3.2)
        axis.set(xlim=(0, 0.82), ylim=limits(layer.measured))
        titled(axis, task, neurons, f"measured {measured:.2f}, before {layer.best_place_before:.2f}, now {layer.best_place:.2f}")
    for neurons, row in zip(report_022.SHOWN_SIZES, axes):
        row[0].set_ylabel(f"{neurons} neurons\n\n{report_022.BOTH_FUNCTIONS}")
    report_022.legend_above(figure, axes[0, 0], 3)
    save_chart(figure, "026-best-place-in-12-layers.png")


def labelled_bars(axis, names: list[str], values: list[float], colors: list[str]) -> None:
    """Thin horizontal bars from zero, with the value at the end of every bar."""
    places = np.arange(len(names))[::-1]
    axis.barh(places, values, height=0.56, color=colors)
    for place, value in zip(places, values):
        axis.text(value + 1, place, f"{value:.1f}%", va="center", color=INK, fontsize=9)
    axis.set_yticks(places, names)
    axis.tick_params(axis="y", length=0, labelcolor=INK)
    axis.grid(False, axis="y")
    axis.set_xlim(0, 114)
    axis.set_xticks(range(0, 101, 20))


def chart_what_we_tried(results: dict) -> None:
    scores = {**results["ideas"], FINAL: scores_of_the_final_formula(results)}
    order = [*(key for key in IDEAS if IDEAS[key][4]), *(key for key in IDEAS if not IDEAS[key][4]), FINAL]
    names = [FINAL if key == FINAL else IDEAS[key][2] for key in order]
    colors = [NOW_COLOR if key == FINAL else BEFORE_COLOR if IDEAS[key][4] else PART_COLOR for key in order]
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    for axis, group, title in zip(axes, ("small", "deeper"), ("Small networks", "Deeper networks")):
        labelled_bars(axis, names, [scores[key][group] for key in order], colors)
        axis.set_title(title, fontsize=10, color=INK)
        axis.set_xlabel("mean score in %")
    figure.tight_layout()
    save_chart(figure, "026-what-we-tried.png")


def chart_scores(results: dict) -> None:
    names = [WHOLE_NETWORK, CHOSEN, "small run", "5/3 loss C^2", "C^2", NOTHING]
    colors = {WHOLE_NETWORK: BEFORE_COLOR, CHOSEN: NOW_COLOR, NOTHING: NOTHING_COLOR}
    figure, axes = plt.subplots(1, 2, figsize=(9, 2.7), sharey=True)
    for axis, kind in zip(axes, ("regression", "classification")):
        labelled_bars(axis, [VERSIONS[name][1] for name in names], [named(results["versions"], name)[kind] for name in names], [colors.get(name, PART_COLOR) for name in names])
        axis.set_title(kind.capitalize(), fontsize=10, color=INK)
        axis.set_xlabel("mean score in %")
    figure.tight_layout()
    save_chart(figure, "026-scores.png")


# ---------------------------------------------------------------- the text

def table(head: tuple[str, ...], rows: list[tuple]) -> str:
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join("---" for _ in head) + " |"]
    return "\n".join(lines + ["| " + " | ".join(map(str, row)) + " |" for row in rows])


def percent(value: float) -> str:
    return f"{value:.1f}%"


def table_of_the_ideas(results: dict) -> str:
    rows = []
    for key, (_, name, _, text, examples) in IDEAS.items():
        idea = results["ideas"][key]
        tried = f" (best of {idea['versions']} versions)" if key in SEVERAL_VERSIONS else ""
        rows.append((text + tried, "yes" if examples else "no", percent(idea["small"]), percent(idea["deeper"])))
    final = scores_of_the_final_formula(results)
    rows.append(tuple(f"**{cell}**" for cell in ("The final formula: the change of the outputs, from the weights", "no", percent(final["small"]), percent(final["deeper"]))))
    return table(("Where we look", "Needs examples", "Small networks", "Deeper networks"), rows)


def mean_of_both(way: dict) -> float:
    return (way["small"] + way["deeper"]) / 2


def table_of_the_strengths(results: dict) -> str:
    ordered = sorted((strength for strength in results["strengths"] if strength["name"] in STRENGTHS), key=mean_of_both, reverse=True)
    return table(("Strength of forgetting F", "Small networks", "Deeper networks", "Mean", "Fitted number k"),
                 [(STRENGTHS[found["name"]], percent(found["small"]), percent(found["deeper"]), percent(mean_of_both(found)), f"{found['factor']:.1f}" if found["factor_was_chosen"] else "") for found in ordered])


def table_of_the_weights(results: dict) -> str:
    return table(("How C is calculated", "Small networks", "Deeper networks", "Mean"),
                 [(text, *map(percent, (found["small"], found["deeper"], mean_of_both(found)))) for name, text in FROM_THE_WEIGHTS.items() for found in [named(results["from_the_weights"], name)]])


def table_of_the_versions(results: dict) -> str:
    """From the best mean score down, and the whole network as the last row."""
    order = sorted((name for name in VERSIONS if name != WHOLE_NETWORK), key=lambda name: -named(results["versions"], name)["mean"])
    rows = []
    for name in [*order, WHOLE_NETWORK]:
        found = named(results["versions"], name)
        cells = (VERSIONS[name][0], *(f"{found[kind]:.1f}%" for kind in ("regression", "classification", "mean")), f"{found['older_networks']['mean']:.1f}%")
        rows.append(tuple(f"**{cell}**" for cell in cells) if name == CHOSEN else cells)
    return table(("Strength of forgetting F", "Regression", "Classification", "Mean", "Check on older networks"), rows)


def table_of_errors(results: dict) -> str:
    chosen = named(results["versions"], CHOSEN)
    names = {"small": "Small networks", "deeper": "Deeper networks", "new_seed": "Deeper networks, third seed"}
    return table(("", "Regression", "Classification"), [(text, *(f"{chosen[f'times_away_{group}_{kind}']:.1f} times" for kind in ("regression", "classification"))) for group, text in names.items()])


def facts(results: dict) -> dict[str, str]:
    versions, layers = {found["name"]: found for found in results["versions"]}, shown_layers(results)
    chosen, whole, before, squared, only_change = (versions[name] for name in (CHOSEN, WHOLE_NETWORK, "5/3 loss C^2", "C^2", "D/4"))
    example = next(network for network in results["networks"] if (network["task"], network["layer"], network["seed"]) == EXAMPLE)
    difference = best_difference(example["added"], example["neurons"], 1e4 * example["change"], example["outputs"])
    times = [layer.times_the_measured_forgetting for layer in layers.values()]
    now, earlier = [layer.score(layer.best_place) for layer in layers.values()], [layer.score(layer.best_place_before) for layer in layers.values()]
    counted = [layer.networks_with_the_change for layer in layers.values()]
    return {
        "chosen_mean": f"{chosen['mean']:.1f}", "whole_mean": f"{whole['mean']:.1f}", "nothing_mean": f"{versions[NOTHING]['mean']:.1f}", "behind_whole": f"{whole['mean'] - chosen['mean']:.1f}",
        "network_count": str(sum(not network["new"] for network in results["networks"])), "regression_outputs": str(next(network["outputs"] for network in results["networks"] if network["task"] == "synthetic")),
        **{f"{kind}_{group}": str(chosen[f"{kind}_{group}_layers"]) for kind in ("regression", "classification") for group in ("small", "deeper")},
        "example_neurons": str(example["neurons"]), "example_added": str(example["added"]), "example_ln": f"{math.log(example['outputs']):.2f}", "example_change": f"{1e4 * example['change']:.1f}",
        "example_difference": f"{difference:.2f}", "example_percent": f"{100 * difference:.0f}",
        "fewest_networks": str(min(counted)), "most_networks": str(max(counted)), "fits": str(sum(0.5 < value < 2 for value in times)), "highest": f"{max(times):.0f}", "lowest": f"{1 / min(times):.0f}",
        "deeper_regression_count": str(len(deeper_regression(results))), "deeper_regression_score": f"{chosen['regression_deeper']:.0f}",
        "not_paying": str(len(layers_that_do_not_pay(layers))),
        "twelve_low": f"{min(now):.0f}", "twelve_high": f"{max(now):.0f}", "twelve_mean": f"{np.mean(now):.0f}", "twelve_before": f"{np.mean(earlier):.0f}",
        "too_small": str(sum(layer.best_place < 0.8 * report_022.measured_best(layer.measured) for layer in layers.values())),
        **{f"{name}_{kind}": f"{way[kind]:.1f}" for name, way in (("squared", squared), ("chosen", chosen)) for kind in ("regression", "classification", "mean")},
        "squared_better": f"{squared['regression'] - chosen['regression']:.1f}", "squared_worse": f"{chosen['classification'] - squared['classification']:.1f}", "before_behind": f"{chosen['mean'] - before['mean']:.1f}",
        "lead_low": f"{before['lead_of_the_chosen'][1]:.1f}", "lead_high": f"{before['lead_of_the_chosen'][2]:.1f}",
        "unsure_helps": f"{chosen['classification'] - only_change['classification']:.1f}", "unsure_costs": f"{only_change['regression'] - chosen['regression']:.1f}",
        "version_count": str(sum(results["ideas"][key]["versions"] for key in SEVERAL_VERSIONS)), "strength_count": str(len(STRENGTHS)), "weight_version_count": str(len(results["from_the_weights"]) - 1),
        **{f"look_{stage}": f"{results['look_ahead'][f'classes only | k = {stage}: sum over the layers, stages as they are']:.1f}" for stage in (0, 1, 2)},
        "look_end": f"{results['look_ahead']['classes only | today: answers of the whole network, on these networks']:.1f}",
        "look_numbers_1": f"{results['look_ahead']['numbers only | k = 1: sum over the layers, stages as they are']:.1f}", "random_deeper": f"{results['ideas']['random']['deeper']:.1f}",
        "table_of_the_ideas": table_of_the_ideas(results), "table_of_the_strengths": table_of_the_strengths(results), "table_of_the_weights": table_of_the_weights(results),
        "table_of_the_versions": table_of_the_versions(results), "table_of_errors": table_of_errors(results),
    }


def filled(text: str, values: dict[str, str]) -> str:
    unused = [name for name in values if f"[[{name}]]" not in text]
    assert not unused, f"the text does not use {unused}"
    for name, value in values.items():
        text = text.replace(f"[[{name}]]", value)
    assert "[[" not in text, text[text.index("[["):][:60]
    return text


# ---------------------------------------------------------------- claims that the text makes in words

def check_claims(results: dict) -> None:
    """Every claim of the text that is not a number."""
    versions, layers = {found["name"]: found for found in results["versions"]}, shown_layers(results)
    assert set(layers_that_do_not_pay(layers)) == {("images", 64), ("language", 64)}, "'with 64 neurons for images (Adam) and text'"
    without_data = {name: found["mean"] for name, found in versions.items() if name != WHOLE_NETWORK}
    assert max(without_data, key=without_data.get) == CHOSEN, "'of the ways in Table 8 that need no data it has the best mean score'"
    assert versions[WHOLE_NETWORK]["mean"] - versions[CHOSEN]["mean"] < 4, "'almost'"
    assert versions["5/3 loss C^2"]["lead_of_the_chosen"][1] < 0, "'this lead could still be chance'"
    assert abs(results["ideas"]["random"]["deeper"] - results["ideas"]["whole"]["deeper"]) < 1, "'as good as with examples'"
    assert results["ideas"]["random"]["deeper"] > scores_of_the_final_formula(results)["deeper"], "'a bit better in deeper networks'"
    assert round(results["look_ahead"]["numbers only | k = 1: sum over the layers, stages as they are"], 1) == round(results["look_ahead"]["numbers only | today: answers of the whole network, on these networks"], 1)
    strengths = {strength["name"]: strength for strength in results["strengths"]}
    assert mean_of_both(strengths["k Change^2"]) < mean_of_both(strengths["5/3 loss Change^2"]), "'without the loss the score falls'"
    assert strengths["k loss"]["deeper"] < strengths["k Change^2"]["deeper"], "'without C it falls much more in deeper networks'"
    assert {strength["name"] for strength in sorted((s for s in results["strengths"] if s["name"] in STRENGTHS), key=mean_of_both)[-2:]} == {"5/3 loss Change^2", "2 loss Change^2"}, "'the best formulas'"
    assert mean_of_both(named(results["from_the_weights"], "through all layers")) > max(mean_of_both(way) for way in results["from_the_weights"] if way["name"] not in ("through all layers", "small run on random inputs"))
    for key, layer in layers.items():
        times = layer.times_the_measured_forgetting
        if key[0].startswith("images"):
            assert times > 1.5, "'for pictures it is too high'"
        if key[0] in ("synthetic", "language") and key[1] in (4, 16):
            assert 0.75 < times < 1.5, "'lies close to the dashed one'"
    assert max(layers.values(), key=lambda layer: layer.times_the_measured_forgetting).measured.task.startswith("images")
    assert min(layers, key=lambda key: layers[key].times_the_measured_forgetting) == ("synthetic", 64), "'for made-up data with 64 neurons it is too low'"
    for network in deeper_regression(results):
        assert 1e4 * network["measured"] > strength_of_forgetting(1e4 * network["change"], network["loss"], network["outputs"]), "'too low in all of them'"
    for network in results["networks"]:
        assert network["outputs"] == {"numbers": 4, "pictures": 10, "text": 1024}[kind_of_data(network["task"])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collect", type=Path, metavar="FOLDER", help="read the result files again and rewrite the snapshot")
    folder = parser.parse_args().collect
    if folder:
        collect(folder)
    results = read_json(SNAPSHOT)
    check_claims(results)
    layers = shown_layers(results)
    chart_what_we_tried(results)
    chart_new_lines(layers)
    chart_three_best_places(layers)
    chart_scores(results)
    REPORT.write_text(filled(TEXT.read_text(encoding="utf-8"), facts(results)), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
