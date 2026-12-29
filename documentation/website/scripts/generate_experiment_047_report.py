"""The report of Experiment 047: where should a network get new neurons, and how many?

    python documentation/website/scripts/generate_experiment_047_report.py              the charts and the page, from the snapshot
    python documentation/website/scripts/generate_experiment_047_report.py --collect    read the result files again first

--collect reads what the experiment wrote: ``grades.json`` of the part "signals", ``summary.json`` of the part "policies", and the
summary of the CIFAR-10 run of Experiment 042 as it stands. Nothing is trained, and no module of the experiment is imported. The text
is in experiment_047_report.md, where every [[name]] is filled in from here.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment-047-where-and-how-much-to-grow"
REPORT = ROOT / f"documentation/website/content/experiments/{NAME}.md"
SNAPSHOT = ROOT / f"documentation/website/data/experiments/{NAME}.json"
CHARTS = ROOT / "documentation/website/app/public/assets/experiments"
TEXT = Path(__file__).with_name("experiment_047_report.md")
RESULTS = ROOT / "experiments/output/exp047_where_and_how_much_to_grow"
EXPERIMENT_042 = ROOT / "experiments/output/exp042_how_many_neurons_to_add/main/summary.json"

DATASETS = {"made_up": "Made-up numbers", "mnist": "MNIST", "fashion_mnist": "Fashion-MNIST"}
INK, MUTED, GRID = "#0b0b0b", "#6b6a66", "#e4e3df"
FROM_WEIGHTS, FROM_GRADIENTS, WITHOUT_A_SIGNAL, WITH_TRAINING = "#2a78d6", "#1b8a7a", "#9a9a94", "#c2317a"
NAMES = {  # how the report calls every signal, policy and choice
    "narrow": "Narrowest layer (1 / neurons)", "inputs_for_a_neuron": "Inputs for every neuron", "rank_used": "Rank used by the weights",
    "different_neurons": "How different the neurons are", "outgoing_length": "Length of the outgoing weights",
    "gradient_at_the_readers": "Gradient at the next layer", "gradient_at_the_layer": "Gradient at the layer itself", "gradient_of_the_weights": "Gradient of the weights",
    "wanted": "Wanted", "wanted_by_the_best": "Wanted, the best directions", "wanted_in_new_directions": "Wanted in unused directions",
    "directions_wanted": "Directions wanted", "wanted_for_a_neuron": "Wanted for every neuron",
    "first_layer": "Always the first layer", "last_layer": "Always the last hidden layer", "random_layer": "A random layer", "best_layer": "The best layer (known only after trying all)",
    "narrowest_layer": "Narrowest layer", "no_growth": "Never grows", "short_trial": "Short trial of every layer (with training)", "formula": "By the formula",
    "budget_first_layer": "All to the first layer", "budget_narrowest_layer": "All to the narrowest layer", "budget_same_part": "Every layer by the same part",
    "budget_formula": "Split by the formula", "budget_short_trial": "Short trial of the four plans (with training)",
    "found_which_layer": "Found formula for question 1", "found_layer_and_number": "Found formula for question 2", "found_worth_it": "Found formula for question 3",
    "style_of_gradmax": "In the style of GradMax", "style_of_north": "In the style of NORTH", "style_of_tiny": "In the style of TINY",
}
QUANTITIES_OF_THE_TRAINING = {"loss": "the loss", "part_of_the_loss_that_is_gone": "the part of the first loss that is gone",
                              "fall_of_the_loss_in_the_last_half": "how far the loss fell in the last half of the training",
                              "fall_of_the_loss_in_the_last_third": "how far the loss fell in the last third of the training",
                              "gradient_at_the_readers_for_the_loss": "the squared gradient at the layers, divided by the squared loss"}
COUNTS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
MOMENTS = {"at_the_end": "after a whole generation", "after_a_short_trial": "after a tenth of a generation"}
WIDTH = 6.8
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "grid.color": GRID, "axes.grid": True, "axes.axisbelow": True, "font.size": 10, "legend.frameon": False})


# ---------------------------------------------------------------- the snapshot

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest_of_experiment_042(summary: dict) -> dict:
    """What the report says about the run of Experiment 042: the mean learning for every number of new neurons, as parts of the
    neurons of the layer, at the end and after a tenth of the training, and how its 50 methods end."""
    groups = {"up to N/2": (0, 0.5), "N": (1, 1), "2N": (2, 2), "4N": (4, 4), "8N": (8, 8)}
    found = {"done": summary["done"], "total": summary["total"], "updated_at": summary["updated_at"], "layers": len(summary["at_the_end"]["layers"]), "learning": {}}
    for moment in ("at_the_end", "after_a_tenth"):
        values = defaultdict(list)
        for layer in summary[moment]["layers"]:
            for new, learning in zip(layer["grid"], layer["learning"]):
                for name, (lowest, highest) in groups.items():
                    if learning is not None and lowest <= new / layer["N"] <= highest and (lowest > 0 or new / layer["N"] <= 0.5):
                        values[name].append(100 * learning)
        found["learning"][moment] = {name: float(np.mean(values[name])) for name in groups}
        methods = summary[moment]["methods"]
        found[moment] = {"best": min(method["loss_above_the_lowest"] for method in methods), "worst": max(method["loss_above_the_lowest"] for method in methods),
                         "adding_nothing": methods[0]["loss_above_the_lowest"] + methods[0]["learning"],
                         "best_learning": max(method["learning"] for method in methods), "worst_learning": min(method["learning"] for method in methods)}
    return found


def collect() -> None:
    snapshot = {"collected_at": datetime.now().isoformat(timespec="minutes"), "signals": read_json(RESULTS / "signals/grades.json"),
                "policies": read_json(RESULTS / "policies/summary.json") if (RESULTS / "policies/summary.json").exists() else None,
                "check": read_json(RESULTS / "check/grades.json") if (RESULTS / "check/grades.json").exists() else None,
                "budget": read_json(RESULTS / "budget/summary.json") if (RESULTS / "budget/summary.json").exists() else None,
                "search": read_json(RESULTS / "search/summary.json") if (RESULTS / "search/summary.json").exists() else None,
                "more_seeds": read_json(RESULTS / "policies_more_seeds/summary.json") if (RESULTS / "policies_more_seeds/summary.json").exists() else None,
                "experiment_042": digest_of_experiment_042(read_json(EXPERIMENT_042)) if EXPERIMENT_042.exists() else None}
    SNAPSHOT.write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    print(f"wrote {SNAPSHOT.relative_to(ROOT)}")


# ---------------------------------------------------------------- helpers

def number(value: float | None, digits: int = 2) -> str:
    if value is None or not math.isfinite(value):
        return "–"
    text = f"{value:.{digits}f}"
    return text.replace("-", "−") if float(text) else text.replace("-", "")


def signed(value: float, digits: int = 2) -> str:
    return ("+" if round(value, digits) > 0 else "") + number(value, digits)


def save_chart(figure, name: str) -> None:
    figure.savefig(CHARTS / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def color_of(name: str, results: dict) -> str:
    if name.startswith("found_"):
        return OURS
    if name.startswith("style_of_"):
        return FROM_GRADIENTS
    if name in results["signals"]["from_the_weights"] or name in ("narrowest_layer", "formula", "budget_formula", "budget_narrowest_layer", "budget_same_part"):
        return FROM_WEIGHTS
    if name in results["signals"]["from_the_gradients"]:
        return FROM_GRADIENTS
    return WITH_TRAINING if name in ("best_layer", "short_trial", "budget_short_trial") else WITHOUT_A_SIGNAL


def needs_of(name: str, results: dict) -> str:
    if name.startswith("found_"):
        return "the weights" if name == "found_which_layer" else "the weights and the history of the training"
    if name.startswith("style_of_"):
        return "the gradients of the training"
    if name in ("narrowest_layer", "formula", "narrow", "inputs_for_a_neuron", "budget_formula", "budget_narrowest_layer", "budget_same_part"):
        return "the structure"
    if name in results["signals"]["from_the_weights"]:
        return "the weights"
    if name in results["signals"]["from_the_gradients"]:
        return "the gradients of the training"
    return "a training of every choice" if name in ("best_layer", "short_trial", "budget_short_trial") else "nothing"


def in_a_list(names: list[str]) -> str:
    return "none" if not names else names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


# ---------------------------------------------------------------- round 1: where

def means_of_where(results: dict, moment: str) -> dict[str, dict[str, float]]:
    """choice -> its grades of "where", the mean over the numbers of new neurons."""
    by_number = results["signals"][moment]["where"]
    names = list(next(iter(by_number.values())))
    return {name: {grade: float(np.mean([of_number[name][grade] for of_number in by_number.values()])) for grade in ("gain_of_the_chosen_layer", "regret", "hit")}
            for name in names}


def best_first(means: dict[str, dict[str, float]]) -> list[str]:
    return sorted(means, key={name: -grades["gain_of_the_chosen_layer"] for name, grades in means.items()}.get)


def chart_of_where(results: dict) -> None:
    """One bar for every signal and every choice without a signal: the gain of the layer it names, best first."""
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH * 1.7, 5.2))
    for axis, (moment, title) in zip(axes, MOMENTS.items()):
        means = means_of_where(results, moment)
        order = best_first(means)
        values = [means[name]["gain_of_the_chosen_layer"] for name in order]
        axis.barh(range(len(order)), values, color=[color_of(name, results) for name in order], height=0.66)
        for place, value in enumerate(values):
            axis.text(value + 0.01 * max(values), place, number(value, 1), va="center", fontsize=8.5, color=INK)
        axis.set_yticks(range(len(order)), [NAMES[name] for name in order], fontsize=8.5)
        axis.set_ylim(len(order) - 0.5, -0.5)
        axis.set_xlim(0, 1.12 * max(values))
        axis.grid(False, axis="y")
        axis.set_title(f"Gain {title}", fontsize=10)
        axis.set_xlabel("gain of the named layer, in % of the loss before\n(0 = the same network without new neurons)", fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in (FROM_WEIGHTS, FROM_GRADIENTS, WITHOUT_A_SIGNAL, WITH_TRAINING)]
    figure.legend(handles, ["signal from the weights", "signal from the gradients of the training", "no signal", "needs a training of every layer"], loc="upper center", ncol=4,
                  bbox_to_anchor=(0.5, 1.04))
    figure.tight_layout()
    save_chart(figure, "047-where.png")


def table_of_where(results: dict) -> str:
    lines = ["| Signal or choice | Needs | Gain of the named layer, whole generation | Lost against the best layer | Names the best layer | Gain, short trial | Order | Tells who has enough |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    at_the_end, short = means_of_where(results, "at_the_end"), means_of_where(results, "after_a_short_trial")
    signals = results["signals"]["at_the_end"]["signals"]
    for name in best_first(at_the_end):
        grades = signals.get(name, {})
        lines.append(f"| {NAMES[name]} | {needs_of(name, results)} | {number(at_the_end[name]['gain_of_the_chosen_layer'], 1)} | {number(at_the_end[name]['regret'], 1)} | "
                     f"{number(100 * at_the_end[name]['hit'], 0)}% | {number(short[name]['gain_of_the_chosen_layer'], 1)} | {number(grades.get('order'))} | {number(grades.get('enough'))} |")
    return "\n".join(lines)


# ---------------------------------------------------------------- how much

def chart_of_how_much(results: dict) -> None:
    """The measured gain against the number of new neurons, one line for every size of layer."""
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH * 1.5, 3.8), sharey=False)
    shades = {"4": "#0d3b78", "16": "#2a78d6", "64": "#9cc4f2"}
    for axis, (moment, title) in zip(axes, MOMENTS.items()):
        how_much = results["signals"][moment]["how_much"]
        for neurons, by_number in how_much.items():
            numbers = sorted(by_number, key=int)
            axis.plot(range(len(numbers)), [by_number[new]["gain"] for new in numbers], marker="o", lw=2, color=shades.get(neurons, MUTED), label=f"layer of {neurons} neurons")
        axis.axhline(0, color=INK, lw=1.4)
        axis.set_xticks(range(len(numbers)), numbers)
        axis.set_xlabel("new neurons", fontsize=9)
        axis.set_title(f"Gain {title}", fontsize=10)
        axis.grid(False, axis="x")
    axes[0].set_ylabel("gain in % of the loss before\n(0 = no new neurons)", fontsize=9)
    axes[0].legend(fontsize=8.5)
    figure.tight_layout()
    save_chart(figure, "047-how-much.png")


def table_of_how_much(results: dict) -> str:
    how_much = results["signals"]["at_the_end"]["how_much"]
    numbers = sorted(next(iter(how_much.values())), key=int)
    lines = ["| Neurons of the layer | " + " | ".join(f"{new} new: gain" for new in numbers) + " | " + " | ".join(f"{new} new: gain for 1000 new weights" for new in numbers) + " |",
             "| --- |" + " ---: |" * (2 * len(numbers))]
    for neurons, by_number in how_much.items():
        lines.append(f"| {neurons} | " + " | ".join(number(by_number[new]["gain"], 1) for new in numbers) + " | "
                     + " | ".join(number(by_number[new]["gain_for_1000_weights"], 1) for new in numbers) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- round 3: the check of the formula

COLORS_OF_THE_DATASETS = {"made_up": "#7446c9", "mnist": "#2a78d6", "fashion_mnist": "#eb6834"}


def chart_of_the_check(results: dict) -> None:
    """Every choice (layer, number of new neurons) of the new networks: the measured gain against the gain that the formula gave."""
    points = results["check"]["points"]
    figure, axis = plt.subplots(figsize=(WIDTH, 5.6))
    for dataset, color in COLORS_OF_THE_DATASETS.items():
        for first, marker in ((True, "o"), (False, "^")):
            own = [point for point in points if point["dataset"] == dataset and point["first_layer"] == first]
            axis.scatter([point["calculated"] for point in own], [point["measured"] for point in own], s=22, color=color, marker=marker, alpha=0.75, linewidths=0,
                         label=f"{DATASETS[dataset]}, {'first layer' if first else 'later layer'}")
    highest = max(max(point["calculated"] for point in points), max(point["measured"] for point in points))
    axis.plot([0, highest], [0, highest], color=INK, lw=1.4)
    axis.annotate("measured = calculated", (0.62 * highest, 0.62 * highest), xytext=(6, -12), textcoords="offset points", fontsize=8.5, color=INK)
    axis.axhline(0, color=MUTED, lw=1.0)
    axis.set_xlabel("gain that the formula gave before the run, in % of the loss before", fontsize=9)
    axis.set_ylabel("measured gain, in % of the loss before\n(0 = the same network without new neurons)", fontsize=9)
    axis.legend(fontsize=8, ncol=2, loc="upper left")
    figure.tight_layout()
    save_chart(figure, "047-check-of-the-formula.png")


def table_of_the_check(results: dict) -> str:
    """One row for every place and size of layer, one column for every number of new neurons: measured / calculated."""
    cells = results["check"]["cells"]
    numbers = sorted({cell["new"] for cell in cells})
    lines = ["| Layer | Neurons | " + " | ".join(f"{new} new: measured / calculated" for new in numbers) + " |", "| --- | ---: |" + " ---: |" * len(numbers)]
    for place in ("first layer", "later layer"):
        for neurons in sorted({cell["neurons"] for cell in cells}):
            own = {cell["new"]: cell for cell in cells if cell["place"] == place and cell["neurons"] == neurons}
            if own:
                lines.append(f"| {place.capitalize()} | {neurons} | " + " | ".join(f"{number(own[new]['measured'], 1)} / {number(own[new]['calculated'], 1)}" for new in numbers) + " |")
    return "\n".join(lines)


def facts_of_the_check(results: dict) -> dict[str, str]:
    check = results["check"]
    return {
        "check_networks": str(check["networks"]), "check_cases": str(check["cases"]), "table_check": table_of_the_check(results),
        "check_explained": in_a_list([f"{number(100 * part, 0)}% on {DATASETS[dataset]}" for dataset, part in check["explained_by_dataset"].items()]),
        "check_order": number(check["order_in_a_network"]), "check_names_the_best": number(100 * check["names_the_best"], 0),
        "check_share": number(100 * check["share_of_the_best_gain"], 0),
        "formula_g": in_a_list([f"{number(value, 0)} for {DATASETS[dataset]}" for dataset, value in check["formula"]["G"].items()]),
        "formula_p": number(check["formula"]["P"]["first_layer"], 1),
        **facts_of_the_wide_layers(check), **facts_of_the_size_of_the_gain(check["size_of_the_gain"]), **facts_of_the_powers(check["powers"]),
    }


def facts_of_the_powers(powers: list[dict]) -> dict[str, str]:
    """The square root next to the power that is closest for the wide layers, on all networks of the rounds 1 and 3."""
    half = next(one for one in powers if one["power"] == 0.5)
    by_distance = {one["power"]: abs(math.log(one["measured_for_calculated_in_wide_layers"])) for one in powers}
    closest = next(one for one in powers if one["power"] == min(by_distance, key=by_distance.get))
    return {"power_half_explained": number(100 * half["explained"], 0), "power_half_wide": number(half["measured_for_calculated_in_wide_layers"], 1),
            "power_closest": number(closest["power"], 1), "power_closest_explained": number(100 * closest["explained"], 0),
            "power_closest_wide": number(closest["measured_for_calculated_in_wide_layers"], 1)}


WIDE_LAYER = 64


def facts_of_the_wide_layers(check: dict) -> dict[str, str]:
    """Where the formula is furthest off: the layers of WIDE_LAYER neurons, the mean of their cells."""
    wide = [cell for cell in check["cells"] if cell["neurons"] == WIDE_LAYER]
    return {"check_wide_measured": number(float(np.mean([cell["measured"] for cell in wide])), 1), "check_wide_calculated": number(float(np.mean([cell["calculated"] for cell in wide])), 1)}


def facts_of_the_size_of_the_gain(size: dict) -> dict[str, str]:
    tried = size["tried"]
    best = max(tried, key={name: grades["within_a_factor_of_two"] for name, grades in tried.items()}.get)
    return {"g_networks": str(size["networks"]), "g_tried": COUNTS[len(tried)], "g_tried_list": in_a_list([QUANTITIES_OF_THE_TRAINING[name] for name in tried]),
            "g_best": QUANTITIES_OF_THE_TRAINING[best], "g_best_within": number(100 * tried[best]["within_a_factor_of_two"], 0)}


# ---------------------------------------------------------------- round 7: the search, and the three questions

QUESTIONS = {  # the question of the search -> (its grade on the check, digits, what the axis says)
    "which_layer": ("gain_of_the_named_layer", 1, "gain of the layer it names,\nin % of the loss before (0 = no new neurons)"),
    "layer_and_number": ("order", 2, "order inside a network\n(1 = all choices in the order of their gains)"),
    "worth_it": ("order_over_all_networks", 2, "order over all networks and datasets\n(1 = it knows how large every gain is)"),
}
TITLES_OF_THE_QUESTIONS = {"which_layer": "1. Which layer?", "layer_and_number": "2. Which layer and how many?", "worth_it": "3. Is it worth it at all?"}
FAMILY = "without gradients"
OURS, SIMPLE, OF_PAPERS = "#0d3b78", "#9a9a94", "#1b8a7a"
REFERENCES = {  # name in the search -> (how the report calls it, its formula, its color)
    "1 / N": ("Narrowest layer", "1 / N", SIMPLE), "size and place": ("Size and place", "P \\cdot \\left(\\tfrac{1}{\\sqrt{N}} - \\tfrac{1}{\\sqrt{N + n}}\\right)", SIMPLE),
    "GradMax": ("In the style of GradMax", "\\textstyle\\sum_{k \\le n} \\sigma_k(M)^2", OF_PAPERS), "NORTH": ("In the style of NORTH", "r_{\\text{act}}", OF_PAPERS),
    "TINY": ("In the style of TINY", "B", OF_PAPERS),
}
FOUND_NAMES = ("Found, first", "Found, second", "Found, third")
LETTERS = {  # the quantities of the found formulas: what the report says about each
    "N": "$N$: the neurons the layer has. From the structure.",
    "first layer": "$P$: the place of the layer, 2.7 for the first hidden layer and 1 for every later one. A constant, fitted in round 1.",
    "place": "$\\ell$: the number of the hidden layer, 1 for the first one. From the structure.",
    "last weights": "$w_{\\text{last}}$: the mean squared weight of the output layer. Calculated from the weights.",
    "loss": "$\\text{loss}$: the validation loss before the growth. From the recorded loss.",
    "moved since start, in": "$m_{\\text{in}}$: how far the incoming weights of the layer moved since the start of the training, as a part of their length at the start. "
                             "A layer that moved far has learned much. From the history of the training.",
    "moved since start, out": "$m_{\\text{out}}$: the same for the weights with which the next layer reads the layer. From the history of the training.",
    "neurons to widest": "$N / N_{\\max}$: the neurons of the layer for those of the widest hidden layer. From the structure.",
    "q_kappa": "$q_\\kappa$: the direction that the weights of the layer lose, 1 minus their smallest singular value for their largest (Experiment 042). Calculated from the weights.",
    "rank used": "$r_{\\text{in}}$: how many directions the weights of the layer use, for every neuron. Calculated from the weights.",
    "size of outgoing": "$\\overline{w_{\\text{out}}^2}$: the mean squared weight with which the next layer reads the layer. Calculated from the weights.",
    "spread of neurons": "$\\text{spread}$: how unequal the lengths of the neurons of the layer are, their spread for their mean. Calculated from the weights.",
    "readers": "$R$: the neurons of the next layer, which read the layer. From the structure.",
    "n": "$n$: the new neurons. The choice.",
    "weights of a neuron": "$c$: the weights that one new neuron of the layer adds. From the structure.",
    "weights of the network": "$W_{\\text{all}}$: all weights of the network. From the structure.",
    "learning L": "$L$: the learning of Experiment 045, $n \\cdot \\text{loss} / (150 \\, (N + n))$. From the structure and the recorded loss.",
    "forgetting F": "$F$: the forgetting of Experiment 045, from how far a change of the layer reaches the outputs. Calculated from the weights.",
    "moved in last half, in": "$h_{\\text{in}}$: how far the incoming weights of the layer moved in the last half of the training, as a part of their length. From the history of the training.",
}
DIFFERENCES = "learning minus forgetting"
CLEARLY_AHEAD = {"which_layer": 0.2, "layer_and_number": 0.03, "worth_it": 0.03}  # of the grade of a question: a formula that is ahead by less is level


def rows_of_a_question(results: dict, question: str) -> list[tuple[str, str, str, dict]]:
    """(name, formula, color, grades) of the three found formulas, the two simple ones and the three in the style of papers,
    from the best grade of the question on the check to the worst."""
    search, grade = results["search"], QUESTIONS[question][0]
    rows = [(name, one["written"], OURS, one) for name, one in zip(FOUND_NAMES, search["best"][FAMILY][question])]
    rows += [(*REFERENCES[name], one) for name, one in search["references"].items()]
    return [rows[place] for place in np.argsort([-row[3]["check"][grade] for row in rows], kind="stable")]


def chart_of_the_three_questions(results: dict) -> None:
    """One picture for every question: the grade on the new networks of the found formulas, the simple ones and the paper styles."""
    figure, axes = plt.subplots(1, 3, figsize=(WIDTH * 1.9, 4.2))
    for axis, (question, (grade, digits, label)) in zip(axes, QUESTIONS.items()):
        rows = rows_of_a_question(results, question)
        values = [row[3]["check"][grade] for row in rows]
        axis.barh(range(len(rows)), values, color=[row[2] for row in rows], height=0.68)
        for place, value in enumerate(values):
            axis.text(value - 0.015 * max(values), place, number(value, digits), va="center", ha="right", fontsize=8.5, color="white", fontweight="bold")
        another = results["search"]["another_seed"]["check"][grade]
        axis.axvline(another, color=INK, lw=1.4, ls="--")
        axis.text(another, -0.62, f"a second training of the same network: {number(another, digits)}", ha="right", va="bottom", fontsize=8, color=INK)
        if question == "which_layer":
            best = rows[0][3]["check"]["gain_of_the_best_layer"]
            axis.axvline(best, color=INK, lw=1.6)
            axis.text(best, len(rows) - 0.22, f"the best layer: {number(best, 1)}", ha="right", va="center", fontsize=8, color=INK)
        axis.set_yticks(range(len(rows)), [row[0] for row in rows], fontsize=8.5)
        axis.set_ylim(len(rows) + 0.15, -1.05)
        axis.set_xlim(0, 1.16 * max(max(values), another))
        axis.grid(False, axis="y")
        axis.set_xlabel(label, fontsize=8.5)
        axis.set_title(TITLES_OF_THE_QUESTIONS[question], fontsize=10.5, fontweight="bold", loc="left")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in (OURS, SIMPLE, OF_PAPERS)]
    figure.legend(handles, ["found by the search, without gradients", "the simple rules of the rounds 1 to 5", "scores in the style of three papers"], loc="upper center", ncol=3,
                  bbox_to_anchor=(0.5, 1.06))
    figure.tight_layout()
    save_chart(figure, "047-three-questions.png")


COLUMNS_OF_THE_QUESTIONS = {  # question -> [(heading, grade, digits, percent)]
    "which_layer": [("Gain of the layer it names", "gain_of_the_named_layer", 1, False), ("Names the best layer", "names_the_best_layer", 0, True)],
    "layer_and_number": [("Order inside a network", "order", 2, False), ("Explained", "explained", 0, True)],
    "worth_it": [("Order over all networks", "order_over_all_networks", 2, False), ("Tells what is worth it", "tells_what_is_worth_it", 2, False),
                 ("Within a factor of two", "within_a_factor_of_two", 0, True)],
}


def table_of_a_question(results: dict, question: str) -> str:
    columns = COLUMNS_OF_THE_QUESTIONS[question]
    lines = ["| Score | Formula | Needs | " + " | ".join(heading for heading, _, _, _ in columns) + " |", "| --- | --- | --- |" + " ---: |" * len(columns)]
    for name, formula, _, one in rows_of_a_question(results, question):
        cells = [number(100 * one["check"][grade], digits) + "%" if percent else number(one["check"][grade], digits) for _, grade, digits, percent in columns]
        lines.append(f"| {name} | ${formula}$ | {one['needs']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def letters_of_the_found(results: dict) -> str:
    """One line for every quantity of the formulas that the report writes out: the three products of every question, and the best
    difference of every question. A quantity without a text of its own gets its name from the search."""
    search = results["search"]
    shown = [one for rows in search["best"][FAMILY].values() for one in rows] + [rows[0] for rows in search["best"][DIFFERENCES].values()]
    every = {name for one in shown for name in one["quantities"]}
    lines = [f"- {LETTERS[name]}" for name in LETTERS if name in every]
    lines += [f"- ${search['symbols'][name][0]}$: {name}. Needs: the {search['symbols'][name][1]}." for name in sorted(every - set(LETTERS))]
    return "\n".join(lines)


def differences_written(results: dict) -> str:
    search = results["search"]
    return "\n\n".join(f"**{TITLES_OF_THE_QUESTIONS[question]}**\n\n$${search['best'][DIFFERENCES][question][0]['written']}$$" for question in QUESTIONS)


def table_of_the_differences(results: dict) -> str:
    search = results["search"]
    lines = ["| Question | Its grade | Learning minus forgetting | Best product of round 7 | Size and place |", "| --- | --- | ---: | ---: | ---: |"]
    for question, (grade, digits, label) in QUESTIONS.items():
        cells = [number(one["check"][grade], digits) for one in (search["best"][DIFFERENCES][question][0], search["best"][FAMILY][question][0], search["references"]["size and place"])]
        lines.append(f"| {TITLES_OF_THE_QUESTIONS[question]} | {label.splitlines()[0].rstrip(',')} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def answer_of_the_differences(results: dict) -> str:
    search = results["search"]
    ahead = [TITLES_OF_THE_QUESTIONS[question][:1] for question, (grade, _, _) in QUESTIONS.items()
             if search["best"][DIFFERENCES][question][0]["check"][grade] - search["best"][FAMILY][question][0]["check"][grade] > CLEARLY_AHEAD[question]]
    if not ahead:
        return "no. The shape learning minus forgetting is level with the products on all three questions."
    return f"a little, for question {in_a_list(ahead)}; on the other questions it is level with the products."


def facts_of_the_search(results: dict) -> dict[str, str]:
    search = results["search"]
    found, references, everything = search["best"][FAMILY], search["references"], search["best"]["everything"]
    facts = {"search_differences": f"{search['formulas'][DIFFERENCES]:,}", "differences_written": differences_written(results), "table_differences": table_of_the_differences(results),
             "differences_answer": answer_of_the_differences(results)}
    facts |= {"search_formulas": f"{sum(search['formulas'].values()):,}", "search_formulas_without_gradients": f"{search['formulas'][FAMILY]:,}", "search_quantities": str(search["quantities"]),
             "search_cases": str(search["cases_of_round_1"]), "search_check_cases": str(search["cases_of_the_check"]), "letters_of_the_found": letters_of_the_found(results),
             "part_worth_it": number(100 * search["part_worth_it_on_the_check"], 0)}
    for question, (grade, digits, _) in QUESTIONS.items():
        facts |= {f"{question}_another_seed": number(search["another_seed"]["check"][grade], digits), f"table_{question}": table_of_a_question(results, question), f"{question}_found": number(found[question][0]["check"][grade], digits),
                  f"{question}_found_formula": found[question][0]["written"], f"{question}_with_gradients": number(everything[question][0]["check"][grade], digits),
                  f"{question}_narrowest": number(references["1 / N"]["check"][grade], digits), f"{question}_size_and_place": number(references["size and place"]["check"][grade], digits),
                  f"{question}_papers": in_a_list([f'{name} {number(references[name]["check"][grade], digits)}' for name in ("GradMax", "NORTH", "TINY")])}
    worth = {name: one["check"] for name, one in (("found", found["worth_it"][0]), ("place", references["size and place"]))}
    return facts | {"worth_it_another_seed_within": number(100 * search["another_seed"]["check"]["within_a_factor_of_two"], 0), "which_layer_best": number(references["1 / N"]["check"]["gain_of_the_best_layer"], 1),
                    "worth_it_found_tells": number(worth["found"]["tells_what_is_worth_it"]), "worth_it_place_tells": number(worth["place"]["tells_what_is_worth_it"]),
                    "worth_it_found_within": number(100 * worth["found"]["within_a_factor_of_two"], 0), "worth_it_place_within": number(100 * worth["place"]["within_a_factor_of_two"], 0)}


FOUND_POLICIES = ("found_which_layer", "found_layer_and_number", "found_worth_it")
STYLES_OF_THE_PAPERS = ("style_of_gradmax", "style_of_north", "style_of_tiny")
SHOWN_POLICIES = ("short_trial", "formula", "narrowest_layer", *FOUND_POLICIES, *STYLES_OF_THE_PAPERS, "first_layer", "random_layer", "last_layer")


def networks_where_lower(rows: list[dict], policy: str, other: str) -> int:
    return networks_compared(rows, policy, other)[0]


def networks_compared(rows: list[dict], policy: str, other: str) -> tuple[int, int, int]:
    """In how many of the networks (dataset, start and seed) the first policy ends with a lower, the same and a higher validation
    loss than the other. The same: both chose the same layers."""
    losses = {(row["dataset"], row["structure"], row["seed"], row["policy"]): row["loss"] for row in rows}
    pairs = [(losses[(*network, policy)], losses[(*network, other)]) for network in {key[:3] for key in losses}]
    return sum(1 for first, second in pairs if first < second), sum(1 for first, second in pairs if first == second), sum(1 for first, second in pairs if first > second)


RULES_WITH_MORE_SEEDS = (*FOUND_POLICIES, "formula", "narrowest_layer", "short_trial")


def whole_networks(rows: list[dict]) -> list[dict]:
    """The rows of the rules of round 10 and of never growing, for the networks (dataset, start, seed) that have all of them."""
    wanted = (*RULES_WITH_MORE_SEEDS, "no_growth")
    by_network = defaultdict(list)
    for row in rows:
        if row["policy"] in wanted:
            by_network[row["dataset"], row["structure"], row["seed"]].append(row)
    return [row for of_network in by_network.values() if len(of_network) == len(wanted) for row in of_network]


def facts_of_more_seeds(results: dict) -> dict[str, str]:
    """Round 10: the found formulas and the simple rules on three more seeds, next to the three seeds of round 8 and to all six."""
    more = results["more_seeds"]
    if not more:
        return {"more_seeds": "Pending: round 10 has not finished a network yet.", "more_seeds_sentence": ""}
    old, new = whole_networks(results["policies"]["rows"]), whole_networks(more["rows"])
    if not new:
        return {"more_seeds": "Pending: round 10 has not finished a network yet.", "more_seeds_sentence": ""}
    groups = {"Seeds 30 to 32 (round 8)": old, "Seeds 33 to 35 (round 10)": new, "All six seeds": old + new}
    means = {name: losses_of(rows)[None] for name, rows in groups.items()}
    networks = len(old + new) // (len(RULES_WITH_MORE_SEEDS) + 1)
    lines = ["| Rule | " + " | ".join(groups) + f" | Against size and place in {networks} networks: lower / the same / higher |", "| --- |" + " ---: |" * (len(groups) + 1)]
    for policy in sorted(RULES_WITH_MORE_SEEDS, key=means["All six seeds"].get):
        wins = "–" if policy == "formula" else " / ".join(str(count) for count in networks_compared(old + new, policy, "formula"))
        lines.append(f"| {NAMES[policy]} | " + " | ".join(number(means[name][policy], 1) for name in groups) + f" | {wins} |")
    partial = "" if more["status"] == "complete" else f"Partial: {more['done']} of {more['total']} runs of round 10, updated {more['updated_at']}; the table has the networks that are whole.\n\n"
    six, (lower, same, higher) = means["All six seeds"], networks_compared(old + new, "found_which_layer", "formula")
    sentence = (f" With three more seeds (round 10) it ends at {number(six['found_which_layer'], 1)}% over all six seeds, size and place at {number(six['formula'], 1)}% and the short trial at "
                f"{number(six['short_trial'], 1)}%. Of {networks} networks it ends lower than size and place in {lower}, the same in {same} and higher in {higher}.")
    return {"more_seeds": partial + "\n".join(lines), "more_seeds_sentence": sentence}


def facts_of_the_found_policies(losses: dict, rows: list[dict]) -> dict[str, str]:
    mean = losses[None]
    best_found, best_style = min(FOUND_POLICIES, key=mean.get), min(STYLES_OF_THE_PAPERS, key=mean.get)
    wins = {f"found_wins_against_{name}": str(networks_where_lower(rows, "found_which_layer", other))
            for name, other in (("formula", "formula"), ("trial", "short_trial"), ("narrowest", "narrowest_layer"))}
    networks = len({(row["dataset"], row["structure"], row["seed"]) for row in rows})
    lead = "with three seeds this lead is small and not yet safe."
    return wins | {"found_lead": lead, "found_which_layer_loss": number(mean["found_which_layer"], 1), "found_policies": in_a_list([f"{NAMES[policy].lower()} {number(mean[policy], 1)}%" for policy in sorted(FOUND_POLICIES, key=mean.get)]),
            "styles_of_the_papers": in_a_list([f"{NAMES[policy].lower()} {number(mean[policy], 1)}%" for policy in sorted(STYLES_OF_THE_PAPERS, key=mean.get)]),
            "best_found_policy": NAMES[best_found], "best_found_policy_loss": number(mean[best_found], 1), "best_style": NAMES[best_style], "best_style_loss": number(mean[best_style], 1),
            "found_against_the_rules": ("lower than" if mean[best_found] < min(mean["formula"], mean["narrowest_layer"]) else "not lower than")}


# ---------------------------------------------------------------- round 2: the policies

def losses_of_the_policies(results: dict) -> dict[str, dict[str, float]]:
    return losses_of(results["policies"]["rows"])


def losses_of(rows: list[dict]) -> dict[str, dict[str, float]]:
    """dataset -> policy -> the mean validation loss at the end. The key None: the mean of the datasets of the loss in % of the
    loss of the network that never grows."""
    found = {}
    for dataset in DATASETS:
        by_policy = defaultdict(list)
        for row in rows:
            if row["dataset"] == dataset:
                by_policy[row["policy"]].append(row["loss"])
        if by_policy:
            found[dataset] = {policy: float(np.mean(values)) for policy, values in by_policy.items()}
    policies = [policy for policy in next(iter(found.values())) if all(policy in of_dataset for of_dataset in found.values())]
    found[None] = {policy: float(np.mean([100 * of_dataset[policy] / of_dataset["no_growth"] for dataset, of_dataset in found.items() if dataset])) for policy in policies}
    return found


def policies_best_first(losses: dict) -> list[str]:
    return sorted(losses[None], key=losses[None].get)


def chart_of_the_policies(results: dict) -> None:
    losses = losses_of_the_policies(results)
    shown = {dataset: {policy: loss for policy, loss in of_dataset.items() if policy in (*SHOWN_POLICIES, "no_growth")} for dataset, of_dataset in losses.items()}
    chart_of_grown_networks(results, shown, "047-policies.png")


def chart_of_the_budget(results: dict) -> None:
    chart_of_grown_networks(results, losses_of(results["budget"]["rows"]), "047-budget.png")


def chart_of_grown_networks(results: dict, losses: dict, file: str) -> None:
    """One picture for every dataset and one for the mean: the validation loss at the end of every policy, the lowest mean on the left."""
    order = [policy for policy in policies_best_first(losses) if policy != "no_growth"]
    panels = [dataset for dataset in losses if dataset] + [None]
    figure, axes = plt.subplots(1, len(panels), figsize=(WIDTH * 1.9, 5.6))
    for axis, dataset in zip(axes, panels):
        values = [losses[dataset][policy] for policy in order]
        axis.bar(range(len(order)), values, color=[color_of(policy, results) for policy in order], width=0.75)
        for place, value in enumerate(values):  # the number stands inside its bar, so that it does not cover the line of the network that never grows
            axis.text(place, value - 0.02 * max(values), number(value, 3 if dataset else 1), ha="center", va="top", rotation=90, fontsize=7.5, color="white",
                      fontweight="bold" if value == min(values) else "normal")
        if dataset:
            axis.axhline(losses[dataset]["no_growth"], color=INK, lw=1.6)
        axis.set_xticks(range(len(order)), [NAMES[policy] for policy in order], rotation=90, fontsize=7.5)
        axis.set_ylim(0, 1.08 * max(max(values), losses[dataset]["no_growth"] if dataset else 0))
        axis.grid(False, axis="x")
        axis.set_title(DATASETS[dataset] if dataset else "Mean, in % of the loss of\nthe network that never grows", fontsize=9.5, fontweight="normal" if dataset else "bold")
    axes[0].set_ylabel("validation loss at the end\n(lower is better)", fontsize=9)
    figure.tight_layout()
    save_chart(figure, file)


def table_of_the_budget(results: dict) -> str:
    """One row for every plan: its loss at the end, and the network it built (the mean neurons of the first hidden layer and of a later one, the weights)."""
    rows = results["budget"]["rows"]
    losses = losses_of(rows)
    datasets = [dataset for dataset in losses if dataset]
    lines = ["| Plan | Needs | " + " | ".join(DATASETS[dataset] for dataset in datasets) + " | Mean, in % of never growing | Neurons at the end: first layer / a later layer | Weights at the end |",
             "| --- | --- |" + " ---: |" * (len(datasets) + 3)]
    for policy in policies_best_first(losses):
        own = [row for row in rows if row["policy"] == policy]
        first, later = float(np.mean([row["neurons_at_the_end"][0] for row in own])), float(np.mean([np.mean(row["neurons_at_the_end"][1:]) for row in own]))
        lines.append(f"| {NAMES[policy]} | {needs_of(policy, results)} | " + " | ".join(number(losses[dataset][policy], 3) for dataset in datasets)
                     + f" | {number(losses[None][policy], 1)} | {first:.0f} / {later:.0f} | {float(np.mean([row['weights_at_the_end'] for row in own])):,.0f} |")
    return "\n".join(lines)


def facts_of_the_budget(results: dict) -> dict[str, str]:
    losses = losses_of(results["budget"]["rows"])
    mean, order = losses[None], [policy for policy in policies_best_first(losses) if policy != "no_growth"]
    plans = [policy for policy in order if policy != "budget_short_trial"]
    behind = mean["budget_formula"] - mean[plans[0]]
    if plans[0] == "budget_formula":
        answer = f'the split by the formula is the best of the four plans ({number(mean["budget_formula"], 1)}% of the loss of the network that never grows; the next plan, "{NAMES[plans[1]]}", {number(mean[plans[1]], 1)}%).'
    else:
        answer = (f'no: "{NAMES[plans[0]]}" ends lowest ({number(mean[plans[0]], 1)}% of the loss of the network that never grows), and the split by the formula ends '
                  f'{number(behind, 1)} points behind it ({number(mean["budget_formula"], 1)}%).')
    lowest = {dataset: min(plans, key=of_dataset.get) for dataset, of_dataset in losses.items() if dataset}
    ahead = mean[plans[0]] - mean["budget_short_trial"]
    summary = (f'the best plan without training was "{NAMES[plans[0]]}" ({number(mean[plans[0]], 1)}% of the loss of the network that never grows; the next one, '
               f'"{NAMES[plans[1]]}", {number(mean[plans[1]], 1)}%), and a short trial of the plans ended {number(abs(ahead), 1)} points {"lower" if ahead > 0 else "higher"} ({number(mean["budget_short_trial"], 1)}%)')
    return {"table_budget": table_of_the_budget(results), "budget_answer": answer, "budget_trial": number(mean["budget_short_trial"], 1), "budget_summary": summary,
            "budget_by_dataset": in_a_list([f'"{NAMES[plan]}" on {DATASETS[dataset]}' for dataset, plan in lowest.items()]),
            "budget_networks": str(len({(row["dataset"], row["structure"], row["seed"]) for row in results["budget"]["rows"]}))}


def table_of_the_policies(results: dict) -> str:
    losses = losses_of_the_policies(results)
    datasets = [dataset for dataset in losses if dataset]
    lines = ["| Policy | Needs | " + " | ".join(DATASETS[dataset] for dataset in datasets) + " | Mean, in % of never growing | Layers it chose (first / later) | Weights at the end |",
             "| --- | --- |" + " ---: |" * (len(datasets) + 3)]
    rows = results["policies"]["rows"]
    for policy in [policy for policy in policies_best_first(losses) if policy in (*SHOWN_POLICIES, "no_growth")]:
        chosen = [layer for row in rows if row["policy"] == policy for layer in row["chosen_layers"]]
        first = f"{100 * sum(1 for layer in chosen if layer == 1) / len(chosen):.0f}% / {100 * sum(1 for layer in chosen if layer != 1) / len(chosen):.0f}%" if chosen else "–"
        weights = float(np.mean([row["weights_at_the_end"] for row in rows if row["policy"] == policy]))
        lines.append(f"| {NAMES[policy]} | {needs_of(policy, results)} | " + " | ".join(number(losses[dataset][policy], 3) for dataset in datasets)
                     + f" | {number(losses[None][policy], 1)} | {first} | {weights:,.0f} |")
    return "\n".join(lines)


# ---------------------------------------------------------------- the text

def filled(text: str, values: dict[str, str]) -> str:
    """The short report of 29 December does not show every fact of the rounds 1 to 5 any more; the facts it leaves out are printed."""
    print("facts that the text does not use:", [name for name in values if f"[[{name}]]" not in text])
    for name, value in values.items():
        text = text.replace(f"[[{name}]]", value)
    assert "[[" not in text, text[text.index("[["):][:60]
    return text


CLOSE_TO_THE_TRIAL = 1.5  # points of the loss of the network that never grows: a rule that ends this close to the short trial is as good


def answer_of_the_policies(losses: dict) -> str:
    """The first sentence about the growing networks, from the numbers: how the two rules that need only the structure end
    against the short trial of every layer."""
    mean = losses[None]
    best_rule = min(("narrowest_layer", "formula"), key=mean.get)
    behind = mean[best_rule] - mean["short_trial"]
    if behind <= CLOSE_TO_THE_TRIAL:
        return f'a rule that needs only the structure ends as low as the short trial of every layer: "{NAMES[best_rule]}" is {number(abs(behind), 1)} points {"behind" if behind > 0 else "ahead of"} it.'
    return f'the short trial of every layer ends lowest, and the best rule that needs only the structure, "{NAMES[best_rule]}", ends {number(behind, 1)} points behind it.'


def facts(results: dict) -> dict[str, str]:
    signals, old = results["signals"], results["experiment_042"]
    at_the_end, short = means_of_where(results, "at_the_end"), means_of_where(results, "after_a_short_trial")
    order = [name for name in best_first(at_the_end) if name != "best_layer"]
    of_signals = [name for name in order if name in signals["from_the_weights"] or name in signals["from_the_gradients"]]
    losses = losses_of_the_policies(results)
    policies = policies_best_first(losses)
    with_signal = [policy for policy in policies if policy in signals["from_the_weights"] or policy in signals["from_the_gradients"]]
    weights = {policy: float(np.mean([row["weights_at_the_end"] for row in results["policies"]["rows"] if row["policy"] == policy])) for policy in policies}
    assert weights["wanted_for_a_neuron"] < weights["narrowest_layer"], "the networks of 'wanted for every neuron' do not have fewer weights than those of the size rule"
    assert of_signals[0] == "narrow", "the narrowest layer is not the best signal of round 1 any more: the text says it is"
    enough = signals["at_the_end"]["signals"]
    best_at_enough = max(enough, key={name: grades["enough"] for name, grades in enough.items()}.get)
    return {
        "networks": str(signals["networks"]), "cases": str(signals["cases"]),
        "table_where": table_of_where(results), "table_how_much": table_of_how_much(results), "table_policies": table_of_the_policies(results),
        "best_signal": NAMES[of_signals[0]], "best_signal_gain": number(at_the_end[of_signals[0]]["gain_of_the_chosen_layer"], 1),
        "best_signal_hit": number(100 * at_the_end[of_signals[0]]["hit"], 0), "best_signal_regret": number(at_the_end[of_signals[0]]["regret"], 1),
        "best_layer_gain": number(at_the_end["best_layer"]["gain_of_the_chosen_layer"], 1), "random_layer_gain": number(at_the_end["random_layer"]["gain_of_the_chosen_layer"], 1),
        "first_layer_gain": number(at_the_end["first_layer"]["gain_of_the_chosen_layer"], 1), "first_layer_hit": number(100 * at_the_end["first_layer"]["hit"], 0),
        "best_at_enough": NAMES[best_at_enough], "best_at_enough_grade": number(enough[best_at_enough]["enough"]),
        "best_policy_with_a_signal": NAMES[with_signal[0]], "best_policy_with_a_signal_loss": number(losses[None][with_signal[0]], 1),
        "short_trial_loss": number(losses[None]["short_trial"], 1), "first_layer_loss": number(losses[None]["first_layer"], 1),
        "narrowest_layer_loss": number(losses[None]["narrowest_layer"], 1), "formula_loss": number(losses[None]["formula"], 1),
        "policies_answer": answer_of_the_policies(losses),
        "random_layer_loss": number(losses[None]["random_layer"], 1), "last_layer_loss": number(losses[None]["last_layer"], 1),
        "policy_networks": str(len({(row["dataset"], row["structure"], row["seed"]) for row in results["policies"]["rows"]})),
        "old_done": str(old["done"]), "old_total": str(old["total"]), "old_layers": str(old["layers"]),
        "old_table": "\n".join(["| New neurons, for N old ones | Learning at the end of the training | Learning after a tenth of it |", "| --- | ---: | ---: |"]
                               + [f"| {name} | {signed(old['learning']['at_the_end'][name], 1)} | {signed(old['learning']['after_a_tenth'][name], 1)} |" for name in old["learning"]["at_the_end"]]),
        "old_best_method": number(old["at_the_end"]["best"], 1), "old_adding_nothing": number(old["at_the_end"]["adding_nothing"], 1),
        "old_worst_method": number(old["at_the_end"]["worst"], 1),
    } | facts_of_the_check(results) | facts_of_the_budget(results) | facts_of_the_search(results) | facts_of_the_found_policies(losses, results["policies"]["rows"]) | facts_of_more_seeds(results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--collect", action="store_true", help="read the result files again and rewrite the snapshot")
    if parser.parse_args().collect:
        collect()
    results = read_json(SNAPSHOT)
    chart_of_where(results)
    chart_of_how_much(results)
    chart_of_the_policies(results)
    chart_of_the_three_questions(results)
    REPORT.write_text(filled(TEXT.read_text(encoding="utf-8"), facts(results)), encoding="utf-8")
    print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
