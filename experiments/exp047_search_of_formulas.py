"""Experiment 047, round 7: a search through many thousand formulas for where and how much to grow.

Nothing is trained here. The saved networks of round 1 (117) and of round 3 (78) have, for every layer and number of new neurons,
the measured gain and about 60 quantities that were known before the growth: the structure, the weights, the letters of the
earlier reports (learning L, forgetting F, the best difference d, the reach D, q_r, q_kappa, C), the history of the training, and
the gradients of training examples. A formula is

    score = size x quantity_1 ^ a x quantity_2 ^ b (x quantity_3 ^ c)

with one of five forms of *size* (how the score rises with the number of new neurons n in a layer of N neurons) and exponents
from a short list. Every formula is graded on round 1 for three questions, the best three for every question are kept, and only
those are graded on the networks of round 3, which the search never saw:

    question 1, which layer         the gain of the layer with the highest score, for a given number of new neurons
    question 2, layer and number    the rank correlation of the scores with the gains over the choices of one network
    question 3, is it worth it      the rank correlation over the choices of all networks and datasets together: the score has to
                                    say how large a gain is, with nothing fitted to a network or a dataset

Scores in the style of three papers are graded the same way: GradMax (the largest squared singular values of the gradient that
new neurons would get), NORTH (the effective rank of the outputs of the layer), TINY (the expressivity bottleneck).

Usage:
    python experiments/exp047_search_of_formulas.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.exp047_grades_of_the_signals import FIRST_LAYER_IN_THE_FORMULA, grade_of_a_formula, places_of_the_networks, write_json  # noqa: E402

DRAW_ARCHITECTURE_PDFS = False  # this script does not train with growingnn
OUTPUT = ROOT / "experiments/output/exp047_where_and_how_much_to_grow"
EXPONENTS = (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0)
KEPT = 3  # the best formulas of every question that are graded on the check
WIDENED = 30  # the best formulas of a question that are tried with one more quantity
WIDENINGS = 1  # how many times over
WEIGHTS_OF_FORGETTING = (0.1, 0.3, 1.0)  # of the forgetting part, when both parts have the same median on round 1 (round 9)
LEARNING_PARTS = 40  # the best products of every question that are tried as the learning part of a difference
WORTH_IT = 1.0  # % of the loss before: a growth that gains less is not worth it (question 3)
SMALLEST = 1e-300

# name -> (the key of a case, what is added to make it positive, how the report writes it, what it needs)
QUANTITIES = {
    "N": ("neurons", 0, "N", "structure"), "n": ("new", 0, "n", "structure"), "N + n": ("neurons_after", 0, "(N + n)", "structure"),
    "inputs": ("inputs", 0, "I", "structure"), "readers": ("readers", 0, "R", "structure"),
    "inputs for a neuron": ("inputs_for_a_neuron", 0, "(I / N)", "structure"), "readers for a neuron": ("readers_for_a_neuron", 0, "(R / N)", "structure"),
    "weights of a neuron": ("weights_of_a_neuron", 0, "c", "structure"), "place": ("layer", 0, "\\ell", "structure"), "layers": ("layers", 0, "\\Lambda", "structure"),
    "neurons to widest": ("neurons_to_widest", 0, "(N / N_{\\max})", "structure"), "neurons to mean": ("neurons_to_mean", 0, "(N / \\bar N)", "structure"),
    "weights of the network": ("weights_of_the_network", 0, "W_{\\text{all}}", "structure"), "neurons of the network": ("neurons_of_the_network", 0, "N_{\\text{all}}", "structure"),
    "first layer": ("first_layer", 0, "P", "structure"),
    "loss": ("loss_before", 0, "\\text{loss}", "loss"), "part of the loss gone": ("part_of_the_loss_gone", 1, "(1 + \\text{gone})", "loss"),
    "fall in the last half": ("fall_in_the_last_half", 1, "(1 + \\text{fall})", "loss"),
    "learning L": ("learning", 0, "L", "loss"), "forgetting F": ("forgetting", 0, "F", "weights"), "best difference d": ("difference", 0, "d", "weights"),
    "reach D": ("reach", 0, "D", "weights"), "rank of the readers": ("rank_of_the_readers", 0, "r_{\\text{out}}", "weights"),
    "last weights": ("last_weights", 0, "w_{\\text{last}}", "weights"), "q_r": ("q_r", 1, "(1 + q_r)", "weights"), "q_kappa": ("q_kappa", 1, "(1 + q_\\kappa)", "weights"),
    "C": ("C", 1, "(1 + C)", "weights"), "rank used": ("rank_used", 0, "r_{\\text{in}}", "weights"), "similar neurons": ("similar_neurons", 1, "(1 + \\text{similar})", "weights"),
    "outgoing length": ("outgoing_length", 0, "\\lVert w_{\\text{out}} \\rVert", "weights"),
    "size of incoming": ("size_of_incoming", 0, "\\overline{w_{\\text{in}}^2}", "weights"), "size of outgoing": ("size_of_outgoing", 0, "\\overline{w_{\\text{out}}^2}", "weights"),
    "spread of neurons": ("spread_of_neurons", 1, "(1 + \\text{spread})", "weights"),
    "stable rank in": ("stable_rank_in", 0, "s_{\\text{in}}", "weights"), "stable rank out": ("stable_rank_out", 0, "s_{\\text{out}}", "weights"),
    "moved since start, in": ("moved_since_start_in", 0, "m_{\\text{in}}", "history"), "moved since start, out": ("moved_since_start_out", 0, "m_{\\text{out}}", "history"),
    "moved in last half, in": ("moved_in_last_half_in", 0, "h_{\\text{in}}", "history"), "moved in last half, out": ("moved_in_last_half_out", 0, "h_{\\text{out}}", "history"),
    "silent neurons": ("silent_neurons", 1, "(1 + \\text{silent})", "gradients"), "rank of the outputs": ("rank_of_the_outputs", 0, "r_{\\text{act}}", "gradients"),
    "bottleneck": ("bottleneck", 0, "B", "gradients"), "bottleneck part": ("bottleneck_part", 1, "(1 + b)", "gradients"),
    "gradient for the weights": ("gradient_for_the_weights", 0, "g_w", "gradients"), "gradient for the loss": ("gradient_for_the_loss", 0, "g_{\\text{loss}}", "gradients"),
    "gradient at the readers": ("gradient_at_the_readers", 0, "\\lVert \\delta_{\\text{next}} \\rVert^2", "gradients"),
    "gradient at the layer": ("gradient_at_the_layer", 0, "\\lVert \\delta \\rVert^2", "gradients"),
    "gradient of the weights": ("gradient_of_the_weights", 0, "\\lVert \\partial W \\rVert^2", "gradients"),
    "wanted": ("wanted", 0, "\\lVert M \\rVert^2", "gradients"), "wanted for a neuron": ("wanted_for_a_neuron", 0, "(\\lVert M \\rVert^2 / N)", "gradients"),
    "wanted by the best": ("wanted_by_the_best", 0, "\\textstyle\\sum_{k \\le n} \\sigma_k(M)^2", "gradients"),
    "wanted in new directions": ("part_wanted_in_new_directions", 1, "(1 + \\text{new})", "gradients"),
    "directions wanted": ("directions_wanted", 0, "r_{\\text{eff}}(M)", "gradients"),
}
SIZES = {  # name -> how the report writes it
    "S": "\\left(\\tfrac{1}{\\sqrt{N}} - \\tfrac{1}{\\sqrt{N + n}}\\right)", "S, power 1/4": "\\left(N^{-1/4} - (N + n)^{-1/4}\\right)",
    "S, power 1": "\\left(\\tfrac{1}{N} - \\tfrac{1}{N + n}\\right)", "ln": "\\ln\\left(1 + \\tfrac{n}{N}\\right)", "none": "",
}
ORDER_OF_NEEDS = ("structure", "loss", "weights", "history", "gradients")
# the families of formulas: name -> what their quantities may need. "without gradients" is where this research wants to go: the
# structure, the weights, the recorded loss and the history of the training, with no run of the network.
FAMILIES = {"everything": ORDER_OF_NEEDS, "without gradients": ("structure", "loss", "weights", "history")}
FAMILY_THAT_GROWS = "without gradients"  # its best formula of every question is tried in networks that grow
# the scores in the style of the papers, and the simple ones of the rounds before: name -> (size, [(quantity, exponent)])
REFERENCES = {
    "1 / N": ("none", [("N", -1.0)]), "size and place": ("S", [("first layer", 1.0)]),
    "GradMax": ("none", [("wanted by the best", 1.0)]), "NORTH": ("none", [("rank of the outputs", 1.0)]), "TINY": ("none", [("bottleneck", 1.0)]),
}


def cases_of_a_part(output: Path, part: str) -> list[dict]:
    """Every case (layer and number of new neurons) of a part with everything that was known about its layer before the growth."""
    cases = json.loads((output / f"{part}/summary.json").read_text(encoding="utf-8"))["cases"]
    letters = {(row["dataset"], row["structure"], row["seed"], row["layer"], row["new"]): row
               for row in json.loads((output / "letters/summary.json").read_text(encoding="utf-8"))["rows"] if row["part"] == part}
    features = {(row["dataset"], row["structure"], row["seed"], row["layer"]): row
                for row in json.loads((output / "features/summary.json").read_text(encoding="utf-8"))["rows"] if row["part"] == part}
    joined = []
    for case in cases:
        key = (case["dataset"], case["structure"], case["seed"], case["layer"])
        case = case | letters[(*key, case["new"])] | features[key]
        joined.append(case | {"neurons_after": case["neurons"] + case["new"], "wanted_for_a_neuron": case["wanted"] / case["neurons"],
                              "part_wanted_in_new_directions": case["wanted_in_new_directions"] / max(case["wanted"], SMALLEST),
                              "first_layer": FIRST_LAYER_IN_THE_FORMULA if case["layer"] == 1 else 1.0})
    return joined


def logarithms_of_the_quantities(cases: list[dict]) -> np.ndarray:
    """(quantities, cases): the logarithm of every quantity of QUANTITIES."""
    return np.log(np.maximum(np.array([[case[key] + shift for case in cases] for key, shift, _, _ in QUANTITIES.values()], dtype=float), SMALLEST))


def logarithms_of_the_sizes(cases: list[dict]) -> np.ndarray:
    """(sizes, cases): the logarithm of every form of SIZES."""
    neurons, new = np.array([case["neurons"] for case in cases], dtype=float), np.array([case["new"] for case in cases], dtype=float)
    return np.log(np.array([neurons ** -0.5 - (neurons + new) ** -0.5, neurons ** -0.25 - (neurons + new) ** -0.25, 1 / neurons - 1 / (neurons + new),
                            np.log(1 + new / neurons), np.ones(len(cases))]))


def ranks_in_rows(values: np.ndarray) -> np.ndarray:
    """The place of every value in its row, 0 for the lowest. Equal values get neighbouring places."""
    return np.argsort(np.argsort(values, axis=-1), axis=-1).astype(float)


def correlation_of_rows(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first, second = first - first.mean(-1, keepdims=True), second - second.mean(-1, keepdims=True)
    return (first * second).sum(-1) / np.sqrt((first ** 2).sum(-1) * (second ** 2).sum(-1) + SMALLEST)


class Grader:
    """Grades many formulas at once on the cases of one part, for the three questions."""

    def __init__(self, cases: list[dict]):
        self.gains = np.array([case["gain"] for case in cases])
        networks, with_a_number = defaultdict(list), defaultdict(list)
        for place, case in enumerate(cases):
            networks[case["dataset"], case["structure"], case["seed"]].append(place)
            with_a_number[case["dataset"], case["structure"], case["seed"], case["new"]].append(place)
        self.networks_by_size = self.by_size(networks.values())
        self.choices_of_a_layer_by_size = self.by_size(with_a_number.values())
        self.count_of_networks, self.count_of_choices = len(networks), len(with_a_number)
        self.ranks_of_all_gains = ranks_in_rows(self.gains[None])[0]

    @staticmethod
    def by_size(groups) -> list[np.ndarray]:
        sizes = defaultdict(list)
        for places in groups:
            sizes[len(places)].append(places)
        return [np.array(groups_of_a_size) for groups_of_a_size in sizes.values()]

    def grades(self, scores: np.ndarray) -> np.ndarray:
        """*scores*: (formulas, cases). (formulas, 3): the grade of every formula for the questions 1, 2 and 3."""
        which_layer = sum(np.take_along_axis(self.gains[places][None].repeat(len(scores), 0), scores[:, places].argmax(-1)[..., None], -1)[..., 0].sum(-1)
                          for places in self.choices_of_a_layer_by_size) / self.count_of_choices
        layer_and_number = sum(correlation_of_rows(ranks_in_rows(scores[:, places]), ranks_in_rows(self.gains[places])[None]).sum(-1)
                               for places in self.networks_by_size) / self.count_of_networks
        worth_it = correlation_of_rows(ranks_in_rows(scores), self.ranks_of_all_gains[None])
        return np.stack([which_layer, layer_and_number, worth_it], 1)


def scores_of(formula: tuple, sizes: np.ndarray, quantities: np.ndarray) -> np.ndarray:
    """The logarithm of the score of one formula (size, [(quantity, exponent), ...]) for every case."""
    size, factors = formula
    names = list(QUANTITIES)
    return sizes[list(SIZES).index(size)] + sum(exponent * quantities[names.index(name)] for name, exponent in factors)


def search(sizes: np.ndarray, quantities: np.ndarray, grader: Grader, allowed: tuple[str, ...]) -> tuple[list[tuple], np.ndarray]:
    """Every formula with one and with two quantities whose needs are *allowed*, and the best ones with more (the best formulas of
    every question are widened by one quantity, three times over). The formulas and their grades on round 1."""
    names = list(QUANTITIES)
    terms = [(name, exponent) for name in names if QUANTITIES[name][3] in allowed for exponent in EXPONENTS]
    of_terms = np.array([exponent * quantities[names.index(name)] for name, exponent in terms])
    formulas, grades = [], []
    for size_place, size in enumerate(SIZES):
        formulas += [(size, [])] + [(size, [term]) for term in terms]
        grades.append(grader.grades(np.concatenate([sizes[size_place][None], sizes[size_place] + of_terms])))
        for first in range(len(terms)):
            later = [second for second in range(first + 1, len(terms)) if terms[second][0] != terms[first][0]]
            if later:
                formulas += [(size, [terms[first], terms[second]]) for second in later]
                grades.append(grader.grades(sizes[size_place] + of_terms[first] + of_terms[later]))
    grades = np.concatenate(grades)
    for question in list(range(3)) * WIDENINGS:
        for place in np.argsort(-grades[:, question])[:WIDENED]:
            size, factors = formulas[place]
            used = {name for name, _ in factors}
            more = [term for term in terms if term[0] not in used]
            wider = [(size, factors + [term]) for term in more]
            base = scores_of(formulas[place], sizes, quantities)
            formulas += wider
            grades = np.concatenate([grades, grader.grades(base + np.array([exponent * quantities[names.index(name)] for name, exponent in more]))])
    return formulas, grades


def values_of(formula, sizes: np.ndarray, quantities: np.ndarray) -> np.ndarray:
    """The score of one formula for every case. A formula is a product (size, factors) or, since round 9, a difference
    {"learning": product, "forgetting": product, "weight": number}: learning minus weight x forgetting."""
    if isinstance(formula, dict):
        return np.exp(scores_of(formula["learning"], sizes, quantities)) - formula["weight"] * np.exp(scores_of(formula["forgetting"], sizes, quantities))
    return np.exp(scores_of(formula, sizes, quantities))


def search_of_differences(sizes: np.ndarray, quantities: np.ndarray, grader: Grader, products: list[tuple], grades: np.ndarray, allowed: tuple[str, ...]) -> tuple[list[dict], np.ndarray]:
    """Round 9, learning minus forgetting: the best products of every question as the learning part, less a weight times one
    quantity with a power as the forgetting part. The weight is one of WEIGHTS_OF_FORGETTING when both parts have the same median
    on round 1. A difference can be below zero, which a product cannot: it can say that a growth is not worth it."""
    forgetting = [("none", [(name, exponent)]) for name in QUANTITIES if QUANTITIES[name][3] in allowed for exponent in EXPONENTS]
    of_forgetting = np.exp(np.array([scores_of(formula, sizes, quantities) for formula in forgetting]))
    formulas, found = [], []
    for question in range(3):
        for place in np.argsort(-grades[:, question])[:LEARNING_PARTS]:
            learning = np.exp(scores_of(products[place], sizes, quantities))
            same = np.median(learning) / np.median(of_forgetting, axis=1)
            for weight in WEIGHTS_OF_FORGETTING:
                formulas += [{"learning": products[place], "forgetting": one, "weight": float(weight * scale)} for one, scale in zip(forgetting, same)]
                found.append(grader.grades(learning[None] - weight * same[:, None] * of_forgetting))
    return formulas, np.concatenate(found)


def written_number(value: float) -> str:
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa} \\cdot 10^{{{int(exponent)}}}"


def as_saved(formula) -> dict:
    if isinstance(formula, dict):
        return {"learning": as_saved(formula["learning"]), "forgetting": as_saved(formula["forgetting"]), "weight": formula["weight"]}
    return {"size": formula[0], "factors": [list(factor) for factor in formula[1]]}


def quantities_of(formula) -> list[str]:
    if isinstance(formula, dict):
        return quantities_of(formula["learning"]) + quantities_of(formula["forgetting"])
    return [name for name, _ in formula[1]]


def written(formula) -> str:
    """The formula as the report shows it."""
    if isinstance(formula, dict):
        return f"{written(formula['learning'])} \\; - \\; {written_number(formula['weight'])} \\cdot {written(formula['forgetting'])}"
    size, factors = formula
    parts = [SIZES[size]] if SIZES[size] else []
    for name, exponent in factors:
        symbol = QUANTITIES[name][2]
        parts.append(symbol if exponent == 1 else f"{symbol}^{{{exponent:g}}}")
    return " \\cdot ".join(parts)


def needs_of(formula) -> str:
    return max([QUANTITIES[name][3] for name in quantities_of(formula)] or ["structure"], key=ORDER_OF_NEEDS.index)


def area_under_the_curve(scores: np.ndarray, positive: np.ndarray) -> float:
    """The chance that a choice that is worth it has a higher score than one that is not."""
    if positive.all() or not positive.any():
        return float("nan")
    ranks = ranks_in_rows(scores[None])[0]
    return float((ranks[positive].mean() - (positive.sum() - 1) / 2) / (~positive).sum())


def gains_with_another_seed(cases: list[dict]) -> np.ndarray:
    """For every choice: the measured gain of the same choice in the same network trained with the next seed. As a score it is what
    a formula could know at most about a network before the growth: everything but the chance of one training."""
    gains = {(case["dataset"], case["structure"], case["seed"], case["layer"], case["new"]): case["gain"] for case in cases}
    seeds = sorted({case["seed"] for case in cases})
    following = dict(zip(seeds, seeds[1:] + seeds[:1]))
    return np.array([gains[case["dataset"], case["structure"], following[case["seed"]], case["layer"], case["new"]] for case in cases])


def grade_of_one(formula, cases: list[dict], scale: dict[str, float], constant: float) -> dict:
    return grade_of_scores(values_of(formula, logarithms_of_the_sizes(cases), logarithms_of_the_quantities(cases)), cases, scale, constant)


def grade_of_scores(scores: np.ndarray, cases: list[dict], scale: dict[str, float], constant: float) -> dict:
    """The exact grades of the scores of one part. *scale*: G for every dataset, *constant*: one number for all datasets, both
    from round 1. within_a_factor_of_two: of the choices that gain more than WORTH_IT."""
    gains = np.array([case["gain"] for case in cases])
    grade = grade_of_a_formula(scores, cases, places_of_the_networks(cases), scale)
    large = gains > WORTH_IT
    ratio = constant * scores[large] / gains[large]
    return grade | {"order_over_all_networks": float(correlation_of_rows(ranks_in_rows(scores[None]), ranks_in_rows(gains[None]))[0]),
                    "tells_what_is_worth_it": area_under_the_curve(scores, large), "within_a_factor_of_two": float(np.mean((ratio > 0.5) & (ratio < 2)))}


def graded(formula: tuple, of_round_1: list[dict], of_the_check: list[dict]) -> dict:
    scores = values_of(formula, logarithms_of_the_sizes(of_round_1), logarithms_of_the_quantities(of_round_1))
    gains, of_dataset = np.array([case["gain"] for case in of_round_1]), np.array([case["dataset"] for case in of_round_1])
    scale = {dataset: float(scores[of_dataset == dataset] @ gains[of_dataset == dataset] / (scores[of_dataset == dataset] @ scores[of_dataset == dataset]))
             for dataset in sorted(set(of_dataset.tolist()))}
    constant = float(np.median(gains[gains > WORTH_IT] / scores[gains > WORTH_IT]))
    return as_saved(formula) | {"written": written(formula), "needs": needs_of(formula), "quantities": quantities_of(formula),
            "round_1": grade_of_one(formula, of_round_1, scale, constant), "check": grade_of_one(formula, of_the_check, scale, constant)}


QUESTIONS = ("which_layer", "layer_and_number", "worth_it")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    arguments = parser.parse_args()
    of_round_1, of_the_check = cases_of_a_part(arguments.output, "signals"), cases_of_a_part(arguments.output, "check")
    sizes, quantities, grader = logarithms_of_the_sizes(of_round_1), logarithms_of_the_quantities(of_round_1), Grader(of_round_1)
    found = {"updated_at": datetime.now().isoformat(timespec="seconds"), "formulas": {}, "quantities": len(QUANTITIES), "sizes": len(SIZES),
             "cases_of_round_1": len(of_round_1), "cases_of_the_check": len(of_the_check), "worth_it": WORTH_IT,
             "part_worth_it_on_the_check": float(np.mean([case["gain"] > WORTH_IT for case in of_the_check])),
             "symbols": {name: [symbol, needs] for name, (_, _, symbol, needs) in QUANTITIES.items()},
             "another_seed": {"check": grade_of_scores(gains_with_another_seed(of_the_check), of_the_check, {dataset: 1.0 for dataset in sorted({case["dataset"] for case in of_the_check})}, 1.0)},
             "references": {name: graded(formula, of_round_1, of_the_check) for name, formula in REFERENCES.items()}, "best": {}}
    for family, allowed in FAMILIES.items():
        formulas, grades = search(sizes, quantities, grader, allowed)
        found["formulas"][family] = len(formulas)
        found["best"][family] = {question: [graded(formulas[index], of_round_1, of_the_check) for index in np.argsort(-grades[:, place])[:KEPT]]
                                 for place, question in enumerate(QUESTIONS)}
        if family == FAMILY_THAT_GROWS:
            differences, of_differences = search_of_differences(sizes, quantities, grader, formulas, grades, allowed)
            found["formulas"]["learning minus forgetting"] = len(differences)
            found["best"]["learning minus forgetting"] = {question: [graded(differences[index], of_round_1, of_the_check) for index in np.argsort(-of_differences[:, place])[:KEPT]]
                                                          for place, question in enumerate(QUESTIONS)}
        write_json(arguments.output / "search/summary.json", found)
    growing = arguments.output / "search/formulas_that_grow.json"
    if not growing.exists():  # fixed before any network grows by them, and never changed after
        write_json(growing, {"fixed_at": datetime.now().isoformat(timespec="seconds"), "family": FAMILY_THAT_GROWS,
                             "formulas": {question: {"size": rows[0]["size"], "factors": rows[0]["factors"]} for question, rows in found["best"][FAMILY_THAT_GROWS].items()}})
    print(f"{found['formulas']} formulas from {len(QUANTITIES)} quantities")
    line = "{:44s} | which layer {:5.1f} ({:.1f})  order {:5.2f}  all networks {:5.2f}  worth it {:.2f}  factor 2 {:3.0f}%  explained {:5.2f} | round 1: {:5.1f} {:5.2f} {:5.2f}"
    groups = [("references", list(found["references"].items()))]
    for family, questions in found["best"].items():
        groups += [(f"{family}: {question}", [(one["written"][-44:], one) for one in rows]) for question, rows in questions.items()]
    for group, rows in groups:
        print(group)
        for name, one in rows:
            check, first = one["check"], one["round_1"]
            print(line.format(name, check["gain_of_the_named_layer"], check["gain_of_the_best_layer"], check["order"], check["order_over_all_networks"], check["tells_what_is_worth_it"],
                              100 * check["within_a_factor_of_two"], check["explained"], first["gain_of_the_named_layer"], first["order"], first["order_over_all_networks"]))


if __name__ == "__main__":
    main()
