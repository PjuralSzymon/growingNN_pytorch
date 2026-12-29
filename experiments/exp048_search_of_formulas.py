"""Experiment 048: a search through formulas on the measured gains of real growingnn networks (the part gains).

Nothing is trained here. Every candidate of the part gains (a layer and a number of new neurons, at one moment of one network) has
its measured gain and everything that was known before the growth. A formula is

    score = size x quantity_1 ^ a x quantity_2 ^ b (x quantity_3 ^ c)

as in round 7 of Experiment 047. Every formula is graded on the networks of some seeds (--chosen-on), the best ones are kept, and
only those are graded on the networks of the other seeds, which the search never saw. The grade is the order inside a moment:
the rank correlation of the scores with the measured gains over the candidates of one moment, the mean of the moments. Next to
it: the gain of the candidate with the highest score. The scores of the approaches of the experiment are graded the same way.

Usage:
    python experiments/exp048_search_of_formulas.py                     # the runs of the cluster
    python experiments/exp048_search_of_formulas.py --small --chosen-on 1 2
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DRAW_ARCHITECTURE_PDFS = False  # this script does not train
OUTPUT = ROOT / "experiments/output/exp048_which_layer_and_how_many"
EXPONENTS = (-1.0, -0.5, 0.5, 1.0)
KEPT = 10
WIDENED = 20  # the best formulas with two quantities that are tried with a third one
SMALLEST = 1e-300
# name -> (what is added to make it positive, how the report writes it, what it needs)
QUANTITIES = {
    "neurons": (0, "N", "structure"), "new": (0, "n", "structure"), "neurons_after": (0, "(N + n)", "structure"), "inputs": (0, "I", "structure"),
    "readers": (0, "R", "structure"), "inputs_for_a_neuron": (0, "(I / N)", "structure"), "readers_for_a_neuron": (0, "(R / N)", "structure"),
    "place": (0, "\\ell", "structure"), "part_of_the_depth": (0, "(\\ell / \\Lambda)", "structure"), "added_parameters": (0, "c_{\\text{all}}", "structure"),
    "parameters_of_a_neuron": (0, "c", "structure"), "loss": (0, "\\text{loss}", "loss"), "last_weights": (0, "w_{\\text{last}}", "weights"),
    "rank_used": (0, "r_{\\text{in}}", "weights"), "spread_of_neurons": (1, "(1 + \\text{spread})", "weights"), "q_kappa": (1, "(1 + q_\\kappa)", "weights"),
    "size_of_incoming": (0, "\\overline{w_{\\text{in}}^2}", "weights"), "size_of_outgoing": (0, "\\overline{w_{\\text{out}}^2}", "weights"),
    "moved_since_start_in": (0, "m_{\\text{in}}", "history"), "gradient_of_a_weight": (0, "\\overline{|g|}", "gradients"),
    "sensitivity_of_a_weight": (0, "\\overline{|g w|}", "gradients"), "gradient_of_the_weights": (0, "\\lVert g \\rVert^2", "gradients"),
    "rank_of_the_outputs": (0, "r_{\\text{act}}", "gradients"),
}
SIZES = {"S": "\\left(\\tfrac{1}{\\sqrt{N}} - \\tfrac{1}{\\sqrt{N + n}}\\right)", "S, power 1": "\\left(\\tfrac{1}{N} - \\tfrac{1}{N + n}\\right)",
         "ln": "\\ln\\left(1 + \\tfrac{n}{N}\\right)", "none": ""}
ORDER_OF_NEEDS = ("structure", "loss", "weights", "history", "gradients")
FAMILIES = {"everything": ORDER_OF_NEEDS, "without gradients": ("structure", "loss", "weights", "history")}


def moments_of(output: Path) -> list[dict]:
    """Every moment of every finished network of the part gains: its dataset and seed, and its candidates with all quantities."""
    moments = []
    for path in sorted((output / "gains" / "runs").glob("*/seed*.json")):
        if path.name.endswith(".partial.json"):
            continue
        saved = json.loads(path.read_text(encoding="utf-8"))
        for moment in saved["moments"]:
            cases = []
            for candidate in moment["candidates"]:
                layer = moment["layers"][candidate["layer"]]
                cases.append(layer | candidate | {"neurons_after": layer["neurons"] + candidate["new"], "inputs_for_a_neuron": layer["inputs"] / layer["neurons"],
                                                  "readers_for_a_neuron": layer["readers"] / layer["neurons"], "part_of_the_depth": layer["place"] / layer["layers"],
                                                  "parameters_of_a_neuron": candidate["added_parameters"] / candidate["new"],
                                                  "loss": moment["loss_before"]})  # never the loss that the candidate reached: that is the answer
            moments.append({"dataset": saved["dataset"], "seed": saved["seed"], "cases": cases})
    return moments


def tables_of(moments: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(moments, candidates) of gains, (quantities, moments, candidates) and (sizes, moments, candidates) of logarithms. Every moment
    has the same number of candidates: every hidden layer with every ratio."""
    gains = np.array([[case["gain"] for case in moment["cases"]] for moment in moments])
    quantities = np.log(np.maximum(np.array([[[case[name] + shift for case in moment["cases"]] for moment in moments] for name, (shift, _, _) in QUANTITIES.items()], dtype=float), SMALLEST))
    neurons, new = (np.array([[case[name] for case in moment["cases"]] for moment in moments], dtype=float) for name in ("neurons", "new"))
    sizes = np.log(np.array([neurons ** -0.5 - (neurons + new) ** -0.5, 1 / neurons - 1 / (neurons + new), np.log(1 + new / neurons), np.ones_like(neurons)]))
    return gains, quantities, sizes


def ranks_in_rows(values: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(values, axis=-1), axis=-1).astype(float)


def grades_of(scores: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """*scores*: (formulas, moments, candidates). (formulas, 2): the order inside a moment and the gain of the named candidate."""
    first, second = ranks_in_rows(scores), ranks_in_rows(gains)[None]
    first, second = first - first.mean(-1, keepdims=True), second - second.mean(-1, keepdims=True)
    order = ((first * second).sum(-1) / np.sqrt((first ** 2).sum(-1) * (second ** 2).sum(-1) + SMALLEST)).mean(-1)
    named = np.take_along_axis(np.broadcast_to(gains, scores.shape), scores.argmax(-1)[..., None], -1)[..., 0].mean(-1)
    return np.stack([order, named], 1)


def scores_of(formula: tuple, quantities: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    size, factors = formula
    names = list(QUANTITIES)
    return sizes[list(SIZES).index(size)] + sum(exponent * quantities[names.index(name)] for name, exponent in factors)


def search(gains: np.ndarray, quantities: np.ndarray, sizes: np.ndarray, allowed: tuple[str, ...]) -> tuple[list[tuple], np.ndarray]:
    """Every formula with at most two quantities whose needs are *allowed*, and the best ones with a third."""
    names = list(QUANTITIES)
    terms = [(name, exponent) for name in names if QUANTITIES[name][2] in allowed for exponent in EXPONENTS]
    of_terms = np.array([exponent * quantities[names.index(name)] for name, exponent in terms])
    formulas, grades = [], []
    for place, size in enumerate(SIZES):
        formulas += [(size, [])] + [(size, [term]) for term in terms]
        grades.append(grades_of(np.concatenate([sizes[place][None], sizes[place] + of_terms]), gains))
        for first in range(len(terms)):
            later = [second for second in range(first + 1, len(terms)) if terms[second][0] != terms[first][0]]
            if later:
                formulas += [(size, [terms[first], terms[second]]) for second in later]
                grades.append(grades_of(sizes[place] + of_terms[first] + of_terms[later], gains))
    grades = np.concatenate(grades)
    for place in np.argsort(-grades[:, 0])[:WIDENED]:
        size, factors = formulas[place]
        more = [term for term in terms if term[0] not in {name for name, _ in factors}]
        formulas += [(size, factors + [term]) for term in more]
        grades = np.concatenate([grades, grades_of(scores_of(formulas[place], quantities, sizes) + np.array([exponent * quantities[names.index(name)] for name, exponent in more]), gains)])
    return formulas, grades


def written(formula: tuple) -> str:
    size, factors = formula
    parts = [SIZES[size]] if SIZES[size] else []
    for name, exponent in factors:
        parts.append(QUANTITIES[name][1] if exponent == 1 else f"{QUANTITIES[name][1]}^{{{exponent:g}}}")
    return " \\cdot ".join(parts)


def needs_of(formula: tuple) -> str:
    return max([QUANTITIES[name][2] for name, _ in formula[1]] or ["structure"], key=ORDER_OF_NEEDS.index)


def grades_of_the_approaches(moments: list[dict]) -> dict[str, dict]:
    """The scores that the experiment itself saved for every candidate, graded on these moments."""
    gains = np.array([[case["gain"] for case in moment["cases"]] for moment in moments])
    found = {}
    for approach in moments[0]["cases"][0]["scores"]:
        scores = np.nan_to_num(np.array([[case["scores"][approach] for case in moment["cases"]] for moment in moments], dtype=float), nan=-1e300)
        order, named = grades_of(scores[None], gains)[0]
        found[approach] = {"order": float(order), "gain_of_the_named": float(named)}
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--small", action="store_true", help="the runs of the quick rounds before the cluster")
    parser.add_argument("--chosen-on", nargs="+", type=int, default=[1, 3, 5, 7], help="the seeds whose networks choose the formulas; the others check them")
    arguments = parser.parse_args()
    output = arguments.output / "small" if arguments.small else arguments.output
    moments = moments_of(output)
    chosen_on, checked_on = ([moment for moment in moments if (moment["seed"] in arguments.chosen_on) == chooses] for chooses in (True, False))
    gains, quantities, sizes = tables_of(chosen_on)
    check_gains, check_quantities, check_sizes = tables_of(checked_on)
    found = {"updated_at": datetime.now().isoformat(timespec="seconds"), "moments_that_choose": len(chosen_on), "moments_that_check": len(checked_on),
             "gain_of_the_best_candidate_on_the_check": float(check_gains.max(-1).mean()), "approaches_on_the_check": grades_of_the_approaches(checked_on), "formulas": {}, "best": {}}
    for family, allowed in FAMILIES.items():
        formulas, grades = search(gains, quantities, sizes, allowed)
        found["formulas"][family], found["best"][family] = len(formulas), []
        for place in np.argsort(-grades[:, 0])[:KEPT]:
            order, named = grades_of(scores_of(formulas[place], check_quantities, check_sizes)[None], check_gains)[0]
            found["best"][family].append({"size": formulas[place][0], "factors": [list(factor) for factor in formulas[place][1]], "written": written(formulas[place]),
                                          "needs": needs_of(formulas[place]), "chosen_on": {"order": float(grades[place, 0]), "gain_of_the_named": float(grades[place, 1])},
                                          "check": {"order": float(order), "gain_of_the_named": float(named)}})
    path = output / "search" / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(found), encoding="utf-8")
    print(f"{found['formulas']} formulas; {len(chosen_on)} moments choose, {len(checked_on)} check; the best candidate gains {found['gain_of_the_best_candidate_on_the_check']:.1f}")
    for approach, grades in sorted(found["approaches_on_the_check"].items(), key=lambda pair: -pair[1]["order"]):
        print(f"   approach {approach:32s} check: order {grades['order']:5.2f}  gain of the named {grades['gain_of_the_named']:5.1f}")
    for family, rows in found["best"].items():
        print(family)
        for one in rows:
            print(f"   {one['size']:10s} {str(one['factors']):100s} check: order {one['check']['order']:5.2f} gain {one['check']['gain_of_the_named']:5.1f} | chosen on: {one['chosen_on']['order']:5.2f}")


if __name__ == "__main__":
    main()
