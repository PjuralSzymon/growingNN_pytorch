"""Experiment 047, the grades: how well does every signal say where new neurons help, and how much.

This file only reads what ``exp047_where_and_how_much_to_grow.py`` saved (the cases of ``summary.json``), so it can run while that
experiment is going. It writes ``grades.json`` next to the summary.

A case is one hidden layer of one trained network with one number of new neurons: the signals of the layer before the growth, and the
measured gain after it (the loss without new neurons minus the loss of the grown network, in % of the loss before).

    where       In every network the signal names the layer with its highest value. Graded: how often that is the layer with the
                highest gain (hit), the gain of the named layer, and how much gain is lost against the best layer (regret). Next to
                the signals stand three choices that need no signal: always the first layer, a random layer (the mean of the layers),
                and the best layer (which only a trial of every layer can know).
    order       The rank correlation of the signal with the gain over all layers of a dataset.
    enough      A layer has enough neurons when ENOUGH_NEW_NEURONS new ones gain less than ENOUGH_GAIN % of the loss. Graded: how
                well the signal tells such layers from the others (the area under the curve; 0.5 is chance, 1 is perfect).
    how_much    The mean gain for every size of layer and number of new neurons, and the gain for every 1000 new weights.

In every mean each dataset counts the same.

    $env:PYTHONPATH = "."; python experiments\\exp047_grades_of_the_signals.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from experiments.exp024_1_difference_of_copied_neurons import write_json

OUTPUT = ROOT / "experiments/output/exp047_where_and_how_much_to_grow"
FROM_THE_WEIGHTS = ("narrow", "inputs_for_a_neuron", "rank_used", "different_neurons", "outgoing_length")
FROM_THE_GRADIENTS = ("gradient_at_the_readers", "gradient_at_the_layer", "gradient_of_the_weights", "wanted", "wanted_by_the_best", "wanted_in_new_directions",
                      "directions_wanted", "wanted_for_a_neuron")
SIGNALS = (*FROM_THE_WEIGHTS, *FROM_THE_GRADIENTS)
MOMENTS = {"at_the_end": "gain", "after_a_short_trial": "gain_of_a_short_trial"}
ENOUGH_NEW_NEURONS, ENOUGH_GAIN = 8, 1.0


def with_more_signals(case: dict) -> dict:
    """The signals that are made from the saved ones: how different the neurons are (1 - similar_neurons), and how much the loss
    asks for at every neuron the layer already has (wanted / neurons)."""
    return case | {"different_neurons": 1 - case["similar_neurons"], "wanted_for_a_neuron": case["wanted"] / case["neurons"]}


def ranks(values: np.ndarray) -> np.ndarray:
    """1 for the lowest value. Equal values share the mean of their ranks."""
    lower = (values[None, :] < values[:, None]).sum(1)
    equal = (values[None, :] == values[:, None]).sum(1)
    return 1 + lower + (equal - 1) / 2


def rank_correlation(first: np.ndarray, second: np.ndarray) -> float:
    if len(first) < 3 or np.ptp(first) == 0 or np.ptp(second) == 0:
        return float("nan")
    return float(np.corrcoef(ranks(first), ranks(second))[0, 1])


def area_under_the_curve(signal: np.ndarray, needs_more: np.ndarray) -> float:
    """The chance that a layer that needs more neurons has a higher signal than a layer that has enough."""
    with_need, without = signal[needs_more], signal[~needs_more]
    if not len(with_need) or not len(without):
        return float("nan")
    higher = (with_need[:, None] > without[None, :]).sum() + 0.5 * (with_need[:, None] == without[None, :]).sum()
    return float(higher / (len(with_need) * len(without)))


def over_the_datasets(by_dataset: dict[str, float]) -> float:
    values = [value for value in by_dataset.values() if not np.isnan(value)]
    return float(np.mean(values)) if values else float("nan")


def networks_of(cases: list[dict], new: int) -> dict[tuple, list[dict]]:
    """(dataset, structure, seed) -> the cases of its layers with *new* new neurons, in the order of the layers."""
    found = defaultdict(list)
    for case in sorted(cases, key=lambda one: one["layer"]):
        if case["new"] == new:
            found[case["dataset"], case["structure"], case["seed"]].append(case)
    return found


def grade_of_a_choice(chosen_gains: dict[str, list[float]], best_gains: dict[str, list[float]], hits: dict[str, list[float]]) -> dict:
    by_dataset = {dataset: float(np.mean(values)) for dataset, values in chosen_gains.items()}
    regret = {dataset: float(np.mean(np.array(best_gains[dataset]) - np.array(values))) for dataset, values in chosen_gains.items()}
    hit = {dataset: float(np.mean(values)) for dataset, values in hits.items()}
    return {"gain_of_the_chosen_layer": over_the_datasets(by_dataset), "regret": over_the_datasets(regret), "hit": over_the_datasets(hit), "gain_by_dataset": by_dataset}


def where(cases: list[dict], new: int, gain: str) -> dict:
    """signal or choice -> its grade, when every network gets *new* neurons in the layer that the signal names."""
    chosen, best, hits = defaultdict(lambda: defaultdict(list)), defaultdict(list), defaultdict(lambda: defaultdict(list))
    for (dataset, _, _), layers in networks_of(cases, new).items():
        gains = np.array([layer[gain] for layer in layers])
        best[dataset].append(float(gains.max()))
        choices = {name: int(np.argmax([layer[name] for layer in layers])) for name in SIGNALS} | {"first_layer": 0, "last_layer": len(layers) - 1}
        for name, place in choices.items():
            chosen[name][dataset].append(float(gains[place]))
            hits[name][dataset].append(float(gains[place] == gains.max()))
        chosen["random_layer"][dataset].append(float(gains.mean()))
        hits["random_layer"][dataset].append(float(1 / len(layers)))
        chosen["best_layer"][dataset].append(float(gains.max()))
        hits["best_layer"][dataset].append(1.0)
    return {name: grade_of_a_choice(chosen[name], best, hits[name]) for name in chosen}


def order_and_enough(cases: list[dict], gain: str) -> dict:
    """signal -> the rank correlation with the gain over all cases of a dataset, and how well it tells the layers that have enough
    neurons from the others; the mean of the datasets."""
    found = {}
    datasets = sorted({case["dataset"] for case in cases})
    for name in SIGNALS:
        order, enough = {}, {}
        for dataset in datasets:
            own = [case for case in cases if case["dataset"] == dataset]
            order[dataset] = rank_correlation(np.array([case[name] for case in own]), np.array([case[gain] for case in own]))
            of_the_test = [case for case in own if case["new"] == ENOUGH_NEW_NEURONS]
            enough[dataset] = area_under_the_curve(np.array([case[name] for case in of_the_test]), np.array([case[gain] >= ENOUGH_GAIN for case in of_the_test]))
        found[name] = {"order": over_the_datasets(order), "order_by_dataset": order, "enough": over_the_datasets(enough), "enough_by_dataset": enough}
    return found


def how_much(cases: list[dict], gain: str) -> dict:
    """neurons of the layer -> number of new neurons -> the mean gain, the mean gain for every 1000 new weights, and the part of
    the cases with a gain of at least ENOUGH_GAIN; the mean of the datasets."""
    found = {}
    for neurons in sorted({case["neurons"] for case in cases}):
        found[str(neurons)] = {}
        for new in sorted({case["new"] for case in cases}):
            own = [case for case in cases if case["neurons"] == neurons and case["new"] == new]
            by_dataset = defaultdict(list)
            for case in own:
                by_dataset[case["dataset"]].append((case[gain], 1000 * case[gain] / case["new_weights"], float(case[gain] >= ENOUGH_GAIN)))
            means = np.mean([np.mean(values, 0) for values in by_dataset.values()], 0)
            found[str(neurons)][str(new)] = {"gain": float(means[0]), "gain_for_1000_weights": float(means[1]), "part_that_gains": float(means[2]), "cases": len(own)}
    return found


def grades_of(cases: list[dict]) -> dict:
    cases = [with_more_signals(case) for case in cases]
    numbers = sorted({case["new"] for case in cases})
    return {"cases": len(cases), "networks": len({(case["dataset"], case["structure"], case["seed"]) for case in cases}),
            "datasets": sorted({case["dataset"] for case in cases}), "from_the_weights": list(FROM_THE_WEIGHTS), "from_the_gradients": list(FROM_THE_GRADIENTS),
            **{moment: {"where": {str(new): where(cases, new, gain) for new in numbers}, "signals": order_and_enough(cases, gain), "how_much": how_much(cases, gain)}
               for moment, gain in MOMENTS.items()}}


# ---------------------------------------------------------------- the check of the formula

def gain_by_the_formula(case: dict, formula: dict) -> float:
    """gain = G x P x (1 / sqrt(N) - 1 / sqrt(N + n)): G belongs to the dataset, P to the place of the layer."""
    place = formula["P"]["first_layer"] if case["layer"] == 1 else formula["P"]["later_layers"]
    return formula["G"][case["dataset"]] * place * (case["neurons"] ** -0.5 - (case["neurons"] + case["new"]) ** -0.5)


def explained(measured: np.ndarray, calculated: np.ndarray) -> float:
    """The part of the differences between the measured gains that the calculated ones explain, with nothing fitted."""
    return float(1 - ((measured - calculated) ** 2).sum() / ((measured - measured.mean()) ** 2).sum())


def grades_of_the_check(cases: list[dict], formula: dict) -> dict:
    """How well the formula that was fixed before gives the gains of new networks with new numbers of neurons.

    explained           by dataset: the part of the differences between the measured gains that the formula explains
    order_in_a_network  the rank correlation of formula and measurement over the choices (layer, number) of one network, the mean
    names_the_best      how often the choice with the highest calculated gain is the one with the highest measured gain, and how
                        much of the highest measured gain the named choice has (the sums of both over the networks)
    cells               place of the layer, its neurons, the new neurons -> the mean measured and the mean calculated gain"""
    measured, calculated = np.array([case["gain"] for case in cases]), np.array([gain_by_the_formula(case, formula) for case in cases])
    of_dataset = np.array([case["dataset"] for case in cases])
    networks = defaultdict(list)
    for place, case in enumerate(cases):
        networks[case["dataset"], case["structure"], case["seed"]].append(place)
    order, hits, of_the_named, of_the_best = [], [], [], []
    for places in networks.values():
        order.append(rank_correlation(calculated[places], measured[places]))
        named = places[int(np.argmax(calculated[places]))]
        hits.append(float(measured[named] == measured[places].max()))
        of_the_named.append(measured[named])
        of_the_best.append(measured[places].max())
    cells = defaultdict(list)
    for case, real, by_formula in zip(cases, measured, calculated):
        cells["first layer" if case["layer"] == 1 else "later layer", case["neurons"], case["new"]].append((real, by_formula))
    return {"cases": len(cases), "networks": len(networks),
            "explained_by_dataset": {dataset: explained(measured[of_dataset == dataset], calculated[of_dataset == dataset]) for dataset in sorted(set(of_dataset.tolist()))},
            "order_in_a_network": float(np.nanmean(order)), "names_the_best": float(np.mean(hits)), "share_of_the_best_gain": float(np.sum(of_the_named) / np.sum(of_the_best)),
            "cells": [{"place": place, "neurons": neurons, "new": new, "measured": float(np.mean(values, 0)[0]), "calculated": float(np.mean(values, 0)[1]), "cases": len(values)}
                      for (place, neurons, new), values in sorted(cells.items())],
            "points": [{"dataset": case["dataset"], "first_layer": case["layer"] == 1, "measured": float(real), "calculated": float(by_formula)}
                       for case, real, by_formula in zip(cases, measured, calculated)]}


# ---------------------------------------------------------------- the size of the gain, G

FIRST_LAYER_IN_THE_FORMULA = 2.7
FROM_THE_TRAINING_BEFORE = ("loss", "part_of_the_loss_that_is_gone", "fall_of_the_loss_in_the_last_half", "fall_of_the_loss_in_the_last_third", "gradient_at_the_readers_for_the_loss")


def size_of_the_gain_of(network: dict) -> dict:
    """One saved network: its G, fitted to all its choices (gain = G x P x (1 / sqrt(N) - 1 / sqrt(N + n))), next to what its
    training before the growth already knows: the loss, the part of the first loss that is gone, how far the loss fell in the last
    half and the last third of the training (as parts of the loss), and the squared gradient at the sums of the layers after the
    first one, divided by the squared loss."""
    steps, losses = np.array(network["before"]["steps"]), np.array([loss[0] for loss in network["before"]["loss"]])
    loss, at_the_end = losses[-1], network["unchanged"]["loss"][-1][0]
    shapes, gains = [], []
    for layer in network["layers"]:
        signals = layer["signals"]
        for new, record in layer["after"].items():
            place = FIRST_LAYER_IN_THE_FORMULA if layer["layer"] == 1 else 1.0
            shapes.append(place * (signals["neurons"] ** -0.5 - (signals["neurons"] + int(new)) ** -0.5))
            gains.append(100 * (at_the_end - record["loss"][-1][0]) / loss)
    shapes, gains = np.array(shapes), np.array(gains)
    return {"dataset": network["dataset"], "G": float(shapes @ gains / (shapes @ shapes)), "loss": float(loss), "part_of_the_loss_that_is_gone": float(1 - loss / losses[0]),
            "fall_of_the_loss_in_the_last_half": float((losses[np.argmin(np.abs(steps - 0.5 * steps[-1]))] - loss) / loss),
            "fall_of_the_loss_in_the_last_third": float((losses[np.argmin(np.abs(steps - 0.7 * steps[-1]))] - loss) / loss),
            "gradient_at_the_readers_for_the_loss": float(sum(layer["signals"]["gradient_at_the_readers"] for layer in network["layers"]) / loss**2)}


def grades_of_the_size_of_the_gain(networks: list[dict]) -> dict:
    """Can G be read from the training before the growth? For every quantity of FROM_THE_TRAINING_BEFORE: its rank correlation with
    G over all networks, the mean of the rank correlations inside the datasets, and, with G = c x quantity and the best c for all
    networks, in what part of the networks that G is within a factor of two of the real one."""
    rows = [size_of_the_gain_of(network) for network in networks]
    real, of_dataset = np.array([row["G"] for row in rows]), np.array([row["dataset"] for row in rows])
    datasets = sorted(set(of_dataset.tolist()))
    found = {"networks": len(rows), "by_dataset": {dataset: float(np.median(real[of_dataset == dataset])) for dataset in datasets}, "tried": {}}
    for name in FROM_THE_TRAINING_BEFORE:
        values = np.array([row[name] for row in rows])
        usable = (values > 0) & (real > 0)
        calculated = np.median(real[usable] / values[usable]) * values
        found["tried"][name] = {"order": rank_correlation(values, real),
                                "order_inside_the_datasets": over_the_datasets({dataset: rank_correlation(values[of_dataset == dataset], real[of_dataset == dataset]) for dataset in datasets}),
                                "within_a_factor_of_two": float(np.mean((calculated[real > 0] / real[real > 0] > 0.5) & (calculated[real > 0] / real[real > 0] < 2)))}
    return found


POWERS = (1.0, 0.75, 0.5, 1 / 3, 0.25, 0.1)
WIDE_LAYER = 64


def powers_of_the_formula(cases: list[dict]) -> list[dict]:
    """After the check, on all cases of the rounds 1 and 3: the formula with other powers in place of the square root,
    gain = G x P x (N^-power - (N + n)^-power), with G fitted to every dataset. For every power: the part of the differences it
    explains (the mean of the datasets), and how many times the measured gain of the layers of WIDE_LAYER neurons is the calculated one."""
    neurons, new = np.array([case["neurons"] for case in cases], dtype=float), np.array([case["new"] for case in cases], dtype=float)
    gain, of_dataset = np.array([case["gain"] for case in cases]), np.array([case["dataset"] for case in cases])
    place = np.where(np.array([case["layer"] == 1 for case in cases]), FIRST_LAYER_IN_THE_FORMULA, 1.0)
    found = []
    for power in POWERS:
        shape, calculated, parts = place * (neurons**-power - (neurons + new) ** -power), np.zeros(len(cases)), []
        for dataset in sorted(set(of_dataset.tolist())):
            own = of_dataset == dataset
            calculated[own] = (shape[own] @ gain[own]) / (shape[own] @ shape[own]) * shape[own]
            parts.append(explained(gain[own], calculated[own]))
        wide = neurons == WIDE_LAYER
        found.append({"power": power, "explained": float(np.mean(parts)), "measured_for_calculated_in_wide_layers": float(gain[wide].mean() / calculated[wide].mean())})
    return found


def saved_networks_of(output: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((output / "runs").glob("*/*/seed*.json"))]


def write_grades_of_the_check(output: Path) -> None:
    formula = json.loads((output.parent / "formula_fixed_before_the_check.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    grades = grades_of_the_check(summary["cases"], formula)
    size = grades_of_the_size_of_the_gain(saved_networks_of(output.parent / "signals") + saved_networks_of(output))
    of_round_1 = json.loads((output.parent / "signals/summary.json").read_text(encoding="utf-8"))["cases"]
    write_json(output / "grades.json", {"updated_at": datetime.now().isoformat(timespec="seconds"), "status": summary["status"], "formula": formula, **grades,
                                        "size_of_the_gain": size, "powers": powers_of_the_formula(of_round_1 + summary["cases"])})
    print("G:", size)
    print("check:", {name: grades[name] for name in ("cases", "networks", "explained_by_dataset", "order_in_a_network", "names_the_best", "share_of_the_best_gain")})


# ---------------------------------------------------------------- round 6: formulas that give every layer and number a score

POWERS_OF_A_LETTER = (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0)
WEIGHTS_OF_A_LETTER = (-0.9, -0.5, 0.5, 1.0, 2.0, 5.0, 10.0)


def size_of(case: dict) -> float:
    """1 / sqrt(N) - 1 / sqrt(N + n): what report 047 found for the size of the layer and the number of new neurons."""
    return case["neurons"] ** -0.5 - (case["neurons"] + case["new"]) ** -0.5


def place_of(case: dict) -> float:
    return FIRST_LAYER_IN_THE_FORMULA if case["layer"] == 1 else 1.0


def size_only(case: dict, letter: float) -> float:
    return size_of(case)


def size_and_place(case: dict, letter: float) -> float:
    return place_of(case) * size_of(case)


def learning_of_report_025(case: dict, letter: float) -> float:
    """G ln(1 + n / N), the learning of report 025, with the place of the layer."""
    return place_of(case) * np.log(1 + case["new"] / case["neurons"])


def learning_of_report_045(case: dict, letter: float) -> float:
    """L = n loss / (150 (N + n))."""
    return case["learning"]


def difference_of_report_045(case: dict, letter: float) -> float:
    """The best difference d = (L / (4 F))^(1/4) as a score: a layer that could take a larger difference needs neurons more."""
    return case["difference"]


def learning_for_forgetting(case: dict, letter: float) -> float:
    """L / F of report 045: learning for every unit of forgetting."""
    return case["learning"] / case["forgetting"]


def used_neurons(case: dict, letter: float) -> float:
    """The size formula with the neurons that the weights really use, N (1 - q_r), in place of N."""
    used = max(1.0, case["neurons"] * (1 - case["q_r"]))
    return used ** -0.5 - (used + case["new"]) ** -0.5


def size_and_reach(case: dict, letter: float) -> float:
    """Size x D^a: how far a change of the layer reaches the outputs (D of report 045)."""
    return size_of(case) * case["reach"] ** letter


def size_and_lost_direction(case: dict, letter: float) -> float:
    return size_of(case) * (1 + letter * case["q_kappa"])


def size_and_concentration(case: dict, letter: float) -> float:
    return size_of(case) * (1 + letter * case["C"])


def size_and_readers(case: dict, letter: float) -> float:
    return size_of(case) * case["rank_of_the_readers"] ** letter


def size_and_inputs(case: dict, letter: float) -> float:
    return size_of(case) * (case["inputs"] / case["neurons"]) ** letter


def size_and_wanted(case: dict, letter: float) -> float:
    """Size x (Wanted for every neuron)^a: with the gradients of the training."""
    return size_of(case) * (case["wanted"] / case["neurons"]) ** letter


def size_and_directions(case: dict, letter: float) -> float:
    return size_of(case) * case["directions_wanted"] ** letter


def place_and_reach(case: dict, letter: float) -> float:
    return place_of(case) * size_of(case) * case["reach"] ** letter


def place_and_wanted(case: dict, letter: float) -> float:
    return place_of(case) * size_of(case) * (case["wanted"] / case["neurons"]) ** letter


FORMULAS = {  # name -> (the score of a case, the values of its one letter that are tried on round 1, what it needs)
    "size_only": (size_only, (0.0,), "the structure"), "size_and_place": (size_and_place, (0.0,), "the structure"),
    "learning_of_report_025": (learning_of_report_025, (0.0,), "the structure"), "learning_of_report_045": (learning_of_report_045, (0.0,), "the structure and the loss"),
    "difference_of_report_045": (difference_of_report_045, (0.0,), "the weights"), "learning_for_forgetting": (learning_for_forgetting, (0.0,), "the weights"),
    "used_neurons": (used_neurons, (0.0,), "the weights"), "size_and_reach": (size_and_reach, POWERS_OF_A_LETTER, "the weights"),
    "size_and_lost_direction": (size_and_lost_direction, WEIGHTS_OF_A_LETTER, "the weights"), "size_and_concentration": (size_and_concentration, WEIGHTS_OF_A_LETTER, "the weights"),
    "size_and_readers": (size_and_readers, POWERS_OF_A_LETTER, "the weights"), "size_and_inputs": (size_and_inputs, POWERS_OF_A_LETTER, "the structure"),
    "size_and_wanted": (size_and_wanted, POWERS_OF_A_LETTER, "the gradients of the training"), "size_and_directions": (size_and_directions, POWERS_OF_A_LETTER, "the gradients of the training"),
    "place_and_reach": (place_and_reach, POWERS_OF_A_LETTER, "the weights"), "place_and_wanted": (place_and_wanted, POWERS_OF_A_LETTER, "the gradients of the training"),
}


def cases_with_letters(cases: list[dict], letters: list[dict], part: str) -> list[dict]:
    """Every case of a part with the letters of the earlier formulas for its layer and its number of new neurons."""
    by_key = {(row["dataset"], row["structure"], row["seed"], row["layer"], row["new"]): row for row in letters if row["part"] == part}
    return [case | by_key[case["dataset"], case["structure"], case["seed"], case["layer"], case["new"]] for case in cases]


def places_of_the_networks(cases: list[dict]) -> list[list[int]]:
    networks = defaultdict(list)
    for place, case in enumerate(cases):
        networks[case["dataset"], case["structure"], case["seed"]].append(place)
    return list(networks.values())


def order_in_a_network(scores: np.ndarray, gains: np.ndarray, networks: list[list[int]]) -> float:
    """The rank correlation of scores and gains over the choices (layer, number) of one network, the mean of the networks."""
    return float(np.nanmean([rank_correlation(scores[places], gains[places]) for places in networks]))


def grade_of_a_formula(scores: np.ndarray, cases: list[dict], networks: list[list[int]], scale: dict[str, float]) -> dict:
    """order: the rank correlation inside a network. where: the gain of the layer with the highest score, the mean of the numbers
    of new neurons and of the datasets, and how often it is the best layer. best_choice: how much of the gain of the best choice
    (layer and number) the choice with the highest score has. explained: with one G for every dataset (*scale*, from round 1),
    the part of the differences between the gains that the formula explains, the mean of the datasets."""
    gains, of_dataset = np.array([case["gain"] for case in cases]), np.array([case["dataset"] for case in cases])
    named, best, hits = defaultdict(list), defaultdict(list), []
    for places in networks:
        for new in sorted({cases[place]["new"] for place in places}):
            own = [place for place in places if cases[place]["new"] == new]
            chosen = own[int(np.argmax(scores[own]))]
            named[cases[chosen]["dataset"]].append(gains[chosen])
            best[cases[chosen]["dataset"]].append(gains[own].max())
            hits.append(float(gains[chosen] == gains[own].max()))
    of_the_named = [gains[places[int(np.argmax(scores[places]))]] for places in networks]
    parts = {dataset: explained(gains[of_dataset == dataset], scale[dataset] * scores[of_dataset == dataset]) for dataset in scale}
    return {"order": order_in_a_network(scores, gains, networks), "gain_of_the_named_layer": over_the_datasets({dataset: float(np.mean(values)) for dataset, values in named.items()}),
            "gain_of_the_best_layer": over_the_datasets({dataset: float(np.mean(values)) for dataset, values in best.items()}), "names_the_best_layer": float(np.mean(hits)),
            "share_of_the_best_choice": float(np.sum(of_the_named) / np.sum([gains[places].max() for places in networks])), "explained": over_the_datasets(parts)}


def grades_of_the_formulas(of_round_1: list[dict], of_the_check: list[dict]) -> dict:
    """Every formula of FORMULAS: its letter is the value with the highest order inside a network on round 1, its G for every
    dataset is fitted on round 1, and then it is graded on round 1 and, with nothing fitted again, on the check."""
    found = {}
    gains = np.array([case["gain"] for case in of_round_1])
    networks, of_dataset = places_of_the_networks(of_round_1), np.array([case["dataset"] for case in of_round_1])
    for name, (score, letters, needs) in FORMULAS.items():
        by_letter = {letter: np.array([score(case, letter) for case in of_round_1]) for letter in letters}
        orders = {letter: order_in_a_network(scores, gains, networks) for letter, scores in by_letter.items()}
        letter = max(orders, key=orders.get)
        scores = by_letter[letter]
        scale = {dataset: float(scores[of_dataset == dataset] @ gains[of_dataset == dataset] / (scores[of_dataset == dataset] @ scores[of_dataset == dataset])) for dataset in sorted(set(of_dataset.tolist()))}
        found[name] = {"needs": needs, "letter": letter, "round_1": grade_of_a_formula(scores, of_round_1, networks, scale),
                       "check": grade_of_a_formula(np.array([score(case, letter) for case in of_the_check]), of_the_check, places_of_the_networks(of_the_check), scale)}
    return found


def write_grades_of_the_formulas(output: Path) -> None:
    letters = json.loads((output / "letters/summary.json").read_text(encoding="utf-8"))["rows"]
    parts = {part: cases_with_letters(json.loads((output / f"{part}/summary.json").read_text(encoding="utf-8"))["cases"], letters, part) for part in ("signals", "check")}
    grades = grades_of_the_formulas(parts["signals"], parts["check"])
    write_json(output / "letters/grades.json", {"updated_at": datetime.now().isoformat(timespec="seconds"), "cases_of_round_1": len(parts["signals"]), "cases_of_the_check": len(parts["check"]),
                                                "formulas": grades})
    order = {name: -one["check"]["order"] for name, one in grades.items()}
    print("formula                        letter | check: order, gain of the named layer (best layer), names the best layer, share of the best choice, explained | round 1 order")
    for name in sorted(grades, key=order.get):
        check = grades[name]["check"]
        print(f"   {name:28s} {grades[name]['letter']:6.2f} | {check['order']:5.2f}  {check['gain_of_the_named_layer']:5.1f} ({check['gain_of_the_best_layer']:.1f})  {100 * check['names_the_best_layer']:3.0f}%  "
              f"{100 * check['share_of_the_best_choice']:3.0f}%  {check['explained']:6.2f} | {grades[name]['round_1']['order']:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT / "signals")
    parser.add_argument("--check", action="store_true", help="grade the formula on the part check instead")
    parser.add_argument("--formulas", action="store_true", help="grade the formulas of round 6 instead")
    arguments = parser.parse_args()
    if arguments.check:
        write_grades_of_the_check(OUTPUT / "check")
        return
    if arguments.formulas:
        write_grades_of_the_formulas(OUTPUT)
        return
    summary = json.loads((arguments.output / "summary.json").read_text(encoding="utf-8"))
    grades = grades_of(summary["cases"])
    write_json(arguments.output / "grades.json", {"updated_at": datetime.now().isoformat(timespec="seconds"), "status": summary["status"], **grades})
    for moment in MOMENTS:
        print(f"== {moment}: where (mean over the numbers of new neurons): gain of the chosen layer, regret, hit | order | enough")
        names = list(grades[moment]["where"][str(min(int(new) for new in grades[moment]["where"]))])
        means = {name: np.mean([[one[name]["gain_of_the_chosen_layer"], one[name]["regret"], one[name]["hit"]] for one in grades[moment]["where"].values()], 0) for name in names}
        gain_of_the_chosen_layer = {name: float(means[name][0]) for name in names}
        for name in sorted(names, key=gain_of_the_chosen_layer.get, reverse=True):
            signal = grades[moment]["signals"].get(name, {})
            print(f"   {name:28s} {means[name][0]:7.2f} {means[name][1]:7.2f} {means[name][2]:6.2f} | {signal.get('order', float('nan')):6.2f} | {signal.get('enough', float('nan')):5.2f}")


if __name__ == "__main__":
    main()
