"""Experiment 024.4: which simple formulas, with which settings, fit the learning, the forgetting and the top of many layers?

Experiments 024.1 to 024.3 found the formulas: the forgetting of a grown layer is C d^p, the learning is a logarithm of
the copy gap d, and the top (the difference with the most learning) follows from the two. The formula note of
2026-12-17 collects more forms of these formulas, fitting ranges, weightings and ways to predict the top, which were
not compared on many layers. This experiment does that. It has three stages:

    stage 1  collect   many networks: the four tasks, layers of 2 to 96 neurons that get as many more (SIZES), and a
                       layer of 8 neurons with factors 1.5, 3 and 5 (FACTOR_AXIS). Every network is trained and grown as
                       in Experiment 024.2 (measure_network), and its forgetting is calculated from its weights before
                       any training, as in Experiment 024.3 (calculated_forgetting).
    stage 2  compare   for every layer, every setting is fitted to the measured means and scored: the learning forms
                       (LEARNING_FORMS, with their fitting ranges and weightings), the forgetting forms
                       (FORGETTING_FORMS), and the top predicted from each pair (TOP_RULES).
             The text networks that were not trained here are read from Experiment 024.2, which trained the same
             layers in the same way. Their forgetting constants come from the text networks of Experiment 024.3, and
             are compared with the forgetting measured on those same networks.
    stage 3  return    the settings with the smallest median error over all layers, and over the layers of each task,
                       in ``best_settings.json``. The full table of every setting is in ``summary.json``.

Rules, fixed before the run and not changed by any result:

- A setting is ranked by the median over all layers. Its best layer does not count, and its worst layer is shown. A
  layer where a formula gave no value counts as infinitely wrong.
- The line to beat for the top is the typical (middle) top of the other layers of the same task.
- Nothing is dropped: every finished layer is in the table, with the layers where a formula gave no top marked as
  ``missing``. No limit is put on a formula so that it fits.
- The fitting ranges are from the lowest copy gap of 0.001 up to the measured top, or up to half of it. The error is
  measured on the range it was fitted to, and for the half-top fit also on the range above half to the top.
- Learning is what the new neurons learn: the loss before the growth minus the loss after the training, minus the same
  with exact copies (copy gap 0). Forgetting is the squared change of the signal the next layer gets, as a part of how
  much the signal varies between examples, as in Experiment 024.2. The loss jump is the loss right after the growth
  minus the loss before it.

Running. Text trains on the GPU and the other tasks on the CPU, as in Experiment 024.2:

    python -u -m experiments.exp024_4_formula_settings --tasks synthetic images images_sgd
    python -u -m experiments.exp024_4_formula_settings --tasks language --workers 1
    python -u -m experiments.exp024_4_formula_settings --only-summary

Every finished network is one JSON file in OUTPUT and is not trained again. After every network ``summary.json``,
``best_settings.json`` and ``progress.json`` are rewritten, from the networks finished so far. Each layer reports how
many networks it used.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from operator import attrgetter
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import least_squares

import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

from experiments.exp024_1_neuron_difference import case_settings, write_json
from experiments import exp024_2_layer_size_and_growth as layer_experiment
from experiments import exp024_3_forgetting_from_weights as weights_experiment
from experiments.exp024_2_layer_size_and_growth import (
    DEVICES,
    GAPS,
    RANDOM_CHANGES,
    STEPS_AFTER,
    TASKS,
    Growth,
    copies_of_every_neuron,
    data_of,
    measure_network,
    trained_small_network,
)
from experiments.exp024_3_forgetting_from_weights import POWERS, calculated_forgetting

OUTPUT = Path(__file__).parent / "output" / "exp024_4_formula_settings"
NETWORKS = 10  # for every layer and task
WORKERS = 4
SIZES = (2, 4, 8, 16, 32, 64, 96)  # layers that get as many neurons as they have
FACTOR_AXIS = (1.5, 3.0, 5.0)  # the layer of 8 neurons with other growth factors
GROWTHS = list(dict.fromkeys([Growth(neurons, 2.0) for neurons in SIZES] + [Growth(8, factor) for factor in FACTOR_AXIS]))
LOWEST_GAP = 0.001  # as in Experiment 024.2: the smallest copy gap the formulas are fitted to
RANGES = ("to_top", "to_half_top")
WEIGHTINGS = ("every_gap", "every_decade")  # every gap counts once, or every decade of gaps counts once
START_GRID = np.logspace(-6, 1, 141)  # the start s of the logarithms
POWER_GRID = np.linspace(0.05, 1.5, 146)  # a power learned from the data, one per layer
FIXED_POWERS = (0.25, 1 / 3, 0.5, 2 / 3, 0.75, 1.0)  # one power for every layer
TOP_GRID = np.logspace(-3, math.log10(2.0), 400)  # where the top and the crossings are searched
FORGETTING_FORMS = ("calculated_fixed_power", "per_added_neuron_fixed_power", "calculated_fitted_power",
                    "measured_fitted_power")
TOP_RULES = ("mixed_top", "mixed_crossing", "mixed_crossing_over_1.9", "measured_jump_crossing")
SECTIONS = {"learning": "error", "forgetting": "error", "top": "abs_log_ratio"}
RULE_TEXT = ("Ranked by the median over all layers (the best and the worst layer are shown). Missing = the formula "
             "gave no value for that layer. Best per task = the lowest median over the layers of that task. Baselines "
             "fitted to the measured forgetting, and the measured crossing, are in the table but are not ranked, "
             "because they are not predictions from the weights.")
TYPICAL_TOP = "typical_of_task|none|typical_of_task"
SMALL_GAP = 0.03  # where C of a saved layer is read from its measured forgetting
BASELINES = ("measured_fitted_power", "measured|", "typical_of_task|")  # in the table, never in the ranking


# ---------------------------------------------------------------- the formulas

def logarithm_basis(gaps: np.ndarray, start: float) -> np.ndarray:
    """learning = scale x log10(1 + d / s): the letters of Experiment 024.2, without E."""
    return np.log10(1 + gaps / start)


def squared_logarithm_basis(gaps: np.ndarray, start: float) -> np.ndarray:
    """learning = scale x log10(1 + (d / s)^2): the form of the formula note, step 2 of Experiment 023."""
    return np.log10(1 + (gaps / start) ** 2)


def power_basis(gaps: np.ndarray, power: float) -> np.ndarray:
    """learning = scale x d^q: the power q is one setting, or one value per layer."""
    return gaps**power


def learning_forms(power: int) -> list[tuple[str, object, np.ndarray]]:
    """Every learning form with the parameters it is fitted over: (name, basis, parameters). The mirror of the
    forgetting has the power 1/p of the activation, and the fixed powers are the same for every layer."""
    forms = [("logarithm", logarithm_basis, START_GRID),
             ("logarithm_squared", squared_logarithm_basis, START_GRID),
             ("power_free", power_basis, POWER_GRID),
             ("power_mirror_of_forgetting", power_basis, np.array([1 / power]))]
    forms += [(f"power_{fixed:.2f}", power_basis, np.array([fixed])) for fixed in FIXED_POWERS]
    return forms


def learning_key(form: str, fit_range: str, weighting: str) -> str:
    return f"{form}|{fit_range}|{weighting}"


def weights_for(gaps: np.ndarray, weighting: str) -> np.ndarray:
    """Every gap counts once, or every decade of gaps counts once, so the many small gaps do not outweigh the rest."""
    if weighting == "every_gap":
        return np.ones(len(gaps))
    _, decade_of_gap, counts = np.unique(np.floor(np.log10(gaps)), return_inverse=True, return_counts=True)
    return 1.0 / counts[decade_of_gap]


def fitted_learning(gaps: np.ndarray, learning: np.ndarray, basis, parameters: np.ndarray, weights: np.ndarray) -> tuple:
    """The parameter and the scale with the smallest weighted squared error. For every parameter the scale is the
    least-squares answer, so only the parameter is searched."""
    best = None
    for parameter in parameters:
        shape = basis(gaps, parameter)
        denominator = np.sum(weights * shape * shape)
        scale = np.sum(weights * shape * learning) / denominator if denominator > 0 else 0.0
        error = np.sum(weights * (learning - scale * shape) ** 2)
        if best is None or error < best[2]:
            best = (float(parameter), float(scale), float(error))
    return best[:2]


def rms_in_percent(measured: np.ndarray, predicted: np.ndarray, top_learning: float) -> float | None:
    """The root mean square distance, as a part of the highest learning."""
    if measured.size == 0 or top_learning <= 0:
        return None
    return float(np.sqrt(np.mean((measured - predicted) ** 2)) / top_learning)


def crossing_gap(difference: np.ndarray, grid: np.ndarray) -> float | None:
    """The first difference where the first line stops being above the second one; None when it never is."""
    falling = np.flatnonzero((difference[:-1] > 0) & (difference[1:] <= 0))
    return float(grid[falling[0] + 1]) if len(falling) else None


def top_gap_of(difference: np.ndarray, grid: np.ndarray) -> float:
    """The difference where the learning rises as fast as the forgetting: the place of the most net learning."""
    return float(grid[np.argmax(difference)])


def top_record(top: float | None, measured_top: float, gaps: np.ndarray, learning: np.ndarray) -> dict:
    """A predicted top, how far it is from the measured one, and which part of the highest learning the layer has
    there. The learning counts too because the top is often flat."""
    kept = None if top is None else float(np.interp(math.log(top), np.log(gaps), learning) / learning.max())
    return {"top": top, "abs_log_ratio": log_error(top, measured_top), "learning_kept": kept}


def log_error(predicted: float | None, measured: float | None) -> float | None:
    if predicted is None or measured is None or predicted <= 0 or measured <= 0:
        return None
    return abs(math.log(predicted / measured))


# ---------------------------------------------------------------- one layer

def learning_of_runs(runs: list[dict]) -> np.ndarray:
    """What the new neurons learn, (networks, gaps): the loss before minus the loss at the end, minus the exact copies."""
    before = np.array([run["loss_before"] for run in runs])
    final = np.array([run["loss"][-1] for run in runs])
    learning = before[:, None] - final
    return learning - learning[:, :1]


def loss_jump_of_runs(runs: list[dict]) -> np.ndarray:
    """How much the loss rises right after the growth, before any training: (networks, gaps)."""
    before = np.array([run["loss_before"] for run in runs])
    return np.array([run["loss"][0] for run in runs]) - before[:, None]


def forgetting_of_networks(task: str, growth: Growth, runs: list[dict]) -> dict | None:
    """The calculated constant and the measured forgetting of the same networks. Text networks of Experiment 024.2 were
    saved without their weights, so for them both come from Experiment 024.3; None for a layer it did not have."""
    if "calculated" in runs[0]:
        return {"gaps": np.array(runs[0]["gaps"]), "networks": len(runs),
                "constant": float(np.mean([run["calculated"]["constant"] for run in runs])),
                "measured": np.mean([run["forgetting"]["layer"] for run in runs], 0)}
    factor = f"{growth.factor:g}"
    others = [run for run in weights_experiment.read_finished(weights_experiment.OUTPUT, task, growth.neurons)
              if factor in run["factors"]]
    if not others:
        return None
    return {"gaps": np.array(others[0]["gaps"]), "networks": len(others),
            "constant": float(np.mean([run["factors"][factor]["constant"] for run in others])),
            "measured": np.mean([run["factors"][factor]["measured"] for run in others], 0)}


def analyse_layer(task: str, growth: Growth, runs: list[dict], constant_of_one_copy_each: float | None) -> dict:
    """Fits every setting to the means of one layer and scores it against the measured means.
    *constant_of_one_copy_each* is the forgetting constant of the same layer when every neuron gets one copy."""
    case = TASKS[task]
    gaps = np.array(runs[0]["gaps"])
    usable = gaps >= LOWEST_GAP
    learning = learning_of_runs(runs).mean(0)
    jump = loss_jump_of_runs(runs).mean(0)
    checked = forgetting_of_networks(task, growth, runs)
    neurons, added = growth.neurons, sum(copies_of_every_neuron(growth)) - growth.neurons
    power = POWERS[case.activation]
    top_index = np.flatnonzero(usable)[np.argmax(learning[usable])]
    top_gap, top_learning = float(gaps[top_index]), float(learning[top_index])
    upto_top = usable & (gaps <= top_gap)
    upto_half_top = usable & (gaps <= top_gap / 2)
    beyond_half_top = usable & (gaps > top_gap / 2) & (gaps <= top_gap)
    fit_masks = {"to_top": upto_top, "to_half_top": upto_half_top}

    learning_records, fitted = {}, {}
    for form, basis, parameters in learning_forms(power):
        for fit_range, mask in fit_masks.items():
            for weighting in WEIGHTINGS:
                key = learning_key(form, fit_range, weighting)
                parameter, scale = fitted_learning(gaps[mask], learning[mask], basis, parameters,
                                                   weights_for(gaps[mask], weighting))
                predicted = scale * basis(gaps, parameter)
                beyond = (rms_in_percent(learning[beyond_half_top], predicted[beyond_half_top], top_learning)
                          if fit_range == "to_half_top" else None)
                error = rms_in_percent(learning[mask], predicted[mask], top_learning)
                learning_records[key] = {"parameter": parameter, "scale": scale, "error": error,
                                         "error_beyond": beyond}
                fitted[key] = (basis, parameter, scale)

    forgetting_forms, forgetting_records = {}, {}
    if checked:
        small = (checked["gaps"] >= LOWEST_GAP) & (checked["gaps"] <= top_gap)
        checked_gaps, forgotten = checked["gaps"][small], checked["measured"][small]
        slope, intercept = np.polyfit(np.log(checked_gaps), np.log(forgotten), 1)
        forgetting_forms = {"calculated_fixed_power": (checked["constant"], power),
                            "calculated_fitted_power": (checked["constant"], float(slope)),
                            "measured_fitted_power": (float(np.exp(intercept)), float(slope))}
        if constant_of_one_copy_each is not None:
            forgetting_forms["per_added_neuron_fixed_power"] = (constant_of_one_copy_each / neurons * added, power)
        for name, (coefficient, exponent) in forgetting_forms.items():
            log_ratio = np.log(coefficient * checked_gaps**exponent / forgotten)
            forgetting_records[name] = {"coefficient": coefficient, "power": exponent,
                                        "error": float(math.expm1(np.sqrt(np.mean(log_ratio**2))))}

    jump_on_grid = np.interp(np.log(TOP_GRID), np.log(gaps[usable]), jump[usable])
    learning_on_grid = np.interp(np.log(TOP_GRID), np.log(gaps[usable]), learning[usable])
    measured_crossing = crossing_gap(learning_on_grid - jump_on_grid, TOP_GRID)
    top_records = {"measured|none|measured_jump_crossing": top_record(
        measured_crossing, top_gap, gaps[usable], learning[usable])}
    for key, (basis, parameter, scale) in fitted.items():
        learning_grid = scale * basis(TOP_GRID, parameter)
        for name, (coefficient, exponent) in forgetting_forms.items():
            difference = learning_grid - coefficient * TOP_GRID**exponent
            crossing = crossing_gap(difference, TOP_GRID)
            tops = {"mixed_top": top_gap_of(difference, TOP_GRID), "mixed_crossing": crossing,
                    "mixed_crossing_over_1.9": crossing / 1.9 if crossing is not None else None}
            for rule in TOP_RULES[:3]:
                top_records[f"{key}|{name}|{rule}"] = top_record(tops[rule], top_gap, gaps[usable], learning[usable])
        jump_crossing = crossing_gap(learning_grid - jump_on_grid, TOP_GRID)
        top_records[f"{key}|none|measured_jump_crossing"] = top_record(
            jump_crossing, top_gap, gaps[usable], learning[usable])

    return {"task": task, "growth": str(growth), "neurons": neurons, "factor": growth.factor, "added": added,
            "networks": len(runs), "activation": case.activation, "power": power, "top_gap": top_gap,
            "top_learning": top_learning,
            "measured": {"gaps": gaps.tolist(), "learning": learning.tolist(), "loss_jump": jump.tolist()},
            "measured_forgetting": {"networks": checked["networks"], "gaps": checked["gaps"].tolist(),
                                    "forgetting": checked["measured"].tolist()} if checked else None,
            "learning": learning_records, "forgetting": forgetting_records,
            "top": top_records}


# ---------------------------------------------------------------- a layer calculated from layers of other sizes

def saved_layers(task: str) -> dict[str, dict]:
    """The 35 layers of Experiment 024.2 with the means over all their networks: 30 to 100, so more than here."""
    path = layer_experiment.OUTPUT / f"summary_{task}.json"
    if not path.is_file():
        return {}
    layers = {}
    for name, saved in json.loads(path.read_text(encoding="utf-8"))["layers"].items():
        neurons, factor = name.split("x")
        growth, gaps = Growth(int(neurons), float(factor)), np.array(saved["gaps"])
        learning, forgotten = np.array(saved["learning"]) - saved["learning"][0], np.array(saved["forgetting"])
        power, small, top = POWERS[TASKS[task].activation], np.abs(gaps - SMALL_GAP).argmin(), learning.argmax()
        layers[name] = {"neurons": growth.neurons, "added": sum(copies_of_every_neuron(growth)) - growth.neurons,
                        "loss_before": saved["loss_before"], "networks": saved["networks"], "power": power, "gaps": gaps,
                        "learning": learning, "forgetting": forgotten, "top_gap": float(gaps[top]),
                        "top_learning": float(learning[top]), "C": float(forgotten[small] / gaps[small] ** power)}
    return layers


def known_before(layer: dict) -> np.ndarray:
    """What every letter of a layer is calculated from. Nothing here needs a training of the grown layer."""
    return np.array([1.0, math.log(layer["loss_before"]), math.log(layer["added"])])


def by_rule(constants: np.ndarray, layer: dict) -> float:
    """A letter of a layer: constant x loss_before^power x added^power."""
    return math.exp(float(np.clip(constants @ known_before(layer), -30, 20)))


def distances_from_learning(constants: np.ndarray, layers: list[dict]) -> np.ndarray:
    """How far a x log10(1 + (d / s)^2) is from the measured learning up to half of the top, as a part of the highest
    learning, when a and s come from the rule. Every layer counts the same."""
    distances = []
    for layer in layers:
        used = (layer["gaps"] >= LOWEST_GAP) & (layer["gaps"] <= layer["top_gap"] / 2)
        shape = squared_logarithm_basis(layer["gaps"][used], by_rule(constants[3:], layer))
        distance = by_rule(constants[:3], layer) * shape - layer["learning"][used]
        distances.append(distance / layer["top_learning"] / math.sqrt(max(used.sum(), 1)))
    return np.concatenate(distances)


def constants_of_learning(layers: list[dict]) -> np.ndarray:
    """The constants of a and s that fit all *layers* together. A soft loss keeps one odd layer from deciding."""
    typical = math.log(np.median([layer["top_learning"] for layer in layers]) / 3)
    fits = [least_squares(distances_from_learning, [typical, 0, 0, math.log(start), 0, 0], args=(layers,),
                          loss="soft_l1", f_scale=0.1) for start in (1e-4, 1e-2, 5e-2)]
    return min(fits, key=attrgetter("cost")).x


def distances_from_letters(constants: np.ndarray, known: np.ndarray, logarithms: np.ndarray) -> np.ndarray:
    return known @ constants - logarithms


def constants_of_letter(layers: list[dict], letters: list[float]) -> np.ndarray:
    """The constants of the rule for a letter that is known for every one of *layers*."""
    known, logarithms = np.array([known_before(layer) for layer in layers]), np.log(letters)
    return least_squares(distances_from_letters, [np.median(logarithms), 0, 0], args=(known, logarithms),
                         loss="soft_l1", f_scale=0.2).x


def price_at_top(layer: dict, a: float, s: float) -> float:
    """k of a layer with a known top: there the learning rises as fast as k x forgetting."""
    squared = (layer["top_gap"] / s) ** 2
    rise_of_learning = 2 * a / math.log(10) * squared / (1 + squared)  # times d, as the next line
    rise_of_forgetting = layer["power"] * layer["C"] * layer["top_gap"] ** layer["power"]
    return rise_of_learning / rise_of_forgetting


def calculated_layer(layer: dict, others: list[dict], constant_from_weights: float | None) -> dict:
    """Every letter and the LFI of *layer*. Its measured learning, forgetting and top are not used: C comes from its
    weights (or from the rule, when its weights were not saved) and the constants of the rules from *others*."""
    of_learning = constants_of_learning(others)
    a, s = by_rule(of_learning[:3], layer), by_rule(of_learning[3:], layer)
    prices = [price_at_top(other, by_rule(of_learning[:3], other), by_rule(of_learning[3:], other)) for other in others]
    of_price = constants_of_letter(others, prices)
    k = by_rule(of_price, layer)
    C = constant_from_weights or by_rule(constants_of_letter(others, [other["C"] for other in others]), layer)
    net = a * squared_logarithm_basis(TOP_GRID, s) - k * C * TOP_GRID ** layer["power"]
    return {"a": a, "s": s, "k": k, "C": C, "C_from_weights": constant_from_weights is not None,
            "top": top_gap_of(net, TOP_GRID), "constants": {"a": of_learning[:3].tolist(), "s": of_learning[3:].tolist(),
                                                           "k": of_price.tolist()}}


def add_calculated_layers(cases: dict[str, dict]) -> None:
    """The calculation for every layer of *cases*, next to what Experiment 024.2 measured there. The constants come only
    from layers of other sizes, so from other networks than the ones of the layer."""
    for task in TASKS:
        layers = saved_layers(task)
        for case in (case for case in cases.values() if case["task"] == task and case["growth"] in layers):
            layer = layers[case["growth"]]
            others = [other for other in layers.values() if other["neurons"] != layer["neurons"]]
            forgetting = case["forgetting"].get("calculated_fixed_power")
            calculated = calculated_layer(layer, others, forgetting["coefficient"] if forgetting else None)
            constants = np.array(calculated["constants"]["a"] + calculated["constants"]["s"])
            usable = layer["gaps"] >= LOWEST_GAP
            record = top_record(calculated["top"], layer["top_gap"], layer["gaps"][usable], layer["learning"][usable])
            case["calculated"] = calculated | record | {
                "error": float(np.linalg.norm(distances_from_learning(constants, [layer]))),
                "typical_top_of_others": float(np.median([other["top_gap"] for other in others])),
                "measured": {name: layer[name].tolist() if name in ("gaps", "learning", "forgetting") else layer[name]
                             for name in ("networks", "gaps", "learning", "forgetting", "top_gap", "top_learning", "loss_before")}}


# ---------------------------------------------------------------- settings over all layers

def settings_summary(cases: dict[str, dict], section: str, measure: str) -> dict:
    """For every setting of a section: the median, the 75th percentile and the worst layer over all layers, and the
    median of every task. Layers where the setting gave no value are counted as missing."""
    keys = list(dict.fromkeys(key for case in cases.values() for key in case[section]))
    summary = {}
    for key in keys:
        found = [(case["task"], case[section][key][measure]) for case in cases.values() if key in case[section]]
        values = np.array([math.inf if value is None else value for _, value in found])
        entry = {"layers": len(found), "missing": sum(value is None for _, value in found)}
        if np.isfinite(np.percentile(values, 75)):
            entry |= {"median": float(np.median(values)), "p75": float(np.percentile(values, 75)),
                      "worst": float(values[np.isfinite(values)].max()), "per_task": {}}
            for task in TASKS:
                task_values = [math.inf if value is None else value for name, value in found if name == task]
                if task_values and math.isfinite(np.median(task_values)):
                    entry["per_task"][task] = float(np.median(task_values))
        else:
            entry |= {"median": None, "p75": None, "worst": None, "per_task": {}}
        summary[key] = entry
    return summary


def best_settings(settings: dict) -> dict:
    """The lowest median of every section, over all layers and within each task."""
    best = {}
    ranked_keys = {section: [key for key in settings[section] if not key.startswith(BASELINES)
                             and "measured_fitted_power" not in key] for section in SECTIONS}
    for section in SECTIONS:
        ranked = sorted((key for key in ranked_keys[section] if settings[section][key]["median"] is not None),
                        key=lambda key: settings[section][key]["median"])
        best[section] = {"best": ranked[0] if ranked else None, "ranking": ranked[:5]}
    best["per_task"] = {}
    for task in TASKS:
        best["per_task"][task] = {}
        for section in SECTIONS:
            ranked = sorted((key for key in ranked_keys[section] if task in settings[section][key]["per_task"]),
                            key=lambda key: settings[section][key]["per_task"][task])
            best["per_task"][task][section] = ranked[0] if ranked else None
    return best


# ---------------------------------------------------------------- files, summaries and progress

def unit_path(output: Path, task: str, growth: Growth, seed: int) -> Path:
    return output / "runs" / task / str(growth) / f"network{seed:03d}.json"


def unit_settings(task: str) -> dict:
    """What a saved network must have been made with to be used again."""
    return case_settings(TASKS[task]) | {"steps_after": STEPS_AFTER[task], "gaps": GAPS,
                                         "random_changes": RANDOM_CHANGES}


def read_finished(output: Path, task: str, growth: Growth) -> list[dict]:
    folder = unit_path(output, task, growth, 0).parent
    runs = []
    for path in sorted(folder.glob("network*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["settings"] == unit_settings(task):
            runs.append(saved)
    return runs


def networks_of_layer(output: Path, task: str, growth: Growth) -> list[dict]:
    """The networks trained here, or the same number of networks of the same layer from Experiment 024.2."""
    return read_finished(output, task, growth) or [
        run for run in layer_experiment.read_finished(layer_experiment.OUTPUT, task, growth) if run["seed"] < NETWORKS]


def constant_of_one_copy_each(networks: dict, task: str, neurons: int) -> float | None:
    growth = Growth(neurons, 2.0)
    runs = networks.get((task, growth))
    checked = forgetting_of_networks(task, growth, runs) if runs else None
    return checked["constant"] if checked else None


def learning_errors_with_more_networks() -> dict:
    """The same learning fits on the means that Experiment 024.2 saved over 30 (text) or up to 100 networks of every
    layer, to see whether the order of the shapes is only luck of the networks used here. The middle of all layers."""
    errors = {}
    for task, case in TASKS.items():
        path = layer_experiment.OUTPUT / f"summary_{task}.json"
        if not path.is_file():
            continue
        layers = json.loads(path.read_text(encoding="utf-8"))["layers"]
        for layer in (layers[str(growth)] for growth in GROWTHS if str(growth) in layers):
            gaps, learning = np.array(layer["gaps"]), np.array(layer["learning"]) - layer["learning"][0]
            fitted = (gaps >= LOWEST_GAP) & (gaps <= gaps[learning.argmax()] / 2)
            for form, basis, parameters in learning_forms(POWERS[case.activation]):
                parameter, scale = fitted_learning(gaps[fitted], learning[fitted], basis, parameters, np.ones(fitted.sum()))
                errors.setdefault(form, []).append(
                    rms_in_percent(learning[fitted], scale * basis(gaps[fitted], parameter), learning.max()))
    return {form: float(np.median(of_layers)) for form, of_layers in errors.items()}


def add_typical_tops(cases: dict[str, dict]) -> None:
    """The line to beat: the middle top of the other layers of the task, as the prediction for every layer."""
    for name, case in cases.items():
        others = [other["top_gap"] for key, other in cases.items() if other["task"] == case["task"] and key != name]
        if others:
            gaps, learning = np.array(case["measured"]["gaps"]), np.array(case["measured"]["learning"])
            usable = gaps >= LOWEST_GAP
            case["top"][TYPICAL_TOP] = top_record(float(np.median(others)), case["top_gap"], gaps[usable], learning[usable])


def write_summary(output: Path, status: str, done: int, total: int) -> dict:
    """Every layer with a finished network, and the settings over them."""
    found = {(task, growth): networks_of_layer(output, task, growth) for task in TASKS for growth in GROWTHS}
    networks = {layer: runs for layer, runs in found.items() if runs}
    cases = {f"{task}/{growth}": analyse_layer(task, growth, runs, constant_of_one_copy_each(networks, task, growth.neurons))
             for (task, growth), runs in networks.items()}
    add_typical_tops(cases)
    add_calculated_layers(cases)
    settings = {section: settings_summary(cases, section, measure) for section, measure in SECTIONS.items()}
    best = best_settings(settings)
    summary = {"status": status, "done": done, "total": total,
               "updated_at": datetime.now().isoformat(timespec="seconds"), "gaps": GAPS, "lowest_gap": LOWEST_GAP,
               "rule": RULE_TEXT, "layers": len(cases), "settings": settings, "best": best,
               "learning_errors_with_more_networks": learning_errors_with_more_networks(), "cases": cases}
    write_json(output / "summary.json", summary)
    write_json(output / "best_settings.json", {"status": status, "networks_used": done, "best": best,
                                               "layers": len(cases)})
    return summary


def write_progress(output: Path, status: str, done: int, total: int, started: float, last_unit: str) -> None:
    write_json(output / "progress.json", {
        "status": status, "done": done, "total": total, "last_finished": last_unit,
        "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_seconds": round(time.time() - started)})


# ---------------------------------------------------------------- running

def run_unit(output: Path, task: str, growth: Growth, seed: int) -> tuple[str, bool]:
    """Train and grow one network, measure it and calculate its forgetting, then save it. Returns the name of the unit
    and False when its file was already there."""
    path, settings = unit_path(output, task, growth, seed), unit_settings(task)
    name = f"{task} {growth} network {seed}"
    if path.is_file() and json.loads(path.read_text(encoding="utf-8"))["settings"] == settings:
        return name, False
    device, started = DEVICES[task], time.time()
    print(f"START {name}", flush=True)
    measured = measure_network(task, growth, seed, device)
    network = trained_small_network(task, growth.neurons, seed, device)
    copies = copies_of_every_neuron(growth)
    calculated = calculated_forgetting(network, data_of(task, seed, device).validation_inputs,
                                       TASKS[task].activation, copies)
    record = {"settings": settings, "seconds": round(time.time() - started, 1), "neurons": growth.neurons,
              "factor": growth.factor, "added": sum(copies) - growth.neurons, "calculated": calculated, **measured}
    write_json(path, record)
    learning = learning_of_runs([record])[0]
    print(f"DONE {name} in {time.time() - started:.0f}s: largest learning {learning.max():.4f}, "
          f"calculated forgetting constant {calculated['constant']:.4g}", flush=True)
    return name, True


def run_units(output: Path, units: list[tuple[str, Growth, int]], workers: int) -> Iterator[str]:
    if workers == 1:
        for task, growth, seed in units:
            yield run_unit(output, task, growth, seed)[0]
        return
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(2,)) as pool:
        futures = [pool.submit(run_unit, output, task, growth, seed) for task, growth, seed in units]
        for future in as_completed(futures):
            yield future.result()[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--tasks", nargs="+", choices=list(TASKS), default=list(TASKS))
    parser.add_argument("--networks", type=int, default=NETWORKS, help="for every layer and task")
    parser.add_argument("--workers", type=int, default=WORKERS, help="networks measured at the same time")
    parser.add_argument("--only-summary", action="store_true", help="rewrite the summary from the saved networks")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    # seed first, so that every layer has the same number of networks while the run is still going
    units = [(task, growth, seed) for seed in range(arguments.networks) for task in arguments.tasks for growth in GROWTHS]
    started, done, last = time.time(), 0, "none"
    if arguments.only_summary:
        done = sum(unit_path(arguments.output, *unit).is_file() for unit in units)
        status = "complete" if done == len(units) else "partial"
        write_summary(arguments.output, status, done, len(units))
        write_progress(arguments.output, status, done, len(units), started, last)
        return
    write_progress(arguments.output, "running", done, len(units), started, last)
    for name in run_units(arguments.output, units, arguments.workers):
        done += 1
        last = name
        write_summary(arguments.output, "running", done, len(units))
        write_progress(arguments.output, "running", done, len(units), started, last)
    write_summary(arguments.output, "complete", done, len(units))
    write_progress(arguments.output, "complete", done, len(units), started, last)


if __name__ == "__main__":
    main()
