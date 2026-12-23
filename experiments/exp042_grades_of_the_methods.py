"""Experiment 042, the grades: how good is every method, from the saved cases.

This file only reads what ``exp042_how_many_neurons_to_add.py`` saved, so it can run while that experiment is going.

A case is one hidden layer of one trained network. It was grown by the numbers of the grid and by the number of every method,
and every grown network trained on. A layer here is the mean over the networks (seeds) of one dataset, structure and layer.
Learning, forgetting and the cost of copies are parts of the loss before the growth:

    learning          the loss of the network without new neurons minus the loss of the grown one, after the same training
    forgetting        the squared Change of the answers right after the growth
    cost of copies    the loss with exact copies (d = 0) minus the loss without new neurons, after the same training
    best number       of the grid and 0: the one with the highest learning minus forgetting

Every method gets four grades:

    learning      how far its learning model is from the measured learning, over the grid, in % of the loss
    forgetting    how many times its forgetting model is away from the measured forgetting, over the grid; where a model gives no
                  forgetting or less than none, this can not be said, and the part of the grid where that happens is given next to it
    best number   how far its number of new neurons is from the best number: |ln((n + 1) / (n_best + 1))|
    result        the loss and accuracy after training with its number: how far the loss ends above the lowest loss of the grid
                  and 0 (in % of the loss before), how often it is better than no new neurons, and its rank among the methods

The models are graded three times: with the numbers that were fixed before the run, with numbers fitted to the other datasets
(a dataset never sees its own results), and, for the learning models, fitted to the other points of the same layer, which shows
whether the shape of the model can follow a measured curve at all. A method with numbers of the other datasets gives another
number of new neurons, which was not trained: its loss is read from the grid, on a straight line between the trained numbers.

In every mean each dataset counts the same. The grades are made at the end of the training after the growth and after a tenth
of it, which is about as long as Experiment 040 (report 025) trained on.
"""

from __future__ import annotations

import csv
import json
import warnings
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

import experiments.exp042_methods_for_the_number_of_neurons as methods
from experiments.exp024_1_difference_of_copied_neurons import write_json
from experiments.exp041_grades_of_the_formula_sets import by_dataset, over_the_datasets, plain, ranks

MOMENTS_OF_THE_GRADES = {"at_the_end": -1, "after_a_tenth": 1}  # of the training after the growth
TABLE_OF_THE_METHODS = ["dataset", "depth", "width", "seed", "layer", "N", "K", "method", "learning_model", "forgetting_model", "n", "at_the_limit", "d", "weights",
                        "loss_before", "accuracy_before", "loss_right_after", "accuracy_right_after", "loss_after_training", "accuracy_after_training",
                        "loss_without_new_neurons", "accuracy_without_new_neurons", "forgetting", "learning", "best_number_of_the_grid", "loss_of_the_best_number",
                        "rank", "is_best", "is_worst", "better_than_no_new_neurons"]
TABLE_OF_THE_COUNTS = ["dataset", "depth", "width", "seed", "layer", "N", "K", "n", "exact_copies", "d", "weights", "loss_before", "accuracy_before",
                       "loss_right_after", "accuracy_right_after", "loss_after_training", "accuracy_after_training", "loss_without_new_neurons",
                       "accuracy_without_new_neurons", "forgetting", "learning"]


# ---------------------------------------------------------------- the saved cases as arrays

def saved_cases(output: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((output / "runs").glob("*/*/*/layer*.json"))]


def layer_of(case: dict) -> tuple:
    return case["dataset"], case["depth"], case["width"], case["layer"]


def at_the_numbers(rows: dict[int, dict], wanted: list[int], name: str, moment: int | None, without_new_neurons: float) -> np.ndarray:
    """One value for every number of new neurons; a number of 0 gets the value of the network without new neurons."""
    values = []
    for new in wanted:
        value = without_new_neurons if new == 0 else rows[new][name]
        values.append(np.nan if value is None else value if moment is None or new == 0 else value[moment])
    return np.array(values, dtype=float)


def measured_of(case: dict, moment: int) -> dict:
    """*grid*: one entry for every number of the grid. *methods*: one for every method. Losses and accuracies are those at the
    *moment* of the training after the growth; right after the growth is its start."""
    grid, chosen, unchanged = case["grid"], [method["n"] for method in case["methods"]], case["unchanged"]
    with_difference = {row["n"]: row for row in case["counts"] if not row["exact_copies"]}
    exact = {row["n"]: row for row in case["counts"] if row["exact_copies"]}
    no_accuracy = unchanged["accuracy"] is None
    loss_before, loss_unchanged = unchanged["loss"][0], unchanged["loss"][moment]
    accuracy_before, accuracy_unchanged = (np.nan, np.nan) if no_accuracy else (unchanged["accuracy"][0], unchanged["accuracy"][moment])
    loss_grid = at_the_numbers(with_difference, grid, "loss", moment, loss_unchanged)
    found = {"grid": np.array(grid), "x": np.array(grid) / case["N"], "chosen": np.array(chosen), "loss_before": loss_before, "loss_unchanged": loss_unchanged,
             "accuracy_before": accuracy_before, "accuracy_unchanged": accuracy_unchanged, "loss_grid": loss_grid,
             "learning": (loss_unchanged - loss_grid) / loss_before,
             "forgetting": at_the_numbers(with_difference, grid, "change", None, 0.0) ** 2 / loss_before,
             "cost_of_copies": (at_the_numbers(exact, grid, "loss", moment, loss_unchanged) - loss_unchanged) / loss_before,
             "lowest_loss": min(loss_unchanged, float(loss_grid.min()))}
    return found | {"loss_methods": at_the_numbers(with_difference, chosen, "loss", moment, loss_unchanged),
                    "loss_right_after_methods": at_the_numbers(with_difference, chosen, "loss", 0, loss_before),
                    "accuracy_methods": at_the_numbers(with_difference, chosen, "accuracy", moment, accuracy_unchanged),
                    "accuracy_right_after_methods": at_the_numbers(with_difference, chosen, "accuracy", 0, accuracy_before),
                    "forgetting_methods": at_the_numbers(with_difference, chosen, "change", None, 0.0) ** 2,
                    "d_methods": at_the_numbers(with_difference, chosen, "d", None, 0.0),
                    "weights_methods": at_the_numbers(with_difference, chosen, "weights", None, case["weights_before"])}


def loss_read_from_the_grid(measured: dict, wanted: np.ndarray) -> np.ndarray:
    """The loss for numbers of new neurons that were not trained: on a straight line between the trained ones, over ln(1 + n)."""
    numbers, losses = np.concatenate([[0], measured["grid"]]), np.concatenate([[measured["loss_unchanged"]], measured["loss_grid"]])
    return np.interp(np.log1p(wanted), np.log1p(numbers), losses)


# ---------------------------------------------------------------- the layers: means over the networks

def curves_of_the_layers(cases: list[dict], measured: list[dict]) -> list[dict]:
    """For every layer: the mean learning, forgetting and cost of copies over its networks, and the best number of new neurons."""
    places = defaultdict(list)
    for place, case in enumerate(cases):
        places[layer_of(case)].append(place)
    layers = []
    for (dataset, depth, width, layer), members in places.items():
        learning, forgetting, cost = (np.mean([measured[place][name] for place in members], 0) for name in ("learning", "forgetting", "cost_of_copies"))
        grid, gain = measured[members[0]]["grid"], learning - forgetting
        layers.append({"dataset": dataset, "depth": depth, "width": width, "layer": layer, "N": cases[members[0]]["N"], "members": members, "grid": grid,
                       "x": measured[members[0]]["x"], "learning": learning, "forgetting": forgetting, "cost_of_copies": cost,
                       "best_number": int(grid[gain.argmax()]) if gain.max() > 0 else 0, "best_number_by_loss": int(grid[learning.argmax()]) if learning.max() > 0 else 0})
    return layers


def letters_at_the_grid(case: dict, measured: dict) -> dict:
    return methods.LayerBeforeGrowth(**case["layer_before"]).letters(measured["grid"])


def numbers_from_the_other_datasets(cases: list[dict], measured: list[dict], layers: list[dict]) -> dict[str, dict]:
    """For every dataset: the numbers of all models, fitted to the layers (learning) and networks (forgetting) of the other
    datasets. Every layer counts the same. Empty with fewer than two datasets."""
    datasets = sorted({layer["dataset"] for layer in layers})
    if len(datasets) < 2:
        return {}
    found = {}
    for left_out in datasets:
        others = [layer for layer in layers if layer["dataset"] != left_out]
        x, learning = (np.concatenate([layer[name] for layer in others]) for name in ("x", "learning"))
        weights = np.concatenate([np.full(len(layer["x"]), 1 / len(layer["x"])) for layer in others])
        networks = [place for layer in others for place in layer["members"]]
        letters = [letters_at_the_grid(cases[place], measured[place]) for place in networks]
        of_networks = {name: np.concatenate([np.broadcast_to(one[name], measured[place]["x"].shape) for one, place in zip(letters, networks)]) for name in letters[0]}
        x_networks, forgetting = (np.concatenate([measured[place][name] for place in networks]) for name in ("x", "forgetting"))
        found[left_out] = {"learning": {name: model.fitted(x, learning, weights) for name, model in methods.LEARNING_MODELS.items()},
                           "forgetting": {name: model.fitted(x_networks, forgetting, of_networks) for name, model in methods.FORGETTING_MODELS.items()}}
    return found


# ---------------------------------------------------------------- the grades

def distance_when_left_out(model: methods.LearningModel, x: np.ndarray, learning: np.ndarray) -> float:
    """Every point of a layer is calculated from a fit to its other points: the mean distance to the measured learning."""
    missed = []
    for place in range(len(x)):
        others = np.arange(len(x)) != place
        missed.append(abs(model.value(x[place:place + 1], model.fitted(x[others], learning[others]))[0] - learning[place]))
    return float(np.mean(missed))


def grades_of_the_learning_models(layers: list[dict], numbers: dict, of_others: dict[str, dict], with_the_fit_to_one_layer: bool) -> dict:
    datasets = np.array([layer["dataset"] for layer in layers])
    found = {"without_a_model": plain({"distance": over_the_datasets(np.array([100 * np.abs(layer["learning"]).mean() for layer in layers]), datasets)})}
    for name, model in methods.LEARNING_MODELS.items():
        fixed = np.array([100 * np.abs(model.value(layer["x"], numbers["learning"][name]) - layer["learning"]).mean() for layer in layers])
        grades = {"formula": model.formula, "numbers": numbers["learning"][name], "distance": over_the_datasets(fixed, datasets), "distance_by_dataset": by_dataset(fixed, datasets)}
        if of_others:
            other = np.array([100 * np.abs(model.value(layer["x"], of_others[layer["dataset"]]["learning"][name]) - layer["learning"]).mean() for layer in layers])
            grades["distance_with_numbers_of_the_other_datasets"] = over_the_datasets(other, datasets)
        if with_the_fit_to_one_layer:
            grades["distance_when_fitted_to_the_layer"] = over_the_datasets(np.array([100 * distance_when_left_out(model, layer["x"], layer["learning"]) for layer in layers]), datasets)
        found[name] = plain(grades)
    return found


def times_away(calculated: np.ndarray, measured: np.ndarray) -> float:
    """How many times too high or too low, in the mean over the numbers of new neurons for which both are above 0."""
    there = (measured > 0) & (calculated > 0)
    if not there.any():
        return np.nan
    return float(np.exp(np.abs(np.log(calculated[there] / measured[there])).mean()))


def part_without_forgetting(calculated: np.ndarray) -> float:
    """The part of the numbers of new neurons for which a model gives no forgetting, or less than none."""
    return float((calculated <= 0).mean())


def grades_of_the_forgetting_models(cases: list[dict], measured: list[dict], layers: list[dict], numbers: dict, of_others: dict[str, dict]) -> dict:
    datasets, found = np.array([layer["dataset"] for layer in layers]), {}
    letters = [letters_at_the_grid(case, one) for case, one in zip(cases, measured)]
    for name, model in methods.FORGETTING_MODELS.items():
        calculated = [np.mean([model.value(measured[place]["x"], letters[place], numbers["forgetting"][name]) for place in layer["members"]], 0) for layer in layers]
        fixed = np.array([times_away(one, layer["forgetting"]) for one, layer in zip(calculated, layers)])
        grades = {"formula": model.formula, "numbers": numbers["forgetting"][name], "times_away": over_the_datasets(fixed, datasets), "times_away_by_dataset": by_dataset(fixed, datasets),
                  "part_without_forgetting": over_the_datasets(np.array([part_without_forgetting(one) for one in calculated]), datasets)}
        if of_others:
            other = np.array([times_away(np.mean([model.value(measured[place]["x"], letters[place], of_others[layer["dataset"]]["forgetting"][name])
                                                  for place in layer["members"]], 0), layer["forgetting"]) for layer in layers])
            grades["times_away_with_numbers_of_the_other_datasets"] = over_the_datasets(other, datasets)
        found[name] = plain(grades)
    return found


def distance_of_the_number(chosen: np.ndarray, best: int) -> np.ndarray:
    return np.abs(np.log((chosen + 1) / (best + 1)))


def results_of_the_methods(measured: dict, loss: np.ndarray, accuracy: np.ndarray) -> dict[str, np.ndarray]:
    """For the networks that the methods chose in one case, from their losses and accuracies after the training."""
    place = ranks(loss)
    return {"loss_above_the_lowest": 100 * (loss - measured["lowest_loss"]) / measured["loss_before"], "learning": 100 * (measured["loss_unchanged"] - loss) / measured["loss_before"],
            "accuracy_gain": 100 * (accuracy - measured["accuracy_unchanged"]), "better_than_no_new_neurons": (loss < measured["loss_unchanged"]).astype(float),
            "rank": place, "is_best": (place == place.min()).astype(float), "is_worst": (place == place.max()).astype(float)}


def grades_of_the_methods(cases: list[dict], measured: list[dict], layers: list[dict], of_others: dict[str, dict]) -> list[dict]:
    """One row of numbers for every method: the means over all cases, each dataset counting the same."""
    best = {place: layer["best_number"] for layer in layers for place in layer["members"]}
    datasets, gathered = np.array([case["dataset"] for case in cases]), defaultdict(list)
    for place, (case, one) in enumerate(zip(cases, measured)):
        chosen = one["chosen"]
        for name, values in results_of_the_methods(one, one["loss_methods"], one["accuracy_methods"]).items():
            gathered[name].append(values)
        gathered["new_neurons_for_every_old_one"].append(chosen / case["N"])
        gathered["distance_of_the_number"].append(distance_of_the_number(chosen, best[place]))
        gathered["adds_nothing"].append((chosen == 0).astype(float))
        gathered["at_the_limit"].append(np.array([method["at_the_limit"] for method in case["methods"]], dtype=float))
        if of_others:
            again = np.array([method["n"] for method in methods.counts_of_the_methods(of_others[case["dataset"]], methods.LayerBeforeGrowth(**case["layer_before"]))])
            gathered["distance_of_the_number_with_numbers_of_the_other_datasets"].append(distance_of_the_number(again, best[place]))
            gathered["loss_above_the_lowest_with_numbers_of_the_other_datasets"].append(100 * (loss_read_from_the_grid(one, again) - one["lowest_loss"]) / one["loss_before"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a dataset of numbers has no accuracy, and its mean is empty
        means = {name: over_the_datasets(np.array(values), datasets) for name, values in gathered.items()}
    of_datasets = by_dataset(np.array(gathered["loss_above_the_lowest"]), datasets)
    rows = [{"method": method.number, "learning_model": method.learning, "forgetting_model": method.forgetting, **{name: values[place] for name, values in means.items()},
             "loss_above_the_lowest_by_dataset": {dataset: values[place] for dataset, values in of_datasets.items()}} for place, method in enumerate(methods.METHODS)]
    return plain(sorted(rows, key=lambda row: row["loss_above_the_lowest"]))


def grades_of(cases: list[dict], numbers: dict, moment: int, with_the_fit_to_one_layer: bool = True) -> dict:
    measured = [measured_of(case, moment) for case in cases]
    layers = curves_of_the_layers(cases, measured)
    of_others = numbers_from_the_other_datasets(cases, measured, layers)
    kept = ("dataset", "depth", "width", "layer", "N", "grid", "learning", "forgetting", "cost_of_copies", "best_number", "best_number_by_loss")
    return {"learning_models": grades_of_the_learning_models(layers, numbers, of_others, with_the_fit_to_one_layer),
            "forgetting_models": grades_of_the_forgetting_models(cases, measured, layers, numbers, of_others),
            "methods": grades_of_the_methods(cases, measured, layers, of_others),
            "layers": plain([{name: layer[name] for name in kept} | {"networks": len(layer["members"])} for layer in layers])}


# ---------------------------------------------------------------- files

def write_summary(output: Path, status: str, done: int, total: int) -> None:
    """The grades of everything that is saved so far. *done* and *total* count the networks of the run."""
    cases = saved_cases(output)
    summary = {"status": status, "done": done, "total": total, "updated_at": datetime.now().isoformat(timespec="seconds"), "cases": len(cases),
               "datasets": sorted({case["dataset"] for case in cases})}
    if cases:
        numbers = methods.fixed_numbers()
        summary |= {name: grades_of(cases, numbers, moment, with_the_fit_to_one_layer=name == "at_the_end") for name, moment in MOMENTS_OF_THE_GRADES.items()}
    write_json(output / "summary.json", summary)


def lines_of_a_case(case: dict) -> tuple[list[list], list[list]]:
    """For the two tables: one line for every method, and one for every network that was trained. At the end of the training."""
    one = measured_of(case, MOMENTS_OF_THE_GRADES["at_the_end"])
    start = [case[name] for name in ("dataset", "depth", "width", "seed", "layer", "N", "K")]
    without = [one["loss_unchanged"], one["accuracy_unchanged"]]
    best = int(one["loss_grid"].argmin())
    best_number = int(one["grid"][best]) if one["loss_grid"][best] < one["loss_unchanged"] else 0
    results = results_of_the_methods(one, one["loss_methods"], one["accuracy_methods"])
    of_methods = [[*start, method["method"], method["learning"], method["forgetting"], method["n"], method["at_the_limit"], one["d_methods"][place], one["weights_methods"][place],
                   one["loss_before"], one["accuracy_before"], one["loss_right_after_methods"][place], one["accuracy_right_after_methods"][place], one["loss_methods"][place],
                   one["accuracy_methods"][place], *without, one["forgetting_methods"][place], one["loss_unchanged"] - one["loss_methods"][place], best_number,
                   one["lowest_loss"], results["rank"][place], bool(results["is_best"][place]), bool(results["is_worst"][place]), bool(results["better_than_no_new_neurons"][place])]
                  for place, method in enumerate(case["methods"])]
    of_counts = []
    for row in case["counts"]:
        accuracy = [np.nan, np.nan] if row["accuracy"] is None else [row["accuracy"][0], row["accuracy"][-1]]
        of_counts.append([*start, row["n"], row["exact_copies"], row["d"], row["weights"], one["loss_before"], one["accuracy_before"], row["loss"][0], accuracy[0],
                          row["loss"][-1], accuracy[1], *without, row["change"] ** 2, one["loss_unchanged"] - row["loss"][-1]])
    return of_methods, of_counts


def write_tables(output: Path) -> None:
    """``all_methods.csv``: what every method did in every case. ``all_counts.csv``: every network that was grown and trained."""
    lines = [lines_of_a_case(case) for case in saved_cases(output)]
    for file_name, header, place in (("all_methods.csv", TABLE_OF_THE_METHODS, 0), ("all_counts.csv", TABLE_OF_THE_COUNTS, 1)):
        with (output / file_name).open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            for of_a_case in lines:
                writer.writerows(of_a_case[place])
