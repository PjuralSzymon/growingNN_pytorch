"""Experiment 042, the calculations: how many new neurons every method gives a layer, from its weights.

This file is not an experiment: nothing is trained and no network runs here. ``exp042_how_many_neurons_to_add.py`` is the experiment.

A layer of N neurons gets n new ones, x = n / N. A method is one model for what the network learns from them and one for what it
forgets, both as parts of the loss before. It adds the number of neurons at which learning minus forgetting is highest:

    learning(n) = loss B(x)        forgetting(n) = loss F(x)        n_best = the n from 0 to MOST_NEW_NEURONS N with the highest B - F

    L1   a x                                   L6   a (s(k (x - x0)) - s(-k x0)) / (1 - s(-k x0)),  s(z) = 1 / (1 + e^-z)
    L2   a (1 - e^(-k x))                      L7   a min(x / x0, 1)
    L3   a ln(1 + k x)                         L8   a x - b x^2
    L4   a k x / (1 + k x)                     L9   a (x - (1 - e^(-k x)) / k)
    L5   a x^p                                 L10  a max(0, x - x0)^p

    F1   x / 600  (report 025)                 F6   x (a + c q_kappa)
    F2   x / 600 (1 + alpha q_r)               F7   x (a + c d_r)
    F3   a x + b x^2                           F10  x (a + b q_r + c q_kappa + d C + e d_r)
    F5   x (a + c C)

F5, F6 and F7 are a x (1 + alpha letter) with alpha = c / a, written so that every number only multiplies. The method with the
learning model Li and the forgetting model Fj has the number 10 (i - 1) + j; METHODS holds the 50 that are tested.

The letters of a layer, all from its weights:

    q_r       1 minus the effective rank of its incoming weights (the r_in of Experiment 041): 0 when all directions are used
    q_kappa   1 minus the smallest divided by the largest singular value of its incoming weights: 1 when one direction is lost
    C         how unevenly the next layer reads its neurons, from 0 (all the same) to 1 (only one is read)
    d_r       the squared length of the changes that the copies get, divided by that of all incoming weights of the layer

Every new neuron is a copy that differs by d, and d also comes from the weights alone (report 026, row C001 of Experiment 041):

    d = (n ln K / (150 N D))^(1/4), at most 1        D = D_all for this number of new neurons

D_all is a c^2 + b c for the part c = min(1, n / N) of the neurons that get a copy, so two calculations give it for every n.

The numbers of the models (a, b, k, p, x0, alpha, ...) are the same for every layer. NUMBERS_FILE holds the ones that were fixed
before the run; ``fitted`` finds the numbers with which a model comes closest to measured points.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import experiments.exp041_formulas_from_the_weights as formulas

NUMBERS_FILE = Path(__file__).parent / "exp042_numbers_fixed_before_the_run.json"
MOST_NEW_NEURONS = 8  # times the layer
LEARNING_CONSTANT = 150  # of report 022, in the difference d
FORGETTING_OF_REPORT_025 = 600
RATES = np.geomspace(0.01, 100, 41)  # tried values of k
POWERS = np.linspace(0.1, 3, 30)  # of p
STARTS = np.geomspace(0.05, 8, 30)  # of x0
SELECTED_FORGETTING = {1: (1,), 2: (1, 2, 3, 5, 6, 7, 10), 3: (1, 2, 3, 5, 6, 7, 10), 4: (1, 2, 3, 5, 6, 7, 10), 5: (1, 3, 5),
                       6: (1, 2, 3, 5, 6, 7, 10), 7: (1, 2, 5), 8: (1, 2, 3, 5, 6, 7, 10), 9: (1, 3), 10: (1, 2, 5, 6, 7, 10)}  # for every learning model


# ---------------------------------------------------------------- the learning models

def straight_line(x: np.ndarray) -> np.ndarray:
    return x


def minus_square(x: np.ndarray) -> np.ndarray:
    return -x**2


def saturating(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    return 1 - np.exp(-k * x)


def logarithm(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    return np.log1p(k * x)


def rational(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    return k * x / (1 + k * x)


def power(x: np.ndarray, p: np.ndarray) -> np.ndarray:
    return x**p


def sigmoid_from_zero(x: np.ndarray, k: np.ndarray, x0: np.ndarray) -> np.ndarray:
    """An S-curve around x0 that is 0 for no new neurons and goes to 1."""
    start = 1 / (1 + np.exp(k * x0))
    return (1 / (1 + np.exp(-k * (x - x0))) - start) / (1 - start)


def capped_line(x: np.ndarray, x0: np.ndarray) -> np.ndarray:
    return np.minimum(x / x0, 1)


def accelerating(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    return x - (1 - np.exp(-k * x)) / k


def above_a_start(x: np.ndarray, x0: np.ndarray, p: np.ndarray) -> np.ndarray:
    return np.maximum(0, x - x0) ** p


@dataclass(frozen=True)
class LearningModel:
    """B(x) = the sum of every column times its number. *multiply*: the numbers that multiply a column. *tried*: the other numbers,
    which a column gets, with the values that a fit tries."""

    name: str
    formula: str
    columns: tuple[Callable, ...]
    multiply: tuple[str, ...]
    tried: dict[str, np.ndarray]

    def value(self, x: np.ndarray, numbers: dict[str, float]) -> np.ndarray:
        inside = {name: numbers[name] for name in self.tried}
        with np.errstate(over="ignore"):
            return sum(numbers[name] * column(x, **inside) for name, column in zip(self.multiply, self.columns))

    def fitted(self, x: np.ndarray, measured: np.ndarray, weights: np.ndarray | None = None) -> dict[str, float]:
        """The numbers with which the model comes closest to the points (least squares). Every combination of the tried values is
        one row, and the numbers that multiply are solved exactly for it."""
        weights = np.ones(len(x)) if weights is None else weights
        combinations = list(itertools.product(*self.tried.values()))
        grid = np.array(combinations, dtype=float).reshape(len(combinations), len(self.tried))
        inside = {name: grid[:, place, None] for place, name in enumerate(self.tried)}
        with np.errstate(over="ignore"):
            columns = np.stack([np.broadcast_to(column(x[None, :], **inside), (len(grid), len(x))) for column in self.columns], 1) * np.sqrt(weights)
        target = measured * np.sqrt(weights)
        both, right = columns @ columns.transpose(0, 2, 1), columns @ target
        solved = (np.linalg.pinv(both) @ right[:, :, None])[:, :, 0]
        missed = target @ target - 2 * (solved * right).sum(1) + (solved * (both @ solved[:, :, None])[:, :, 0]).sum(1)
        best = int(np.argmin(missed))
        return dict(zip(self.multiply, solved[best].tolist())) | dict(zip(self.tried, grid[best].tolist()))


LEARNING_MODELS = {model.name: model for model in (
    LearningModel("L1", "a x", (straight_line,), ("a",), {}),
    LearningModel("L2", "a (1 - e^(-k x))", (saturating,), ("a",), {"k": RATES}),
    LearningModel("L3", "a ln(1 + k x)", (logarithm,), ("a",), {"k": RATES}),
    LearningModel("L4", "a k x / (1 + k x)", (rational,), ("a",), {"k": RATES}),
    LearningModel("L5", "a x^p", (power,), ("a",), {"p": POWERS}),
    LearningModel("L6", "a (s(k (x - x0)) - s(-k x0)) / (1 - s(-k x0))", (sigmoid_from_zero,), ("a",), {"k": RATES, "x0": STARTS}),
    LearningModel("L7", "a min(x / x0, 1)", (capped_line,), ("a",), {"x0": STARTS}),
    LearningModel("L8", "a x - b x^2", (straight_line, minus_square), ("a", "b"), {}),
    LearningModel("L9", "a (x - (1 - e^(-k x)) / k)", (accelerating,), ("a",), {"k": RATES}),
    LearningModel("L10", "a max(0, x - x0)^p", (above_a_start,), ("a",), {"x0": STARTS, "p": POWERS}),
)}


# ---------------------------------------------------------------- the forgetting models

def forgetting_of_report_025(x: np.ndarray, letters: dict) -> np.ndarray:
    return x / FORGETTING_OF_REPORT_025


def report_025_times_rank_deficit(x: np.ndarray, letters: dict) -> np.ndarray:
    return x / FORGETTING_OF_REPORT_025 * letters["q_r"]


def line(x: np.ndarray, letters: dict) -> np.ndarray:
    return x


def square(x: np.ndarray, letters: dict) -> np.ndarray:
    return x**2


def line_times_rank_deficit(x: np.ndarray, letters: dict) -> np.ndarray:
    return x * letters["q_r"]


def line_times_lost_direction(x: np.ndarray, letters: dict) -> np.ndarray:
    return x * letters["q_kappa"]


def line_times_concentration(x: np.ndarray, letters: dict) -> np.ndarray:
    return x * letters["C"]


def line_times_perturbation(x: np.ndarray, letters: dict) -> np.ndarray:
    return x * letters["d_r"]


@dataclass(frozen=True)
class ForgettingModel:
    """F(x) = *fixed* plus the sum of every column times its number. Fixed part and columns get x and the letters of the layer."""

    name: str
    formula: str
    fixed: Callable | None
    columns: tuple[Callable, ...]
    numbers: tuple[str, ...]

    def value(self, x: np.ndarray, letters: dict, numbers: dict[str, float]) -> np.ndarray:
        fixed = self.fixed(x, letters) if self.fixed else np.zeros_like(x, dtype=float)
        return fixed + sum(numbers[name] * column(x, letters) for name, column in zip(self.numbers, self.columns))

    def fitted(self, x: np.ndarray, measured: np.ndarray, letters: dict, weights: np.ndarray | None = None) -> dict[str, float]:
        """Least squares on the forgetting divided by x, so that a few new neurons count as much as many. *x* is above 0."""
        if not self.columns:
            return {}
        weights = np.sqrt(np.ones(len(x)) if weights is None else weights)
        fixed = self.fixed(x, letters) if self.fixed else 0.0
        table = np.stack([np.broadcast_to(column(x, letters), x.shape) / x * weights for column in self.columns], 1)
        return dict(zip(self.numbers, np.linalg.lstsq(table, (measured - fixed) / x * weights, rcond=None)[0].tolist()))


FORGETTING_MODELS = {model.name: model for model in (
    ForgettingModel("F1", "x / 600", forgetting_of_report_025, (), ()),
    ForgettingModel("F2", "x / 600 (1 + alpha q_r)", forgetting_of_report_025, (report_025_times_rank_deficit,), ("alpha",)),
    ForgettingModel("F3", "a x + b x^2", None, (line, square), ("a", "b")),
    ForgettingModel("F5", "x (a + c C)", None, (line, line_times_concentration), ("a", "c")),
    ForgettingModel("F6", "x (a + c q_kappa)", None, (line, line_times_lost_direction), ("a", "c")),
    ForgettingModel("F7", "x (a + c d_r)", None, (line, line_times_perturbation), ("a", "c")),
    ForgettingModel("F10", "x (a + b q_r + c q_kappa + d C + e d_r)", None,
                    (line, line_times_rank_deficit, line_times_lost_direction, line_times_concentration, line_times_perturbation), ("a", "b", "c", "d", "e")),
)}


@dataclass(frozen=True)
class Method:
    number: int
    learning: str
    forgetting: str


METHODS = tuple(Method(10 * (learning - 1) + forgetting, f"L{learning}", f"F{forgetting}")
                for learning, selected in SELECTED_FORGETTING.items() for forgetting in selected)


# ---------------------------------------------------------------- the letters of a layer

def rank_deficit(weights: torch.Tensor) -> float:
    """q_r."""
    return 1 - formulas.effective_rank(weights)


def lost_direction(weights: torch.Tensor) -> float:
    """q_kappa."""
    parts = torch.linalg.svdvals(weights)
    return float(1 - parts[-1] / parts[0])


def concentration_of_the_readers(reader: torch.Tensor) -> float:
    """C: the next layer reads neuron i with the weights of column i. With the share p_i of every neuron in the sum of all squared
    weights, C = (N sum p_i^2 - 1) / (N - 1)."""
    neurons = reader.shape[1]
    if neurons == 1:
        return 0.0
    share = reader.square().sum(0)
    share = share / share.sum()
    return float((neurons * share.square().sum() - 1) / (neurons - 1))


def part_of_the_weights_that_gets_a_change(squared_lengths: list[float], new: np.ndarray) -> np.ndarray:
    """The squared length of the changes of all copies when d = 1, divided by that of all incoming weights of the layer. A copy
    gets a change as long as the weights of its neuron, and a neuron without a copy does not change. The first neurons get one
    copy more when the new neurons cannot be shared equally, as in report 022."""
    so_far = np.concatenate([[0.0], np.cumsum(squared_lengths)])
    copies, with_one_more = np.divmod(len(squared_lengths) + new, len(squared_lengths))
    changed = (copies + 1) * so_far[with_one_more] + np.where(copies > 1, copies, 0) * (so_far[-1] - so_far[with_one_more])
    return changed / (so_far[-1] + formulas.SMALL_NUMBER)


@dataclass
class LayerBeforeGrowth:
    """What the methods may know about a layer: its sizes, its letters, and what gives the difference d for every number of new
    neurons. *change_of_single_copies* and *change_of_pairs*: D_all = change_of_pairs c^2 + change_of_single_copies c, in %^2.
    *squared_lengths*: of the incoming weights of every neuron."""

    neurons: int
    outputs: int
    rank_deficit: float
    lost_direction: float
    concentration: float
    change_of_single_copies: float
    change_of_pairs: float
    squared_lengths: list[float]

    def changes_of_the_outputs(self, new: np.ndarray) -> np.ndarray:
        """D_all for every number of new neurons."""
        copied = np.minimum(1, new / self.neurons)
        return self.change_of_pairs * copied**2 + self.change_of_single_copies * copied

    def differences(self, new: np.ndarray) -> np.ndarray:
        """d for every number of new neurons, at most the largest difference of growingnn; 0 for no new neurons."""
        with np.errstate(divide="ignore", invalid="ignore"):
            raw = (new * math.log(self.outputs) / (LEARNING_CONSTANT * self.neurons * self.changes_of_the_outputs(new))) ** 0.25
        return np.where(new > 0, np.minimum(formulas.LARGEST_DIFFERENCE, np.nan_to_num(raw, nan=np.inf)), 0.0)

    def perturbations(self, new: np.ndarray) -> np.ndarray:
        """d_r for every number of new neurons: a copy gets a change that is d times as long as the weights of its neuron."""
        return self.differences(new) ** 2 * part_of_the_weights_that_gets_a_change(self.squared_lengths, new)

    def letters(self, new: np.ndarray) -> dict:
        return {"q_r": self.rank_deficit, "q_kappa": self.lost_direction, "C": self.concentration, "d_r": self.perturbations(new)}


def layer_before_growth(layers: formulas.Layers, place: int, activation: str, tokens: bool) -> LayerBeforeGrowth:
    """*place*: the hidden layer that will grow, 0 for the first one. *tokens*: the network reads two tokens and not numbers."""
    weight, reader = layers[place][0].double(), layers[place + 1][0].double()
    neurons = len(weight)
    all_copied = formulas.letters_of_a_layer(layers, place, activation, neurons, tokens)["D_all"]
    pairs = 0.0
    if neurons > 1:
        part = 1 / neurons
        one_copied = formulas.letters_of_a_layer(layers, place, activation, 1, tokens)["D_all"]
        pairs = (one_copied - part * all_copied) / (part**2 - part)
    return LayerBeforeGrowth(neurons, len(layers[-1][0]), rank_deficit(weight), lost_direction(weight), concentration_of_the_readers(reader),
                             all_copied - pairs, pairs, weight.square().sum(1).tolist())


# ---------------------------------------------------------------- what the methods say

def fixed_numbers(path: Path | None = None) -> dict:
    """{"learning": {model: its numbers}, "forgetting": {model: its numbers}}, as they were fixed before the run."""
    saved = json.loads((path or NUMBERS_FILE).read_text(encoding="utf-8"))
    return {kind: {name: model["numbers"] for name, model in saved[kind].items()} for kind in ("learning", "forgetting")}


def counts_of_the_methods(numbers: dict, layer: LayerBeforeGrowth) -> list[dict]:
    """For every method: the number of new neurons with the highest learning minus forgetting, from 0 to MOST_NEW_NEURONS times
    the layer. *at_the_limit*: it is the most that was allowed, so the method may want more."""
    new = np.arange(MOST_NEW_NEURONS * layer.neurons + 1)
    x, letters = new / layer.neurons, layer.letters(new)
    learning = {name: model.value(x, numbers["learning"][name]) for name, model in LEARNING_MODELS.items()}
    forgetting = {name: model.value(x, letters, numbers["forgetting"][name]) for name, model in FORGETTING_MODELS.items()}
    rows = []
    for method in METHODS:
        best = int(np.argmax(np.nan_to_num(learning[method.learning] - forgetting[method.forgetting], nan=-np.inf)))
        rows.append({"method": method.number, "learning": method.learning, "forgetting": method.forgetting, "n": best, "at_the_limit": best == int(new[-1])})
    return rows


def fitted_numbers(x: np.ndarray, learning: np.ndarray, forgetting: np.ndarray, letters: dict, weights: np.ndarray | None = None) -> dict:
    """The numbers of every model for these points: one point is one number of new neurons in one layer, with its measured learning
    and forgetting as parts of the loss before, and the letters of its layer."""
    return {"learning": {name: model.fitted(x, learning, weights) for name, model in LEARNING_MODELS.items()},
            "forgetting": {name: model.fitted(x, forgetting, letters, weights) for name, model in FORGETTING_MODELS.items()}}
