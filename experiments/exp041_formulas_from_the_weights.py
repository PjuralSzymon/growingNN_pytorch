"""Experiment 041, the calculations: every formula set of the file, from the weights of a network.

This file is not an experiment: nothing is trained and no network runs here. ``exp041_formula_sets_for_new_neurons.py`` is the experiment.

A formula set is one row of ``neuron_learning_forgetting_100_formula_sets_exp026.csv``: a strength of learning L and a strength of
forgetting F. Its two curves and its best difference are

    learning(d) = L ln(d / d0)        forgetting(d) = F d^4        d_best = (L / (4 F))^(1/4)

L and F are read from the file as they are written there. They may use these letters, all known before the layer grows:

    n, N      new neurons, and neurons of the layer now
    K         outputs of the network
    loss      the last validation loss that the training recorded
    eps       SMALL_NUMBER
    r_in      effective rank of the incoming weights of the layer, from 0 to 1: (e^H - 1) / (R - 1), with H the entropy of the
              singular values divided by their sum, and R the largest possible rank. 1 when R = 1
    r_out     the same for the weights of the next layer, which reads the layer
    v_row     1 minus the mean |cosine| between the incoming weights of two neurons
    a_f       the part of its inputs for which a neuron passes a change on: |f'(z)| > ACTIVE_ABOVE times the steepest slope of f
    D_all     how much the outputs of the network change in a small test, where the copies differ by TEST_DIFFERENCE: the mean
              square of the change of an output, after what all outputs share is taken away, in %^2. This is the D of report 026
    D_next    the same at the next layer, where the calculation stops
    D_post    the same at the layer itself, right after its activation
    D_corr    D_all when inputs of the layer change together: two inputs made by neurons with similar weights
    D_spec    an upper limit for D_all: every later layer stretches a change by at most its largest singular value
    D_norm    D_all divided by the mean square of the weights of the last layer, for one output: D_all / (|W_head|^2 / K + eps)

No D is measured. The sum z of every neuron is taken as a bell curve, whose middle and spread come from the weights, and the
inputs of the network have mean 0 and spread 1 (for tokens: every token is equally likely). One copy of a neuron moves z by
+delta and the other one by -delta. What is left of both is the bend g = (f(z + delta) + f(z - delta)) / 2 - f(z), and the later
layers pass it on. With one output nothing is shared between outputs, so nothing is taken away there.
"""

from __future__ import annotations

import ast
import csv
import math
import operator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

FORMULA_FILE = Path(__file__).parent / "neuron_learning_forgetting_100_formula_sets_exp026.csv"
SMALL_NUMBER = 1e-8  # the eps of the file
TEST_DIFFERENCE = 0.1  # of the small test that D stands for
LARGEST_DIFFERENCE = 1.0  # as in growingnn
ACTIVE_ABOVE = 0.1  # of the steepest slope
PERCENT_SQUARED = 100.0**2

ACTIVATIONS = {"tanh": torch.tanh, "relu": torch.relu, "gelu": F.gelu}
STEEPEST_SLOPE = {"tanh": 1.0, "relu": 1.0, "gelu": 1.129}
STEP_FOR_THE_SLOPE = 1e-3
BELL = torch.linspace(-6, 6, 2401, dtype=torch.float64)
BELL_WEIGHTS = torch.exp(-BELL**2 / 2) / torch.exp(-BELL**2 / 2).sum()
SHAPES = 6  # polynomials that describe what a neuron makes of its sum
SIZES_OF_THE_MOVE = 24  # over which the mean of delta is taken

OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}
FUNCTIONS = {"ln": np.log, "sqrt": np.sqrt}

Layers = list[tuple[torch.Tensor, torch.Tensor]]  # weights (neurons x inputs) and bias of every layer, the output layer last


# ---------------------------------------------------------------- the formula sets of the file

@dataclass(frozen=True)
class FormulaSet:
    """One row of the file. The two strengths are kept as parsed formulas."""

    name: str
    learning: str  # L01 to L10
    forgetting: str  # F01 to F10
    learning_strength: ast.expr
    forgetting_strength: ast.expr


def parsed_formula(text: str) -> ast.expr:
    """The right side of "L_1 = n * loss / (150 * N)". The file writes powers with ^."""
    return ast.parse(text.split("=", 1)[1].strip().replace("^", "**"), mode="eval").body


def formula_sets(path: Path = FORMULA_FILE) -> list[FormulaSet]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        return [FormulaSet(row["candidate_id"], row["learning_id"], row["forgetting_id"], parsed_formula(row["learning_strength_L"]),
                           parsed_formula(row["forgetting_strength_F"])) for row in csv.DictReader(file)]


def value_of(formula: ast.expr, values: dict[str, float]) -> np.float64:
    """A formula may hold numbers, the letters of *values*, + - * / ^, ln and sqrt. A division by zero gives infinity."""
    if isinstance(formula, ast.Constant) and isinstance(formula.value, (int, float)):
        return np.float64(formula.value)
    if isinstance(formula, ast.Name):
        return np.float64(values[formula.id])
    if isinstance(formula, ast.BinOp) and type(formula.op) in OPERATIONS:
        return OPERATIONS[type(formula.op)](value_of(formula.left, values), value_of(formula.right, values))
    if isinstance(formula, ast.UnaryOp) and type(formula.op) in OPERATIONS:
        return OPERATIONS[type(formula.op)](value_of(formula.operand, values))
    if isinstance(formula, ast.Call) and isinstance(formula.func, ast.Name) and formula.func.id in FUNCTIONS and len(formula.args) == 1:
        return FUNCTIONS[formula.func.id](value_of(formula.args[0], values))
    raise ValueError(f"not a formula of the file: {ast.dump(formula)}")


def number_or_none(value: float) -> float | None:
    """For JSON, which has no infinity."""
    return float(value) if math.isfinite(value) else None


def differences_of_the_formula_sets(sets: list[FormulaSet], values: dict[str, float]) -> list[dict]:
    """For every set: L, F, the best difference as the formula gives it (d_raw) and as the copies get it (d_used, at most
    LARGEST_DIFFERENCE). A set has no value when L or F cannot be calculated, for example F01 with one output (ln 1 = 0)."""
    rows = []
    with np.errstate(all="ignore"):
        for one in sets:
            learning, forgetting = value_of(one.learning_strength, values), value_of(one.forgetting_strength, values)
            raw = (learning / (4 * forgetting)) ** 0.25
            has_value = bool(np.isfinite(learning) and np.isfinite(forgetting) and not np.isnan(raw))
            rows.append({"set": one.name, "learning": one.learning, "forgetting": one.forgetting, "L": number_or_none(learning), "F": number_or_none(forgetting),
                         "d_raw": number_or_none(raw) if has_value else None, "d_used": float(min(LARGEST_DIFFERENCE, raw)) if has_value else None,
                         "was_clipped": bool(raw > LARGEST_DIFFERENCE) if has_value else None})
    return rows


# ---------------------------------------------------------------- bell curves

def mean_over_the_bell(values: torch.Tensor) -> torch.Tensor:
    return values @ BELL_WEIGHTS


def slope_of(points: torch.Tensor, activation: str) -> torch.Tensor:
    function = ACTIVATIONS[activation]
    return (function(points + STEP_FOR_THE_SLOPE) - function(points - STEP_FOR_THE_SLOPE)) / (2 * STEP_FOR_THE_SLOPE)


def shapes_over_the_bell() -> torch.Tensor:
    """The polynomials He_1 to He_SHAPES (a line, a parabola, ...), scaled to mean square 1 over the bell curve."""
    rows = [torch.ones_like(BELL), BELL]
    for order in range(1, SHAPES):
        rows.append(BELL * rows[-1] - order * rows[-2])
    return torch.stack([row / math.sqrt(math.factorial(order)) for order, row in enumerate(rows)][1:])


@dataclass
class Bells:
    """One bell curve for every neuron: its middle and its spread."""

    middle: torch.Tensor
    spread: torch.Tensor

    def points(self) -> torch.Tensor:
        return self.middle[:, None] + self.spread[:, None] * BELL

    def after(self, activation: str) -> Bells:
        values = ACTIVATIONS[activation](self.points())
        middle = mean_over_the_bell(values)
        return Bells(middle, (mean_over_the_bell(values.square()) - middle.square()).clamp_min(0).sqrt())

    @property
    def mean_square(self) -> torch.Tensor:
        return self.middle.square() + self.spread.square()


def plain_inputs(size: int, tokens: bool) -> Bells:
    """What comes into a network: numbers with mean 0 and spread 1. For text, two tokens, each with its own half of the columns:
    a column is 1 with the same chance for every token, otherwise 0."""
    if tokens:
        chance = 2 / size
        return Bells(torch.full((size,), chance, dtype=torch.float64), torch.full((size,), math.sqrt(chance), dtype=torch.float64))
    return Bells(torch.zeros(size, dtype=torch.float64), torch.ones(size, dtype=torch.float64))


def sums_of_plain_inputs(weight: torch.Tensor, bias: torch.Tensor, tokens: bool) -> Bells:
    plain = plain_inputs(weight.shape[1], tokens)
    return Bells(bias + weight @ plain.middle, (weight.square() @ plain.spread.square()).sqrt())


@dataclass
class Bend:
    """For every neuron: the mean and the mean square of the bend g and of f(z), and how much of every shape is in g."""

    g: torch.Tensor
    g_square: torch.Tensor
    f: torch.Tensor
    f_square: torch.Tensor
    g_shapes: torch.Tensor


def bend_of(sums: Bells, move: torch.Tensor, activation: str) -> Bend:
    """*move*: the spread of delta for every neuron. delta is as often above as below zero, and g is the same for both."""
    sizes = torch.special.ndtri((torch.arange(SIZES_OF_THE_MOVE, dtype=torch.float64) + 0.5) / SIZES_OF_THE_MOVE / 2 + 0.5)
    function, z, shapes = ACTIVATIONS[activation], sums.points(), shapes_over_the_bell()
    now = function(z)
    first, second = torch.zeros(len(z), dtype=z.dtype), torch.zeros(len(z), dtype=z.dtype)
    g_shapes = torch.zeros(len(z), SHAPES, dtype=z.dtype)
    for size in sizes:
        delta = (move * size)[:, None]
        g = (function(z + delta) + function(z - delta)) / 2 - now
        first += mean_over_the_bell(g) / len(sizes)
        second += mean_over_the_bell(g.square()) / len(sizes)
        g_shapes += (g * BELL_WEIGHTS) @ shapes.T / len(sizes)
    return Bend(first, second, mean_over_the_bell(now), mean_over_the_bell(now.square()), g_shapes)


# ---------------------------------------------------------------- the layer that grows

def without_what_all_outputs_share(weights: torch.Tensor) -> torch.Tensor:
    """One row for every output. With one output nothing is shared."""
    return weights if len(weights) == 1 else weights - weights.mean(0, keepdim=True)


@dataclass
class GrowingLayer:
    """A layer whose neurons get copies, seen only through weights.

    *later*: weights, bias and activation ("" for none) of every layer after it, the next layer first. *copied*: the part of the
    neurons that gets a copy. *together*: how much two inputs of the layer change together, None when every input changes alone."""

    weight: torch.Tensor
    bias: torch.Tensor
    comes_in: Bells
    activation: str
    later: list[tuple[torch.Tensor, torch.Tensor, str]]
    copied: float
    together: torch.Tensor | None = None

    @cached_property
    def how_the_sums_change_together(self) -> torch.Tensor:
        spread = self.weight * self.comes_in.spread
        return spread @ spread.T if self.together is None else spread @ self.together @ spread.T

    @cached_property
    def sums(self) -> Bells:
        return Bells(self.bias + self.weight @ self.comes_in.middle, self.how_the_sums_change_together.diagonal().clamp_min(0).sqrt())

    @cached_property
    def bend(self) -> Bend:
        move = TEST_DIFFERENCE * self.weight.norm(dim=1) * self.comes_in.mean_square.mean().sqrt()
        return bend_of(self.sums, move, self.activation)

    def change_at(self, reader: torch.Tensor) -> float:
        """The mean square of what the bends add to a neuron of *reader*, after what all its neurons share is taken away. Neurons
        that read the same inputs bend together: rho_ij is the correlation of their sums, and the bends of i and j change together
        by sum_m rho_ij^m c_mi c_mj, with c_m the part of the shape m in g."""
        reader, bend, spread = without_what_all_outputs_share(reader), self.bend, self.sums.spread
        middle, shapes = self.copied * bend.g, self.copied * bend.g_shapes
        correlation = self.how_the_sums_change_together / (spread[:, None] * spread[None, :]).clamp_min(1e-300)
        together = sum(correlation ** (order + 1) * shapes[:, order, None] * shapes[None, :, order] for order in range(SHAPES))
        together.fill_diagonal_(0)
        together += torch.diag((self.copied * bend.g_square - middle.square()).clamp_min(0))
        return float(((reader @ middle).square().sum() + ((reader @ together) * reader).sum()) / len(reader))

    def change_of_the_outputs(self) -> float:
        """D_all as a part. With layers between the next layer and the outputs, an activation passes on its slope times the change."""
        reader, reader_bias, activation = self.later[0]
        if len(self.later) == 1:
            return self.change_at(reader)
        bend, middle = self.bend, self.copied * self.bend.g
        added = Bells(reader @ middle, (reader.square() @ (self.copied * bend.g_square - middle.square()).clamp_min(0)).sqrt())
        total = Bells(reader_bias + reader @ bend.f, (reader.square() @ (bend.f_square - bend.f.square()).clamp_min(0)).sqrt())
        for place, (weight, bias, next_activation) in enumerate(self.later[1:], 2):
            if place == len(self.later):
                weight = without_what_all_outputs_share(weight)
            slope = slope_of(total.points(), activation)
            middle = mean_over_the_bell(slope) * added.middle
            added = Bells(weight @ middle, (weight.square() @ (mean_over_the_bell(slope.square()) * added.mean_square - middle.square()).clamp_min(0)).sqrt())
            after = total.after(activation)
            total = Bells(bias + weight @ after.middle, (weight.square() @ after.spread.square()).sqrt())
            activation = next_activation
        return float(added.mean_square.mean())

    def change_at_the_layer(self) -> float:
        """D_post as a part: the mean square of the bend of a neuron."""
        return float(self.copied * self.bend.g_square.mean())

    def upper_limit_for_the_outputs(self) -> float:
        """D_spec as a part: a later layer stretches a change by at most its largest singular value, and an activation by at most its
        steepest slope."""
        stretch = 1.0
        for place, (weight, _, activation) in enumerate(self.later, 1):
            if place == len(self.later):
                weight = without_what_all_outputs_share(weight)
            stretch *= float(torch.linalg.matrix_norm(weight, ord=2)) * (STEEPEST_SLOPE[activation] if activation else 1.0)
        return stretch**2 * float(self.copied * self.bend.g_square.sum()) / len(self.later[-1][0])


# ---------------------------------------------------------------- the letters

def effective_rank(weights: torch.Tensor) -> float:
    largest = min(weights.shape)
    if largest == 1:
        return 1.0
    parts = torch.linalg.svdvals(weights)
    parts = parts / parts.sum()
    entropy = -(parts * parts.clamp_min(1e-300).log()).sum()
    return float((entropy.exp() - 1) / (largest - 1))


def difference_of_the_neurons(weights: torch.Tensor) -> float:
    """v_row. A neuron without weights counts as the same as every other one, and a single neuron as different."""
    neurons = len(weights)
    if neurons == 1:
        return 1.0
    lengths = weights.norm(dim=1)
    cosines = (weights @ weights.T).abs() / (lengths[:, None] * lengths[None, :])
    cosines = torch.where(torch.isfinite(cosines), cosines, torch.ones_like(cosines))
    return float(1 - (cosines.sum() - cosines.diagonal().sum()) / (neurons * (neurons - 1)))


def active_part(sums: Bells, activation: str) -> float:
    """a_f."""
    passes_on = slope_of(sums.points(), activation).abs() > ACTIVE_ABOVE * STEEPEST_SLOPE[activation]
    return float(mean_over_the_bell(passes_on.double()).mean())


def inputs_that_change_together(layers: Layers, place: int) -> torch.Tensor | None:
    """For D_corr: the cosine between the weights of the two neurons of the layer before that make the two inputs. The first
    layer reads the data, and no weights say how the data changes together."""
    if place == 0:
        return None
    before = layers[place - 1][0]
    lengths = before.norm(dim=1)
    return before @ before.T / (lengths[:, None] * lengths[None, :]).clamp_min(1e-300)


def letters_of_a_layer(layers: Layers, place: int, activation: str, new: int, tokens: bool) -> dict[str, float]:
    """Everything a formula of the file may use besides n, N, K, loss and eps. *place*: the hidden layer that gets *new* neurons,
    0 for the first one. *tokens*: the network reads two tokens and not numbers. The layer before the growing one gets plain
    inputs itself, as in report 026."""
    layers = [(weight.double(), bias.double()) for weight, bias in layers]
    weight, bias = layers[place]
    later = [(next_weight, next_bias, activation if index < len(layers) - 1 else "") for index, (next_weight, next_bias) in enumerate(layers) if index > place]
    if place == 0:
        comes_in = plain_inputs(weight.shape[1], tokens)
    else:
        comes_in = sums_of_plain_inputs(*layers[place - 1], tokens and place == 1).after(activation)
    copied, head = min(1.0, new / len(weight)), layers[-1][0]
    alone = GrowingLayer(weight, bias, comes_in, activation, later, copied)
    with_others = GrowingLayer(weight, bias, comes_in, activation, later, copied, inputs_that_change_together(layers, place))
    change = PERCENT_SQUARED * alone.change_of_the_outputs()
    return {"r_in": effective_rank(weight), "r_out": effective_rank(later[0][0]), "v_row": difference_of_the_neurons(weight),
            "a_f": active_part(alone.sums, activation), "D_all": change, "D_next": PERCENT_SQUARED * alone.change_at(later[0][0]),
            "D_post": PERCENT_SQUARED * alone.change_at_the_layer(), "D_corr": PERCENT_SQUARED * with_others.change_of_the_outputs(),
            "D_spec": PERCENT_SQUARED * alone.upper_limit_for_the_outputs(), "D_norm": change / (float(head.square().sum()) / len(head) + SMALL_NUMBER)}
