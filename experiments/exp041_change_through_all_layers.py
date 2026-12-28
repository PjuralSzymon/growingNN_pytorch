"""Experiment 041, a better D: how much the outputs change in the small test, followed through every layer of the network.

This file is not an experiment: nothing is trained and no network runs here. It is the calculation of report 045.

D is the mean square of the change of an output when every neuron of a layer gets copies that differ by TEST_DIFFERENCE, after what all
outputs share is taken away, in %^2. ``exp041_formulas_from_the_weights.py`` calculates it too (D_all), with two shortcuts that hurt in
networks with many layers:

    - what comes into the growing layer is taken from the one layer before it, as if that layer read the data
    - behind the next layer every neuron is taken to change on its own, so changes that belong together cancel out

Here both are gone. The sums of a layer are bell curves that belong together: they have middles m and a table S that says how much
every two of them move together (their covariance). Both are followed from the inputs, which have mean 0 and spread 1 and are
independent (for tokens: every token is equally likely), to the outputs:

    into the next layer      m = b + W mean(x)          S = W cov(x) W^T
    through the activation   cov(f_i, f_j) = sum_m rho_ij^m c_mi c_mj, with rho_ij = S_ij / (s_i s_j) and c_mi the part of the
                             m-th Hermite polynomial in f of neuron i

The change of the outputs goes the same way. It starts as the bend g = (f(z + delta) + f(z - delta)) / 2 - f(z) of the growing layer. A
later activation multiplies a change by its slope, and slope and change are taken to be independent of each other.

The best difference of report 026 used D_all. The one of report 045 is the formula set C020 of Experiment 041 (L02 with F10) with this D:

    L = n loss / (150 (N + n))         F = D / (4 |W_last|^2 / K) r_out         d_best = (L / (4 F))^(1/4)

|W_last|^2 / K is the mean square of the weights of the last layer for one output, and r_out the effective rank of the weights that read
the growing layer, from 0 to 1.
"""

from __future__ import annotations

import torch

from experiments.exp041_formulas_from_the_weights import (
    ACTIVATIONS,
    BELL,
    BELL_WEIGHTS,
    LARGEST_DIFFERENCE,
    PERCENT_SQUARED,
    SHAPES,
    SMALL_NUMBER,
    TEST_DIFFERENCE,
    Bells,
    Layers,
    bend_of,
    effective_rank,
    mean_over_the_bell,
    plain_inputs,
    shapes_over_the_bell,
    slope_of,
    without_what_all_outputs_share,
)

LEARNING_CONSTANT = 150  # of report 022

Belonging = tuple[torch.Tensor, torch.Tensor]  # the middle of every neuron, and the covariance of every two


def covariance_from_the_shapes(shapes: torch.Tensor, own: torch.Tensor, correlation: torch.Tensor) -> torch.Tensor:
    """*shapes*: how much of every Hermite polynomial is in the value of a neuron. *own*: the variance of every neuron, which is exact."""
    together = sum(correlation ** (order + 1) * shapes[:, order, None] * shapes[None, :, order] for order in range(SHAPES))
    together.fill_diagonal_(0)
    return together + torch.diag(own.clamp_min(0))


def values_that_belong_together(values: torch.Tensor, correlation: torch.Tensor) -> Belonging:
    """*values*: what every neuron makes of its sum, at the points of the bell curve."""
    middle = mean_over_the_bell(values)
    shapes = (values * BELL_WEIGHTS) @ shapes_over_the_bell().T
    return middle, covariance_from_the_shapes(shapes, mean_over_the_bell(values.square()) - middle.square(), correlation)


def correlation_of(covariance: torch.Tensor) -> torch.Tensor:
    spread = covariance.diagonal().clamp_min(1e-300).sqrt()
    return (covariance / (spread[:, None] * spread[None, :])).clamp(-1, 1)


def bend_of_the_growing_layer(sums: Bells, correlation: torch.Tensor, move: torch.Tensor, activation: str, copied: float) -> Belonging:
    """The change of the output of the layer that grows. *copied*: the part of its neurons that gets a copy."""
    bend = bend_of(sums, move, activation)
    middle = copied * bend.g
    return middle, covariance_from_the_shapes(copied * bend.g_shapes, copied * bend.g_square - middle.square(), correlation)


def change_behind_an_activation(change: Belonging, slopes: Belonging) -> Belonging:
    """Every change is multiplied by the slope of the activation there."""
    middle, together = slopes[0] * change[0], slopes[0][:, None] * slopes[0][None, :] + slopes[1]
    return middle, (change[0][:, None] * change[0][None, :] + change[1]) * together - middle[:, None] * middle[None, :]


def change_through_all_layers(layers: Layers, place: int, activation: str, new: int, tokens: bool) -> float:
    """D in %^2. *place*: the hidden layer that gets *new* neurons, 0 for the first one. *tokens*: the network reads tokens."""
    layers = [(weight.double(), bias.double()) for weight, bias in layers]
    plain, copied = plain_inputs(layers[0][0].shape[1], tokens), min(1.0, new / len(layers[place][0]))
    comes_in: Belonging = (plain.middle, torch.diag(plain.spread.square()))
    change: Belonging | None = None
    for index, (weight, bias) in enumerate(layers):
        if index == len(layers) - 1:
            reader = without_what_all_outputs_share(weight)
            return PERCENT_SQUARED * float(((reader @ change[0]).square() + (reader @ change[1] @ reader.T).diagonal()).mean())
        covariance = weight @ comes_in[1] @ weight.T
        correlation = correlation_of(covariance)
        sums = Bells(bias + weight @ comes_in[0], covariance.diagonal().clamp_min(0).sqrt())
        if index == place:
            size_of_the_inputs = (comes_in[0].square() + comes_in[1].diagonal()).mean().sqrt()
            change = bend_of_the_growing_layer(sums, correlation, TEST_DIFFERENCE * weight.norm(dim=1) * size_of_the_inputs, activation, copied)
        elif index > place:
            slopes = values_that_belong_together(slope_of(sums.points(), activation), correlation)
            change = change_behind_an_activation((weight @ change[0], weight @ change[1] @ weight.T), slopes)
        comes_in = values_that_belong_together(ACTIVATIONS[activation](sums.points()), correlation)
    raise ValueError("a network needs an output layer")


def size_of_the_last_weights(layers: Layers) -> float:
    """|W_last|^2 / K: the mean square of the weights of the output layer for one output."""
    last = layers[-1][0]
    return float(last.double().square().sum()) / len(last) + SMALL_NUMBER


def rank_of_the_readers(layers: Layers, place: int) -> float:
    """r_out: the effective rank of the weights that read the hidden layer *place*, from 0 to 1."""
    return effective_rank(layers[place + 1][0].double())


def strength_of_learning(new: int, neurons: int, loss: float) -> float:
    """L02 of the formula file."""
    return new * loss / (LEARNING_CONSTANT * (neurons + new))


def strength_of_forgetting(change: float, size_of_the_last_weights: float, rank_of_the_readers: float) -> float:
    """F10 of the formula file. *change*: D."""
    return change / (4 * size_of_the_last_weights) * rank_of_the_readers


def best_difference(learning: float, forgetting: float) -> float:
    """Where L ln(d / d0) and F d^4 are equally steep, at most the largest difference of growingnn."""
    if forgetting <= 0:
        return LARGEST_DIFFERENCE
    return min(LARGEST_DIFFERENCE, (learning / (4 * forgetting)) ** 0.25)


def best_difference_of_a_layer(layers: Layers, place: int, activation: str, new: int, loss: float, tokens: bool) -> float:
    """Everything together, from the weights and the last recorded loss."""
    change = change_through_all_layers(layers, place, activation, new, tokens)
    forgetting = strength_of_forgetting(change, size_of_the_last_weights(layers), rank_of_the_readers(layers, place))
    return best_difference(strength_of_learning(new, len(layers[place][0]), loss), forgetting)
