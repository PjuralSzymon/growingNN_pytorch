"""Experiment 046: our way to add neurons next to other published ways. How much does each one learn, and how much does it forget?

A layer of N neurons gets n new ones. The number is given, because this experiment asks only how the new neurons start. Every way
(WAYS) grows a copy of the same trained network, and all copies train on with the same batches, next to the network without new neurons:

    ours                    copies with the difference of report 045 (L02 with F10, D through all layers), from the weights alone
    net2net                 exact copies (Net2Net, Chen et al. 2015): the copies share the old outgoing weight
    net2net_with_noise      the same with a difference of 0.01. The paper asks for a little noise and gives no size
    random                  random incoming and outgoing weights, as long as those of the old neurons ("random pad" of Net2Net)
    random_without_output   random incoming weights, outgoing weights 0: nothing changes at first (the start of NORTH*, Maile et al. 2022)
    opposite_pairs          pairs with the same random incoming weights and opposite outgoing ones, so they cancel out (the idea of Variance
                            Transfer, Yuan et al. 2023, without its scaling of the old weights and of the learning rates)
    gradmax                 incoming weights 0, outgoing weights from the gradient (GradMax, Evci et al. 2022). The only one that needs
                            data: a forward and a backward run on GRADMAX_EXAMPLES training examples
    copies_with_a_fixed_difference    copies that all differ by FIXED_DIFFERENCE, whatever the layer: what a formula has to beat

Round 2 of the fair comparison adjusts our way (WAYS_OF_ROUND_2). The first round showed that copies pay for their forgetting and that
ways without forgetting learn as much. So a new neuron is now a *relative* of an old one:

    relative_<d>            its incoming weights are those of its parent, turned towards a random direction by the difference d (0: an
                            exact copy, inf: a random direction as long as the parent). Its outgoing weights are 0 and the parent stays
                            as it is, so nothing is forgotten, whatever d is
    relative_<d>_with_output_<s>    the same, and the relatives of a parent get the part s of its outgoing weights; the parent keeps the rest
    new_directions          random incoming weights without the directions that the old neurons already look at, outgoing weights 0
                            (NORTH-Weight, Maile et al. 2022). A layer with as many neurons as inputs has no free direction: there it
                            is the same as random_without_output

Round 3 (WAYS_OF_ROUND_3) keeps the outgoing weights at 0 and asks how the incoming weights of a new random neuron should be set. What
comes into the growing layer is calculated from the weights of the layers before, as the D of report 045 is: no data and no run.

    random_without_output_x<f>    as random_without_output, with incoming weights f times as long: the next layer hears the neuron
                                  f times as loud
    half_active                   a random direction; the bias is set so that the sum of the neuron is around 0 (it is active for
                                  about half of what comes in), and the length so that the sum spreads as much as that of the old
                                  neurons (the middle one). Both from the calculated inputs of the layer
    half_active_x2                the same, with twice the spread
    random_where_the_layer_listens    random incoming weights that are large for the inputs that the old neurons weigh strongly:
                                  for every input, as large as the old weights of that input are (their root mean square)
    mirror                        the first new neuron of every parent has the opposite incoming weights and bias of its parent: its
                                  sum is minus that of the parent, so with ReLU it is active exactly where the parent is not. More
                                  new neurons than old ones: the rest are random. Outgoing weights 0
    mirror_0.3                    the same, with every mirror turned towards a random direction by the difference 0.3
    mix_of_the_old_ones           the incoming weights and the bias of a new neuron are a random mix of those of the old neurons,
                                  so its sum is the same mix of the sums of the old neurons. Outgoing weights 0
    gradmax_then_random           GradMax, and the new neurons that it has no direction for are random with output 0 (needs data)

Round 4 (WAYS_OF_ROUND_4) follows what round 3 showed: quieter new neurons learned more. A new neuron is a product of two ends, its
incoming and its outgoing weights, and nothing changes at first as long as one end is 0. The round asks how small the other end should
be, and which end should be the one at 0.

    random_without_output_x<f>    as in round 3, now with f below 1: the random end is quieter
    random_without_input          the other end at 0: incoming weights and bias 0, random outgoing weights as long as those of the old
                                  neurons. The sum of the neuron is 0 for everything that comes in, so it gives 0 and nothing changes
                                  at first. Its incoming weights are learned from the first step. As GradMax, without the gradient
    random_without_input_x<f>     the same, with outgoing weights f times as long

Round 5 (WAYS_OF_ROUND_5) follows round 4: neurons without input learned the most with SGD and with a low learning rate, neurons
without output with Adam and a high one. So it puts both kinds into one layer, and looks closer at the neurons without input.

    random_without_input_orthogonal    as random_without_input, with outgoing weights at right angles to each other while there are
                                       no more new neurons than readers: every new neuron speaks in its own direction
    both_kinds                         half of the new neurons are random_without_input, the other half random_without_output
    both_kinds_quiet                   the same, with the outgoing weights of the first half 0.3 times and the incoming weights of
                                       the second half 0.5 times as long

Round 6 (WAYS_OF_ROUND_6) is the last comparison: the published ways and the two new kinds on the same networks, with seeds that
chose nothing in the rounds before.

Round 7 (WAYS_OF_ROUND_7) has the ways of round 6 with plain SGD, and one more that makes GradMax as strong as we can with SGD:

    gradmax_then_random_without_input  GradMax, and the new neurons that it has no direction for are random_without_input. With
                                       SGD that kind learned more than random_without_output, which gradmax_then_random fills in

Round 8 (WAYS_OF_ROUND_8) is our adjusted way. The rounds before showed that the kind with incoming weights 0 learns more only in
a layer that has many more inputs than neurons, and less everywhere else. So the shape of the layer decides, without data:

    input_0_where_there_is_room        random_without_input in a layer that has more inputs than neurons, also after the growth: there
                                       the new neurons can learn directions of what comes in that no neuron looks at yet. In every
                                       other layer random_without_output
    both_kinds_where_there_is_room     the same, with both_kinds in the layers that have room

Round 9 (WAYS_OF_ROUND_9) asks whether the two ways of round 8 gain from quieter neurons, with the lengths that round 5 found:

    input_0_quiet_where_there_is_room       as input_0_where_there_is_room, with outgoing weights 0.3 times as long
    both_kinds_quiet_where_there_is_room    as both_kinds_where_there_is_room, with both_kinds_quiet in the layers that have room

Both new kinds have relatives in published work. random_without_output is a common start. The "Random" that the GradMax paper
compares with has the form of random_without_input, with very short outgoing weights (a norm of 0.0001); here they are as long as
those of the old neurons, which round 5 found to matter with SGD.

These are our own short versions of the methods, not the code of their authors. NEEDS_DATA says which ones use examples. As GradMax asks
for it, ReLU has the slope 1 at exactly 0 here, for all ways; with the usual 0 its neurons would never learn.

This file holds the ways, and the *first look*: it uses the trained networks that Experiment 041 saved, with n = N, so only the training
after the growth is new. Learning is the loss of the network without new neurons minus the loss of the grown one, after the same
training. Forgetting is the squared Change of the answers right after the growth (report 022). Both are counted in % of the loss before.
The full comparison, on new networks, is ``exp046_fair_comparison_of_the_ways.py``.

From the repository root (CIFAR-10 is for the cluster):

    $env:PYTHONPATH = "."; python experiments\\exp046_ways_to_add_neurons.py --datasets made_up mnist fashion_mnist text
    $env:PYTHONPATH = "."; python experiments\\exp046_ways_to_add_neurons.py --datasets cifar10
    $env:PYTHONPATH = "."; python experiments\\exp046_ways_to_add_neurons.py --only-summary

One JSON file for every network; a finished one is not trained again. ``progress.json`` and ``summary.json`` are rewritten while it runs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import as_completed
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch

import experiments.exp024_1_difference_of_copied_neurons as report_022
import experiments.exp041_change_through_all_layers as through_all_layers
import experiments.exp041_formula_sets_for_new_neurons as exp041
import experiments.exp041_formulas_from_the_weights as formulas
import growingnn.core.config as growingnn_config

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: these networks are not growingnn models

OUTPUT = ROOT / "experiments/output/exp046_ways_to_add_neurons"
WORKERS, THREADS_OF_A_WORKER = 4, 2
MOMENTS_OF_ADDING = exp041.MOMENTS_OF_ADDING
LITTLE_NOISE = 0.01  # difference of net2net_with_noise
FIXED_DIFFERENCE = 0.3  # of copies_with_a_fixed_difference: the fixed one that learned the most in the first look
GRADMAX_EXAMPLES = 512  # training examples for the gradient
SECONDS_BETWEEN_SUMMARIES = 60

Weights = exp041.Weights


# ---------------------------------------------------------------- the layer that grows

def relu_with_slope_one_at_zero(values: torch.Tensor) -> torch.Tensor:
    return values * (values >= 0)


class LayerThatGrows:
    """One hidden layer of a trained network that gets *new* neurons (as many as it has when None), and what the ways may use of it.
    Weights are (1, neurons, inputs)."""

    def __init__(self, network: Weights, place: int, task: report_022.Task, data: report_022.Data, loss: float, seed: int, new: int | None = None):
        self.network, self.place, self.task, self.data, self.loss = network, place, task, data, loss
        self.weight, self.bias, self.reader = network[2 * place][0], network[2 * place + 1][0], network[2 * place + 2][0]
        self.neurons = len(self.weight)
        self.new = self.neurons if new is None else new
        self.generator = torch.Generator().manual_seed(1_000 * seed + place)

    def random_rows(self, rows: int, length: int, size: torch.Tensor) -> torch.Tensor:
        """*rows* random directions, each as long as *size*."""
        values = torch.randn(rows, length, generator=self.generator, dtype=torch.float64)
        return values * size / values.norm(dim=1, keepdim=True)

    def random_incoming(self, rows: int) -> torch.Tensor:
        """As long as the incoming weights of the old neurons are on average."""
        return self.random_rows(rows, self.weight.shape[1], self.weight.norm(dim=1).mean())

    def random_outgoing(self, columns: int) -> torch.Tensor:
        return self.random_rows(columns, len(self.reader), self.reader.norm(dim=0).mean()).T

    def with_neurons_next_to_the_old_ones(self, incoming: torch.Tensor, outgoing: torch.Tensor, bias: torch.Tensor | None = None) -> Weights:
        """The old neurons stay as they are. New neurons have the bias 0 when none is given."""
        grown = [weight.clone() for weight in self.network]
        grown[2 * self.place] = torch.cat([self.weight, incoming])[None]
        grown[2 * self.place + 1] = torch.cat([self.bias, torch.zeros(len(incoming), 1, dtype=torch.float64) if bias is None else bias])[None]
        grown[2 * self.place + 2] = torch.cat([self.reader, outgoing], 1)[None]
        return grown

    def with_this_layer(self, weight: torch.Tensor, bias: torch.Tensor, reader: torch.Tensor) -> Weights:
        """The network with the weights and biases of the layer and the weights of its reader replaced: for the ways that also
        change the old neurons."""
        grown = [one.clone() for one in self.network]
        grown[2 * self.place], grown[2 * self.place + 1], grown[2 * self.place + 2] = weight[None], bias[None], reader[None]
        return grown

    def chosen_examples(self) -> torch.Tensor:
        """The places of GRADMAX_EXAMPLES training examples, for the ways that need examples."""
        return torch.randint(len(self.data.inputs), (GRADMAX_EXAMPLES,), generator=self.generator)

    def what_the_layer_reads(self, inputs: torch.Tensor) -> torch.Tensor:
        """What comes into the layer for *inputs*: (examples, inputs of the layer)."""
        if inputs.is_floating_point():
            signal = inputs.double()
        else:  # tokens: every one is a column of the first layer
            signal = torch.zeros(len(inputs), self.network[0].shape[2], dtype=torch.float64).scatter_add_(1, inputs, torch.ones_like(inputs, dtype=torch.float64))
        activation = report_022.ACTIVATIONS[self.task.activation]
        for weight, bias in zip(self.network[:2 * self.place:2], self.network[1:2 * self.place:2]):
            signal = activation(signal @ weight[0].T + bias[0, :, 0])
        return signal

    def old_neurons_with_bias(self) -> torch.Tensor:
        """The incoming weights of the old neurons with the bias in the last place: (neurons, inputs + 1)."""
        return torch.cat([self.weight, self.bias], 1)

    def with_silent_neurons(self, incoming_with_bias: torch.Tensor) -> Weights:
        """New neurons next to the old ones with outgoing weights 0. *incoming_with_bias*: one row for a new neuron, the bias last."""
        return self.with_neurons_next_to_the_old_ones(incoming_with_bias[:, :-1], torch.zeros(len(self.reader), len(incoming_with_bias), dtype=torch.float64),
                                                      incoming_with_bias[:, -1:])

    def with_copies(self, difference: float) -> Weights:
        """The new neurons are copies of the old ones, which differ by *difference*, as in report 022."""
        copies = copies_of_every_neuron(self.neurons, self.new)
        changes = report_022.changes_that_cancel_out(self.weight, copies, self.generator)
        return exp041.grown_networks(self.network, self.place, changes, [difference], copies)

    def with_both_kinds(self, without_input: int, outgoing_times: float, incoming_times: float) -> Weights:
        """*without_input* of the new neurons have incoming weights 0 and random outgoing weights, *outgoing_times* as long as those
        of the old neurons. The others have random incoming weights, *incoming_times* as long as those of the old neurons, and
        outgoing weights 0. Every new neuron gives or passes on 0 at first, so nothing changes."""
        without_output = self.new - without_input
        incoming = torch.cat([torch.zeros(without_input, self.weight.shape[1], dtype=torch.float64), incoming_times * self.random_incoming(without_output)])
        outgoing = torch.cat([outgoing_times * self.random_outgoing(without_input), torch.zeros(len(self.reader), without_output, dtype=torch.float64)], 1)
        return self.with_neurons_next_to_the_old_ones(incoming, outgoing)

    def with_mirrors(self, difference: float) -> Weights:
        """New neurons with outgoing weights 0. The first new neuron of every parent is its mirror: incoming weights and bias are
        (-w + difference |w| e) / sqrt(1 + difference^2) and -b / sqrt(1 + difference^2), with the weights w and the bias b of the
        parent and a random direction e. The parents are chosen as the copies of report 022 are. When there are more new neurons
        than parents, the others are random, as long as the old neurons are on average."""
        relatives = torch.tensor(copies_of_every_neuron(self.neurons, self.new)) - 1
        parent = torch.nonzero(relatives > 0)[:, 0]
        weight, length = self.weight[parent], self.weight[parent].norm(dim=1, keepdim=True)
        shrink = 1 / math.sqrt(1 + difference**2)
        mirrors = shrink * (-weight + difference * length * self.random_rows(len(parent), weight.shape[1], torch.tensor(1.0, dtype=torch.float64)))
        others = self.random_incoming(self.new - len(parent))
        bias = torch.cat([-shrink * self.bias[parent], torch.zeros(len(others), 1, dtype=torch.float64)])
        return self.with_neurons_next_to_the_old_ones(torch.cat([mirrors, others]), torch.zeros(len(self.reader), self.new, dtype=torch.float64), bias)

    def with_relatives(self, difference: float, share: float) -> Weights:
        """Every new neuron is a relative of an old one, its parent. Its incoming weights are (w + difference |w| e) / sqrt(1 +
        difference^2), with the weights w of the parent and a random direction e: as long as w, and turned away from it by
        *difference*. Its bias shrinks in the same way. The relatives of one parent get the part *share* of its outgoing weights,
        in equal parts, and the parent keeps the rest. The parents are chosen as the copies of report 022 are."""
        relatives = torch.tensor(copies_of_every_neuron(self.neurons, self.new)) - 1  # of every old neuron
        parent = torch.repeat_interleave(torch.arange(self.neurons), relatives)
        weight, length = self.weight[parent], self.weight[parent].norm(dim=1, keepdim=True)
        direction = self.random_rows(len(parent), weight.shape[1], torch.tensor(1.0, dtype=torch.float64))
        if math.isinf(difference):
            incoming, bias = length * direction, torch.zeros(len(parent), 1, dtype=torch.float64)
        else:
            shrink = 1 / math.sqrt(1 + difference**2)
            incoming, bias = shrink * (weight + difference * length * direction), shrink * self.bias[parent]
        grown = self.with_neurons_next_to_the_old_ones(incoming, share * self.reader[:, parent] / relatives[parent], bias)
        grown[2 * self.place + 2][0, :, :self.neurons] *= torch.where(relatives > 0, 1 - share, 1.0)
        return grown


    def what_comes_in(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The mean of every input of the layer, and how much every two inputs move together (their covariance), calculated from
        the weights of the layers before, as the D of report 045 is: what comes into the network has mean 0 and spread 1 (tokens:
        every token is equally likely), and the sum of every neuron is a bell curve. No data and no run of the network."""
        tokens = not self.data.inputs.is_floating_point()
        plain = formulas.plain_inputs(self.network[0].shape[2], tokens)
        mean, covariance = plain.middle, torch.diag(plain.spread.square())
        for weight, bias in zip(self.network[:2 * self.place:2], self.network[1:2 * self.place:2]):
            of_the_sums = weight[0] @ covariance @ weight[0].T
            sums = formulas.Bells(bias[0, :, 0] + weight[0] @ mean, of_the_sums.diagonal().clamp_min(0).sqrt())
            mean, covariance = through_all_layers.values_that_belong_together(formulas.ACTIVATIONS[self.task.activation](sums.points()),
                                                                              through_all_layers.correlation_of(of_the_sums))
        return mean, covariance

    def with_half_active_neurons(self, spread: float) -> Weights:
        """New neurons with random directions and outgoing weights 0. The sum of a new neuron has the calculated middle 0, and
        *spread* times the calculated spread of the middle one of the old neurons."""
        mean, covariance = self.what_comes_in()
        of_the_old_ones = ((self.weight @ covariance) * self.weight).sum(1).clamp_min(0).sqrt().median()
        incoming = self.random_rows(self.new, self.weight.shape[1], torch.tensor(1.0, dtype=torch.float64))
        of_the_new_ones = ((incoming @ covariance) * incoming).sum(1, keepdim=True).clamp_min(1e-300).sqrt()
        incoming = incoming * spread * of_the_old_ones / of_the_new_ones
        return self.with_neurons_next_to_the_old_ones(incoming, torch.zeros(len(self.reader), self.new, dtype=torch.float64), -(incoming @ mean)[:, None])


def copies_of_every_neuron(neurons: int, new: int) -> list[int]:
    """How many copies every old neuron becomes when the layer gets *new* neurons, as in report 022."""
    return report_022.copies_of_every_neuron(report_022.Growth(neurons, 1 + new / neurons))


def places_of_the_new_neurons(way: str, neurons: int, new: int) -> list[int]:
    """Where the new neurons are in the grown layer. Among copies, the first copy of a neuron counts as the old one."""
    if way not in WAYS_WITH_COPIES:
        return list(range(neurons, neurons + new))
    places, first = [], 0
    for copies in copies_of_every_neuron(neurons, new):
        places += range(first + 1, first + copies)
        first += copies
    return places


# ---------------------------------------------------------------- the ways to add neurons

def ours(layer: LayerThatGrows) -> Weights:
    layers = [(weight[0], bias[0, :, 0]) for weight, bias in zip(layer.network[::2], layer.network[1::2])]
    tokens = not layer.data.inputs.is_floating_point()
    return layer.with_copies(through_all_layers.best_difference_of_a_layer(layers, layer.place, layer.task.activation, layer.new, layer.loss, tokens))


def copies_with_a_fixed_difference(layer: LayerThatGrows) -> Weights:
    return layer.with_copies(FIXED_DIFFERENCE)


def net2net(layer: LayerThatGrows) -> Weights:
    return layer.with_copies(0.0)


def net2net_with_noise(layer: LayerThatGrows) -> Weights:
    return layer.with_copies(LITTLE_NOISE)


def random_neurons(layer: LayerThatGrows) -> Weights:
    return layer.with_neurons_next_to_the_old_ones(layer.random_incoming(layer.new), layer.random_outgoing(layer.new))


def random_without_output(layer: LayerThatGrows) -> Weights:
    incoming = layer.random_incoming(layer.new)
    return layer.with_neurons_next_to_the_old_ones(incoming, torch.zeros(len(layer.reader), layer.new, dtype=torch.float64))


def random_with_a_little_output(layer: LayerThatGrows, times: float) -> Weights:
    """Random incoming weights, and random outgoing weights *times* as long as those of the old neurons. The next layer hears the
    new neurons a little, so a little is forgotten at the moment of adding. times = 0 is random_without_output, times = 1 is
    random_neurons; all three draw the same random numbers."""
    return layer.with_neurons_next_to_the_old_ones(layer.random_incoming(layer.new), times * layer.random_outgoing(layer.new))


def opposite_pairs(layer: LayerThatGrows) -> Weights:
    pairs = layer.new // 2  # an odd number of new neurons would leave one without a partner
    assert 2 * pairs == layer.new, "opposite pairs need an even number of new neurons"
    incoming, outgoing = layer.random_incoming(pairs), layer.random_outgoing(pairs)
    return layer.with_neurons_next_to_the_old_ones(torch.cat([incoming, incoming]), torch.cat([outgoing, -outgoing], 1))


def gradmax(layer: LayerThatGrows) -> Weights:
    """The outgoing weights are the directions of the next layer in which the loss would fall fastest: the largest left singular vectors
    of the mean of dL/dz (next layer) times the inputs of the growing layer. The mean length of all new ones is that of the old ones. A
    layer has at most as many such directions as it has inputs or readers; further neurons start with 0."""
    chosen = torch.randint(len(layer.data.inputs), (GRADMAX_EXAMPLES,), generator=layer.generator)
    inputs, activation = layer.data.inputs[chosen], report_022.ACTIVATIONS[layer.task.activation]
    if inputs.is_floating_point():
        signal = inputs.double()
    else:  # tokens: every one is a column of the first layer
        signal = torch.zeros(len(inputs), layer.network[0].shape[2], dtype=torch.float64).scatter_add_(1, inputs, torch.ones_like(inputs, dtype=torch.float64))
    comes_in = signal
    for index, (weight, bias) in enumerate(zip(layer.network[::2], layer.network[1::2])):
        if index == layer.place:
            comes_in = signal
        signal = signal @ weight[0].T + bias[0, :, 0]
        if index == layer.place + 1:
            signal = read = signal.detach().requires_grad_()
        if index < len(layer.network) // 2 - 1:
            signal = activation(signal)
    slope, = torch.autograd.grad(report_022.losses(signal[None], layer.data.targets[chosen]).sum(), read)
    directions, sizes, _ = torch.linalg.svd(slope.T @ comes_in, full_matrices=False)
    outgoing = torch.zeros(len(layer.reader), layer.new, dtype=torch.float64)
    found = min(layer.new, directions.shape[1])
    outgoing[:, :found] = directions[:, :found]
    outgoing *= layer.reader.norm(dim=0).mean()
    return layer.with_neurons_next_to_the_old_ones(torch.zeros(layer.new, layer.weight.shape[1], dtype=torch.float64), outgoing)


def relative(layer: LayerThatGrows, difference: float, share: float = 0.0) -> Weights:
    return layer.with_relatives(difference, share)


def new_directions(layer: LayerThatGrows) -> Weights:
    """What is left of random incoming weights when everything that lies in the incoming weights of the old neurons is taken away,
    as long as before. Where nothing is left, the random weights stay."""
    incoming = layer.random_incoming(layer.new)
    _, sizes, directions = torch.linalg.svd(layer.weight, full_matrices=False)
    looked_at = directions[sizes > 1e-10 * sizes[0]]
    rest = incoming - (incoming @ looked_at.T) @ looked_at
    has_room = rest.norm(dim=1, keepdim=True) > 1e-6 * incoming.norm(dim=1, keepdim=True)
    rest = torch.where(has_room, rest * incoming.norm(dim=1, keepdim=True) / rest.norm(dim=1, keepdim=True).clamp_min(1e-300), incoming)
    return layer.with_neurons_next_to_the_old_ones(rest, torch.zeros(len(layer.reader), layer.new, dtype=torch.float64))


def random_without_output_and_louder(layer: LayerThatGrows, times: float) -> Weights:
    return layer.with_neurons_next_to_the_old_ones(times * layer.random_incoming(layer.new), torch.zeros(len(layer.reader), layer.new, dtype=torch.float64))


def random_without_input(layer: LayerThatGrows, times: float = 1.0) -> Weights:
    return layer.with_neurons_next_to_the_old_ones(torch.zeros(layer.new, layer.weight.shape[1], dtype=torch.float64), times * layer.random_outgoing(layer.new))


def random_without_input_orthogonal(layer: LayerThatGrows) -> Weights:
    outgoing = layer.random_outgoing(layer.new)
    if layer.new <= len(layer.reader):
        directions, _ = torch.linalg.qr(outgoing)
        outgoing = directions * layer.reader.norm(dim=0).mean()
    return layer.with_neurons_next_to_the_old_ones(torch.zeros(layer.new, layer.weight.shape[1], dtype=torch.float64), outgoing)


def both_kinds(layer: LayerThatGrows, outgoing_times: float = 1.0, incoming_times: float = 1.0) -> Weights:
    return layer.with_both_kinds(layer.new // 2, outgoing_times, incoming_times)


def random_where_the_layer_listens(layer: LayerThatGrows) -> Weights:
    of_every_input = layer.weight.square().mean(0).sqrt()
    incoming = torch.randn(layer.new, layer.weight.shape[1], generator=layer.generator, dtype=torch.float64) * of_every_input
    incoming = incoming * layer.weight.norm(dim=1).mean() / incoming.norm(dim=1, keepdim=True)
    return layer.with_neurons_next_to_the_old_ones(incoming, torch.zeros(len(layer.reader), layer.new, dtype=torch.float64))


def mix_of_the_old_ones(layer: LayerThatGrows) -> Weights:
    mix = torch.randn(layer.new, layer.neurons, generator=layer.generator, dtype=torch.float64)
    incoming = mix @ layer.weight
    as_long_as_the_old_ones = layer.weight.norm(dim=1).mean() / incoming.norm(dim=1, keepdim=True)
    return layer.with_neurons_next_to_the_old_ones(incoming * as_long_as_the_old_ones, torch.zeros(len(layer.reader), layer.new, dtype=torch.float64),
                                                   (mix @ layer.bias) * as_long_as_the_old_ones)


def mirror(layer: LayerThatGrows, difference: float = 0.0) -> Weights:
    return layer.with_mirrors(difference)


def half_active(layer: LayerThatGrows, spread: float = 1.0) -> Weights:
    return layer.with_half_active_neurons(spread)


def gradmax_then_random(layer: LayerThatGrows) -> Weights:
    grown = gradmax(layer)
    without_a_direction = torch.cat([torch.zeros(layer.neurons, dtype=torch.bool), grown[2 * layer.place + 2][0, :, layer.neurons:].norm(dim=0) == 0])
    grown[2 * layer.place][0, without_a_direction] = layer.random_incoming(int(without_a_direction.sum()))
    return grown


def gradmax_then_random_without_input(layer: LayerThatGrows) -> Weights:
    """GradMax, and the new neurons that it has no direction for get random outgoing weights, as long as those of the old neurons.
    Their incoming weights stay 0, as those of all GradMax neurons."""
    grown = gradmax(layer)
    of_the_new_ones = grown[2 * layer.place + 2][0][:, layer.neurons:]
    without_a_direction = of_the_new_ones.norm(dim=0) == 0
    of_the_new_ones[:, without_a_direction] = layer.random_outgoing(int(without_a_direction.sum()))
    return grown


def has_room_for_learned_neurons(layer: LayerThatGrows) -> bool:
    """The layer has more inputs than neurons, also after the growth. From the shape of the weights alone."""
    return layer.weight.shape[1] > layer.neurons + layer.new


def input_0_where_there_is_room(layer: LayerThatGrows) -> Weights:
    return random_without_input(layer) if has_room_for_learned_neurons(layer) else random_without_output(layer)


def both_kinds_where_there_is_room(layer: LayerThatGrows) -> Weights:
    return both_kinds(layer) if has_room_for_learned_neurons(layer) else random_without_output(layer)


QUIET_OUTGOING, QUIET_INCOMING = 0.3, 0.5  # the lengths of both_kinds_quiet, from round 5


def input_0_quiet_where_there_is_room(layer: LayerThatGrows) -> Weights:
    return random_without_input(layer, QUIET_OUTGOING) if has_room_for_learned_neurons(layer) else random_without_output(layer)


def both_kinds_quiet_where_there_is_room(layer: LayerThatGrows) -> Weights:
    return both_kinds(layer, QUIET_OUTGOING, QUIET_INCOMING) if has_room_for_learned_neurons(layer) else random_without_output(layer)


# ---------------------------------------------------------------- the old way of growingnn

DIFFERENCE_OF_DOUBLED_NEURONS = 0.1  # growingnn's DOUBLED_NEURONS_DIFFERENCE before 21 December 2026


def quasi_identity(neurons: int, grown: int) -> torch.Tensor:
    """growingnn's quasi-identity (eye_stretch in growingnn/utils/quaziIdentity.py): the identity of the larger size, resized to
    (neurons, grown) with the linear interpolation of OpenCV. When a layer doubles, every old neuron gives half of itself to two
    new ones."""
    return torch.from_numpy(np.ascontiguousarray(cv2.resize(np.eye(max(neurons, grown)), (neurons, grown)).T))


def told_apart(doubled: torch.Tensor) -> torch.Tensor:
    """growingnn's tell_copies_apart on the rows of *doubled*, which holds every old neuron as two equal rows one after the other:
    a part of the next neuron is added to the first row and taken from the second, so that the two can learn different things."""
    first, second = doubled.unflatten(0, (-1, 2)).unbind(1)
    part_of_the_next_neuron = DIFFERENCE_OF_DOUBLED_NEURONS * first.roll(-1, 0)
    return torch.stack((first + part_of_the_next_neuron, second - part_of_the_next_neuron), 1).flatten(0, 1)


def quasi_identity_of_main(layer: LayerThatGrows) -> Weights:
    """How growingnn added neurons at first (and still does on the branch main): every weight that has the neurons of the layer on
    one side is multiplied by the quasi-identity. All neurons of the layer change, also the old ones. When the layer doubles,
    every old neuron becomes two equal ones with half of its incoming and half of its outgoing weights."""
    matrix = quasi_identity(layer.neurons, layer.neurons + layer.new)
    return layer.with_this_layer(matrix.T @ layer.weight, matrix.T @ layer.bias, layer.reader @ matrix)


def quasi_identity_with_a_difference(layer: LayerThatGrows) -> Weights:
    """How growingnn's AddNeurons added neurons right before the copies with a calculated difference (until 21 December 2026):
    quasi_identity_of_main, and when the layer doubles, the two neurons that an old one became are told apart by
    DIFFERENCE_OF_DOUBLED_NEURONS of the next neuron, in their incoming weights and biases."""
    matrix = quasi_identity(layer.neurons, layer.neurons + layer.new)
    weight, bias = matrix.T @ layer.weight, matrix.T @ layer.bias
    if layer.new == layer.neurons:
        weight, bias = told_apart(weight), told_apart(bias)
    return layer.with_this_layer(weight, bias, layer.reader @ matrix)


# ---------------------------------------------------------------- NORTH* (Maile et al., 2022)

NORTH_CANDIDATES_FOR_A_NEW_NEURON = 4  # NORTH-Select: random candidates for every new neuron; the paper leaves the number open
NORTH_SMALLEST_DIMENSION = 0.01  # of the largest singular value: a smaller one does not count as a dimension; the paper says "a small threshold"
NO_DIRECTION = 1e-10  # of the largest singular value: below it a direction is not used by the old neurons


def as_long_as_the_old_neurons(layer: LayerThatGrows, rows: torch.Tensor) -> torch.Tensor:
    """NORTH* gives every new neuron the weight norm of the old ones: *rows* (incoming weights with the bias), each as long as an
    old neuron is on average."""
    return rows * layer.old_neurons_with_bias().norm(dim=1).mean() / rows.norm(dim=1, keepdim=True)


def random_rows_with_bias(layer: LayerThatGrows, rows: int) -> torch.Tensor:
    return torch.randn(rows, layer.weight.shape[1] + 1, generator=layer.generator, dtype=torch.float64)


def north_weight(layer: LayerThatGrows) -> Weights:
    """NORTH-Weight: outgoing weights 0, and random incoming weights (with the bias) projected onto the kernel of the weights of
    the layer, so that a new neuron looks only where no old neuron looks. Needs no examples. A layer whose old neurons already
    use every direction has no kernel; there the random weights stay as they are, which is the RandomInit of the same paper."""
    random = random_rows_with_bias(layer, layer.new)
    _, sizes, directions = torch.linalg.svd(layer.old_neurons_with_bias(), full_matrices=True)
    kernel = directions[int((sizes > NO_DIRECTION * sizes.max()).sum()):]
    return layer.with_silent_neurons(as_long_as_the_old_neurons(layer, random @ kernel.T @ kernel if len(kernel) else random))


def orthogonality_of(activations: torch.Tensor) -> tuple[int, float]:
    """The orthogonality metric of NORTH* for what the neurons of a layer give (examples, neurons): the effective dimension, how
    many singular values count as a dimension, and then the sum of the singular values, which the paper uses to break ties."""
    sizes = torch.linalg.svdvals(activations / len(activations))
    return int((sizes > NORTH_SMALLEST_DIMENSION * sizes.max()).sum()), float(sizes.sum())


def north_select(layer: LayerThatGrows) -> Weights:
    """NORTH-Select: outgoing weights 0. Random candidates are made, and those are kept whose answers on examples, each candidate
    alone next to the old neurons, give the layer the largest orthogonality metric. Needs examples and a run forward."""
    reads, activation = layer.what_the_layer_reads(layer.data.inputs[layer.chosen_examples()]), report_022.ACTIVATIONS[layer.task.activation]
    old = activation(reads @ layer.weight.T + layer.bias[:, 0])
    candidates = as_long_as_the_old_neurons(layer, random_rows_with_bias(layer, NORTH_CANDIDATES_FOR_A_NEW_NEURON * layer.new))
    of_the_candidates = activation(reads @ candidates[:, :-1].T + candidates[:, -1])
    metric = [orthogonality_of(torch.cat([old, of_the_candidates[:, place:place + 1]], 1)) for place in range(len(candidates))]
    best = sorted(range(len(candidates)), key=metric.__getitem__, reverse=True)[:layer.new]
    return layer.with_silent_neurons(candidates[best])


# ---------------------------------------------------------------- Firefly (Wu et al., 2020)

FIREFLY_LARGEST_STEP = 0.01  # epsilon: how far a candidate may move the network; the paper gives no number
FIREFLY_SPREAD = 0.1  # of the random start of the candidates, N(0, 0.1) in the paper
FIREFLY_STEPS = 20  # gradient steps on the candidates before they are scored; the paper: "a small number"
FIREFLY_RATE = 0.01  # of Adam in those steps, for the directions; a step size moves a tenth of FIREFLY_LARGEST_STEP at a time
FIREFLY_POINTS = 3  # points of the integrated gradient, as in the paper


class FireflyCandidates:
    """All candidates of Firefly for one layer of N neurons that gets n new ones:

    - N splits: an old neuron becomes two with half of its outgoing weights each, whose incoming weights (with the bias) are the
      old ones plus and minus step x direction;
    - n new neurons with their own incoming weights (with the bias), and outgoing weights step x direction.

    *steps* has one step size for every candidate, the splits first. A step of 0 leaves the candidate out."""

    def __init__(self, layer: LayerThatGrows):
        self.layer = layer
        chosen = layer.chosen_examples()
        self.inputs, self.targets = layer.data.inputs[chosen], layer.data.targets[chosen]
        self.steps = torch.full((layer.neurons + layer.new,), FIREFLY_LARGEST_STEP, dtype=torch.float64)
        self.of_splits = FIREFLY_SPREAD * random_rows_with_bias(layer, layer.neurons)
        self.incoming_of_new = FIREFLY_SPREAD * random_rows_with_bias(layer, layer.new)
        self.outgoing_of_new = FIREFLY_SPREAD * torch.randn(len(layer.reader), layer.new, generator=layer.generator, dtype=torch.float64)

    def directions(self) -> list[torch.Tensor]:
        return [self.of_splits, self.incoming_of_new, self.outgoing_of_new]

    def network_with_all(self, steps: torch.Tensor) -> Weights:
        """The network with every candidate in it: 2 N + n neurons in the layer."""
        old, of_splits = self.layer.old_neurons_with_bias(), steps[:self.layer.neurons, None] * self.of_splits
        incoming = torch.cat([old + of_splits, old - of_splits, self.incoming_of_new])
        reader = torch.cat([self.layer.reader / 2, self.layer.reader / 2, steps[self.layer.neurons:] * self.outgoing_of_new], 1)
        return self.layer.with_this_layer(incoming[:, :-1], incoming[:, -1:], reader)

    def loss(self, steps: torch.Tensor) -> torch.Tensor:
        outputs = exp041.outputs_of_networks(self.network_with_all(steps), self.inputs, self.layer.task.activation)
        return report_022.losses(outputs, self.targets).sum()

    def keep_within_the_limits(self) -> None:
        """The limits of the paper: no step larger than FIREFLY_LARGEST_STEP, and no direction of a candidate longer than 1."""
        with torch.no_grad():
            self.steps.clamp_(-FIREFLY_LARGEST_STEP, FIREFLY_LARGEST_STEP)
            self.of_splits.div_(self.of_splits.norm(dim=1, keepdim=True).clamp_min(1.0))
            of_new = torch.cat([self.incoming_of_new, self.outgoing_of_new.T], 1).norm(dim=1).clamp_min(1.0)
            self.incoming_of_new.div_(of_new[:, None])
            self.outgoing_of_new.div_(of_new)

    def train(self) -> None:
        """Step one of the paper: a few gradient steps on the step sizes and directions of all candidates, on the examples."""
        parameters = [self.steps, *self.directions()]
        for parameter in parameters:
            parameter.requires_grad_()
        optimizer = torch.optim.Adam([{"params": [self.steps], "lr": FIREFLY_LARGEST_STEP / 10}, {"params": self.directions(), "lr": FIREFLY_RATE}])
        for _ in range(FIREFLY_STEPS):
            optimizer.zero_grad()
            self.loss(self.steps).backward()
            optimizer.step()
            self.keep_within_the_limits()
        for parameter in parameters:
            parameter.requires_grad_(False)

    def scores(self) -> torch.Tensor:
        """Step two of the paper: for every candidate the mean slope of the loss along its step size, from 0 to its trained value
        (FIREFLY_POINTS points), with all other candidates at their trained values."""
        scores = torch.zeros_like(self.steps)
        for candidate in range(len(self.steps)):
            for point in range(1, FIREFLY_POINTS + 1):
                steps = self.steps.clone()
                steps[candidate] *= (2 * point - 1) / (2 * FIREFLY_POINTS)
                slope, = torch.autograd.grad(self.loss(steps.requires_grad_()), steps)
                scores[candidate] += slope[candidate] / FIREFLY_POINTS
        return scores

    def network_with_the_best(self, scores: torch.Tensor) -> Weights:
        """The n candidates with the largest scores get the largest step against their slope; all others are left out. The second
        half of a chosen split and the chosen new neurons stand next to the old neurons."""
        neurons, chosen = self.layer.neurons, torch.zeros(len(scores), dtype=torch.bool)
        chosen[scores.abs().topk(self.layer.new).indices] = True
        steps = torch.where(chosen, torch.where(scores > 0, -FIREFLY_LARGEST_STEP, FIREFLY_LARGEST_STEP), 0.0).double()
        split, new = chosen[:neurons], chosen[neurons:]
        old, of_splits = self.layer.old_neurons_with_bias(), steps[:neurons, None] * self.of_splits
        incoming = torch.cat([old + of_splits, (old - of_splits)[split], self.incoming_of_new[new]])
        reader = torch.cat([self.layer.reader * torch.where(split, 0.5, 1.0), self.layer.reader[:, split] / 2, steps[neurons:][new] * self.outgoing_of_new[:, new]], 1)
        return self.layer.with_this_layer(incoming[:, :-1], incoming[:, -1:], reader)


def firefly(layer: LayerThatGrows) -> Weights:
    """Firefly: candidates are splits of the old neurons and new neurons with small outgoing weights. They are trained for a few
    steps on examples, and the candidates that would lower the loss the most are kept. Needs examples and runs forward and
    backward. Our short version: one batch of examples, as many new candidates as new neurons."""
    candidates = FireflyCandidates(layer)
    candidates.train()
    return candidates.network_with_the_best(candidates.scores())


WAYS = {"ours": ours, "net2net": net2net, "net2net_with_noise": net2net_with_noise, "random": random_neurons, "random_without_output": random_without_output,
        "opposite_pairs": opposite_pairs, "gradmax": gradmax}
WAYS_OF_THE_FAIR_COMPARISON = WAYS | {"copies_with_a_fixed_difference": copies_with_a_fixed_difference}  # the first look ran without it
DIFFERENCES_OF_RELATIVES, DIFFERENCES_OF_RELATIVES_WITH_OUTPUT, OUTPUT_OF_RELATIVES = (0.0, 0.1, 0.3, 1.0, 3.0, math.inf), (0.1, 0.3, 1.0), 0.1
WAYS_OF_ROUND_2 = ({"ours": ours, "random_without_output": random_without_output}  # the first two as in round 1, to see that the rounds can be compared
                   | {f"relative_{difference:g}": partial(relative, difference=difference) for difference in DIFFERENCES_OF_RELATIVES}
                   | {f"relative_{difference:g}_with_output_{OUTPUT_OF_RELATIVES:g}": partial(relative, difference=difference, share=OUTPUT_OF_RELATIVES)
                      for difference in DIFFERENCES_OF_RELATIVES_WITH_OUTPUT}
                   | {"new_directions": new_directions})
TIMES_AS_LOUD = (0.5, 2.0, 4.0)
WAYS_OF_ROUND_3 = ({"ours": ours, "random_without_output": random_without_output}
                   | {f"random_without_output_x{times:g}": partial(random_without_output_and_louder, times=times) for times in TIMES_AS_LOUD}
                   | {"half_active": half_active, "half_active_x2": partial(half_active, spread=2.0), "random_where_the_layer_listens": random_where_the_layer_listens,
                      "mirror": mirror, "mirror_0.3": partial(mirror, difference=0.3), "mix_of_the_old_ones": mix_of_the_old_ones,
                      "gradmax_then_random": gradmax_then_random})
TIMES_AS_LOUD_IN_ROUND_4, TIMES_AS_LOUD_WITHOUT_INPUT = (0.5, 0.25, 0.1, 0.03), (1.0, 0.3)
WAYS_OF_ROUND_4 = ({"ours": ours, "random_without_output": random_without_output}
                   | {f"random_without_output_x{times:g}": partial(random_without_output_and_louder, times=times) for times in TIMES_AS_LOUD_IN_ROUND_4}
                   | {"random_without_input" + ("" if times == 1 else f"_x{times:g}"): partial(random_without_input, times=times) for times in TIMES_AS_LOUD_WITHOUT_INPUT}
                   | {"gradmax": gradmax, "gradmax_then_random": gradmax_then_random})
WAYS_OF_ROUND_5 = {"ours": ours, "random_without_output": random_without_output, "random_without_input": random_without_input,
                   "random_without_input_x0.1": partial(random_without_input, times=0.1), "random_without_input_x3": partial(random_without_input, times=3.0),
                   "random_without_input_orthogonal": random_without_input_orthogonal, "both_kinds": both_kinds,
                   "both_kinds_quiet": partial(both_kinds, outgoing_times=QUIET_OUTGOING, incoming_times=QUIET_INCOMING)}
WAYS_OF_ROUND_6 = {"ours": ours, "net2net_with_noise": net2net_with_noise, "opposite_pairs": opposite_pairs, "random_without_output": random_without_output,
                   "gradmax": gradmax, "gradmax_then_random": gradmax_then_random, "random_without_input": random_without_input, "both_kinds": both_kinds}
WAYS_OF_ROUND_7 = WAYS_OF_ROUND_6 | {"gradmax_then_random_without_input": gradmax_then_random_without_input}
WAYS_OF_ROUND_8 = {"ours": ours, "random_without_output": random_without_output, "random_without_input": random_without_input, "both_kinds": both_kinds,
                   "gradmax": gradmax, "gradmax_then_random": gradmax_then_random, "gradmax_then_random_without_input": gradmax_then_random_without_input,
                   "input_0_where_there_is_room": input_0_where_there_is_room, "both_kinds_where_there_is_room": both_kinds_where_there_is_room}
WAYS_OF_ROUND_9 = {"ours": ours, "random_without_output": random_without_output,  # the first two as in round 8, to see that the rounds can be compared
                   "input_0_quiet_where_there_is_room": input_0_quiet_where_there_is_room, "both_kinds_quiet_where_there_is_room": both_kinds_quiet_where_there_is_room}
LITTLE_OUTPUTS = (0.03, 0.1, 0.3)
WAYS_OF_ROUND_10 = ({"ours": ours, "random_without_output": random_without_output}  # a little forgetting on purpose: is it worth anything?
                    | {f"random_with_output_x{times:g}": partial(random_with_a_little_output, times=times) for times in LITTLE_OUTPUTS}
                    | {"random": random_neurons, "random_without_input": random_without_input})
WAYS_THAT_GROW_SEVERAL_TIMES = ({name: WAYS_OF_THE_FAIR_COMPARISON[name] for name in ("ours", "copies_with_a_fixed_difference", "net2net_with_noise", "random_without_output",
                                                                                    "opposite_pairs", "gradmax")} | {"gradmax_then_random": gradmax_then_random})
WAYS_THAT_GROW_SEVERAL_TIMES_IN_ROUND_2 = {  # the first two as in round 1; then what the rounds 2 to 5 of the single growth found
    "ours": ours, "random_without_output": random_without_output, "relative_1": partial(relative, difference=1.0),
    "random_without_output_x0.25": partial(random_without_output_and_louder, times=0.25), "random_without_input": random_without_input, "both_kinds": both_kinds,
    "both_kinds_quiet": partial(both_kinds, outgoing_times=0.3, incoming_times=0.5)}
WAYS_WITH_A_NAME = {"ours": ours,  # as in the rounds before, to see that the rounds can be compared; then two published ways and growingnn's old way
                    "firefly": firefly, "north_select": north_select, "north_weight": north_weight,
                    "quasi_identity": quasi_identity_with_a_difference, "quasi_identity_of_main": quasi_identity_of_main}
WAYS_WITH_COPIES = ("ours", "net2net", "net2net_with_noise", "copies_with_a_fixed_difference")
NEEDS_DATA = ("gradmax", "gradmax_then_random", "gradmax_then_random_without_input", "firefly", "north_select")


# ---------------------------------------------------------------- one network

def measure_layer(network: Weights, unchanged: dict, place: int, task: report_022.Task, data: report_022.Data, seed: int) -> dict:
    """Grow one layer in every way, measure what is forgotten, and train all of them on together."""
    loss, grown, seconds = unchanged["loss"][0][0], [], {}
    for name, way in WAYS.items():
        layer = LayerThatGrows(network, place, task, data, loss, seed)
        started = time.perf_counter()
        grown.append(way(layer))
        seconds[name] = time.perf_counter() - started
    together = [torch.cat(weights) for weights in zip(*grown)]
    change = exp041.changes_of_the_answers(network, together, data, task.activation)
    history, _ = exp041.train(together, data, task, task.steps_after, exp041.SEED_OF_THE_TRAINING_AFTER + seed, exp041.MOMENTS)
    return {"layer": place + 1, "ways": list(WAYS), "seconds": seconds, "change": change, **history, "unchanged": unchanged}


def run_network(output: Path, dataset: str, depth: int, width: int, seed: int) -> str:
    name, path = f"{dataset} {depth}x{width} seed {seed}", output / "runs" / dataset / f"{depth}x{width}" / f"seed{seed}.json"
    source = exp041.network_folder(exp041.OUTPUT, dataset, depth, width, seed) / "network.pt"
    if path.is_file():
        return f"SKIP {name}"
    if not source.is_file():
        return f"MISSING {name}: Experiment 041 has not trained this network"
    report_022.wait_for_free_memory()
    report_022.ACTIVATIONS["relu"] = relu_with_slope_one_at_zero
    started, task = time.time(), exp041.TASKS[dataset]
    data, saved = exp041.data_of(dataset, seed if dataset in exp041.OTHER_DATA_FOR_EVERY_SEED else 0), torch.load(source, weights_only=False)
    cases = [{"moment": moment, **measure_layer(saved["moments"][moment]["weights"], saved["moments"][moment]["unchanged"], place, task, data, seed)}
             for moment in MOMENTS_OF_ADDING for place in range(depth)]
    path.parent.mkdir(parents=True, exist_ok=True)
    report_022.write_json(path, {"dataset": dataset, "depth": depth, "width": width, "seed": seed, "cases": cases})
    return f"DONE {name} after {time.time() - started:.0f}s"


# ---------------------------------------------------------------- the summary

def grades_of_a_case(case: dict) -> dict[str, np.ndarray]:
    """One number for every way, in % of the loss before. *learning_early*: after the first fifth of the training."""
    loss, without = np.array(case["loss"]), np.array([moment[0] for moment in case["unchanged"]["loss"]])
    learning, forgetting = 100 * (without[:, None] - loss) / without[0], 100 * np.square(case["change"]) / without[0]
    return {"learning": learning[-1], "learning_early": learning[1], "forgetting": forgetting, "net": learning[-1] - forgetting, "rise": -learning[0],
            "pays": 100.0 * (learning[-1] > 0), "seconds": np.array([case["seconds"][name] for name in case["ways"]])}


def write_summary(output: Path, status: str) -> None:
    """The mean over the seeds of every kind of growth, then over the kinds, then over the datasets, so every dataset counts the same."""
    kinds = defaultdict(list)
    for path in sorted((output / "runs").glob("*/*/seed*.json")):
        network = json.loads(path.read_text(encoding="utf-8"))
        for case in network["cases"]:
            kinds[network["dataset"], network["depth"], network["width"], case["layer"], case["moment"]].append(grades_of_a_case(case))
    if not kinds:
        return
    keys = sorted(kinds)
    means = {grade: np.array([np.mean([case[grade] for case in kinds[key]], 0) for key in keys]) for grade in kinds[keys[0]][0]}
    datasets, widths = np.array([key[0] for key in keys]), np.array([key[2] for key in keys])
    summary = {"status": status, "ways": list(WAYS), "needs_data": NEEDS_DATA, "networks": len(list((output / "runs").glob("*/*/seed*.json"))), "kinds_of_growth": len(keys), "keys": keys,
               "of_every_kind": {name: values.tolist() for name, values in means.items()}}
    for group, own in {"all": widths > 0, **{str(width): widths == width for width in sorted(set(widths.tolist()))}}.items():
        by_dataset = {name: {grade: values[own & (datasets == name)].mean(0).tolist() for grade, values in means.items()} for name in sorted(set(datasets.tolist()))}
        summary[group] = {"by_dataset": by_dataset, "mean": {grade: np.mean([one[grade] for one in by_dataset.values()], 0).tolist() for grade in means}}
    report_022.write_json(output / "summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", choices=exp041.TASKS, default=list(exp041.TASKS))
    parser.add_argument("--seeds", type=int, default=exp041.SEEDS)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--only-summary", action="store_true")
    arguments = parser.parse_args()
    output = arguments.output
    if arguments.only_summary:
        write_summary(output, "from the saved networks")
        return
    exp041.write_code_version(output)
    units = [(dataset, depth, width, seed) for seed in range(arguments.seeds) for dataset in arguments.datasets for width in exp041.WIDTHS for depth in exp041.DEPTHS]
    started = written = time.time()
    with exp041.pool_of_workers(arguments.workers, THREADS_OF_A_WORKER) as pool:
        for done, finished in enumerate(as_completed([pool.submit(run_network, output, *unit) for unit in units]), 1):
            print(finished.result(), flush=True)
            status = "complete" if done == len(units) else "running"
            report_022.write_progress(output, status, done, len(units), started)
            if time.time() - written > SECONDS_BETWEEN_SUMMARIES or done == len(units):
                write_summary(output, status)
                written = time.time()


if __name__ == "__main__":
    main()
