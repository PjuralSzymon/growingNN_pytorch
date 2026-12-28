"""The ways to add neurons of Experiment 046."""

from dataclasses import replace

import pytest
import torch

from experiments import exp024_1_difference_of_copied_neurons as report_022
from experiments import exp041_formula_sets_for_new_neurons as exp041
from experiments import exp046_ways_to_add_neurons as exp046

NOTHING_CHANGES = ("net2net", "random_without_output", "opposite_pairs", "gradmax")


@pytest.fixture(autouse=True)
def relu_as_in_the_experiment(monkeypatch):
    monkeypatch.setitem(report_022.ACTIVATIONS, "relu", exp046.relu_with_slope_one_at_zero)


def growing_layer(place: int, activation: str = "relu") -> exp046.LayerThatGrows:
    task = replace(exp041.TASKS["mnist"], inputs=12, outputs=5, activation=activation)
    generator = torch.Generator().manual_seed(0)
    inputs, targets = torch.randn(700, 12, generator=generator), torch.randint(5, (700,), generator=generator)
    data = report_022.Data(inputs, targets, inputs[:100], targets[:100])
    return exp046.LayerThatGrows(exp041.new_network(task, 2, 6, 1), place, task, data, 1.5, 0)


def answers(weights: exp041.Weights, layer: exp046.LayerThatGrows) -> torch.Tensor:
    return exp041.outputs_of_networks(weights, layer.data.inputs.double(), layer.task.activation)


@pytest.mark.parametrize("place", [0, 1])
@pytest.mark.parametrize("name", exp046.WAYS)
def test_the_layer_has_twice_as_many_neurons_and_only_some_ways_change_the_answers(name, place):
    layer = growing_layer(place)
    grown = exp046.WAYS[name](layer)
    assert grown[2 * place].shape[1] == 12 and grown[2 * place + 2].shape[2] == 12
    same = torch.allclose(answers(grown, layer), answers(layer.network, layer))
    assert same == (name in NOTHING_CHANGES)


@pytest.mark.parametrize("activation", ["relu", "tanh", "gelu"])
def test_gradmax_gives_a_larger_gradient_than_other_directions_of_the_same_size(activation):
    layer = growing_layer(1, activation)
    layer.data = report_022.Data(layer.data.inputs[:1].repeat(8, 1), layer.data.targets[:1].repeat(8), layer.data.validation_inputs, layer.data.validation_targets)
    best = exp046.gradmax(layer)
    other = [weight.clone() for weight in best]
    new = slice(layer.neurons, None)
    turned = torch.linalg.qr(torch.randn(5, 5, generator=torch.Generator().manual_seed(3), dtype=torch.float64)).Q
    other[4][:, :, new] = turned @ best[4][:, :, new][:, :, torch.randperm(6, generator=torch.Generator().manual_seed(4))]
    sizes = []
    for weights in (best, other):
        weights = [weight.requires_grad_() for weight in weights]
        loss = report_022.losses(exp041.outputs_of_networks(weights, layer.data.inputs.double(), activation), layer.data.targets).sum()
        sizes.append(float(torch.autograd.grad(loss, weights[2])[0][:, new].norm()))
    assert sizes[0] >= sizes[1] * (1 - 1e-9) and sizes[0] > 0
