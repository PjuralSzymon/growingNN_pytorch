"""The calculation of D through all layers (report 045). Random inputs are used only here, to check what is calculated."""

import math

import pytest
import torch

from experiments import exp041_change_through_all_layers as through
from experiments import exp041_formulas_from_the_weights as formulas

EXAMPLES = 40_000
DRAWS = 40


def network(widths: list[int], seed: int) -> formulas.Layers:
    generator = torch.Generator().manual_seed(seed)
    return [(torch.randn(after, before, generator=generator, dtype=torch.float64) / math.sqrt(before), 0.3 * torch.randn(after, generator=generator, dtype=torch.float64))
            for before, after in zip(widths, widths[1:])]


def outputs_from(layers: formulas.Layers, values: torch.Tensor, activation: str) -> torch.Tensor:
    """What the layers make of *values*, one column for every example."""
    for index, (weight, bias) in enumerate(layers):
        values = weight @ values + bias[:, None]
        if index < len(layers) - 1:
            values = formulas.ACTIVATIONS[activation](values)
    return values


def measured_change(layers: formulas.Layers, place: int, activation: str) -> float:
    """D of a doubled layer, measured: two copies with opposite random changes on random inputs, the mean of many changes."""
    generator, found = torch.Generator().manual_seed(1), []
    inputs = torch.randn(layers[0][0].shape[1], EXAMPLES, generator=generator, dtype=torch.float64)
    function = formulas.ACTIVATIONS[activation]
    comes_in = function(outputs_from(layers[:place], inputs, activation)) if place else inputs
    weight, bias = layers[place]
    now = outputs_from(layers[place + 1:], function(weight @ comes_in + bias[:, None]), activation)
    for _ in range(DRAWS):
        change = torch.randn(weight.shape, generator=generator, dtype=torch.float64)
        change *= formulas.TEST_DIFFERENCE * weight.norm(dim=1, keepdim=True) / change.norm(dim=1, keepdim=True)
        both = (function((weight + change) @ comes_in + bias[:, None]) + function((weight - change) @ comes_in + bias[:, None])) / 2
        moved = outputs_from(layers[place + 1:], both, activation) - now
        found.append((moved - moved.mean(0)).square().mean())
    return formulas.PERCENT_SQUARED * float(torch.stack(found).mean())


@pytest.mark.parametrize("activation", ["tanh", "relu", "gelu"])
def test_with_one_hidden_layer_it_is_the_change_of_report_026(activation):
    layers = network([12, 8, 5], seed=0)
    before = formulas.letters_of_a_layer(layers, 0, activation, 8, tokens=False)["D_all"]
    assert through.change_through_all_layers(layers, 0, activation, 8, tokens=False) == pytest.approx(before, rel=1e-6)


@pytest.mark.parametrize("activation", ["tanh", "relu", "gelu"])
@pytest.mark.parametrize("place", [0, 1, 3])
def test_it_is_close_to_a_run_on_random_inputs(activation, place):
    layers = network([32, 24, 24, 24, 24, 6], seed=3)
    calculated = through.change_through_all_layers(layers, place, activation, 24, tokens=False)
    assert calculated == pytest.approx(measured_change(layers, place, activation), rel=0.5)


def test_with_one_output_nothing_is_taken_away_and_the_formula_has_a_value():
    change = through.change_through_all_layers(network([6, 4, 1], seed=0), 0, "tanh", 4, tokens=False)
    assert change > 0
    assert through.strength_of_forgetting(change, 1.0, 1.0) > 0


def test_the_size_of_the_last_weights_and_the_rank_of_the_readers_come_from_the_weights():
    layers = network([6, 4, 3], seed=0)
    assert through.size_of_the_last_weights(layers) == pytest.approx(float(layers[-1][0].square().sum()) / 3)
    assert 0 < through.rank_of_the_readers(layers, 0) <= 1
    reader_of_rank_one = [layers[0], (torch.ones(3, 4, dtype=torch.float64), layers[1][1])]
    assert through.rank_of_the_readers(reader_of_rank_one, 0) == pytest.approx(0, abs=1e-6)


def test_the_best_difference_is_where_learning_minus_forgetting_is_largest():
    learning, forgetting = through.strength_of_learning(16, 16, 1.6), through.strength_of_forgetting(5.0, 2.0, 0.8)
    best = through.best_difference(learning, forgetting)
    gains = [learning * math.log(d) - forgetting * d**4 for d in (0.97 * best, best, 1.03 * best)]
    assert max(gains) == gains[1]
    assert best == pytest.approx((16 * 1.6 * 2.0 / (150 * 32 * 5.0 * 0.8)) ** 0.25)


def test_the_best_difference_of_a_layer_puts_the_three_steps_together():
    layers = network([12, 8, 8, 5], seed=2)
    change = through.change_through_all_layers(layers, 1, "relu", 8, tokens=False)
    expected = through.best_difference(through.strength_of_learning(8, 8, 1.2),
                                       through.strength_of_forgetting(change, through.size_of_the_last_weights(layers), through.rank_of_the_readers(layers, 1)))
    assert through.best_difference_of_a_layer(layers, 1, "relu", 8, 1.2, tokens=False) == pytest.approx(expected)


def test_without_forgetting_the_best_difference_is_the_largest_one():
    assert through.best_difference(0.1, 0.0) == formulas.LARGEST_DIFFERENCE
