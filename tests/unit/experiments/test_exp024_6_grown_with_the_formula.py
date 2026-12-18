import math

import pytest
import torch

from experiments.exp024_1_neuron_difference import Data, distances_from_old_answers, losses
from experiments.exp024_2_layer_size_and_growth import Growth, changes_that_cancel_out, copies_of_every_neuron, grown_networks, mean_losses
from experiments.exp024_6_grown_with_the_formula import (
    FIXED, MADE_UP, NETWORKS, NORMS, POWERS, ROUNDS, TASKS, TASKS_OF_THE_TEST, TEST_DIFFERENCE, answers_as_a_matrix, calculated_difference,
    change_of_a_matrix, chances_of_the_classes, data_from_a_big_network, loss_that_nobody_can_avoid, mean_scores, with_zeros_for_the_new_neurons,
)

NEURONS, INPUTS, OUTPUTS, EXAMPLES = 6, 8, 4, 500


def small_network() -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    shapes = ((1, NEURONS, INPUTS), (1, NEURONS, 1), (1, OUTPUTS, NEURONS), (1, OUTPUTS, 1))
    return [torch.randn(shape, generator=generator, dtype=torch.float64) for shape in shapes]


def made_up_data(classes: bool) -> Data:
    generator = torch.Generator().manual_seed(2)
    inputs = torch.randn(EXAMPLES, INPUTS, generator=generator, dtype=torch.float64)
    targets = torch.randint(OUTPUTS, (EXAMPLES,), generator=generator) if classes else torch.randn(EXAMPLES, OUTPUTS, generator=generator, dtype=torch.float64)
    return Data(inputs, targets, inputs, targets)


def copied(factor: float) -> tuple[list[torch.Tensor], list[int], torch.Tensor]:
    network, copies = small_network(), copies_of_every_neuron(Growth(NEURONS, factor))
    return network, copies, changes_that_cancel_out(network[0][0], copies, torch.Generator().manual_seed(3))


@pytest.mark.parametrize("norm", NORMS)
def test_the_change_is_zero_for_equal_matrices_and_a_part_of_the_bigger_one_otherwise(norm):
    matrix = torch.tensor([[3.0, 0.0], [0.0, 4.0]])
    assert change_of_a_matrix(matrix, matrix, norm) == 0
    assert change_of_a_matrix(matrix, 2 * matrix, norm) == pytest.approx(1 / 2)


@pytest.mark.parametrize("factor", [1.5, 2.0, 3.0])
def test_the_weights_change_by_the_same_part_in_every_layer(factor):
    network, copies, changes = copied(factor)
    network[0] = network[0] / network[0].norm(dim=2, keepdim=True)
    exact_copies = grown_networks(network, changes, [0.0], copies)[0][0]
    new = sum(copies) - NEURONS
    assert change_of_a_matrix(with_zeros_for_the_new_neurons(network[0][0], copies), exact_copies) == pytest.approx(math.sqrt(new / (NEURONS + new)))


@pytest.mark.parametrize("classes", [False, True])
def test_the_squared_change_of_the_answers_is_the_forgetting(classes):
    (network, copies, changes), data = copied(2.0), made_up_data(classes)
    grown = grown_networks(network, changes, [0.05], copies)
    old, new = (answers_as_a_matrix(weights, data, "tanh") for weights in (network, grown))
    size = 2 if classes else old.square().mean().item()
    outputs = [(weights[2] @ torch.tanh(weights[0] @ data.inputs.T + weights[1]) + weights[3]).transpose(1, 2) for weights in (grown, network)]
    assert size * change_of_a_matrix(old, new) ** 2 == pytest.approx(distances_from_old_answers(*outputs, data.targets).item(), rel=0.02)


@pytest.mark.parametrize("activation", POWERS)
@pytest.mark.parametrize("classes, kind", [(False, "numbers"), (True, "classes")])
def test_learning_and_forgetting_are_equally_steep_at_the_calculated_difference(classes, kind, activation):
    (network, copies, changes), data = copied(1.5), made_up_data(classes)
    shares = {"numbers": 0.05, "classes": 0.004}
    found = calculated_difference(network, changes, copies, data, activation, 2.0, shares)
    assert found["strength_of_learning"] == pytest.approx(shares[kind] * 0.5 * 2.0)
    assert found["strength_of_forgetting"] * TEST_DIFFERENCE ** POWERS[activation] == pytest.approx(found["size"] * found["change"] ** 2)
    best, power = found["best_difference"], POWERS[activation]
    assert found["strength_of_learning"] / best == pytest.approx(power * found["strength_of_forgetting"] * best ** (power - 1))


def test_a_perfect_network_still_has_the_loss_that_nobody_can_avoid():
    perfect = data_from_a_big_network(0).validation_targets[None]
    assert loss_that_nobody_can_avoid("numbers_with_noise", 0) == pytest.approx(losses(perfect, TASKS["numbers_with_noise"].data(0).validation_targets).item(), rel=0.03)
    drawn = TASKS["classes_by_chance"].data(0).validation_targets
    assert loss_that_nobody_can_avoid("classes_by_chance", 0) == pytest.approx(losses(chances_of_the_classes(perfect[0]).log()[None], drawn).item(), rel=0.03)
    assert loss_that_nobody_can_avoid("certain_classes", 0) == 0 and loss_that_nobody_can_avoid("images", 0) is None


def test_the_score_compares_with_the_best_fixed_difference_and_skips_moments_without_a_gain():
    columns = len(FIXED) + 1
    nothing, learned = [1.0] * columns, [1.0] * (columns - 3) + [0.8, 0.9, 0.7]  # the last one is the calculated difference
    run = {"loss": [nothing, nothing, learned], "forgetting": [0.0] * columns}
    assert mean_scores([run, run]) == pytest.approx([0.0] * (columns - 3) + [100, 50, 150])


def test_every_task_is_trained_and_only_the_made_up_ones_know_what_can_be_learned():
    assert set(NETWORKS) == set(TASKS) and set(TASKS_OF_THE_TEST) < set(TASKS)
    assert {"numbers_with_noise", "classes_by_chance", "certain_classes", "synthetic"} < set(MADE_UP) and "language" not in MADE_UP


def test_the_final_round_has_other_networks_than_the_first_one():
    first, final = (range(one.first_network, one.first_network + max(NETWORKS.values())) for one in (ROUNDS["first"], ROUNDS["final"]))
    assert not set(first) & set(final)
    assert ROUNDS["first"].output != ROUNDS["final"].output


def test_the_loss_before_the_growth_is_that_of_exact_copies():
    (network, copies, changes), data = copied(3.0), made_up_data(classes=True)
    old, new = (mean_losses(weights, data.inputs, data.targets, "gelu")[0] for weights in (network, grown_networks(network, changes, [0.0], copies)))
    assert new == pytest.approx(old)
