"""Experiment 024.1: how a layer grows, what is measured, the formulas, and how a run is saved."""

import json
import math
import sys
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

import experiments.exp024_1_difference_of_copied_neurons as experiment
from experiments.exp024_1_difference_of_copied_neurons import Data, Growth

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
    network, copies = small_network(), experiment.copies_of_every_neuron(Growth(NEURONS, factor))
    return network, copies, experiment.changes_that_cancel_out(network[0][0], copies, torch.Generator().manual_seed(3))


# ---------------------------------------------------------------- how a layer grows

@pytest.mark.parametrize("growth, copies", [
    (Growth(4, 2.0), [2, 2, 2, 2]), (Growth(4, 1.5), [2, 2, 1, 1]), (Growth(4, 2.5), [3, 3, 2, 2]), (Growth(2, 5.0), [5, 5])])
def test_a_layer_grows_to_the_right_number_of_neurons(growth, copies):
    assert experiment.copies_of_every_neuron(growth) == copies


def test_changes_are_as_long_as_the_neuron_equally_far_from_each_other_and_cancel_out():
    layer = small_network()[0][0]
    changes = experiment.changes_that_cancel_out(layer[:3], [4, 2, 1], torch.Generator().manual_seed(0))
    of_first, of_second, of_third = changes[:4], changes[4:6], changes[6:]
    for neuron, of_neuron in ((layer[0], of_first), (layer[1], of_second)):
        torch.testing.assert_close(of_neuron.norm(dim=1), neuron.norm().expand(len(of_neuron)))
        torch.testing.assert_close(of_neuron.sum(0), torch.zeros_like(neuron), atol=1e-12, rtol=0)
    distances = torch.pdist(of_first)
    torch.testing.assert_close(distances, distances[0].expand_as(distances))
    assert torch.equal(of_third, torch.zeros_like(of_third))


@pytest.mark.parametrize("factor", [1.5, 2.0, 3.0])
@pytest.mark.parametrize("classes", [False, True])
def test_exact_copies_forget_nothing_and_a_bigger_difference_forgets_more(classes, factor):
    (network, copies, changes), data = copied(factor), made_up_data(classes)
    change, rise = experiment.forgetting(network, changes, copies, [0.0, 0.1, 0.5], data, "gelu")
    assert change[0] < 1e-12 < change[1] < change[2]
    assert abs(rise[0]) < 1e-12 < rise[1] < rise[2]


def test_exact_copies_stay_exact_copies_and_different_ones_do_not():
    network, copies, changes = copied(2.0)
    grown = experiment.grown_networks(network, changes, [0.0, 0.1], copies)
    trained, history = experiment.train(grown, made_up_data(classes=False), experiment.MADE_UP, steps=20, batch_seed=0, moments=5)
    first, second = trained[0][:, ::2], trained[0][:, 1::2]
    assert history["steps"] == [0, 4, 8, 12, 16, 20]
    torch.testing.assert_close(first[0], second[0], atol=1e-13, rtol=0)
    assert (first[1] - second[1]).abs().max() > 1e-3


def test_a_token_picks_its_column_of_the_layer():
    task = experiment.FOUR_TASKS["language"]
    weights, tokens = experiment.new_network(task, neurons=3, seed=0), torch.tensor([[5, 1024], [1023, 2047], [0, 1500]])
    one_hot = torch.zeros(len(tokens), task.inputs, dtype=torch.float64).scatter_(1, tokens, 1.0)
    torch.testing.assert_close(experiment.network_outputs(weights, tokens, "gelu"), experiment.network_outputs(weights, one_hot, "gelu"))


# ---------------------------------------------------------------- the Change of a matrix

@pytest.mark.parametrize("norm", experiment.NORMS)
def test_the_change_is_zero_for_equal_matrices_and_a_part_of_the_bigger_one_otherwise(norm):
    matrix = torch.tensor([[3.0, 0.0], [0.0, 4.0]])
    assert experiment.change_of_a_matrix(matrix, matrix, norm) == 0
    assert experiment.change_of_a_matrix(matrix, 2 * matrix, norm) == pytest.approx(1 / 2)


@pytest.mark.parametrize("factor", [1.5, 2.0, 3.0])
def test_the_weights_change_by_the_same_part_in_every_layer(factor):
    network, copies, changes = copied(factor)
    network[0] = network[0] / network[0].norm(dim=2, keepdim=True)
    exact_copies = experiment.grown_networks(network, changes, [0.0], copies)[0][0]
    new = sum(copies) - NEURONS
    change = experiment.change_of_a_matrix(experiment.with_zeros_for_the_new_neurons(network[0][0], copies), exact_copies)
    assert change == pytest.approx(math.sqrt(new / (NEURONS + new)))


@pytest.mark.parametrize("classes", [False, True])
def test_the_squared_change_of_the_answers_is_the_rise_of_the_loss(classes):
    (network, copies, changes), data = copied(2.0), made_up_data(classes)
    (change,), (rise,) = experiment.forgetting(network, changes, copies, [0.05], data, "tanh")
    assert experiment.size_of_the_answers(network, data, "tanh") * change**2 == pytest.approx(rise, rel=0.02)


def test_the_rise_of_the_loss_for_classes_is_the_divergence_of_the_probabilities():
    (network, copies, changes), data = copied(2.0), made_up_data(classes=True)
    old, new = (experiment.network_outputs(weights, data.inputs, "tanh")[0] for weights in (network, experiment.grown_networks(network, changes, [0.3], copies)))
    divergence = F.kl_div(new.log_softmax(1), old.log_softmax(1), reduction="batchmean", log_target=True)
    assert experiment.forgetting(network, changes, copies, [0.3], data, "tanh")[1][0] == pytest.approx(divergence.item())


# ---------------------------------------------------------------- the formulas and the score

def test_learning_and_forgetting_are_equally_steep_at_the_difference_of_our_formula():
    growth, loss, change = 0.5, 2.0, 0.003
    best = experiment.our_formula(growth, loss, change)
    strength_of_learning, strength_of_forgetting = growth * loss / experiment.LEARNING_CONSTANT, (100 * change) ** 2
    assert strength_of_forgetting * experiment.TEST_DIFFERENCE**4 == pytest.approx(change**2)  # the function goes through the small test
    assert strength_of_learning / best == pytest.approx(4 * strength_of_forgetting * best**3)


@pytest.mark.parametrize("activation, power", experiment.POWERS_OF_THE_LONGER_FORMULA.items())
@pytest.mark.parametrize("kind, share", experiment.SHARES_OF_THE_LONGER_FORMULA.items())
def test_learning_and_forgetting_are_equally_steep_at_the_difference_of_the_longer_formula(kind, share, activation, power):
    growth, loss, change, size = 0.5, 2.0, 0.003, 1.7
    best = experiment.longer_formula(growth, loss, change, size, activation, kind)
    strength_of_forgetting = size * change**2 / experiment.TEST_DIFFERENCE**power
    assert share * growth * loss / best == pytest.approx(power * strength_of_forgetting * best ** (power - 1))


def test_the_score_compares_with_the_best_fixed_difference_and_skips_moments_without_a_gain():
    nothing, learned = [1.0] * 5, [1.0, 0.8, 0.9, 0.7, 0.7]  # the last two differences are calculated ones
    network = {"loss": [nothing, nothing, learned], "changes": [0.0, 0.0, 0.0, 0.0, 0.1]}
    assert experiment.mean_scores([network, network], fixed=3) == pytest.approx([0, 100, 50, 150, 145])


# ---------------------------------------------------------------- the parts and a small run

def test_every_layer_of_the_report_is_there_once():
    layers = experiment.PARTS["layers"]
    assert len(layers.growths) * len(layers.tasks) == 140
    assert not set(experiment.PARTS["new_sizes"].growths) & set(layers.growths)
    for part in experiment.PARTS.values():
        assert len(set(part.growths)) == len(part.growths) and part.differences[0] == 0
        assert all(sum(experiment.copies_of_every_neuron(growth)) == growth.neurons * growth.factor for growth in part.growths)
        assert all(task.steps_after % part.moments == 0 for task in part.tasks.values())


def test_the_test_of_the_formula_has_its_own_networks():
    numbers = {name: set(range(part.first_network, part.first_network + max(part.networks))) for name, part in experiment.PARTS.items()}
    assert not any(numbers["formula"] & numbers[name] for name in numbers if name != "formula")


@pytest.fixture
def small_run(tmp_path, monkeypatch):
    """Two networks of three layers of the made-up task, with four differences and a short training."""
    part = replace(experiment.PARTS["formula"], tasks={"synthetic": replace(experiment.MADE_UP, steps=30, steps_after=10)}, networks=(2, 0, 0),
                   growths=[Growth(4, 2.0), Growth(8, 1.5), Growth(8, 2.0)], differences=[0.0, 0.01, 0.1, 0.5], random_changes=2)
    monkeypatch.setitem(experiment.PARTS, "formula", part)
    monkeypatch.setattr(experiment, "wait_for_free_memory", lambda: None)
    return tmp_path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_network_grows_with_the_fixed_and_the_calculated_differences_and_is_not_trained_again(small_run, capsys):
    experiment.run_unit(small_run, "formula", "synthetic", 8, 900)
    saved = read(experiment.unit_path(small_run, "synthetic", Growth(8, 1.5), 900))
    assert saved["differences"][:4] == [0.0, 0.01, 0.1, 0.5] and len(saved["differences"]) == 6
    assert saved["differences"][-1] == pytest.approx(experiment.our_formula(0.5, saved["loss_before"], saved["calculation"]["change"]))
    assert saved["changes_of_the_trained_copies"][2] == pytest.approx(saved["calculation"]["change"])
    assert len(saved["loss"]) == 6 and all(len(row) == 6 for row in (*saved["loss"], saved["changes"], saved["forgetting"]))
    assert capsys.readouterr().out.count("DONE") == 2

    experiment.run_unit(small_run, "formula", "synthetic", 8, 900)
    assert "DONE" not in capsys.readouterr().out


def test_the_summary_shows_the_layers_that_are_finished_so_far(small_run, monkeypatch):
    experiment.run_unit(small_run, "formula", "synthetic", 4, 900)
    monkeypatch.setattr(sys, "argv", ["experiment", "--part", "formula", "--output", str(small_run), "--only-summary"])
    experiment.main()
    summary = read(small_run / "summary.json")
    assert set(summary["layers"]) == {"synthetic/4x2"} and summary["total"] == 4  # two networks of 4 and two of 8 neurons
    assert list(summary["mean_scores"]) == ["0.0", "0.01", "0.1", "0.5", "longer formula", "our formula"]
