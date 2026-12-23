"""Unit tests for ``growingnn.actions.utils.best_difference``."""

import copy

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from growingnn.actions.add_neurons import AddNeurons
from growingnn.actions.utils.best_difference import best_difference, best_difference_for, choose_examples_to_measure_change
from growingnn.core import config
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel
from growingnn.training.task import NEXT_TOKEN_IGNORE_INDEX, ClassificationTask, NextTokenTask

INPUTS, CLASSES, NUMBERS = torch.randn(3_000, 6), torch.randint(0, 4, (3_000,)), torch.randn(3_000, 4)
LOSS = 1.7  # what the training measured last


def _traced(activation: nn.Module) -> TracedModel:
    """The weights are big, so that the answers change enough for a difference below the largest one."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 12), activation, nn.Linear(12, 4))
    with torch.no_grad():
        for weight in model.parameters():
            weight.mul_(4)
    return TracedModel.create(model, (1, 6))


def _trained(targets: torch.Tensor) -> RunningConfig:
    """What the trainer gives the search: the test examples and the last validation loss."""
    running_config = RunningConfig(generations=1, epochs=1)
    running_config.examples_to_measure_change = choose_examples_to_measure_change(DataLoader(TensorDataset(INPUTS, targets), batch_size=500), ClassificationTask(), "cpu")
    running_config.loss_before_search = LOSS
    return running_config


def _answers_when_doubled(traced: TracedModel, difference: float, inputs: torch.Tensor) -> torch.Tensor:
    grown = copy.deepcopy(traced)
    AddNeurons(["0", 2.0, difference, 5]).execute(grown)
    with torch.no_grad():
        return grown.gm(inputs)


def test_the_formula_gives_the_difference_of_the_text_layer_of_report_022():
    """16 neurons get 16 more, the loss is 3.305, and the answers change by 0.756% in the small test."""
    assert best_difference(16, 16, 3.305, 0.00756) == pytest.approx(0.313, abs=0.001)
    assert best_difference(32, 16, 3.305, 0.00756) == pytest.approx(0.313 * 2 ** (1 / 4), abs=0.001)  # twice as many new ones


def test_the_formula_takes_the_largest_difference_when_nothing_can_be_forgotten_and_a_fixed_one_without_a_loss():
    assert best_difference(16, 16, 3.305, 0.0) == config.ADD_NEURONS_LARGEST_DIFFERENCE
    assert best_difference(16, 16, float("nan"), 0.00756) == config.ADD_NEURONS_DIFFERENCE_WITHOUT_DATA


def test_without_the_loss_or_the_examples_of_a_training_the_difference_is_fixed():
    traced, trained = _traced(nn.Tanh()), _trained(CLASSES)
    group = traced.layer_output_group("0")
    without_loss = _trained(CLASSES)
    without_loss.loss_before_search = None

    for running_config in (None, RunningConfig(generations=1, epochs=1), without_loss):
        assert best_difference_for(traced.gm, group, 24, 5, running_config) == config.ADD_NEURONS_DIFFERENCE_WITHOUT_DATA
    assert best_difference_for(traced.gm, group, 24, 5, trained) != config.ADD_NEURONS_DIFFERENCE_WITHOUT_DATA


@pytest.mark.parametrize("targets", [CLASSES, NUMBERS])
@pytest.mark.parametrize("activation", [nn.Tanh(), nn.ReLU()])
def test_the_difference_is_the_one_of_report_022(activation, targets):
    """
    d = (n loss / (600 N Change^2))^(1/4), with the loss of the training and the Change of the answers in percent, in
    the Frobenius norm. For classes the matrices hold the roots of the probabilities.
    """
    # Arrange
    traced, measured = _traced(activation), config.ADD_NEURONS_TEST_ANSWERS
    old, new = (_answers_when_doubled(traced, difference, INPUTS[:measured]) for difference in (0.0, 0.1))
    if not targets.is_floating_point():
        old, new = old.softmax(1).sqrt(), new.softmax(1).sqrt()
    change = 100 * (old - new).norm() / max(old.norm(), new.norm())

    # Act
    difference = best_difference_for(traced.gm, traced.layer_output_group("0"), 24, 5, _trained(targets))

    # Assert
    assert difference == pytest.approx(float((12 * LOSS / (600 * 12 * change**2)) ** (1 / 4)), rel=1e-3)


def test_another_size_of_the_small_test_gives_almost_the_same_difference(monkeypatch):
    traced, trained = _traced(nn.Tanh()), _trained(CLASSES)
    group = traced.layer_output_group("0")
    with_a_tenth = best_difference_for(traced.gm, group, 24, 5, trained)

    monkeypatch.setattr(config, "ADD_NEURONS_TEST_DIFFERENCE", 0.05)

    assert best_difference_for(traced.gm, group, 24, 5, trained) == pytest.approx(with_a_tenth, rel=0.1)


def test_more_new_neurons_need_a_bigger_difference():
    traced, trained = _traced(nn.Tanh()), _trained(CLASSES)
    group = traced.layer_output_group("0")

    doubled, tripled = (sum(best_difference_for(traced.gm, group, size, seed, trained) for seed in range(8)) for size in (24, 36))

    assert doubled < tripled


def test_measuring_leaves_the_network_as_it_is():
    traced, trained = _traced(nn.Tanh()), _trained(CLASSES)
    traced.gm.train()
    group, before = traced.layer_output_group("0"), copy.deepcopy(traced.gm.state_dict())

    best_difference_for(traced.gm, group, 24, 0, trained)

    assert group.size == 12 and traced.gm.training
    assert all(torch.equal(value, traced.gm.state_dict()[name]) for name, value in before.items())


def test_a_network_that_forgets_nothing_gets_the_largest_difference():
    """Without an activation the opposite changes of two copies cancel out completely."""
    traced = _traced(nn.Identity())

    difference = best_difference_for(traced.gm, traced.layer_output_group("0"), 24, 0, _trained(CLASSES))

    assert difference == config.ADD_NEURONS_LARGEST_DIFFERENCE


def test_the_small_test_keeps_the_first_examples_of_the_first_batch():
    inputs, targets = _trained(CLASSES).examples_to_measure_change

    assert len(inputs) == config.ADD_NEURONS_TEST_ANSWERS == 100
    assert torch.equal(inputs, INPUTS[:100]) and torch.equal(targets, CLASSES[:100])


def test_a_text_has_many_answers_so_fewer_texts_are_kept():
    tokens, targets = torch.randint(0, 9, (64, 10)), torch.randint(0, 9, (64, 10))
    targets[:, 8:] = NEXT_TOKEN_IGNORE_INDEX  # 8 answers in every text

    inputs, kept_targets = choose_examples_to_measure_change([(tokens, targets)], NextTokenTask(), "cpu")

    assert len(inputs) == len(kept_targets) == 13  # 13 texts have 104 answers, 12 only 96


def test_padded_positions_of_a_text_are_no_answers():
    """Two texts that differ only in what stands behind their end give the same difference."""
    torch.manual_seed(0)
    traced = TracedModel.create(nn.Sequential(nn.Embedding(9, 6), nn.Linear(6, 12), nn.GELU(), nn.Linear(12, 9)), (1, 10), torch.long)
    tokens, targets = torch.randint(0, 9, (64, 10)), torch.randint(0, 9, (64, 10))
    targets[:, 7:] = NEXT_TOKEN_IGNORE_INDEX
    other_padding = tokens.clone()
    other_padding[:, 7:] = 0
    group = traced.layer_output_group("1")

    differences = []
    for inputs in (tokens, other_padding):
        running_config = RunningConfig(generations=1, epochs=1, task=NextTokenTask())
        running_config.examples_to_measure_change = choose_examples_to_measure_change([(inputs, targets)], NextTokenTask(), "cpu")
        running_config.loss_before_search = LOSS
        differences.append(best_difference_for(traced.gm, group, 24, 0, running_config))

    assert differences[0] == pytest.approx(differences[1])
