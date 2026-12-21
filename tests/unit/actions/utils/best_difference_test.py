"""Unit tests for ``growingnn.actions.utils.best_difference``."""

import copy

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from growingnn.actions.add_neurons import AddNeurons
from growingnn.actions.utils.best_difference import BestDifferenceCalculator
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.training.task import NEXT_TOKEN_IGNORE_INDEX, ClassificationTask, NextTokenTask

INPUTS, CLASSES, NUMBERS = torch.randn(3_000, 6), torch.randint(0, 4, (3_000,)), torch.randn(3_000, 4)


def _traced(activation: nn.Module) -> TracedModel:
    """The weights are big, so that the answers change enough for a difference below the largest one."""
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(6, 12), activation, nn.Linear(12, 4))
    with torch.no_grad():
        for weight in model.parameters():
            weight.mul_(4)
    return TracedModel.create(model, (1, 6))


def _calculator(targets: torch.Tensor) -> BestDifferenceCalculator:
    return BestDifferenceCalculator.from_validation_data(DataLoader(TensorDataset(INPUTS, targets), batch_size=500), ClassificationTask(), "cpu")


def _answers_when_doubled(traced: TracedModel, difference: float, inputs: torch.Tensor) -> torch.Tensor:
    grown = copy.deepcopy(traced)
    AddNeurons(["0", 2.0, difference, 5]).execute(grown)
    with torch.no_grad():
        return grown.gm(inputs)


@pytest.mark.parametrize("targets", [CLASSES, NUMBERS])
@pytest.mark.parametrize("activation", [nn.Tanh(), nn.ReLU()])
def test_the_difference_is_the_one_of_report_021(activation, targets):
    """
    d = (n loss / (600 N Change^2))^(1/4), with the Change of the answers in percent, in the Frobenius norm. For classes the
    matrices hold the roots of the probabilities.
    """
    # Arrange
    traced, measured = _traced(activation), config.ADD_NEURONS_TEST_ANSWERS
    old, new = (_answers_when_doubled(traced, difference, INPUTS[:measured]) for difference in (0.0, 0.1))
    if targets.is_floating_point():
        loss = nn.functional.mse_loss(old, targets[:measured])
    else:
        loss = nn.functional.cross_entropy(old, targets[:measured])
        old, new = old.softmax(1).sqrt(), new.softmax(1).sqrt()
    change = 100 * (old - new).norm() / max(old.norm(), new.norm())

    # Act
    difference = _calculator(targets).best_difference(traced.gm, traced.layer_output_group("0"), 24, seed=5)

    # Assert
    assert difference == pytest.approx(float((12 * loss / (600 * 12 * change**2)) ** (1 / 4)), rel=1e-3)


def test_another_size_of_the_small_test_gives_almost_the_same_difference(monkeypatch):
    traced, calculator = _traced(nn.Tanh()), _calculator(CLASSES)
    group = traced.layer_output_group("0")
    with_a_tenth = calculator.best_difference(traced.gm, group, 24, seed=5)

    monkeypatch.setattr(config, "ADD_NEURONS_TEST_DIFFERENCE", 0.05)

    assert calculator.best_difference(traced.gm, group, 24, seed=5) == pytest.approx(with_a_tenth, rel=0.1)


def test_more_new_neurons_need_a_bigger_difference():
    traced, calculator = _traced(nn.Tanh()), _calculator(CLASSES)
    group = traced.layer_output_group("0")

    doubled, tripled = (sum(calculator.best_difference(traced.gm, group, size, seed) for seed in range(8)) for size in (24, 36))

    assert doubled < tripled


def test_measuring_leaves_the_network_as_it_is():
    traced, calculator = _traced(nn.Tanh()), _calculator(CLASSES)
    traced.gm.train()
    group, before = traced.layer_output_group("0"), copy.deepcopy(traced.gm.state_dict())

    calculator.best_difference(traced.gm, group, 24, seed=0)

    assert group.size == 12 and traced.gm.training
    assert all(torch.equal(value, traced.gm.state_dict()[name]) for name, value in before.items())


def test_a_network_that_forgets_nothing_gets_the_largest_difference():
    """Without an activation the opposite changes of two copies cancel out completely."""
    traced = _traced(nn.Identity())

    difference = _calculator(CLASSES).best_difference(traced.gm, traced.layer_output_group("0"), 24, seed=0)

    assert difference == config.ADD_NEURONS_LARGEST_DIFFERENCE


def test_only_as_many_batches_are_kept_as_the_test_needs(monkeypatch):
    monkeypatch.setattr(config, "ADD_NEURONS_TEST_ANSWERS", 700)

    assert len(_calculator(CLASSES).batches) == 2


def test_padded_positions_of_a_text_are_no_answers():
    """Two texts that differ only in what stands behind their end give the same difference."""
    torch.manual_seed(0)
    traced = TracedModel.create(nn.Sequential(nn.Embedding(9, 6), nn.Linear(6, 12), nn.GELU(), nn.Linear(12, 9)), (1, 10), torch.long)
    tokens, targets = torch.randint(0, 9, (64, 10)), torch.randint(0, 9, (64, 10))
    targets[:, 7:] = NEXT_TOKEN_IGNORE_INDEX
    other_padding = tokens.clone()
    other_padding[:, 7:] = 0
    group = traced.layer_output_group("1")

    differences = [BestDifferenceCalculator.from_validation_data([(inputs, targets)], NextTokenTask(), "cpu").best_difference(traced.gm, group, 24, seed=0)
                   for inputs in (tokens, other_padding)]

    assert differences[0] == pytest.approx(differences[1])
