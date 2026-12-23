"""Unit tests for the efficiency-based simulation scores."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch.nn as nn

from growingnn.simulation.score_functions.score_efficiency import score_count_weights


def _network_with_parameters(count: int) -> nn.Module:
    """A linear layer without bias with exactly *count* parameters."""
    return nn.Sequential(nn.Linear(count, 1, bias=False))


def _config_with_parameters_before(count: int | None) -> SimpleNamespace:
    return SimpleNamespace(parameters_before_search=count)


@pytest.mark.parametrize(
    ("parameters_after", "expected"),
    [(1_000, 1.0), (2_000, 0.5), (4_000, 1 / 3), (8_000, 0.25)],
)
def test_the_parameter_score_is_one_over_one_plus_the_log2_of_the_size_ratio(parameters_after, expected):
    score = score_count_weights(_network_with_parameters(parameters_after), _config_with_parameters_before(1_000))

    assert score == pytest.approx(expected)


def test_the_parameter_score_is_the_same_at_every_size_of_the_network():
    small = score_count_weights(_network_with_parameters(2_000), _config_with_parameters_before(1_000))
    large = score_count_weights(_network_with_parameters(200_000), _config_with_parameters_before(100_000))

    assert small == pytest.approx(large) == pytest.approx(0.5)


def test_a_candidate_with_fewer_parameters_scores_as_one_of_the_same_size():
    score = score_count_weights(_network_with_parameters(500), _config_with_parameters_before(1_000))

    assert score == 1.0


def test_the_parameter_score_needs_the_parameters_before_the_search():
    with pytest.raises(ValueError, match="parameters_before_search"):
        score_count_weights(_network_with_parameters(10), _config_with_parameters_before(None))
