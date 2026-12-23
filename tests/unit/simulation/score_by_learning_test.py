"""Unit tests for learning-based simulation scores."""

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from growingnn.core.config import RunningConfig
from growingnn.simulation.score_functions.score_by_learning import (
    AccuracyMetric,
    accuracy_difference_on_a_straight_line,
    accuracy_difference_smoothed_by_logarithm,
    parse_accuracy_metric,
    score_acc,
    score_accuracy_difference,
    score_accuracy_difference_log,
    score_loss,
)
from growingnn.simulation.score_functions.simulation_score import SimulationScore


def _running_config(accuracy_metric: AccuracyMetric | str = AccuracyMetric.VAL_ACC) -> RunningConfig:
    x = torch.randn(16, 4)
    y = torch.randint(0, 2, (16,))
    train = DataLoader(TensorDataset(x[:12], y[:12]), batch_size=4)
    val = DataLoader(TensorDataset(x[12:], y[12:]), batch_size=4)
    cfg = RunningConfig(generations=1, epochs=1)
    cfg.set_simulation_loaders(train, val)
    cfg.simulation_score = SimulationScore(accuracy_metric=accuracy_metric)
    return cfg


def test_parse_accuracy_metric_accepts_aliases():
    """
    parse_accuracy_metric should normalize common train/val aliases.
    """
    # Arrange / Act / Assert
    assert parse_accuracy_metric("val_acc") is AccuracyMetric.VAL_ACC
    assert parse_accuracy_metric("train") is AccuracyMetric.TRAIN_ACC
    assert parse_accuracy_metric(None) is AccuracyMetric.VAL_ACC


def test_parse_accuracy_metric_rejects_unknown_value():
    """
    parse_accuracy_metric should raise ValueError for unsupported metric names.
    """
    # Arrange / Act / Assert
    with pytest.raises(ValueError, match="Unknown accuracy metric"):
        parse_accuracy_metric("f1")


def test_score_acc_uses_validation_accuracy_by_default():
    """
    score_acc should return the last val_acc when SimulationScore uses val_acc.
    """
    # Arrange
    cfg = _running_config(AccuracyMetric.VAL_ACC)
    model = nn.Linear(2, 1)

    # Act
    with patch(
        "growingnn.simulation.score_functions.score_by_learning.run_simulation_scoring_gradient_descent",
        return_value=(None, {"val_acc": [0.2, 0.55], "train_acc": [0.9]}),
    ):
        result = score_acc(model, cfg)

    # Assert
    assert result == 0.55


def test_score_acc_uses_training_accuracy_when_configured():
    """
    score_acc should return the last train_acc when SimulationScore uses train_acc.
    """
    # Arrange
    cfg = _running_config(AccuracyMetric.TRAIN_ACC)
    model = nn.Linear(2, 1)

    # Act
    with patch(
        "growingnn.simulation.score_functions.score_by_learning.run_simulation_scoring_gradient_descent",
        return_value=(None, {"val_acc": [0.55], "train_acc": [0.2, 0.81]}),
    ):
        result = score_acc(model, cfg)

    # Assert
    assert result == 0.81


def test_score_loss_prefers_lower_validation_loss():
    """
    score_loss should return a higher score for lower val_loss (min(1 / (max(loss, 1e-8) + 1), 1)).
    """

    # Arrange
    cfg = _running_config()
    model = nn.Linear(2, 1)

    # Act
    with patch(
        "growingnn.simulation.score_functions.score_by_learning.run_simulation_scoring_gradient_descent",
        side_effect=[(None, {"val_loss": [0.1]}), (None, {"val_loss": [0.9]})],
    ):
        low_loss_score = score_loss(model, cfg)
        high_loss_score = score_loss(model, cfg)

    # Assert
    assert low_loss_score > high_loss_score
    assert low_loss_score == 1.0 / (0.1 + 1)
    assert high_loss_score == 1.0 / (0.9 + 1)


def test_score_loss_uses_training_loss_when_configured():
    """
    score_loss should grade from train_loss when accuracy_metric is train_acc.
    """
    # Arrange
    cfg = _running_config(AccuracyMetric.TRAIN_ACC)
    model = nn.Linear(2, 1)

    # Act
    with patch(
        "growingnn.simulation.score_functions.score_by_learning.run_simulation_scoring_gradient_descent",
        return_value=(None, {"train_loss": [0.25], "val_loss": [9.0]}),
    ):
        result = score_loss(model, cfg)

    # Assert
    assert result == 1.0 / (0.25 + 1)


def test_score_loss_reward_stays_in_open_interval_zero_one():
    """
    score_loss should map non-negative losses into (0, 1] without saturating below loss 1.
    """

    # Arrange
    cfg = _running_config()
    model = nn.Linear(2, 1)

    # Act
    with patch(
        "growingnn.simulation.score_functions.score_by_learning.run_simulation_scoring_gradient_descent",
        side_effect=[(None, {"val_loss": [0.01]}), (None, {"val_loss": [0.99]})],
    ):
        very_low = score_loss(model, cfg)
        moderate = score_loss(model, cfg)

    # Assert
    assert 0.0 < very_low <= 1.0
    assert 0.0 < moderate <= 1.0
    assert very_low != moderate


def test_accuracy_score_averages_last_epochs(monkeypatch):
    from types import SimpleNamespace
    from growingnn.simulation.score_functions import score_by_learning as module
    from growingnn.simulation.score_functions.simulation_score import SimulationScore

    history = {'val_acc': [0.1, 0.2, 0.4, 0.6], 'val_loss': [1.0, 1.0, 1.0, 1.0]}
    monkeypatch.setattr(module, 'run_simulation_scoring_gradient_descent', lambda model, cfg: (model, history))
    last_only = SimpleNamespace(simulation_score=SimulationScore())
    last_two = SimpleNamespace(simulation_score=SimulationScore(average_last_epochs=2))
    assert module.score_acc(None, last_only) == 0.6
    assert abs(module.score_acc(None, last_two) - 0.5) < 1e-9


@pytest.mark.parametrize(
    ("difference", "expected"),
    [(0.0, 0.5), (0.01, 0.575), (0.05, 0.694), (0.10, 0.760), (1.0, 1.0), (-1.0, 0.0)],
)
def test_score_accuracy_difference_log_smooths_the_difference_by_a_logarithm_between_0_and_1(difference, expected):
    assert accuracy_difference_smoothed_by_logarithm(difference) == pytest.approx(expected, abs=1e-3)


def test_a_fall_of_the_accuracy_scores_as_far_below_one_half_as_the_same_rise_scores_above_it():
    for difference in (0.003, 0.02, 0.2, 0.7):
        rise = accuracy_difference_smoothed_by_logarithm(difference)
        fall = accuracy_difference_smoothed_by_logarithm(-difference)
        assert rise + fall == pytest.approx(1.0)


def test_score_accuracy_difference_log_spreads_small_differences_more_than_large_ones():
    small_step = accuracy_difference_smoothed_by_logarithm(0.02) - accuracy_difference_smoothed_by_logarithm(0.01)
    large_step = accuracy_difference_smoothed_by_logarithm(0.52) - accuracy_difference_smoothed_by_logarithm(0.51)

    assert small_step > 10 * large_step > 0


@pytest.mark.parametrize(
    ("difference", "expected"),
    [(0.0, 0.5), (0.1, 0.55), (-0.1, 0.45), (1.0, 1.0), (-1.0, 0.0)],
)
def test_score_accuracy_difference_puts_the_difference_on_a_straight_line_between_0_and_1(difference, expected):
    assert accuracy_difference_on_a_straight_line(difference) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("score_function", "line"),
    [(score_accuracy_difference, accuracy_difference_on_a_straight_line),
     (score_accuracy_difference_log, accuracy_difference_smoothed_by_logarithm)],
)
def test_both_accuracy_difference_scores_compare_the_accuracy_before_and_after_the_scoring_training(score_function,
                                                                                                     line):
    cfg = _running_config()
    cfg.simulation_score = SimulationScore(average_last_epochs=2)
    model = nn.Linear(4, 2)

    with patch("growingnn.simulation.score_functions.score_by_learning._evaluate", return_value=(0.9, 0.40)), \
            patch("growingnn.simulation.score_functions.score_by_learning.run_simulation_scoring_gradient_descent",
                  return_value=(None, {"val_acc": [0.3, 0.45, 0.50], "train_acc": [0.9]})):
        result = score_function(model, cfg)

    assert result == pytest.approx(line(0.475 - 0.40))


def test_score_accuracy_difference_measures_the_accuracy_before_on_the_images_it_reads_after_the_training():
    model = nn.Linear(4, 2)
    for metric, history, loader_name in ((AccuracyMetric.VAL_ACC, {"val_acc": [0.5]}, "sim_val_loader"),
                                         (AccuracyMetric.TRAIN_ACC, {"train_acc": [0.5]}, "sim_train_loader")):
        cfg = _running_config(metric)
        with patch("growingnn.simulation.score_functions.score_by_learning._evaluate",
                   return_value=(0.9, 0.5)) as accuracy_before, \
                patch("growingnn.simulation.score_functions.score_by_learning.run_simulation_scoring_gradient_descent",
                      return_value=(None, history)):
            assert score_accuracy_difference(model, cfg) == 0.5  # no change
        assert accuracy_before.call_args.args[1] is getattr(cfg, loader_name)


def test_score_accuracy_difference_runs_with_a_real_scoring_training():
    torch.manual_seed(0)
    cfg = _running_config()
    cfg.device = "cpu"
    cfg.criterion = nn.CrossEntropyLoss()  # train_generations always sets it

    straight = score_accuracy_difference(nn.Linear(4, 2), cfg)
    smoothed = score_accuracy_difference_log(nn.Linear(4, 2), cfg)

    assert 0.0 <= straight <= 1.0 and 0.0 <= smoothed <= 1.0
