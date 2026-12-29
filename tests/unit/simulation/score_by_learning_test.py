"""Unit tests for learning-based simulation scores."""

import math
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
    accuracy_difference_smoothed_by_logarithm,
    accuracy_smoothed_by_logarithm,
    loss_and_accuracy_on_scored_examples,
    loss_gain_on_a_logarithmic_scale,
    loss_smoothed_by_logarithm,
    parse_accuracy_metric,
    score_acc,
    score_accuracy_difference_log,
    score_accuracy_gain_log,
    score_accuracy_log,
    score_loss,
    score_loss_gain_log,
    score_loss_log,
)
from growingnn.simulation.score_functions.simulation_score import SimulationScore

_SCORING_TRAINING = "growingnn.simulation.score_functions.score_by_learning.run_simulation_scoring_gradient_descent"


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


def test_score_accuracy_difference_log_compares_the_accuracy_before_and_after_the_scoring_training():
    cfg = _running_config()
    cfg.simulation_score = SimulationScore(average_last_epochs=2)
    model = nn.Linear(4, 2)

    with patch("growingnn.simulation.score_functions.score_by_learning._evaluate", return_value=(0.9, 0.40)), \
            patch("growingnn.simulation.score_functions.score_by_learning.run_simulation_scoring_gradient_descent",
                  return_value=(None, {"val_acc": [0.3, 0.45, 0.50], "train_acc": [0.9]})):
        result = score_accuracy_difference_log(model, cfg)

    assert result == pytest.approx(accuracy_difference_smoothed_by_logarithm(0.475 - 0.40))


def test_score_accuracy_difference_log_measures_the_accuracy_before_on_the_examples_it_reads_after_the_training():
    model = nn.Linear(4, 2)
    for metric, history, loader_name in ((AccuracyMetric.VAL_ACC, {"val_acc": [0.5]}, "sim_val_loader"),
                                         (AccuracyMetric.TRAIN_ACC, {"train_acc": [0.5]}, "sim_train_loader")):
        cfg = _running_config(metric)
        with patch("growingnn.simulation.score_functions.score_by_learning._evaluate",
                   return_value=(0.9, 0.5)) as accuracy_before, \
                patch("growingnn.simulation.score_functions.score_by_learning.run_simulation_scoring_gradient_descent",
                      return_value=(None, history)):
            assert score_accuracy_difference_log(model, cfg) == 0.5  # no change
        assert accuracy_before.call_args.args[1] is getattr(cfg, loader_name)


def test_score_accuracy_difference_log_runs_with_a_real_scoring_training():
    torch.manual_seed(0)
    cfg = _running_config()
    cfg.device = "cpu"
    cfg.criterion = nn.CrossEntropyLoss()  # train_generations always sets it

    assert 0.0 <= score_accuracy_difference_log(nn.Linear(4, 2), cfg) <= 1.0


@pytest.mark.parametrize(("accuracy", "expected"), [(0.0, 0.0), (0.10, 0.520), (0.50, 0.852), (0.80, 0.952), (1.0, 1.0)])
def test_accuracy_log_smooths_the_accuracy_by_a_logarithm_between_0_and_1(accuracy, expected):
    assert accuracy_smoothed_by_logarithm(accuracy) == pytest.approx(expected, abs=1e-3)


def test_accuracy_log_spreads_low_accuracies_and_pulls_high_ones_together():
    low_step = accuracy_smoothed_by_logarithm(0.11) - accuracy_smoothed_by_logarithm(0.10)
    high_step = accuracy_smoothed_by_logarithm(0.81) - accuracy_smoothed_by_logarithm(0.80)

    assert low_step > 5 * high_step > 0


def test_score_accuracy_log_smooths_the_accuracy_after_the_scoring_training():
    cfg = _running_config()

    with patch(_SCORING_TRAINING, return_value=(None, {"val_acc": [0.2, 0.47]})):
        result = score_accuracy_log(nn.Linear(4, 2), cfg)

    assert result == pytest.approx(accuracy_smoothed_by_logarithm(0.47))


@pytest.mark.parametrize(("loss", "expected"), [(0.0, 1.0), (1.0, 0.5), (3.0, 1 / 3), (7.0, 0.25)])
def test_loss_log_uses_the_formula_of_the_parameter_score_with_the_loss(loss, expected):
    assert loss_smoothed_by_logarithm(loss) == pytest.approx(expected)


def test_score_loss_log_reads_the_loss_the_scores_are_set_to_read():
    for metric, history in ((AccuracyMetric.VAL_ACC, {"val_loss": [3.0], "train_loss": [9.0]}),
                            (AccuracyMetric.TRAIN_ACC, {"val_loss": [9.0], "train_loss": [3.0]})):
        with patch(_SCORING_TRAINING, return_value=(None, history)):
            assert score_loss_log(nn.Linear(4, 2), _running_config(metric)) == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("loss_before", "loss_after", "expected"),
    [(2.0, 2.0, 0.5), (2.0, 1.8, 0.576), (2.0, 1.0, 1.0), (2.0, 0.5, 1.0), (2.0, 4.0, 0.0), (2.0, 9.0, 0.0)],
)
def test_loss_gain_log_counts_how_many_times_lower_the_loss_is(loss_before, loss_after, expected):
    assert loss_gain_on_a_logarithmic_scale(loss_before, loss_after) == pytest.approx(expected, abs=1e-3)


def test_loss_gain_log_scores_the_same_relative_change_the_same_at_every_loss():
    assert loss_gain_on_a_logarithmic_scale(0.4, 0.36) == pytest.approx(loss_gain_on_a_logarithmic_scale(4.0, 3.6))


def test_a_loss_that_is_not_a_number_stays_not_a_number_so_the_search_can_leave_the_candidate_out():
    assert math.isnan(loss_gain_on_a_logarithmic_scale(2.0, float("nan")))
    assert math.isnan(loss_smoothed_by_logarithm(float("nan")))
    assert math.isnan(accuracy_smoothed_by_logarithm(float("nan")))


def test_the_gain_scores_compare_the_candidate_with_the_network_the_search_started_from():
    cfg = _running_config()
    cfg.simulation_loss_before_search, cfg.simulation_accuracy_before_search = 2.0, 0.60
    history = {"val_acc": [0.61], "val_loss": [1.8]}

    with patch(_SCORING_TRAINING, return_value=(None, history)):
        accuracy_gain = score_accuracy_gain_log(nn.Linear(4, 2), cfg)
        loss_gain = score_loss_gain_log(nn.Linear(4, 2), cfg)

    assert accuracy_gain == pytest.approx(accuracy_difference_smoothed_by_logarithm(0.01))
    assert loss_gain == pytest.approx(loss_gain_on_a_logarithmic_scale(2.0, 1.8))


def test_a_candidate_that_ends_where_the_network_was_scores_one_half_whatever_the_action_did_first():
    """Unlike the accuracy difference, the gain does not look at the accuracy right after the action."""
    cfg = _running_config()
    cfg.simulation_accuracy_before_search = 0.60

    with patch("growingnn.simulation.score_functions.score_by_learning._evaluate") as accuracy_right_after_the_action, \
            patch(_SCORING_TRAINING, return_value=(None, {"val_acc": [0.60]})):
        result = score_accuracy_gain_log(nn.Linear(4, 2), cfg)

    assert result == 0.5
    accuracy_right_after_the_action.assert_not_called()


def test_the_gain_scores_say_what_is_missing_when_the_network_was_not_measured():
    cfg = _running_config()

    with pytest.raises(ValueError, match="simulation_accuracy_before_search"):
        score_accuracy_gain_log(nn.Linear(4, 2), cfg)
    with pytest.raises(ValueError, match="simulation_loss_before_search"):
        score_loss_gain_log(nn.Linear(4, 2), cfg)


def test_the_network_is_measured_on_the_examples_the_scores_read():
    model = nn.Linear(4, 2)
    for metric, loader_name in ((AccuracyMetric.VAL_ACC, "sim_val_loader"), (AccuracyMetric.TRAIN_ACC, "sim_train_loader")):
        cfg = _running_config(metric)
        with patch("growingnn.simulation.score_functions.score_by_learning._evaluate", return_value=(1.7, 0.4)) as measured:
            assert loss_and_accuracy_on_scored_examples(model, cfg) == (1.7, 0.4)
        assert measured.call_args.args[1] is getattr(cfg, loader_name)


def test_the_new_scores_run_with_a_real_scoring_training():
    torch.manual_seed(0)
    cfg = _running_config()
    cfg.device = "cpu"
    cfg.criterion = nn.CrossEntropyLoss()
    cfg.simulation_loss_before_search, cfg.simulation_accuracy_before_search = \
        loss_and_accuracy_on_scored_examples(nn.Linear(4, 2), cfg)

    for score in (score_accuracy_log, score_accuracy_gain_log, score_loss_log, score_loss_gain_log):
        assert 0.0 <= score(nn.Linear(4, 2), cfg) <= 1.0
