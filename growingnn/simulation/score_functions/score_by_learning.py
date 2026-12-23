"""Learning-based simulation score terms."""

from __future__ import annotations

import math
from enum import Enum

import torch
import torch.fx as fx
import torch.nn as nn

import growingnn.core.config as config
from growingnn.core.config import RunningConfig
from growingnn.simulation.score_functions.simulation_training import (
    run_simulation_scoring_gradient_descent,
)
from growingnn.training.gradient_descent import _evaluate


class AccuracyMetric(str, Enum):
    """Which learning metric simulation uses when grading a candidate."""

    VAL_ACC = "val_acc"
    TRAIN_ACC = "train_acc"


def parse_accuracy_metric(value: AccuracyMetric | str | None) -> AccuracyMetric:
    """Normalize config/HP values to AccuracyMetric. Default remains validation."""
    if value is None:
        return AccuracyMetric.VAL_ACC
    if isinstance(value, AccuracyMetric):
        return value
    normalized = str(value).strip().lower()
    aliases = {
        "val": AccuracyMetric.VAL_ACC,
        "val_acc": AccuracyMetric.VAL_ACC,
        "validation": AccuracyMetric.VAL_ACC,
        "validation_acc": AccuracyMetric.VAL_ACC,
        "train": AccuracyMetric.TRAIN_ACC,
        "train_acc": AccuracyMetric.TRAIN_ACC,
        "training": AccuracyMetric.TRAIN_ACC,
        "training_acc": AccuracyMetric.TRAIN_ACC,
    }
    if normalized not in aliases:
        raise ValueError(
            f"Unknown accuracy metric {value!r}. Expected one of: "
            f"{', '.join(sorted(aliases))}"
        )
    return aliases[normalized]


def _accuracy_metric(running_config: RunningConfig) -> AccuracyMetric:
    score = running_config.simulation_score
    raw = getattr(score, "accuracy_metric", AccuracyMetric.VAL_ACC)
    return parse_accuracy_metric(raw)


def _final_value(values: list[float], running_config: RunningConfig) -> float:
    """Mean of the last ``average_last_epochs`` epochs (default 1: the last epoch only)."""
    count = max(1, int(getattr(running_config.simulation_score, "average_last_epochs", 1)))
    last = values[-count:]
    return float(sum(last) / len(last))


def _history_keys(metric: AccuracyMetric) -> tuple[str, str]:
    if metric is AccuracyMetric.TRAIN_ACC:
        return "train_acc", "train_loss"
    return "val_acc", "val_loss"


def score_acc(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> float:
    metric = _accuracy_metric(running_config)
    acc_key, _ = _history_keys(metric)
    _, history = run_simulation_scoring_gradient_descent(model, running_config)
    return _final_value(history[acc_key], running_config)


def score_loss(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> float:
    metric = _accuracy_metric(running_config)
    _, loss_key = _history_keys(metric)
    _, history = run_simulation_scoring_gradient_descent(model, running_config)
    loss = _final_value(history[loss_key], running_config)
    return min(1.0 / (max(loss, 1e-8) + 1), 1.0)


def score_accuracy_difference(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> float:
    """How much the accuracy of the candidate changes during its scoring training, on a straight line between 0 and 1
    (``accuracy_difference_on_a_straight_line``): 0.5 when it does not change, above 0.5 when it rises, below when it
    falls. The change is measured by ``_accuracy_change_during_scoring_training``."""
    return accuracy_difference_on_a_straight_line(_accuracy_change_during_scoring_training(model, running_config))


def score_accuracy_difference_log(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> float:
    """How much the accuracy of the candidate changes during its scoring training, smoothed by a logarithm to lie
    between 0 and 1 (``accuracy_difference_smoothed_by_logarithm``): 0.5 when it does not change, above 0.5 when it
    rises, below when it falls. The change is measured as for ``score_accuracy_difference``."""
    return accuracy_difference_smoothed_by_logarithm(_accuracy_change_during_scoring_training(model, running_config))


def accuracy_difference_on_a_straight_line(difference: float) -> float:
    """0.5 + 0.5 x d for an accuracy difference d between -1 and 1: no change scores 0.5, a rise of 10 points 0.55."""
    return 0.5 + 0.5 * max(-1.0, min(1.0, difference))


def accuracy_difference_smoothed_by_logarithm(difference: float) -> float:
    """0.5 + 0.5 x sign(d) x log(1 + SCALE x |d|) / log(1 + SCALE) for an accuracy difference d between -1 and 1.

    SCALE is ``ACCURACY_DIFFERENCE_LOGARITHM_SCALE``. No change scores 0.5, a rise from 0 to 1 scores 1, a fall from 1
    to 0 scores 0. The logarithm spreads the small differences, which most candidates have, and flattens the large
    ones.
    """
    scale = config.ACCURACY_DIFFERENCE_LOGARITHM_SCALE
    smoothed = math.log1p(scale * min(abs(difference), 1.0)) / math.log1p(scale)
    return 0.5 + 0.5 * math.copysign(smoothed, difference)


def _accuracy_change_during_scoring_training(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> float:
    """The accuracy after the scoring training minus the accuracy right before it, on the same images.

    After the training it is measured as ``score_acc`` measures it: the mean of the last ``average_last_epochs``
    epochs. The scoring training changes *model* in place, as in ``score_acc``.
    """
    metric = _accuracy_metric(running_config)
    acc_key, _ = _history_keys(metric)
    accuracy_before = _accuracy_before_scoring_training(model, running_config, metric)
    _, history = run_simulation_scoring_gradient_descent(model, running_config)
    accuracy_after = _final_value(history[acc_key], running_config)
    return accuracy_after - accuracy_before


def _accuracy_before_scoring_training(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
    metric: AccuracyMetric,
) -> float:
    """The accuracy of *model* before its scoring training, on the simulation images the score reads after it.

    With the training accuracy, the history measures it while training (in training mode); here it is measured in
    evaluation mode, as no training has happened yet.
    """
    loader = running_config.sim_train_loader if metric is AccuracyMetric.TRAIN_ACC else running_config.sim_val_loader
    device = torch.device(running_config.device)
    _loss, accuracy = _evaluate(model.to(device), loader, running_config.criterion, device, running_config.task)
    return accuracy
