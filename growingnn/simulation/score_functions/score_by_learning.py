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


def score_accuracy_log(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> float:
    """The accuracy of the candidate after its scoring training, smoothed by a logarithm to lie between 0 and 1
    (``accuracy_smoothed_by_logarithm``). It orders candidates as ``score_acc`` does and changes how far apart they
    lie: low accuracies are spread, high ones pulled together."""
    return accuracy_smoothed_by_logarithm(score_acc(model, running_config))


def accuracy_smoothed_by_logarithm(accuracy: float) -> float:
    """log(1 + SCALE x a) / log(1 + SCALE) for an accuracy a between 0 and 1.

    SCALE is ``ACCURACY_DIFFERENCE_LOGARITHM_SCALE``, the same as for the accuracy difference. An accuracy of 0 scores
    0, 10% scores 0.52, 50% scores 0.85 and 100% scores 1.
    """
    scale = config.ACCURACY_DIFFERENCE_LOGARITHM_SCALE
    return math.log1p(scale * min(max(accuracy, 0.0), 1.0)) / math.log1p(scale)


def score_loss(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> float:
    loss = _loss_after_scoring_training(model, running_config)
    return min(1.0 / (max(loss, 1e-8) + 1), 1.0)


def _loss_after_scoring_training(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> float:
    """The loss of the candidate after its scoring training: the mean of the last ``average_last_epochs`` epochs.
    The scoring training changes *model* in place."""
    metric = _accuracy_metric(running_config)
    _, loss_key = _history_keys(metric)
    _, history = run_simulation_scoring_gradient_descent(model, running_config)
    return _final_value(history[loss_key], running_config)


def score_loss_log(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> float:
    """The loss of the candidate after its scoring training, on a logarithmic scale between 0 and 1
    (``loss_smoothed_by_logarithm``). It orders candidates as ``score_loss`` does and changes how far apart they
    lie."""
    return loss_smoothed_by_logarithm(_loss_after_scoring_training(model, running_config))


def loss_smoothed_by_logarithm(loss: float) -> float:
    """1 / (1 + log2(1 + loss)): the formula of the parameter score (``score_count_weights``) with 1 + loss in place
    of the growth of the network.

    A loss of 0 scores 1, a loss of 1 scores 0.5, 3 scores 0.33 and 7 scores 0.25.
    """
    return 1.0 / (1.0 + math.log2(1.0 + max(loss, 0.0)))


def score_accuracy_gain_log(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> float:
    """How much higher the accuracy of the candidate after its scoring training is than the accuracy of the network
    the search started from, on the same examples, smoothed by ``accuracy_difference_smoothed_by_logarithm``: 0.5
    when the candidate ends where the network was, above 0.5 when it ends higher, below when it ends lower.

    ``score_accuracy_difference_log`` counts from the accuracy right after the action instead. It sees only the
    scoring training, so an action that lowers the accuracy first gets its way back counted as a rise. This score
    does not: every candidate of a search is compared with the same accuracy.
    """
    accuracy_before_search = running_config.simulation_accuracy_before_search
    if accuracy_before_search is None:
        raise ValueError("score_accuracy_gain_log needs running_config.simulation_accuracy_before_search, the accuracy "
                         "of the network the search starts from; the trainer measures it before every search.")
    return accuracy_difference_smoothed_by_logarithm(score_acc(model, running_config) - accuracy_before_search)


def score_loss_gain_log(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> float:
    """How many times lower the loss of the candidate after its scoring training is than the loss of the network the
    search started from, on the same examples, on a logarithmic scale between 0 and 1
    (``loss_gain_on_a_logarithmic_scale``): 0.5 for the same loss, above 0.5 for a lower one."""
    loss_before_search = running_config.simulation_loss_before_search
    if loss_before_search is None:
        raise ValueError("score_loss_gain_log needs running_config.simulation_loss_before_search, the loss of the "
                         "network the search starts from; the trainer measures it before every search.")
    return loss_gain_on_a_logarithmic_scale(loss_before_search, _loss_after_scoring_training(model, running_config))


def loss_gain_on_a_logarithmic_scale(loss_before: float, loss_after: float) -> float:
    """0.5 + 0.5 x log2(loss before / loss after), kept between 0 and 1.

    The same loss scores 0.5, a loss 10% lower 0.576, half the loss or less 1, twice the loss or more 0. The same
    relative change scores the same at every loss, as the parameter score does for the size of the network. A loss
    that is not a number stays not a number, so the search can leave a failed training out.
    """
    if not math.isfinite(loss_after):
        return float("nan")
    times_lower = max(loss_before, 1e-8) / max(loss_after, 1e-8)
    return min(1.0, max(0.0, 0.5 + 0.5 * math.log2(times_lower)))


def score_accuracy_difference_log(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> float:
    """How much the accuracy of the candidate changes during its scoring training, smoothed by a logarithm to lie
    between 0 and 1 (``accuracy_difference_smoothed_by_logarithm``): 0.5 when it does not change, above 0.5 when it
    rises, below when it falls. The change is measured by ``_accuracy_change_during_scoring_training``."""
    return accuracy_difference_smoothed_by_logarithm(_accuracy_change_during_scoring_training(model, running_config))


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
    """The accuracy after the scoring training minus the accuracy right before it, on the same examples.

    After the training it is measured as ``score_acc`` measures it: the mean of the last ``average_last_epochs``
    epochs. The scoring training changes *model* in place, as in ``score_acc``.
    """
    metric = _accuracy_metric(running_config)
    acc_key, _ = _history_keys(metric)
    _loss_before, accuracy_before = loss_and_accuracy_on_scored_examples(model, running_config)
    _, history = run_simulation_scoring_gradient_descent(model, running_config)
    accuracy_after = _final_value(history[acc_key], running_config)
    return accuracy_after - accuracy_before


def loss_and_accuracy_on_scored_examples(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> tuple[float, float]:
    """The loss and the accuracy of *model* as it is, without any training, on the simulation examples the scores
    read after a scoring training: the validation part of the simulation set, or its training part when the scores
    use the training accuracy.

    With the training accuracy, the history of a scoring training measures while training (in training mode); here
    the model is measured in evaluation mode, as no training has happened.
    """
    metric = _accuracy_metric(running_config)
    loader = running_config.sim_train_loader if metric is AccuracyMetric.TRAIN_ACC else running_config.sim_val_loader
    device = torch.device(running_config.device)
    return _evaluate(model.to(device), loader, running_config.criterion, device, running_config.task)
