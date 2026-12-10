"""Unit tests for RunningConfig."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from growingnn.core.config import RunningConfig
from growingnn.training.lr_scheduler_action import ActionLearningRateScheduler, LearningRateScheduler, ScheduleMode


def test_enable_experiment_board_false_clears_board_instance():
    """
    When enable_experiment_board is False, experiment_board must stay None even if passed.
    """
    # Arrange
    sentinel = object()

    # Act
    cfg = RunningConfig(
        generations=1,
        epochs=1,
        lr_scheduler=ActionLearningRateScheduler(ScheduleMode.CONSTANT, alpha=0.01),
        enable_experiment_board=False,
        experiment_board=sentinel,
    )

    # Assert
    assert cfg.enable_experiment_board is False
    assert cfg.experiment_board is None


def test_enable_experiment_board_true_keeps_board_instance():
    """
    When enable_experiment_board is True, the provided experiment_board is kept.
    """
    # Arrange
    sentinel = object()

    # Act
    cfg = RunningConfig(
        generations=1,
        epochs=1,
        enable_experiment_board=True,
        experiment_board=sentinel,
    )

    # Assert
    assert cfg.enable_experiment_board is True
    assert cfg.experiment_board is sentinel


def test_running_config_device_defaults_to_cpu_or_cuda():
    """
    RunningConfig.device should resolve to cuda when available, else cpu.
    """
    # Arrange / Act
    cfg = RunningConfig(generations=1, epochs=1)

    # Assert
    assert cfg.device in ("cpu", "cuda")


@pytest.mark.parametrize(
    ("optimizer_class", "settings"),
    [
        (torch.optim.SGD, {"lr": 0.1, "momentum": 0.9, "weight_decay": 1e-4, "nesterov": True}),
        (torch.optim.AdamW, {"lr": 0.003, "betas": (0.8, 0.95), "weight_decay": 0.05}),
        (torch.optim.Adam, {"lr": 0.003, "amsgrad": True}),
        (torch.optim.RMSprop, {"lr": 0.01, "alpha": 0.9}),
        (torch.optim.Adagrad, {"lr": 0.01, "lr_decay": 0.1}),
    ],
)
def test_optimizer_built_for_gives_another_model_the_sent_optimizer(optimizer_class, settings):
    """
    optimizer_built_for should build the sent optimizer's class with its settings over the given model's parameters.
    """
    # Arrange
    starting_model = nn.Linear(4, 2)
    grown_model = nn.Linear(6, 2)
    sent = optimizer_class(starting_model.parameters(), **settings)
    cfg = RunningConfig(generations=1, epochs=1, optimizer=sent)

    # Act
    built = cfg.optimizer_built_for(grown_model)

    # Assert
    assert type(built) is optimizer_class
    assert built is not sent
    assert {name: built.defaults[name] for name in settings} == settings
    built_parameters = built.param_groups[0]["params"]
    assert [id(parameter) for parameter in built_parameters] == [id(parameter) for parameter in grown_model.parameters()]


def test_optimizer_built_for_is_none_when_no_optimizer_was_sent():
    """
    Without a sent optimizer the trainer builds SGD itself, so optimizer_built_for gives None.
    """
    # Arrange
    cfg = RunningConfig(generations=1, epochs=1)

    # Act / Assert
    assert cfg.optimizer_built_for(nn.Linear(4, 2)) is None


def test_an_optimizer_with_several_parameter_groups_is_refused():
    """
    Settings of several parameter groups cannot be given to a grown network's parameters, so RunningConfig refuses them.
    """
    # Arrange
    model = nn.Linear(4, 2)
    sent = torch.optim.AdamW([
        {"params": [model.weight], "weight_decay": 0.05},
        {"params": [model.bias], "weight_decay": 0.0},
    ])

    # Act / Assert
    with pytest.raises(ValueError, match="several parameter groups"):
        RunningConfig(generations=1, epochs=1, optimizer=sent)
