"""Unit tests for optional pre-built simulation loaders in train_generations."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.fx as fx
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import growingnn.core.config

growingnn.core.config.ENABLE_LOGGING = False

from growingnn.core.config import RunningConfig
from growingnn.simulation.score_functions.simulation_score import SimulationScore
from growingnn.simulation.simulation_schedulers import AlwaysSimulationScheduler, NeverSimulationScheduler
from growingnn.training.lr_scheduler_action import ActionLearningRateScheduler, LearningRateScheduler, ScheduleMode
from growingnn.training.stoppers import StopperMode, TrainingStopper
from growingnn.training.trainer import train_generations


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.head = nn.Linear(3, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x.mean(dim=(2, 3)))


def test_train_generations_uses_prebuilt_simulation_loaders():
    """
    train_generations should keep caller-provided sim loaders instead of sampling train_loader.
    """
    # Arrange
    torch.manual_seed(0)
    gm = fx.symbolic_trace(_TinyNet())
    x = torch.randn(16, 3, 32, 32)
    y = torch.randint(0, 2, (16,))
    train_loader = DataLoader(TensorDataset(x[:12], y[:12]), batch_size=4, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[12:], y[12:]), batch_size=4)
    sim_train_loader = DataLoader(TensorDataset(x[:8], y[:8]), batch_size=4)
    sim_val_loader = DataLoader(TensorDataset(x[8:12], y[8:12]), batch_size=4)
    cfg = RunningConfig(
        generations=1,
        epochs=1,
        lr_scheduler=ActionLearningRateScheduler(ScheduleMode.CONSTANT, alpha=0.01),
        stopper=TrainingStopper(StopperMode.EMPTY),
        simulation_scheduler=NeverSimulationScheduler(),
        simulation_set_size=8,
        criterion=nn.CrossEntropyLoss(),
        quiet=True,
    )

    # Act
    with patch("growingnn.training.trainer.sample_loaders") as mock_sample:
        train_generations(
            gm,
            train_loader,
            val_loader,
            cfg,
            sim_train_loader=sim_train_loader,
            sim_val_loader=sim_val_loader,
        )

    # Assert
    mock_sample.assert_not_called()
    assert cfg.sim_train_loader is sim_train_loader
    assert cfg.sim_val_loader is sim_val_loader


def test_train_generations_records_official_test_accuracy_once_per_generation():
    """
    train_generations should append one official test accuracy per generation.
    """
    # Arrange
    torch.manual_seed(0)
    gm = fx.symbolic_trace(_TinyNet())
    x = torch.randn(16, 3, 32, 32)
    y = torch.randint(0, 2, (16,))
    train_loader = DataLoader(TensorDataset(x[:12], y[:12]), batch_size=4, shuffle=True)
    val_loader = DataLoader(TensorDataset(x[12:], y[12:]), batch_size=4)
    test_loader = DataLoader(TensorDataset(x[:4], y[:4]), batch_size=4)
    cfg = RunningConfig(
        generations=2,
        epochs=1,
        lr_scheduler=ActionLearningRateScheduler(ScheduleMode.CONSTANT, alpha=0.01),
        stopper=TrainingStopper(StopperMode.EMPTY),
        simulation_scheduler=NeverSimulationScheduler(),
        simulation_set_size=8,
        criterion=nn.CrossEntropyLoss(),
        quiet=True,
    )

    # Act
    _, summary = train_generations(
        gm,
        train_loader,
        val_loader,
        cfg,
        test_loader=test_loader,
    )

    # Assert
    assert len(summary["test_acc"]) == 2
    assert len(summary["test_loss"]) == 2
    assert all(0.0 <= value <= 1.0 for value in summary["test_acc"])
    assert summary["action_generation"] == []


def test_the_search_calculates_differences_from_the_validation_data_and_the_last_loss():
    """The trainer gives the search the first examples of val_loader, and the validation loss after the last
    epoch."""
    x, y = torch.randn(16, 3, 32, 32), torch.randint(0, 2, (16,))
    val_loader = DataLoader(TensorDataset(x[12:], y[12:]), batch_size=4)
    loader = DataLoader(TensorDataset(x[:12], y[:12]), batch_size=4)
    cfg = RunningConfig(generations=1, epochs=1, criterion=nn.CrossEntropyLoss(), quiet=True, device="cpu")

    _, summary = train_generations(_TinyNet(), loader, val_loader, cfg, sim_train_loader=loader, sim_val_loader=val_loader)

    inputs, targets = cfg.examples_to_measure_change  # the whole first batch, which has fewer than 100 examples
    assert torch.equal(inputs, x[12:]) and torch.equal(targets, y[12:])
    assert cfg.loss_before_search == summary["val_loss"][-1]


class _SearchThatRemembersWhatTheTrainerMeasured:
    """Stands in for a search: it chooses no action and keeps what the trainer measured for it."""

    def __init__(self) -> None:
        self.measured = []

    def get_action(self, traced, config):
        self.measured.append((config.simulation_loss_before_search, config.simulation_accuracy_before_search))
        return None, 0, 0


def _run_with_one_search(score: SimulationScore) -> _SearchThatRemembersWhatTheTrainerMeasured:
    x, y = torch.randn(16, 3, 32, 32), torch.randint(0, 2, (16,))
    loader = DataLoader(TensorDataset(x[:12], y[:12]), batch_size=4)
    simulation_loader = DataLoader(TensorDataset(x[12:], y[12:]), batch_size=4)
    search = _SearchThatRemembersWhatTheTrainerMeasured()
    cfg = RunningConfig(generations=2, epochs=1, criterion=nn.CrossEntropyLoss(), quiet=True, device="cpu",
                        simulation_alg=search, simulation_scheduler=AlwaysSimulationScheduler(0.0, 1),
                        simulation_score=score)
    train_generations(_TinyNet(), loader, simulation_loader, cfg, sim_train_loader=loader,
                      sim_val_loader=simulation_loader)
    return search


def test_the_trainer_measures_the_network_before_a_search_when_a_score_compares_candidates_with_it():
    search = _run_with_one_search(SimulationScore(weight_acc=0.0, weight_loss_gain_log=1.0))

    loss, accuracy = search.measured[0]
    assert loss > 0.0 and 0.0 <= accuracy <= 1.0


def test_the_trainer_does_not_measure_the_network_for_the_other_scores():
    """So runs with the scores that existed before draw the same random numbers as before."""
    search = _run_with_one_search(SimulationScore(weight_acc=1.0, weight_loss_log=1.0, weight_countW=0.1))

    assert search.measured[0] == (None, None)
