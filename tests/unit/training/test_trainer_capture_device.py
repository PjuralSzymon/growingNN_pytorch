"""Unit test: train_generations captures the model on the training device."""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import growingnn.core.config

growingnn.core.config.ENABLE_LOGGING = False

from growingnn.core.config import RunningConfig
from growingnn.simulation.simulation_schedulers import NeverSimulationScheduler
from growingnn.training.lr_scheduler_action import ActionLearningRateScheduler, ScheduleMode
from growingnn.training.stoppers import StopperMode, TrainingStopper
from growingnn.training.trainer import train_generations


class _PositionNet(nn.Module):
    """Makes a tensor in forward; the export records the device it was made on."""

    def __init__(self) -> None:
        super().__init__()
        self.positions = nn.Embedding(6, 3)
        self.head = nn.Linear(3, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        positions = self.positions(torch.arange(x.shape[1], device=x.device))
        return self.head((x + positions).mean(dim=1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_model_given_on_cpu_trains_on_the_gpu():
    """
    A model handed over on the CPU must train on the GPU when it creates tensors in forward.
    """
    # Arrange
    torch.manual_seed(0)
    x = torch.randn(16, 6, 3)
    y = torch.randint(0, 2, (16,))
    train_loader = DataLoader(TensorDataset(x[:12], y[:12]), batch_size=4)
    val_loader = DataLoader(TensorDataset(x[12:], y[12:]), batch_size=4)
    cfg = RunningConfig(
        generations=1,
        epochs=1,
        device="cuda",
        lr_scheduler=ActionLearningRateScheduler(ScheduleMode.CONSTANT, alpha=0.01),
        stopper=TrainingStopper(StopperMode.EMPTY),
        simulation_scheduler=NeverSimulationScheduler(),
        simulation_set_size=8,
        criterion=nn.CrossEntropyLoss(),
        quiet=True,
    )

    # Act
    gm, summary = train_generations(_PositionNet(), train_loader, val_loader, cfg)

    # Assert
    assert next(gm.parameters()).device.type == "cuda"
    assert len(summary["val_acc"]) == 1
