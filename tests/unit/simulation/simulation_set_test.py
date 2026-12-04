"""Unit tests for ``growingnn.simulation.simulation_set``."""

import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from growingnn.simulation.simulation_set import (
    create_simulation_set_sample,
    protected_sampling_indices,
    sample_loaders,
)


def test_protected_sampling_indices_balances_classes():
    """
    protected_sampling_indices should sample from every class in the label vector.
    """
    # Arrange
    labels = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])

    # Act
    indices = protected_sampling_indices(labels, n=6, seed=0)
    picked = labels[indices]

    # Assert
    assert len(set(picked.tolist())) == 3


def test_create_simulation_set_sample_returns_stratified_subset():
    """
    create_simulation_set_sample should return aligned x/y subsets with all classes present.
    """
    # Arrange
    x = torch.arange(9).float().unsqueeze(1)
    y = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])

    # Act
    x_sim, y_sim = create_simulation_set_sample(x, y, amount=6, seed=0)

    # Assert
    assert len(x_sim) == len(y_sim)
    assert len(torch.unique(y_sim)) == 3


def test_sample_loaders_uses_stratified_indices():
    """
    sample_loaders should build smaller loaders that still cover every class.
    """
    # Arrange
    x = torch.randn(30, 4)
    y = torch.randint(0, 3, (30,))
    train = DataLoader(TensorDataset(x, y), batch_size=5)
    val = DataLoader(TensorDataset(x[:12], y[:12]), batch_size=4)

    # Act
    sim_train, sim_val = sample_loaders(train, val, size=9, seed=0)
    train_labels = torch.cat([batch[1] for batch in sim_train])
    val_labels = torch.cat([batch[1] for batch in sim_val])

    # Assert
    assert len(sim_train.dataset) >= 3
    assert len(torch.unique(train_labels)) == 3
    assert len(val_labels) >= 1


def test_moderate_is_the_default_simulation_set():
    """
    The trainer config, sample_loaders and the method lookup should all default to Moderate.
    """
    # Arrange
    import inspect

    from growingnn.core.config import RunningConfig
    from growingnn.simulation.simulation_set import DEFAULT_SIMULATION_SET, simulation_set_algorithm
    from growingnn.simulation.simulation_sets import ModerateSimulationSet

    # Act
    config_default = inspect.signature(RunningConfig).parameters["simulation_set"].default
    loaders_default = inspect.signature(sample_loaders).parameters["method"].default

    # Assert
    assert DEFAULT_SIMULATION_SET == config_default == loaders_default == "moderate"
    assert isinstance(simulation_set_algorithm(), ModerateSimulationSet)
