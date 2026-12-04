"""Build the small loaders used for fast simulation rollouts.

The default method is Moderate, the best one in Experiments 011 and 015. The label-only helpers
(``protected_sampling_indices`` and ``create_simulation_set_sample``) stay stratified random, because the other
methods need the inputs, not only the labels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from torch import nn

from growingnn.simulation.simulation_sets import SIMULATION_SET_ALGORITHMS, SimulationSetAlgorithm
from growingnn.simulation.simulation_sets.base import dataset_labels
from growingnn.simulation.simulation_sets.stratified_random import StratifiedRandomSimulationSet
from growingnn.training.task import Task

DEFAULT_SIMULATION_SET = "moderate"
SIMULATION_SETS: dict[str, type[SimulationSetAlgorithm]] = {
    algorithm.name: algorithm for algorithm in SIMULATION_SET_ALGORITHMS
}
_LABELS_ONLY = StratifiedRandomSimulationSet()


def simulation_set_algorithm(name: str = DEFAULT_SIMULATION_SET) -> SimulationSetAlgorithm:
    """The simulation-set method with this name: moderate, ccs, el2n or stratified_random."""
    if name not in SIMULATION_SETS:
        raise ValueError(f"Unknown simulation set {name!r}; choose from {sorted(SIMULATION_SETS)}")
    return SIMULATION_SETS[name]()


def protected_sampling_indices(
    labels: torch.Tensor | np.ndarray,
    n: int,
    seed: int = 0,
) -> list[int]:
    """Class-balanced random sample (labels only)."""
    return _LABELS_ONLY.select_indices(labels, n, seed)


def _select_at_indices(x: Any, y: Any, indices: list[int]) -> tuple[Any, Any]:
    if torch.is_tensor(x):
        idx = torch.as_tensor(indices, dtype=torch.long)
        return x[idx], y[idx]
    return np.asarray(x)[indices], np.asarray(y)[indices]


def create_simulation_set_sample(
    x: Any,
    y: Any,
    amount: int = 20,
    seed: int = 0,
) -> tuple[Any, Any]:
    indices = protected_sampling_indices(y, amount, seed)
    return _select_at_indices(x, y, indices)


create_simulation_set_SAMLE = create_simulation_set_sample


def sample_loaders(
    train_loader: DataLoader,
    val_loader: DataLoader,
    size: int,
    seed: int = 0,
    method: str = DEFAULT_SIMULATION_SET,
    task: Task | None = None,
    model: nn.Module | None = None,
) -> tuple[DataLoader, DataLoader]:
    """Build simulation loaders with the given method (Moderate by default) for *task*
    (classification when omitted). *model* is needed by tasks whose examples are scored by the
    network."""
    return simulation_set_algorithm(method).sample_loaders(
        train_loader, val_loader, size, seed, task=task, model=model)


__all__ = [
    "DEFAULT_SIMULATION_SET",
    "SIMULATION_SETS",
    "create_simulation_set_SAMLE",
    "create_simulation_set_sample",
    "dataset_labels",
    "protected_sampling_indices",
    "sample_loaders",
    "simulation_set_algorithm",
]
