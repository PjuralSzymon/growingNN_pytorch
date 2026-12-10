"""Shared contract for simulation-set selectors."""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

from growingnn.core.config import DATALOADER_NUM_WORKERS
from growingnn.core.logger import logger
from growingnn.training.task import ClassificationTask, Task, dataset_labels, dataset_matrix

__all__ = ["SimulationSetAlgorithm", "class_center_distance", "dataset_labels", "dataset_matrix"]


def class_center_distance(
    features: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the class center, distance of each row to it, and the median distance."""
    center = features.mean(dim=0)
    distances = (features - center).norm(dim=1)
    return center, distances, distances.median()


class SimulationSetAlgorithm(ABC):
    """Select a class-balanced subset and wrap it as simulation loaders."""

    name: str

    def bind_train(
        self,
        dataset: Dataset,
        seed: int,
        task: Task | None = None,
        model: nn.Module | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return features and scores for the training split. The default uses strata only."""
        return None, None

    def bind_val(
        self,
        dataset: Dataset,
        seed: int,
        task: Task | None = None,
        model: nn.Module | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return features and scores for the validation split."""
        return self.bind_train(dataset, seed, task, model)

    def select_indices(
        self,
        labels: torch.Tensor,
        size: int,
        seed: int = 0,
        *,
        features: torch.Tensor | None = None,
        scores: torch.Tensor | None = None,
        subsample_strata: bool = False,
    ) -> list[int]:
        """Pick up to ``size`` indices, split evenly across classes."""
        labels = torch.as_tensor(labels).reshape(-1)
        if features is not None:
            features = features.detach().float()
            if features.ndim == 1:
                features = features.unsqueeze(1)
            else:
                features = features.reshape(features.shape[0], -1)
        if scores is not None:
            scores = torch.as_tensor(scores).reshape(-1).float()
        unique_classes = torch.unique(labels)
        if len(unique_classes) == 0 or size <= 0:
            return []
        if subsample_strata and len(unique_classes) > size:
            # More strata than requested examples (one per text document): draw the strata.
            generator = torch.Generator().manual_seed(seed)
            chosen = torch.randperm(len(unique_classes), generator=generator)[: int(size)]
            unique_classes = unique_classes[torch.sort(chosen).values]
        per_class = max(1, int(size) // len(unique_classes))
        selected: list[int] = []
        for offset, cls in enumerate(unique_classes.tolist()):
            class_indices = torch.nonzero(labels == cls, as_tuple=False).view(-1)
            quota = min(per_class, int(class_indices.numel()))
            class_features = None if features is None else features[class_indices]
            class_scores = None if scores is None else scores[class_indices]
            picked = self._select_class(
                class_indices,
                quota,
                seed + offset,
                class_features,
                class_scores,
            )
            selected.extend(int(index) for index in picked)
        if len(selected) > size:
            logger.info(
                "Simulation sample count %s exceeds requested %s (classes=%s, min one per class)",
                len(selected),
                size,
                len(unique_classes),
            )
        return selected

    @abstractmethod
    def _select_class(
        self,
        indices: torch.Tensor,
        quota: int,
        seed: int,
        features: torch.Tensor | None,
        scores: torch.Tensor | None,
    ) -> list[int]:
        """Return ``quota`` dataset indices belonging to one class."""

    def sample_loaders(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        size: int,
        seed: int = 0,
        task: Task | None = None,
        model: nn.Module | None = None,
    ) -> tuple[DataLoader, DataLoader]:
        """Build the simulation train and validation loaders for this selector and task."""
        task = task or ClassificationTask()
        train_features, train_scores = self.bind_train(train_loader.dataset, seed, task, model)
        val_features, val_scores = self.bind_val(val_loader.dataset, seed + 1, task, model)
        train_size = min(size, len(train_loader.dataset))
        val_size = min(max(size // 4, 1), len(val_loader.dataset))
        train_idx = self.select_indices(
            task.strata(train_loader.dataset),
            train_size,
            seed,
            features=train_features,
            scores=train_scores,
            subsample_strata=task.subsample_strata,
        )
        val_idx = self.select_indices(
            task.strata(val_loader.dataset),
            val_size,
            seed + 1,
            features=val_features,
            scores=val_scores,
            subsample_strata=task.subsample_strata,
        )
        sim_train = DataLoader(
            Subset(train_loader.dataset, train_idx),
            batch_size=train_loader.batch_size,
            shuffle=True,
            num_workers=DATALOADER_NUM_WORKERS,
        )
        sim_val = DataLoader(
            Subset(val_loader.dataset, val_idx),
            batch_size=val_loader.batch_size,
            num_workers=DATALOADER_NUM_WORKERS,
        )
        return sim_train, sim_val
