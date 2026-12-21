"""What a training example is and how a model is trained and scored on it.

A task answers the questions the training loop and the simulation sets used to answer with
class labels: what the model reads, what the loss and the accuracy are, which examples belong
together (strata, for balanced sampling), which feature vector describes an example, and, when a
model is needed, how hard each example is for it.

Two tasks are built in:

- :class:`ClassificationTask`: one label per example, the model returns one score per class.
  This is what growingnn trained on before tasks existed, and it is the default.
- :class:`NextTokenTask`: token ids in, and for every position the next token out. Examples are
  windows of text; their targets are the same windows shifted by one token. Pad positions carry
  the target ``ignore_index``.

Any other task is a subclass that implements the same methods.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

NEXT_TOKEN_IGNORE_INDEX = -100
TOKEN_FEATURE_DIM = 512  # hashed bag-of-tokens features for text examples


def dataset_labels(dataset: Dataset) -> torch.Tensor:
    """Read one label per example from a dataset or subset."""
    if isinstance(dataset, Subset):
        base_labels = dataset_labels(dataset.dataset)
        return base_labels[torch.as_tensor(list(dataset.indices), dtype=torch.long)]
    if hasattr(dataset, "targets"):
        return torch.as_tensor(dataset.targets)
    if hasattr(dataset, "tensors") and len(dataset.tensors) >= 2:
        return dataset.tensors[1]
    labels = []
    for index in range(len(dataset)):
        item = dataset[index]
        labels.append(item[1] if isinstance(item, tuple) else item[-1])
    return torch.as_tensor(labels)


def dataset_matrix(dataset: Dataset) -> torch.Tensor:
    """Flatten each example into one row."""
    if isinstance(dataset, Subset) and hasattr(dataset.dataset, "tensors"):
        base = dataset.dataset.tensors[0]
        rows = base[torch.as_tensor(list(dataset.indices), dtype=torch.long)]
        return rows.reshape(rows.shape[0], -1).float()
    if hasattr(dataset, "tensors") and len(dataset.tensors) >= 1:
        rows = dataset.tensors[0]
        return rows.reshape(rows.shape[0], -1).float()
    rows = [
        torch.as_tensor(dataset[index][0]).reshape(-1).float()
        for index in range(len(dataset))
    ]
    if not rows:
        return torch.zeros(0, 1)
    return torch.stack(rows)


def _unwrap(dataset: Dataset) -> tuple[Dataset, list[int] | None]:
    """The underlying dataset and the indices of a subset (None for a whole dataset)."""
    if isinstance(dataset, Subset):
        base, inner = _unwrap(dataset.dataset)
        indices = list(dataset.indices)
        if inner is not None:
            indices = [inner[index] for index in indices]
        return base, indices
    return dataset, None


class Task(ABC):
    """How one kind of example is read, trained on, measured and sampled."""

    name: str = "task"
    input_dtype: torch.dtype = torch.float32
    #: True when the simulation set needs the network itself to score examples.
    uses_model_scores: bool = False
    #: True when there may be more strata than examples to sample (one per text document), so the
    #: simulation set draws a subset of strata. False keeps at least one example of every stratum,
    #: which classification needs: every class must be in the simulation set.
    subsample_strata: bool = False

    @abstractmethod
    def model_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        """The tensor the model is called with."""

    @abstractmethod
    def loss(self, outputs: torch.Tensor, targets: torch.Tensor, criterion: nn.Module) -> torch.Tensor:
        """Mean loss over one batch."""

    @abstractmethod
    def weight(self, targets: torch.Tensor) -> int:
        """How many examples (or measured positions) a batch counts for in its averages."""

    @abstractmethod
    def correct(self, outputs: torch.Tensor, targets: torch.Tensor) -> tuple[int, int]:
        """(correct predictions, predictions) of one batch."""

    def answers(self, outputs: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The outputs as a matrix with one row for every answer of the model, and the target of every row:
        one class or token for a row, or as many numbers as the row has."""
        rows = outputs.reshape(-1, outputs.shape[-1])
        return rows, targets.reshape(rows.shape if targets.is_floating_point() else -1)

    @abstractmethod
    def strata(self, dataset: Dataset) -> torch.Tensor:
        """One stratum id per example; balanced sampling draws evenly from every stratum."""

    @abstractmethod
    def features(self, dataset: Dataset) -> torch.Tensor:
        """One feature row per example, for the feature-based simulation sets."""

    def example_scores(self, model: nn.Module, dataset: Dataset, batch_size: int = 64) -> torch.Tensor:
        """Per-example loss of *model* (used when :attr:`uses_model_scores` is True)."""
        raise NotImplementedError(f"{self.name} does not score examples with the network")


class ClassificationTask(Task):
    """One label per example; the model returns one score per class."""

    name = "classification"
    input_dtype = torch.float32

    def model_inputs(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs.float()

    def loss(self, outputs, targets, criterion):
        return criterion(outputs, targets)

    def weight(self, targets):
        return int(targets.size(0))

    def correct(self, outputs, targets):
        _, predicted = outputs.max(dim=1)
        return int((predicted == targets).sum().item()), int(targets.size(0))

    def strata(self, dataset):
        return dataset_labels(dataset)

    def features(self, dataset):
        return dataset_matrix(dataset)


class NextTokenTask(Task):
    """Token ids in, the next token at every position out.

    The dataset yields ``(input_ids, targets)`` pairs of equal length, where ``targets[i]`` is the
    token that follows ``input_ids[i]``. A dataset may also expose ``groups`` (one id per example,
    for example the story a text window came from); those ids are the strata. Without them all
    examples form one stratum, so balanced sampling is a uniform draw.
    """

    name = "next_token"
    input_dtype = torch.long
    uses_model_scores = True
    subsample_strata = True

    def __init__(self, vocabulary_size: int | None = None) -> None:
        self.vocabulary_size = vocabulary_size

    def model_inputs(self, inputs):
        return inputs.long()

    def _flat(self, outputs, targets):
        return outputs.reshape(-1, outputs.shape[-1]), targets.reshape(-1)

    def loss(self, outputs, targets, criterion):
        logits, flat = self._flat(outputs, targets)
        return nn.functional.cross_entropy(logits, flat, ignore_index=NEXT_TOKEN_IGNORE_INDEX)

    def weight(self, targets):
        return int((targets != NEXT_TOKEN_IGNORE_INDEX).sum().item())

    def answers(self, outputs, targets):
        rows, flat = self._flat(outputs, targets)
        measured = flat != NEXT_TOKEN_IGNORE_INDEX
        return rows[measured], flat[measured]

    def correct(self, outputs, targets):
        predicted = outputs.argmax(dim=-1)
        measured = targets != NEXT_TOKEN_IGNORE_INDEX
        hits = ((predicted == targets) & measured).sum().item()
        return int(hits), int(measured.sum().item())

    def strata(self, dataset):
        base, indices = _unwrap(dataset)
        groups = getattr(base, "groups", None)
        if groups is None:
            return torch.zeros(len(dataset), dtype=torch.long)
        values = torch.as_tensor(groups).reshape(-1)
        if indices is not None:
            values = values[torch.as_tensor(indices, dtype=torch.long)]
        return values.long()

    def features(self, dataset):
        rows = torch.zeros(len(dataset), TOKEN_FEATURE_DIM)
        for index in range(len(dataset)):
            tokens = torch.as_tensor(dataset[index][0]).reshape(-1).long()
            counts = torch.bincount(tokens % TOKEN_FEATURE_DIM, minlength=TOKEN_FEATURE_DIM).float()
            rows[index] = counts / counts.sum().clamp_min(1.0)
        return rows

    def example_scores(self, model, dataset, batch_size=64):
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()
        scores: list[torch.Tensor] = []
        try:
            with torch.no_grad():
                for inputs, targets in DataLoader(dataset, batch_size=batch_size):
                    outputs = model(self.model_inputs(inputs.to(device)))
                    logits = outputs.reshape(-1, outputs.shape[-1])
                    per_token = nn.functional.cross_entropy(
                        logits, targets.to(device).reshape(-1),
                        ignore_index=NEXT_TOKEN_IGNORE_INDEX, reduction="none",
                    ).reshape(targets.shape)
                    measured = (targets.to(device) != NEXT_TOKEN_IGNORE_INDEX).float()
                    per_example = per_token.sum(dim=1) / measured.sum(dim=1).clamp_min(1.0)
                    scores.append(per_example.float().cpu())
        finally:
            model.train(was_training)
        return torch.cat(scores) if scores else torch.zeros(0)
