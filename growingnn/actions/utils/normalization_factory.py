"""Factory for normalization layers that fit a layer's output."""

from __future__ import annotations

import torch.nn as nn

_NORMALIZATION_CLASSES = {'BatchNorm1d': nn.BatchNorm1d, 'BatchNorm2d': nn.BatchNorm2d,
                          'BatchNorm3d': nn.BatchNorm3d, 'LayerNorm': nn.LayerNorm}


class NormalizationFactory:
    @staticmethod
    def normalization_kind_and_width_for_layer_output(module: nn.Module, shape: tuple[int, ...]) -> tuple[str, int] | None:
        """Normalization kind and width that fit the output *shape* of *module*, or None.

        Convolutions get the BatchNorm of their dimension over channels. A linear layer with a
        (batch, features) output gets BatchNorm1d; with a longer (batch, ..., features) output,
        such as a sequence, LayerNorm over the features.
        """
        if isinstance(module, nn.Conv1d) and len(shape) == 3:
            return 'BatchNorm1d', shape[1]
        if isinstance(module, nn.Conv2d) and len(shape) == 4:
            return 'BatchNorm2d', shape[1]
        if isinstance(module, nn.Conv3d) and len(shape) == 5:
            return 'BatchNorm3d', shape[1]
        if isinstance(module, nn.Linear):
            if len(shape) == 2:
                return 'BatchNorm1d', shape[1]
            if len(shape) > 2:
                return 'LayerNorm', shape[-1]
        return None

    @staticmethod
    def create(kind: str, width: int) -> nn.Module:
        """A new normalization layer of *kind* with PyTorch's default initialization."""
        return _NORMALIZATION_CLASSES[kind](width)
