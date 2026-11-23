"""Factories for shape-preserving regularization modules."""

from __future__ import annotations

import torch.nn as nn


class RegularizationFactory:
    @staticmethod
    def create_dropout(shape: tuple[int, ...], p: float) -> nn.Module:
        """Channel dropout (Dropout2d) for image maps (batch, channels, height, width); element-wise
        dropout for every other activation, whatever its rank."""
        if len(shape) == 4:
            return nn.Dropout2d(p)
        return nn.Dropout(p)
