"""Factory for building layers from :class:`Layer_Type` (stubs; fill in init logic later)."""

from __future__ import annotations

from enum import Enum

import torch.nn as nn

import growingnn.core.config as config
from growingnn.utils import quaziIdentity


class Layer_Type(Enum):
    ZERO = 1
    EYE = 3


class LinearFactory:

    @staticmethod
    def create_linear(in_features: int, out_features: int, type: Layer_Type) -> nn.Linear:
        if type == Layer_Type.ZERO:
            return LinearFactory.create_zero_linear(in_features, out_features)
        elif type == Layer_Type.EYE:
            return LinearFactory.create_eye_linear(in_features, out_features)
        else:
            raise ValueError(f"Unsupported layer type: {type}")

    @staticmethod
    def create_zero_linear(in_features: int, out_features: int) -> nn.Linear:
        layer = nn.Linear(in_features, out_features)
        layer.weight.data.zero_()
        layer.bias.data.zero_()
        return layer

    @staticmethod
    def create_eye_linear(in_features: int, out_features: int) -> nn.Linear:
        layer = nn.Linear(in_features, out_features)
        quaziIdentity.fill_with_eye_stretch(layer.weight)
        layer.bias.data.zero_()
        return layer

class ConvFactory:

    @staticmethod
    def create_zero_conv(in_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int) -> nn.Conv2d:
        layer = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        layer.weight.data.zero_()
        layer.bias.data.zero_()
        return layer

    @staticmethod
    def create_eye_conv(
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, ...],
        stride: int | tuple[int, ...],
        padding: int | tuple[int, ...],
    ) -> nn.Conv2d:
        # The quasi-identity between channels at the kernel centre (0 elsewhere).
        layer = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        quaziIdentity.fill_with_eye_stretch(layer.weight)
        layer.bias.data.zero_()
        return layer

    @staticmethod
    def create_zero_conv_before_linear(in_channels: int, out_channels: int, kernel_size: int, stride: int, padding: int) -> nn.Conv2d:
        layer = ConvFactory.create_zero_conv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding
        )
        if config.RES_CONV_TO_LINEAR_GLOBAL_POOL_TYPE == "max":
            pool = nn.AdaptiveMaxPool2d(1)
        else:
            pool = nn.AdaptiveAvgPool2d(1)
        layer = nn.Sequential(
            layer,
            pool,
            nn.Flatten(start_dim=1),
        )
        return layer


class FeatureLayerFactory:

    @staticmethod
    def create_layer_over_features(
        shape: tuple[int, ...], feature_axis: int, out_features: int, type: Layer_Type,
    ) -> nn.Module | None:
        """A layer that mixes the features of each position of a tensor of *shape* and reads no other
        position: a linear layer when the features are on the last axis, a 1x1 convolution for an
        image (batch, channels, height, width). None for other layouts."""
        in_features = shape[feature_axis]
        if feature_axis == len(shape) - 1:
            return LinearFactory.create_linear(in_features, out_features, type)
        if feature_axis == 1 and len(shape) == 4:
            create = ConvFactory.create_zero_conv if type == Layer_Type.ZERO else ConvFactory.create_eye_conv
            return create(in_features, out_features, kernel_size=1, stride=1, padding=0)
        return None
