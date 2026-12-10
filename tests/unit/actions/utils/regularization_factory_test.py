"""Unit tests for ``growingnn.actions.utils.regularization_factory``."""

import torch
import torch.nn as nn

from growingnn.actions.utils.regularization_factory import RegularizationFactory
from growingnn.utils.fx.node_analysis import acts_as_dropout


def test_create_dropout_returns_dropout_for_rank2_shape():
    """
    create_dropout should build nn.Dropout for 2D activation shapes.
    """
    # Arrange / Act
    layer = RegularizationFactory.create_dropout((2, 16), p=0.3)

    # Assert
    assert isinstance(layer, nn.Dropout)
    assert layer.p == 0.3


def test_create_dropout_returns_dropout2d_for_rank4_shape():
    """
    create_dropout should build nn.Dropout2d for 4D activation shapes.
    """
    # Arrange / Act
    layer = RegularizationFactory.create_dropout((2, 8, 7, 7), p=0.25)

    # Assert
    assert isinstance(layer, nn.Dropout2d)
    assert layer.p == 0.25


def test_create_dropout_returns_elementwise_dropout_for_sequences_and_volumes():
    """
    create_dropout should build element-wise nn.Dropout for (batch, length, features) and 5-D shapes.
    """
    # Arrange / Act
    layers = [RegularizationFactory.create_dropout(shape, p=0.2) for shape in ((2, 8, 7), (2, 3, 4, 5, 6))]

    # Assert
    assert all(type(layer) is torch.nn.Dropout and layer.p == 0.2 for layer in layers)


def test_dropout_is_recognized_by_behaviour_not_by_class():
    """
    acts_as_dropout should accept any module that is identity in eval mode and random in train mode.
    """
    # Arrange
    class MyDropout(torch.nn.Module):
        def forward(self, x):
            return torch.nn.functional.dropout(x, 0.5, self.training)

    # Act / Assert
    assert acts_as_dropout(MyDropout(), (4, 16))
    assert acts_as_dropout(torch.nn.Dropout1d(0.3), (4, 8, 16))
    assert not acts_as_dropout(torch.nn.ReLU(), (4, 16))
    assert not acts_as_dropout(torch.nn.Linear(16, 16), (4, 16))
