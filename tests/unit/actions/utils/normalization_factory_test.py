"""Unit tests for ``growingnn.actions.utils.normalization_factory``."""

import torch.nn as nn

from growingnn.actions.utils.normalization_factory import NormalizationFactory


def test_normalization_kind_and_width_for_layer_output_follows_the_layer_and_shape():
    assert NormalizationFactory.normalization_kind_and_width_for_layer_output(nn.Conv2d(3, 8, 3), (2, 8, 5, 5)) == ("BatchNorm2d", 8)
    assert NormalizationFactory.normalization_kind_and_width_for_layer_output(nn.Linear(4, 6), (2, 6)) == ("BatchNorm1d", 6)
    assert NormalizationFactory.normalization_kind_and_width_for_layer_output(nn.Linear(4, 6), (2, 7, 6)) == ("LayerNorm", 6)
    assert NormalizationFactory.normalization_kind_and_width_for_layer_output(nn.ReLU(), (2, 6)) is None


def test_create_builds_the_named_class():
    assert isinstance(NormalizationFactory.create("LayerNorm", 6), nn.LayerNorm)
