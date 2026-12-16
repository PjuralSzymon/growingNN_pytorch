"""Unit tests for ``growingnn.utils.fx.layer_outputs``: the axis that holds the features."""

import torch
import torch.nn as nn

from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import ModuleResolver


class EmbeddingThenLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(20, 8)
        self.head = nn.Linear(8, 20)

    def forward(self, tokens):
        return self.head(self.embed(tokens))


class ConvolutionThenLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.head = nn.Linear(8 * 64, 5)

    def forward(self, x):
        return self.head(self.conv(x).flatten(1))


def _feature_axis(traced: TracedModel, node_name: str) -> int | None:
    return traced.layer_outputs().feature_axis(ModuleResolver.find_node(traced.gm, node_name))


def test_features_are_on_the_last_axis_of_a_sequence():
    traced = TracedModel.create(EmbeddingThenLinear(), (1, 8), torch.long)  # as many tokens as features

    assert _feature_axis(traced, "embed") == 2


def test_features_are_the_channels_of_an_image():
    traced = TracedModel.create(ConvolutionThenLinear(), (1, 3, 8, 8))

    assert _feature_axis(traced, "conv") == 1


def test_the_network_input_has_no_axis_made_by_weights():
    traced = TracedModel.create(ConvolutionThenLinear(), (1, 3, 8, 8))

    assert _feature_axis(traced, "x") is None
