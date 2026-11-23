"""Unit tests for ``growingnn.actions.utils.group_resize``."""

import pytest
import torch
import torch.nn as nn

from growingnn.actions.utils.group_resize import can_resize_group, resize_group, size_attributes
from growingnn.actions.utils.group_resize import _constructor_arguments
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from tests.model_factory import ModelFactory


def _attributes(module):
    return size_attributes(type(module), _constructor_arguments(module))


def test_size_attributes_of_a_square_linear_layer_are_told_apart():
    found = _attributes(nn.Linear(8, 8))

    assert found[("weight", 0)] == [("out_features", None)]
    assert found[("weight", 1)] == [("in_features", None)]
    assert found[("bias", 0)] == [("out_features", None)]


def test_size_attributes_of_convolution_and_norms():
    assert _attributes(nn.Conv1d(4, 4, 3))[("weight", 0)] == [("out_channels", None)]
    assert _attributes(nn.BatchNorm2d(6))[("running_var", 0)] == [("num_features", None)]
    assert _attributes(nn.LayerNorm(6))[("weight", 0)] == [("normalized_shape", 0)]


def test_shrinking_below_the_minimum_is_refused():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))
    group = traced.layer_output_group("l2")

    assert can_resize_group(traced.gm, group, config.MINIMUM_MATRIX_SIZE_FOR_NEURONS_REMOVAL)
    assert not can_resize_group(traced.gm, group, config.MINIMUM_MATRIX_SIZE_FOR_NEURONS_REMOVAL - 1)
    assert not can_resize_group(traced.gm, group, group.size)


def test_pinned_group_cannot_be_resized():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))

    with pytest.raises(ValueError):
        resize_group(traced.gm, traced.layer_output_group("l3"), 20)


def test_square_layer_resized_on_one_axis_keeps_the_other_attribute():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))

    resize_group(traced.gm, traced.layer_output_group("l2"), 7)

    assert (traced.gm.l2.in_features, traced.gm.l2.out_features) == (10, 7)
    assert (traced.gm.l3.in_features, traced.gm.l3.out_features) == (7, 10)
    assert traced.gm(torch.randn(2, 4)).shape == (2, 10)
