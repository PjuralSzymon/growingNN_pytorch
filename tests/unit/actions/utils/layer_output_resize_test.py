"""Unit tests for ``growingnn.actions.utils.layer_output_resize``."""

import pytest
import torch
import torch.nn as nn

from growingnn.utils.fx.dry_run import raise_if_network_output_shapes_changed
from growingnn.actions.utils.layer_output_resize import (
    can_resize_layer_output,
    resize_layer_output,
)
from growingnn.actions.utils.layer_output_resize import (
    SizeAttributeFinder,
    new_entries_for_role,
)
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from tests.model_factory import ModelFactory


def _attributes(module):
    return SizeAttributeFinder.size_attributes(type(module), SizeAttributeFinder.constructor_arguments(module))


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

    assert can_resize_layer_output(group, config.MINIMUM_MATRIX_SIZE_FOR_NEURONS_REMOVAL)
    assert not can_resize_layer_output(group, config.MINIMUM_MATRIX_SIZE_FOR_NEURONS_REMOVAL - 1)
    assert not can_resize_layer_output(group, group.size)


def test_pinned_group_cannot_be_resized():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))

    with pytest.raises(ValueError):
        resize_layer_output(traced.gm, traced.layer_output_group("l3"), 20)


def test_square_layer_resized_on_one_axis_keeps_the_other_attribute():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))

    resize_layer_output(traced.gm, traced.layer_output_group("l2"), 7)

    assert (traced.gm.l2.in_features, traced.gm.l2.out_features) == (10, 7)
    assert (traced.gm.l3.in_features, traced.gm.l3.out_features) == (7, 10)
    assert traced.gm(torch.randn(2, 4)).shape == (2, 10)


class _OptionsLinear(nn.Module):
    """A layer that keeps a constructor argument that cannot be hashed."""

    def __init__(self, in_features, out_features, options):
        super().__init__()
        self.in_features, self.out_features, self.options = in_features, out_features, options
        self.weight = nn.Parameter(torch.randn(out_features, in_features))

    def forward(self, x):
        return nn.functional.linear(x, self.weight) * self.options["scale"]


def test_layer_with_an_unhashable_constructor_argument_is_resized():
    model = nn.Sequential(_OptionsLinear(4, 6, {"scale": 0.5}), nn.ReLU(), _OptionsLinear(6, 3, {"scale": 2.0}))
    traced = TracedModel.create(model, (1, 4))

    resize_layer_output(traced.gm, traced.layer_output_group("0"), 9)
    raise_if_network_output_shapes_changed(traced)

    first, second = traced.gm.get_submodule("0"), traced.gm.get_submodule("2")
    assert (first.out_features, second.in_features) == (9, 9)
    assert traced.gm(torch.randn(2, 4)).shape == (2, 3)


def test_new_entries_for_role_follow_the_role():
    traced = TracedModel.create(nn.Sequential(nn.Linear(4, 6), nn.BatchNorm1d(6), nn.Linear(6, 3)), (2, 4))
    layer_output = traced.layer_output_group("0")
    params = {param.name: param for param in layer_output.params()}

    def entries(name):
        return new_entries_for_role(traced.gm.get_parameter(name) if "running" not in name
                                    else traced.gm.get_buffer(name), [2, 4], params[name], layer_output)

    assert entries("0.weight").abs().sum() > 0
    assert torch.all(entries("2.weight") == 0)
    assert torch.all(entries("1.running_var") == 1)
