"""Unit tests for ``growingnn.utils.fx.layer_output_resize``."""

import copy

import pytest
import torch
import torch.nn as nn

from growingnn.utils.fx.dry_run import raise_if_network_output_shapes_changed
from growingnn.utils.fx.layer_output_resize import (
    SizeAttributeFinder,
    add_features_to_layer_output,
    can_resize_layer_output,
    copy_features_of_layer_output,
    new_entries_for_role,
    reproject_axis,
    resize_layer_output,
)
from growingnn.utils.quaziIdentity import get_reshsper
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


def test_growing_rescales_weights_with_the_quasi_identity():
    """
    Growing a layer from 6 to 9 neurons re-projects its rows and the next layer's columns with
    get_reshsper, as before the width groups; per-feature values keep their size.
    """
    # Arrange
    traced = TracedModel.create(nn.Sequential(nn.Linear(4, 6), nn.BatchNorm1d(6), nn.Linear(6, 3)), (2, 4))
    old_rows = traced.gm.get_submodule("0").weight.detach().clone()
    old_columns = traced.gm.get_submodule("2").weight.detach().clone()
    reshaper = get_reshsper(6, 9)

    # Act
    resize_layer_output(traced.gm, traced.layer_output_group("0"), 9)

    # Assert
    assert torch.allclose(traced.gm.get_submodule("0").weight, reshaper.T @ old_rows)
    assert torch.allclose(traced.gm.get_submodule("2").weight, old_columns @ reshaper)
    assert torch.allclose(traced.gm.get_submodule("1").running_var, torch.ones(9))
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


@pytest.mark.parametrize("mode", ["eval", "train"])
def test_adding_features_keeps_the_old_weights_and_the_output(mode):
    """
    Adding features to a layer followed by BatchNorm with trained values leaves the old weights and
    the network's output as they were, in evaluation and in training mode, and the new features
    are not copies of old ones.
    """
    # Arrange
    torch.manual_seed(0)
    traced = TracedModel.create(nn.Sequential(nn.Linear(4, 6), nn.BatchNorm1d(6), nn.ReLU(), nn.Linear(6, 3)), (2, 4))
    norm = traced.gm.get_submodule("1")
    with torch.no_grad():
        norm.running_mean.normal_()
        norm.running_var.uniform_(0.5, 2.0)
        norm.weight.normal_(1.0, 0.3)
        norm.bias.normal_(0.0, 0.3)
    getattr(traced.gm, mode)()
    old_rows = traced.gm.get_submodule("0").weight.detach().clone()
    old_columns = traced.gm.get_submodule("3").weight.detach().clone()
    inputs = torch.randn(8, 4)
    with torch.no_grad():
        before = traced.gm(inputs)

    # Act
    add_features_to_layer_output(traced.gm, traced.layer_output_group("0"), 12)

    # Assert
    first, last = traced.gm.get_submodule("0"), traced.gm.get_submodule("3")
    with torch.no_grad():
        torch.testing.assert_close(traced.gm(inputs), before, rtol=0, atol=1e-6)
    assert torch.equal(first.weight[:6], old_rows)
    assert torch.equal(last.weight[:, :6], old_columns)
    assert torch.count_nonzero(last.weight[:, 6:]) == 0
    assert torch.linalg.matrix_rank(first.weight.detach()) == 4  # as many different rows as inputs allow
    assert not any(torch.equal(new, old) for new in first.weight[6:] for old in old_rows)


def test_adding_features_refuses_a_size_that_is_not_larger():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))

    with pytest.raises(ValueError):
        add_features_to_layer_output(traced.gm, traced.layer_output_group("l2"), 10)


def test_reproject_axis_shrinks_and_grows_the_same_way():
    """
    Shrinking and growing use the same quasi-identity; integer entries take the nearest old feature.
    """
    # Arrange
    tensor = torch.arange(12, dtype=torch.float32).reshape(2, 6)

    # Act
    shrunk = reproject_axis(tensor, 1, 4)
    grown = reproject_axis(tensor, 1, 9)
    integers = reproject_axis(torch.arange(6), 0, 9)

    # Assert
    assert torch.allclose(shrunk, tensor @ get_reshsper(6, 4))
    assert torch.allclose(grown, tensor @ get_reshsper(6, 9))
    assert integers.tolist() == get_reshsper(6, 9).argmax(dim=0).tolist()


def test_growing_more_than_twice_keeps_per_feature_values_and_integers_defined():
    """Past 2x some new features get no old feature from the reshaper; they take the nearest one."""
    running_variance = reproject_axis(torch.full((8,), 2.0), 0, 32, average=True)
    indices = reproject_axis(torch.arange(8), 0, 32)

    torch.testing.assert_close(running_variance, torch.full((32,), 2.0))
    assert indices.tolist() == sorted(indices.tolist()) and set(indices.tolist()) == set(range(8))


class _Residual(nn.Module):
    """``block`` reads the width it makes, and two layers make it together."""

    def __init__(self):
        super().__init__()
        self.enter, self.block, self.leave = nn.Linear(6, 8), nn.Linear(8, 8), nn.Linear(8, 3)

    def forward(self, x):
        x = self.enter(x)
        return self.leave(x + torch.tanh(self.block(x)))


def _with_copies(traced, new_size, difference):
    grown = copy.deepcopy(traced)
    copy_features_of_layer_output(grown.gm, grown.layer_output_group("enter"), new_size, difference, seed=3)
    return grown.gm


def test_the_changes_of_the_copies_cancel_out_and_are_as_long_as_the_feature():
    """``enter`` and ``block`` make the width together, so the changes of both together are as long as the
    weights of both together. ``block`` also reads the width, so its change has the new shape on both axes."""
    # Arrange
    model = _Residual()
    feature_sizes = torch.cat((model.enter.weight, model.block.weight), 1).norm(dim=1).detach()
    traced = TracedModel.create(model, (1, 6))

    # Act
    exact, different = (dict(_with_copies(traced, 16, difference).named_parameters()) for difference in (0.0, 1.0))
    changes = {name: (different[name] - exact[name]).detach() for name in exact}

    # Assert
    assert {name for name, change in changes.items() if change.abs().max() > 0} == {"enter.weight", "block.weight"}
    assert changes["enter.weight"].shape == (16, 6) and changes["block.weight"].shape == (16, 16)
    for name in ("enter.weight", "block.weight"):
        torch.testing.assert_close(changes[name][0::2], -changes[name][1::2])
    of_the_block = 2 * changes["block.weight"][:, 0::2]  # every copy is read with half of the old weight
    torch.testing.assert_close(torch.cat((changes["enter.weight"], of_the_block), 1).norm(dim=1), feature_sizes.repeat_interleave(2))


def test_the_difference_scales_the_changes_and_a_small_one_hardly_changes_the_output():
    traced, inputs = TracedModel.create(_Residual(), (1, 6)), torch.randn(32, 6)

    exact, small, full = (_with_copies(traced, 12, difference) for difference in (0.0, 0.01, 1.0))

    torch.testing.assert_close(small.enter.weight - exact.enter.weight, 0.01 * (full.enter.weight - exact.enter.weight), atol=1e-6, rtol=1e-3)
    with torch.no_grad():
        before = traced.gm(inputs)
        torch.testing.assert_close(exact(inputs), before)
        assert (small(inputs) - before).norm() < 1e-3 * before.norm()


def test_copying_features_refuses_a_size_that_is_not_larger():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))

    with pytest.raises(ValueError):
        copy_features_of_layer_output(traced.gm, traced.layer_output_group("l2"), 10, difference=0.1)
