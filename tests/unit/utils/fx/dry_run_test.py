"""Unit tests for ``growingnn.utils.fx.dry_run``: the check after an architecture edit."""

import pytest
import torch.nn as nn

from growingnn.utils.fx.dry_run import network_output_has_an_axis_of_size, raise_if_network_output_shapes_changed
from growingnn.core.traced_model import TracedModel
from tests.model_factory import ModelFactory


def test_network_output_shapes_are_measured_once_and_kept_after_invalidate():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))

    traced.invalidate()

    assert traced.network_output_shapes == (1, 10)


def test_check_passes_when_the_network_is_unchanged():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))

    raise_if_network_output_shapes_changed(traced)


def test_check_raises_when_the_network_output_shape_changes():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))
    setattr(traced.gm, "l3", nn.Linear(10, 3))

    with pytest.raises(RuntimeError, match="output shapes changed"):
        raise_if_network_output_shapes_changed(traced)


def test_check_raises_when_a_layer_inside_no_longer_fits():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))
    setattr(traced.gm, "l3", nn.Linear(5, 10))

    with pytest.raises(RuntimeError):
        raise_if_network_output_shapes_changed(traced)


def test_network_output_has_an_axis_of_size_ignores_the_batch_axis():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))

    assert network_output_has_an_axis_of_size(traced, 10)
    assert not network_output_has_an_axis_of_size(traced, 1)
    assert not network_output_has_an_axis_of_size(traced, 4)


def test_network_output_has_an_axis_of_size_looks_at_every_output():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))
    traced.network_output_shapes = ((1, 10), (1, 7, 3))

    assert network_output_has_an_axis_of_size(traced, 7)
    assert not network_output_has_an_axis_of_size(traced, 5)
