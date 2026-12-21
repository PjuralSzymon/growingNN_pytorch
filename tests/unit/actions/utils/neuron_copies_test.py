"""Unit tests for ``growingnn.actions.utils.neuron_copies``."""

import pytest
import torch
import torch.nn as nn

from growingnn.actions.utils.neuron_copies import NeuronCopies
from growingnn.core.traced_model import TracedModel
from tests.model_factory import ModelFactory


class _Residual(nn.Module):
    """``block`` reads the width it makes, and three layers make it together."""

    def __init__(self):
        super().__init__()
        self.enter, self.block, self.leave = nn.Linear(6, 8), nn.Linear(8, 8), nn.Linear(8, 3)

    def forward(self, x):
        x = self.enter(x)
        return self.leave(x + torch.tanh(self.block(x)))


def test_the_changes_of_the_copies_cancel_out_and_are_as_long_as_the_feature():
    """``enter`` and ``block`` make the width together, so the changes of both together are as long as the
    weights of both together. ``block`` also reads the width, so its change has the new shape on both axes."""
    model = _Residual()
    feature_sizes = torch.cat((model.enter.weight, model.block.weight), 1).norm(dim=1).detach()
    traced = TracedModel.create(model, (1, 6))

    changes = NeuronCopies.add_to(traced.gm, traced.layer_output_group("enter"), 16, seed=3).changes

    assert {name: tuple(change.shape) for name, change in changes.items()} == {"enter.weight": (16, 6), "block.weight": (16, 16)}
    for change in changes.values():
        assert change.abs().max() > 0
        torch.testing.assert_close(change[0::2], -change[1::2])
    of_the_block = 2 * changes["block.weight"][:, 0::2]  # every copy is read with half of the old weight
    torch.testing.assert_close(torch.cat((changes["enter.weight"], of_the_block), 1).norm(dim=1), feature_sizes.repeat_interleave(2))


def test_the_difference_scales_the_changes_and_a_small_one_hardly_changes_the_output():
    traced, inputs = TracedModel.create(_Residual(), (1, 6)), torch.randn(32, 6)
    with torch.no_grad():
        before = traced.gm(inputs)
    copies = NeuronCopies.add_to(traced.gm, traced.layer_output_group("enter"), 12, seed=3)
    exact = traced.gm.enter.weight.detach().clone()

    copies.make_different(0.01)

    torch.testing.assert_close(traced.gm.enter.weight.detach() - exact, 0.01 * copies.changes["enter.weight"], atol=1e-6, rtol=1e-3)
    with torch.no_grad():
        assert (traced.gm(inputs) - before).norm() < 1e-3 * before.norm()


def test_copying_neurons_refuses_a_size_that_is_not_larger():
    traced = TracedModel.create(ModelFactory.simple_chain_3(neurons=10), (1, 4))

    with pytest.raises(ValueError):
        NeuronCopies.add_to(traced.gm, traced.layer_output_group("l2"), 10)
