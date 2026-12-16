"""Run the network on a probe: in evaluation mode, and to check an architecture edit."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Iterator

import torch
import torch.fx as fx
import torch.nn as nn

if TYPE_CHECKING:
    from growingnn.core.traced_model import TracedModel


@contextlib.contextmanager
def evaluation_mode(module: nn.Module) -> Iterator[None]:
    """Run the block with *module* in evaluation mode and without gradients, then restore its mode.
    Every probe run uses it, so dropout and batch statistics never change what a probe measures."""
    was_training = module.training
    module.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        module.train(was_training)


def output_shapes(gm: fx.GraphModule, probe: torch.Tensor):
    """Shapes of the network's output(s) for *probe*, computed in evaluation mode."""
    with evaluation_mode(gm):
        out = gm(probe)
    if isinstance(out, (tuple, list)):
        return tuple(tuple(item.shape) for item in out)
    return tuple(out.shape)


def network_output_has_an_axis_of_size(traced: TracedModel, size: int) -> bool:
    """True when an output of the network has an axis of *size* besides the batch axis."""
    shapes = traced.network_output_shapes
    if shapes and not isinstance(shapes[0], tuple):
        shapes = (shapes,)
    return any(size in shape[1:] for shape in shapes)


def raise_if_network_output_shapes_changed(traced: TracedModel) -> None:
    """Run the probe through the whole network after an edit. A layer that no longer fits raises
    in the forward pass; output shapes that differ from the ones measured when *traced* was
    created raise RuntimeError. Raising here, where the action is known, is clearer than failing
    in the next training step."""
    shapes = output_shapes(traced.gm, traced.probe())
    if shapes != traced.network_output_shapes:
        raise RuntimeError(
            f"the network's output shapes changed from {traced.network_output_shapes} to {shapes}"
        )
