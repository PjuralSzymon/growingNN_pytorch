"""Check an architecture edit by running the network."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.fx as fx

if TYPE_CHECKING:
    from growingnn.core.traced_model import TracedModel


def output_shapes(gm: fx.GraphModule, probe: torch.Tensor):
    """Shapes of the network's output(s) for *probe*, computed in evaluation mode."""
    was_training = gm.training
    gm.eval()
    try:
        with torch.no_grad():
            out = gm(probe)
    finally:
        gm.train(was_training)
    if isinstance(out, (tuple, list)):
        return tuple(tuple(item.shape) for item in out)
    return tuple(out.shape)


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
