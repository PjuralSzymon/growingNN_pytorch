"""Check an architecture edit by running the network."""

from __future__ import annotations

import torch
import torch.fx as fx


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
