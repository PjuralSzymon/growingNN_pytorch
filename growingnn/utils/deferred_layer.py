"""Layers that are described when an action is listed and built when the action runs.

Action generation lists every candidate at once, and a candidate that carries a built layer holds
its weights: a 2560 x 2560 residual layer for every pair of layers of a transformer does not fit in
memory. A deferred layer is a module of the final class and sizes on the ``meta`` device (no weights
allocated) that remembers how to build the real layer.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn


def deferred(shell: Callable[[], nn.Module], build: Callable[[], nn.Module]) -> nn.Module:
    """A weightless module made by *shell* (it keeps its class, sizes and repr) that
    :func:`materialize` replaces with the module *build* returns."""
    with torch.device("meta"):
        module = shell()
    module._build = build
    return module


def materialize(layer: nn.Module) -> nn.Module:
    """The real layer: built now for a deferred layer, the layer itself otherwise."""
    build = getattr(layer, "_build", None)
    return build() if build is not None else layer
