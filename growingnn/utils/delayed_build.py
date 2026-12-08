"""Delay building a new layer's weights until its action runs.

An action candidate carries the layer it would insert. Action generation lists every candidate at
once, so if each candidate built its layer, all of their weights would be in memory together: a
2560 x 2560 residual layer for every pair of layers of a transformer does not fit.

``delay_build`` gives the candidate a placeholder instead: a layer of the final class and sizes
created on the ``meta`` device, which allocates no weights. It looks like the real layer (same class,
sizes and printout), so the candidate can be listed, compared and printed. When the action runs,
``build_delayed_layer`` replaces the placeholder with the real layer, made by the usual factory
(for example ``LinearFactory.create_linear``). Only when the layer is built changes, not how.
"""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn


def delay_build(placeholder: Callable[[], nn.Module], build: Callable[[], nn.Module]) -> nn.Module:
    """A placeholder now, the real layer only when the action runs.

    The search generates a huge number of actions; building every candidate's layer would overflow
    memory. So *placeholder* makes a weightless layer of the final class and sizes (on the ``meta``
    device), and :func:`build_delayed_layer` calls *build* for the real one when it is needed.
    """
    with torch.device("meta"):
        layer = placeholder()
    layer._build = build
    return layer


def build_delayed_layer(layer: nn.Module) -> nn.Module:
    """The real layer: built now for a layer made by :func:`delay_build`, the layer itself otherwise."""
    build = getattr(layer, "_build", None)
    return build() if build is not None else layer
