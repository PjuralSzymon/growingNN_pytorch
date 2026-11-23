"""Helpers for regression scripts that grow and shrink linear layers (layer_resize_*.py)."""

from __future__ import annotations

import torch.fx as fx
import torch.nn as nn

from growingnn.core.logger import logger
from growingnn.utils.fx_graph_drawer import draw_filtered_fx_graph, draw_torch_fx_graph
from tests.regression.regression_utils import FOLDER_NAME, log_regression_action_error


def find_head_linear_name(gm: fx.GraphModule) -> str | None:
    """Name of the layer whose result the network returns (the class count is pinned there)."""
    output = next(node for node in gm.graph.nodes if node.op == "output")
    source = output.all_input_nodes[0]
    return str(source.target) if source.op == "call_module" else None


def log_linear_widths(gm: fx.GraphModule, *, tag: str) -> None:
    widths = {name: (module.in_features, module.out_features)
              for name, module in gm.named_modules() if isinstance(module, nn.Linear)}
    logger.info("[%s] linear widths (in, out): %s", tag, widths)


def draw_step_graphs(gm: fx.GraphModule, step: int, *, error: bool = False) -> None:
    suffix = f"_error{step}" if error else str(step)
    draw_filtered_fx_graph(gm, f"{FOLDER_NAME}/fx_graph_simplified{suffix}", fmt="pdf")
    draw_torch_fx_graph(gm, f"{FOLDER_NAME}/fx_graph{suffix}", fmt="pdf")


def fail_action_context(gm: fx.GraphModule, chosen, *, step: int, **context) -> None:
    """Log the failing action with its context and draw the graph it broke."""
    draw_step_graphs(gm, step, error=True)
    log_regression_action_error(gm, chosen, step=step, **context)


def check_head_keeps_class_count(
    gm: fx.GraphModule, class_count: int, *, head_name: str | None, step: int
) -> bool:
    """True when the output layer still produces *class_count* outputs."""
    head = gm.get_submodule(head_name) if head_name else None
    if isinstance(head, nn.Linear) and head.out_features == class_count:
        return True
    logger.error("HEAD BROKEN at step %s: %s, expected %s outputs", step, head, class_count)
    return False
