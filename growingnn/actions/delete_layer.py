from collections.abc import Collection
from typing import List

from torch import fx, nn

from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import (
    LayerShapeAnalyser,
    GraphStructureQuery,
    ModelStructureEditor,
)
from growingnn.utils.fx.graph_editor import (
    branch_only_bypass_compatible,
    compute_bypass_matching,
)
from growingnn.utils.fx.sum_nodes import is_merge_branch_layer
from .action import Action


def _find_layer_node(gm: fx.GraphModule, layer_id: str) -> fx.Node:
    return next(
        n for n in gm.graph.nodes
        if n.op == "call_module" and n.target == layer_id
    )


def can_bypass_delete_layer(
    model: nn.Module | fx.GraphModule,
    layer_id: str,
    output_shapes: dict[str, tuple[int, ...]] | None = None,
    input_shapes: dict[str, tuple[int, ...]] | None = None,
    input_shape: tuple[int, ...] | None = None,
    layers: Collection[str] | None = None,
) -> bool:
    """Return True when each successor can be fed by one shape-compatible predecessor.

    *layers* are the modules that act as layers; without them they are found by running the
    graph on a random input of *input_shape*.
    """
    gm = model if isinstance(model, fx.GraphModule) else fx.symbolic_trace(model)
    if output_shapes is None or input_shapes is None:
        output_shapes, input_shapes = LayerShapeAnalyser.collect_layer_shapes(
            gm, input_shape=input_shape
        )
    if layers is None:
        layers = TracedModel.create(gm, input_shape).layers()
    layer_node = _find_layer_node(gm, layer_id)
    if is_merge_branch_layer(layer_node):
        return bool(layer_node.all_input_nodes)
    input_layers = GraphStructureQuery.get_input_layers(layer_id, gm, layers)
    output_layers = GraphStructureQuery.get_output_layers(layer_id, gm, layers)
    if not input_layers:
        return False
    if not output_layers:
        return branch_only_bypass_compatible(layer_node, input_shapes)
    return compute_bypass_matching(input_layers, output_layers, output_shapes, input_shapes) is not None


def _readers_accept_the_input_width(traced: TracedModel, layer_id: str,
                                    output_shapes: dict[str, tuple[int, ...]],
                                    input_shapes: dict[str, tuple[int, ...]]) -> bool:
    """Deleting a layer feeds its input to everything that read its output. When the layer
    changes the width, that works only if nothing on the way to the next layers fixes the width
    (a reshape to attention heads does) and the width does not reach the model's output."""
    if input_shapes.get(layer_id) == output_shapes.get(layer_id):
        return True
    if is_merge_branch_layer(_find_layer_node(traced.gm, layer_id)):
        return True  # the branch is removed from its sum, nothing reads its input instead
    group = traced.layer_output_group(layer_id)
    return group is not None and not group.blocked and not group.pinned


class DelLayer(Action):
    def _execute(self, traced: TracedModel):
        ModelStructureEditor.delete_layer(traced.gm, self.params[0], example=traced.probe())

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def generate_all_actions(traced: TracedModel) -> List[Action]:
        gm = traced.gm
        output_shapes, input_shapes = traced.shapes()
        actions: List[Action] = []
        for layer_id in dict.fromkeys(traced.hidden_modules()):
            if (can_bypass_delete_layer(gm, layer_id, output_shapes, input_shapes, layers=traced.layers())
                    and _readers_accept_the_input_width(traced, layer_id, output_shapes, input_shapes)):
                actions.append(DelLayer([layer_id]))
        return actions

    def __str__(self):
        return " ( Delete Layer Action: " + str(self.params) + " ) "


def explain_delete_layer_blockers(
    graph: TracedModel,
) -> list[tuple[str, str]]:
    """Return (layer_id, reason) for hidden modules that cannot be deleted."""
    gm = graph.gm
    output_shapes, input_shapes = graph.shapes()
    blockers: list[tuple[str, str]] = []
    for layer_id in dict.fromkeys(graph.hidden_modules()):
        if can_bypass_delete_layer(gm, layer_id, output_shapes, input_shapes, layers=graph.layers()):
            continue
        layer_node = _find_layer_node(gm, layer_id)
        if is_merge_branch_layer(layer_node):
            blockers.append((layer_id, "merge branch without FX input"))
            continue
        input_layers = GraphStructureQuery.get_input_layers(layer_id, gm, graph.layers())
        output_layers = GraphStructureQuery.get_output_layers(layer_id, gm, graph.layers())
        if not input_layers:
            blockers.append((layer_id, "no editable predecessors"))
            continue
        if not output_layers:
            if not branch_only_bypass_compatible(layer_node, input_shapes):
                blockers.append((layer_id, "no shape-compatible branch-only bypass"))
            continue
        matching = compute_bypass_matching(input_layers, output_layers, output_shapes, input_shapes)
        blockers.append((
            layer_id,
            f"no shape-compatible matching in={input_layers} out={output_layers} got={matching}",
        ))
    return blockers
