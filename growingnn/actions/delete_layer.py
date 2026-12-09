from typing import List

from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import LayerBypassFinder, ModelStructureEditor, ModuleResolver
from growingnn.utils.fx.sum_nodes import is_merge_branch_layer
from .action import Action


def _readers_accept_the_input_width(traced: TracedModel, layer_id: str,
                                    output_shapes: dict[str, tuple[int, ...]],
                                    input_shapes: dict[str, tuple[int, ...]]) -> bool:
    """Deleting a layer feeds its input to everything that read its output. That is fine when the
    layer keeps the width, when it is a merge branch (it leaves its sum, nothing reads its input
    instead), or when the graph accepts another size for its output."""
    if input_shapes.get(layer_id) == output_shapes.get(layer_id):
        return True
    if is_merge_branch_layer(ModuleResolver.find_call_module(traced.gm.graph.nodes, layer_id)):
        return True
    return traced.layer_output_size_can_change(layer_id)


class DelLayer(Action):
    def _execute(self, traced: TracedModel):
        ModelStructureEditor.delete_layer(traced, self.params[0])

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def generate_all_actions(traced: TracedModel) -> List[Action]:
        output_shapes, input_shapes = traced.shapes()
        actions: List[Action] = []
        for layer_id in traced.hidden_layers():
            if (LayerBypassFinder.can_delete_layer_by_connecting_layers_before_to_layers_after(traced, layer_id)
                    and _readers_accept_the_input_width(traced, layer_id, output_shapes, input_shapes)):
                actions.append(DelLayer([layer_id]))
        return actions

    def __str__(self):
        return " ( Delete Layer Action: " + str(self.params) + " ) "
