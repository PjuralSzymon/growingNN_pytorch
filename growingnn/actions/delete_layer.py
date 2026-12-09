from collections import defaultdict
from typing import List

from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import GraphStructureQuery, LayerBypassFinder, ModelStructureEditor
from .action import Action


class DelLayer(Action):
    """params: [module], or [module, call] for a module used in several places. Delete one hidden
    module: a layer (linear, convolution, ...), or a module that keeps the shape of its input (a
    norm, a dropout, an activation), whose input then goes straight to its readers;
    ``LayerBypassFinder.how_to_delete`` decides which and how. A module used
    in several places (torchvision's ResNet reuses one ReLU) is deleted from one place, the call
    named by its graph node, and stays for the others. Removing a whole residual branch is
    ``ResidualBlockAction``'s job."""

    def _execute(self, traced: TracedModel):
        if len(self.params) > 1:  # one place of a module used in several places; the module stays
            ModelStructureEditor.delete_one_call(traced, self.params[0], self.params[1])
        else:
            ModelStructureEditor.delete_layer(traced, self.params[0])

    @staticmethod
    def generate_all_actions(traced: TracedModel) -> List[Action]:
        calls = defaultdict(list)  # the places each module is called, read once from the graph
        for node in traced.gm.graph.nodes:
            if node.op == "call_module":
                calls[str(node.target)].append(node)
        actions: List[Action] = []
        for module_id in dict.fromkeys(GraphStructureQuery.get_all_hidden_modules(traced.gm)):
            if len(calls[module_id]) == 1:
                if LayerBypassFinder.how_to_delete(traced, module_id) is not None:
                    actions.append(DelLayer([module_id]))
                continue
            for call in calls[module_id]:  # each place is its own action, so none repeats another
                if LayerBypassFinder.call_keeps_the_shape_of_its_one_input(traced, call):
                    actions.append(DelLayer([module_id, call.name]))
        return actions

    def __str__(self):
        return " ( Delete Layer Action: " + str(self.params) + " ) "
