import math
from typing import List

from growingnn.actions.utils.layer_Factory import FeatureLayerFactory
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import LayerShapeAnalyser, ModelStructureEditor, ModuleResolver
from growingnn.utils.fx.position_average import is_plain_position_average
from .action import Action, Layer_Type


class AddAttentionWeights(Action):
    """params: [graph node of the average, query layer, query name, key layer, key name].

    A plain average over positions becomes a weighted one, with weights from the data: attention with
    one head. The query starts at zero, so all weights are equal and the output is kept.
    """

    def _execute(self, traced: TracedModel):
        average_name, query, query_name, key, key_name = self.params
        average = ModuleResolver.find_node(traced.gm, average_name)
        ModelStructureEditor.add_query_and_key_to_position_average(traced.gm, average, query, query_name, key, key_name)

    @staticmethod
    def generate_all_actions(traced: TracedModel) -> List[Action]:
        """One per average over positions that has no query and key yet."""
        gm = traced.gm
        traced.shapes()  # fills the node shape metadata that node_shape reads
        actions: List[Action] = []
        for node in gm.graph.nodes:
            if not is_plain_position_average(node):
                continue
            shape, feature_axis = LayerShapeAnalyser.node_shape(node), node.args[1]
            if math.prod(shape[1:]) // shape[feature_axis] > config.MAX_POSITIONS_FOR_ATTENTION:
                continue
            width = max(config.MIN_ATTENTION_WIDTH, round(shape[feature_axis] * config.ATTENTION_WIDTH_RATIO))
            query = FeatureLayerFactory.create_layer_over_features(shape, feature_axis, width, Layer_Type.ZERO)
            key = FeatureLayerFactory.create_layer_over_features(shape, feature_axis, width, Layer_Type.EYE)
            actions.append(AddAttentionWeights([node.name, query, ModuleResolver.unique_call_module_name("query", gm),
                                                key, ModuleResolver.unique_call_module_name("key", gm)]))
        return actions

    def __str__(self):
        return " ( Add Attention Weights Action: " + str(self.params) + " ) "
