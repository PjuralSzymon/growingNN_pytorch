from typing import List

from torch import nn

from growingnn.actions.utils.layer_Factory import LinearFactory
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import GraphStructureQuery, LayerShapeAnalyser, ModelStructureEditor, ModuleResolver
from .action import Action, Layer_Type


class AddResFeedForwardLayer(Action):
    """params: [graph node, output name, output layer, inner name, inner layer, activation name, activation].

    A feed-forward residual step: the value ``x`` of the node becomes
    ``x + output(activation(inner(x)))``. The inner layer is FEED_FORWARD_WIDTH_RATIO times as wide
    as ``x`` and starts random; the output layer starts at zero, so the network's output is kept
    exactly. An activation behind one layer of the same width brings little: this step gives it a
    wide layer to work on.
    """

    def _execute(self, traced: TracedModel):
        node_name, output_name, output, inner_name, inner, activation_name, activation = self.params
        node = ModuleResolver.find_node(traced.gm, node_name)
        ModelStructureEditor.add_new_feed_forward_branch(traced.gm, node, inner, inner_name, activation,
                                                         activation_name, output, output_name)

    @staticmethod
    def generate_all_actions(traced: TracedModel) -> List[Action]:
        """One per point of the main path (after the first layer and after each sum) whose data has
        its features on the last axis: a vector, or a sequence of vectors."""
        gm = traced.gm
        traced.shapes()  # fills the node shape metadata that node_shape reads
        actions: List[Action] = []
        for node in GraphStructureQuery.main_path_points(gm, traced.layers()):
            shape = LayerShapeAnalyser.node_shape(node)
            if len(shape) not in (2, 3) or traced.layer_outputs().feature_axis(node) != len(shape) - 1:
                continue
            features = shape[-1]
            inner_features = config.FEED_FORWARD_WIDTH_RATIO * features
            if features * inner_features > config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE:
                continue
            actions.append(AddResFeedForwardLayer([
                node.name,
                ModuleResolver.unique_call_module_name("res_feed_forward", gm),
                LinearFactory.create_linear(inner_features, features, Layer_Type.ZERO),
                ModuleResolver.unique_call_module_name("feed_forward_inner", gm),
                nn.Linear(features, inner_features),
                ModuleResolver.unique_call_module_name("feed_forward_activation", gm),
                nn.SiLU(),
            ]))
        return actions

    def __str__(self):
        return " ( Add Res Feed Forward Layer Action: " + str(self.params) + " ) "
