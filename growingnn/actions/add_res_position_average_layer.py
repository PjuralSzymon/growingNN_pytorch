from typing import List

from growingnn.actions.utils.layer_Factory import FeatureLayerFactory
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import GraphStructureQuery, LayerShapeAnalyser, ModelStructureEditor, ModuleResolver
from growingnn.utils.fx.dry_run import network_output_has_an_axis_of_size
from .action import Action, Layer_Type


class AddResPositionAverageLayer(Action):
    """params: [graph node, new layer, name, feature axis, only earlier positions].

    A residual layer that reads the average over the positions: the value ``x`` of the node becomes
    ``x + layer(average_over_positions(x))``. The layer starts at zero, so the output is kept exactly.
    """

    def _execute(self, traced: TracedModel):
        node_name, layer, name, feature_axis, only_earlier = self.params
        node = ModuleResolver.find_node(traced.gm, node_name)
        ModelStructureEditor.add_new_position_average_branch(traced.gm, node, layer, name, feature_axis, only_earlier)

    @staticmethod
    def generate_all_actions(traced: TracedModel) -> List[Action]:
        """One per point of the main path (after the first layer and after each sum) whose data has positions."""
        gm = traced.gm
        traced.shapes()  # fills the node shape metadata that node_shape reads
        actions: List[Action] = []
        for node in GraphStructureQuery.main_path_points(gm, traced.layers()):
            shape = LayerShapeAnalyser.node_shape(node)
            feature_axis = traced.layer_outputs().feature_axis(node)
            if feature_axis is None or shape[feature_axis] ** 2 > config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE:
                continue
            position_sizes = [size for axis, size in enumerate(shape) if axis not in (0, feature_axis)]
            if not position_sizes or max(position_sizes) == 1:
                continue
            layer = FeatureLayerFactory.create_layer_over_features(shape, feature_axis, shape[feature_axis], Layer_Type.ZERO)
            if layer is None:
                continue
            # One output per position: a language model, which must not read the tokens it predicts.
            only_earlier = len(position_sizes) == 1 and network_output_has_an_axis_of_size(traced, position_sizes[0])
            name = ModuleResolver.unique_call_module_name("res_position_average", gm)
            actions.append(AddResPositionAverageLayer([node.name, layer, name, feature_axis, only_earlier]))
        return actions

    def __str__(self):
        return " ( Add Res Position Average Layer Action: " + str(self.params) + " ) "
