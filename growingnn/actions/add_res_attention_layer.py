from typing import List

from growingnn.actions.utils.layer_Factory import LinearFactory
from growingnn.core import config
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import GraphStructureQuery, LayerShapeAnalyser, ModelStructureEditor, ModuleResolver
from growingnn.utils.fx.dry_run import network_output_has_an_axis_of_size
from .action import Action, Layer_Type


class AddResAttentionLayer(Action):
    """params: [graph node, output name, output layer, query name, query layer, key name, key layer,
    only earlier positions].

    One head of attention as a residual step: the value ``x`` of the node becomes
    ``x + output(attention_over_positions(x, query(x), key(x)))``. The output layer starts at zero,
    so the network's output is kept exactly. The query starts at zero too: at first the head reads
    the plain average of the positions, and training then moves the weights where they help. Query
    and key are turned by their positions, so the head can tell a near token from a far one. They
    are ATTENTION_HEAD_WIDTH wide whatever ``x`` is, and stay so: a network gets more attention with
    more heads.
    """

    def _execute(self, traced: TracedModel):
        node_name, output_name, output, query_name, query, key_name, key, only_earlier = self.params
        node = ModuleResolver.find_node(traced.gm, node_name)
        ModelStructureEditor.add_new_attention_branch(traced.gm, node, query, query_name, key, key_name,
                                                      output, output_name, only_earlier)

    @staticmethod
    def generate_all_actions(traced: TracedModel) -> List[Action]:
        """One per point of the main path (after the first layer and after each sum) whose data is a
        sequence: (batch, positions, features)."""
        gm = traced.gm
        traced.shapes()  # fills the node shape metadata that node_shape reads
        actions: List[Action] = []
        for node in GraphStructureQuery.main_path_points(gm, traced.layers()):
            shape = LayerShapeAnalyser.node_shape(node)
            if len(shape) != 3 or traced.layer_outputs().feature_axis(node) != 2:
                continue
            positions, features = shape[1], shape[2]
            if not 1 < positions <= config.MAX_POSITIONS_FOR_ATTENTION:
                continue
            if features ** 2 > config.MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE:
                continue
            width = config.ATTENTION_HEAD_WIDTH
            # One output per position: a language model, which must not read the tokens it predicts.
            only_earlier = network_output_has_an_axis_of_size(traced, positions)
            actions.append(AddResAttentionLayer([
                node.name,
                ModuleResolver.unique_call_module_name("res_attention", gm),
                LinearFactory.create_linear(features, features, Layer_Type.ZERO),
                ModuleResolver.unique_call_module_name("attention_query", gm),
                LinearFactory.create_linear(features, width, Layer_Type.ZERO),
                ModuleResolver.unique_call_module_name("attention_key", gm),
                LinearFactory.create_linear(features, width, Layer_Type.EYE),
                only_earlier,
            ]))
        return actions

    def __str__(self):
        return " ( Add Res Attention Layer Action: " + str(self.params) + " ) "
