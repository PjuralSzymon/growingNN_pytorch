from typing import List

from growingnn.actions.utils.layer_Factory import ConvFactory
from growingnn.core.traced_model import TracedModel
from growingnn.utils.fx import LayerBridgeFinder, ModuleResolver, ModelStructureEditor

from growingnn.core.logger import logger
from .action import Action


class AddSeqConvLayer(Action):
    """
    params: [from_id, to_id, layer, name, insert_before_flatten]
    insert_before_flatten is set in generate_all_actions (True for conv→linear stems).
    """

    def _execute(self, traced: TracedModel):
        from_id, to_id, layer, name, insert_before_flatten = self.params[:5]
        add_batchnorm_and_relu = bool(self.params[5]) if len(self.params) > 5 else False
        before_global_pool = bool(self.params[6]) if len(self.params) > 6 else True
        if insert_before_flatten:
            ModelStructureEditor.add_new_seq_layer_before_flatten(
                traced.gm, from_id, to_id, layer, name,
                add_batchnorm_and_relu=add_batchnorm_and_relu,
                before_global_pool=before_global_pool,
            )
            return
        ModelStructureEditor.add_new_seq_layer(
            traced.gm, from_id, to_id, layer, name, add_batchnorm_and_relu=add_batchnorm_and_relu,
        )

    def can_be_infulenced(self, by_action):
        return False

    @staticmethod
    def generate_all_actions(
        traced: TracedModel,
        add_batchnorm_and_relu: bool = False,
        before_global_pool: bool = True,
    ) -> List[Action]:
        gm = traced.gm
        out_shapes, in_shapes = traced.shapes()
        actions: List[Action] = []
        for layer_from_id, layer_to_id in traced.sequential_pairs():
            s_out = out_shapes.get(layer_from_id)
            s_in = in_shapes.get(layer_to_id)
            layer_from = ModuleResolver.get_layer_module(layer_from_id, gm)
            channels = LayerBridgeFinder.find_seq_conv_bridge_channels(s_out, s_in)

            if channels is not None:
                # Matching 4-D activations: sequential conv between two conv-shaped edges.
                layer = ConvFactory.create_eye_conv(
                    channels, channels, layer_from.kernel_size, stride=1, padding=layer_from.padding,
                )
                insert_before_flatten = False
                logger.debug(
                    "AddSeqConvLayer %s -> %s: matching 4-D eye conv %d out=%s in=%s",
                    layer_from_id, layer_to_id, channels, s_out, s_in,
                )
            elif LayerBridgeFinder.is_seq_conv_before_flatten(gm, layer_from_id, layer_to_id, s_in):
                # Conv→…→flatten→linear: eye conv immediately before flatten.
                eye_shape = LayerBridgeFinder.find_seq_conv_before_flatten_shape(gm, layer_from_id, layer_to_id, s_in)
                if eye_shape is None:
                    logger.debug(
                        "AddSeqConvLayer skip %s -> %s: no matching before-flatten eye shape",
                        layer_from_id, layer_to_id,
                    )
                    continue
                out_channels, kernel_size, padding = eye_shape
                layer = ConvFactory.create_eye_conv(
                    out_channels, out_channels, kernel_size, stride=1, padding=padding,
                )
                insert_before_flatten = True
                logger.debug(
                    "AddSeqConvLayer %s -> %s: before-flatten eye conv %d out=%s in=%s",
                    layer_from_id, layer_to_id, out_channels, s_out, s_in,
                )
            else:
                continue

            name = ModuleResolver.unique_call_module_name("seq_conv", gm)
            params = [layer_from_id, layer_to_id, layer, name, insert_before_flatten]
            if add_batchnorm_and_relu or not before_global_pool:
                params.append(bool(add_batchnorm_and_relu))
                params.append(bool(before_global_pool))
            actions.append(AddSeqConvLayer(params))
        return actions

    def __str__(self):
        return " ( Add Seq Conv Layer Action: " + str(self.params) + " ) "
