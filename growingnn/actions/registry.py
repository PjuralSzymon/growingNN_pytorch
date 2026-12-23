"""Aggregate architecture mutation actions for a traced model."""

from __future__ import annotations

from growingnn.actions.action import Action, Layer_Type
from growingnn.actions.add_attention_weights import AddAttentionWeights
from growingnn.actions.add_normalization import AddNormalization
from growingnn.actions.add_res_conv_layer import AddResConvLayer
from growingnn.actions.add_res_linear_layer import AddResLinearLayer
from growingnn.actions.add_res_position_average_layer import AddResPositionAverageLayer
from growingnn.actions.add_seq_activation_layer import AddSeqActivationLayer
from growingnn.actions.add_seq_dropout_layer import AddSeqDropoutLayer
from growingnn.actions.add_seq_conv_layer import AddSeqConvLayer
from growingnn.actions.add_seq_linear_layer import AddSeqLinearLayer
from growingnn.actions.delete_layer import DelLayer
from growingnn.actions.add_neurons import AddNeurons
from growingnn.actions.delete_neurons import DelNeurons
from growingnn.actions.residual_block import ResidualBlockAction
from growingnn.actions.widen_conv import CHANNELS, GROUPS, KERNEL, WidenConv
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel


def generate_all_actions(traced: TracedModel, config: RunningConfig) -> list[Action]:
    actions: list[Action] = []
    widen_conv_kinds = tuple(kind for kind, enabled in ((CHANNELS, config.ACTIONS_ENABLE_WIDEN_CONV),
                                                        (GROUPS, config.ACTIONS_ENABLE_WIDEN_CONV_GROUPS),
                                                        (KERNEL, config.ACTIONS_ENABLE_WIDEN_CONV_KERNEL)) if enabled)
    if widen_conv_kinds:
        actions.extend(WidenConv.generate_all_actions(traced, kinds=widen_conv_kinds))
    if config.ACTIONS_ENABLE_ADD_NORMALIZATION:
        actions.extend(AddNormalization.generate_all_actions(traced))
    if config.ACTIONS_ENABLE_ADD_SEQ_ACTIVATION:
        actions.extend(AddSeqActivationLayer.generate_all_actions(traced))
    if config.ACTIONS_ENABLE_ADD_RES_POSITION_AVERAGE:
        actions.extend(AddResPositionAverageLayer.generate_all_actions(traced))
    if config.ACTIONS_ENABLE_ADD_ATTENTION_WEIGHTS:
        actions.extend(AddAttentionWeights.generate_all_actions(traced))
    if config.ACTIONS_ENABLE_ADD_RES_LAYER:
        actions.extend(AddResLinearLayer.generate_all_actions(traced, layer_types=(Layer_Type.EYE, Layer_Type.ZERO)))
    if config.ACTIONS_ENABLE_ADD_RES_CONV_LAYER:
        actions.extend(AddResConvLayer.generate_all_actions(traced))
    if config.ACTIONS_ENABLE_RESIDUAL_BLOCK_GROW or config.ACTIONS_ENABLE_RESIDUAL_BLOCK_SHRINK:
        actions.extend(ResidualBlockAction.generate_all_actions(
            traced,
            grow=config.ACTIONS_ENABLE_RESIDUAL_BLOCK_GROW,
            shrink=config.ACTIONS_ENABLE_RESIDUAL_BLOCK_SHRINK,
        ))
    if config.ACTIONS_ENABLE_ADD_SEQ_LAYER:
        actions.extend(AddSeqLinearLayer.generate_all_actions(traced))
    if config.ACTIONS_ENABLE_ADD_SEQ_CONV_LAYER:
        actions.extend(
            AddSeqConvLayer.generate_all_actions(
                traced,
                add_batchnorm_and_relu=False,
                before_global_pool=config.seq_conv_insert_before_global_pool,
            )
        )
        actions.extend(
            AddSeqConvLayer.generate_all_actions(
                traced,
                add_batchnorm_and_relu=True,
                before_global_pool=config.seq_conv_insert_before_global_pool,
            )
        )
    if config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01:
        actions.extend(AddSeqDropoutLayer.generate_all_actions(traced, p=0.1))
    if config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_02:
        actions.extend(AddSeqDropoutLayer.generate_all_actions(traced, p=0.2))
    if config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05:
        actions.extend(AddSeqDropoutLayer.generate_all_actions(traced, p=0.5))
    if config.ACTIONS_ENABLE_ADD_NEURONS_11:
        actions.extend(AddNeurons.generate_all_actions(traced, ratio=1.1, running_config=config))
    if config.ACTIONS_ENABLE_ADD_NEURONS_15:
        actions.extend(AddNeurons.generate_all_actions(traced, ratio=1.5, running_config=config))
    if config.ACTIONS_ENABLE_ADD_NEURONS_20:
        actions.extend(AddNeurons.generate_all_actions(traced, ratio=2.0, running_config=config))
    if config.ACTIONS_ENABLE_DEL_LAYER:
        actions.extend(DelLayer.generate_all_actions(traced))
    if config.ACTIONS_ENABLE_DEL_NEURONS_01:
        actions.extend(DelNeurons.generate_all_actions(traced, ratio=0.1))
    if config.ACTIONS_ENABLE_DEL_NEURONS_05:
        actions.extend(DelNeurons.generate_all_actions(traced, ratio=0.5))
    if config.ACTIONS_ENABLE_DEL_NEURONS_09:
        actions.extend(DelNeurons.generate_all_actions(traced, ratio=0.9))
    return actions
