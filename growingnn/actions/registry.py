"""Aggregate architecture mutation actions for a traced model."""

from __future__ import annotations

import logging

from growingnn.actions.action import Action, Layer_Type
from growingnn.actions.add_normalization import AddNormalization
from growingnn.actions.add_res_conv_layer import AddResConvLayer
from growingnn.actions.add_res_linear_layer import AddResLinearLayer
from growingnn.actions.add_seq_dropout_layer import AddSeqDropoutLayer
from growingnn.actions.add_seq_conv_layer import AddSeqConvLayer
from growingnn.actions.add_seq_linear_layer import AddSeqLinearLayer
from growingnn.actions.low_rank_factorize import LowRankFactorize
from growingnn.actions.delete_layer import DelLayer
from growingnn.actions.add_neurons import AddNeurons
from growingnn.actions.delete_neurons import DelNeurons
from growingnn.actions.residual_block import ResidualBlockAction
from growingnn.actions.widen_conv import WidenConv
from growingnn.actions.utils.factor_finder import measure_layers, sample_inputs
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel

logger = logging.getLogger(__name__)


def generate_all_actions(traced: TracedModel, config: RunningConfig) -> list[Action]:
    """All candidate actions.

    The actions that change a layer's size (AddNeurons, WidenConv, DelNeurons, LowRankFactorize)
    offer one candidate per layer, sized by the factor finder (actions/utils/factor_finder.py) from
    one forward pass over a small sample of training data. Without data each takes the middle of
    its range.
    """
    actions: list[Action] = []
    # The three flags per direction used to pick ratios; any of them now enables the action.
    add_neurons = (config.ACTIONS_ENABLE_ADD_NEURONS_11 or config.ACTIONS_ENABLE_ADD_NEURONS_15
                   or config.ACTIONS_ENABLE_ADD_NEURONS_20)
    del_neurons = (config.ACTIONS_ENABLE_DEL_NEURONS_01 or config.ACTIONS_ENABLE_DEL_NEURONS_05
                   or config.ACTIONS_ENABLE_DEL_NEURONS_09)
    sized = (add_neurons or del_neurons or config.ACTIONS_ENABLE_WIDEN_CONV
             or config.ACTIONS_ENABLE_LOW_RANK_FACTORIZE)
    usage = _measure(traced, config) if sized else {}
    if config.ACTIONS_ENABLE_WIDEN_CONV:
        actions.extend(WidenConv.generate_all_actions(traced, usage=usage))
    if config.ACTIONS_ENABLE_ADD_NORMALIZATION:
        actions.extend(AddNormalization.generate_all_actions(traced))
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
    if add_neurons:
        actions.extend(AddNeurons.generate_all_actions(traced, usage=usage))
    if config.ACTIONS_ENABLE_DEL_LAYER:
        actions.extend(DelLayer.generate_all_actions(traced))
    if del_neurons:
        actions.extend(DelNeurons.generate_all_actions(traced, usage=usage))
    if config.ACTIONS_ENABLE_LOW_RANK_FACTORIZE:
        actions.extend(LowRankFactorize.generate_all_actions(traced, usage=usage))
    return actions


def _measure(traced: TracedModel, config: RunningConfig) -> dict[str, float]:
    """The factor finder's usage per layer, or none (every size in the middle of its range) if the
    sample cannot be run through the model."""
    try:
        return measure_layers(traced.gm, sample_inputs(config))
    except Exception as error:  # noqa: BLE001 - sizing must never stop the search
        logger.warning("factor finder could not measure the model, using the middle of each range: %s", error)
        return {}
