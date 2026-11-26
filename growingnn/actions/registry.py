"""Aggregate architecture mutation actions for a traced model."""

from __future__ import annotations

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
from growingnn.actions.utils.amount import Calibration, safe_layer_statistics
from growingnn.core import config as growingnn_config
from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel


def generate_all_actions(traced: TracedModel, config: RunningConfig) -> list[Action]:
    """All candidate actions. Actions with an amount offer one amount per layer.

    The amounts are measured on a batch of simulation training data (see actions/utils/amount.py).
    Without simulation loaders or a criterion each of those actions uses one default amount.
    """
    actions: list[Action] = []
    # The three flags per direction used to pick ratios; any of them now enables the action.
    add_neurons = (config.ACTIONS_ENABLE_ADD_NEURONS_11 or config.ACTIONS_ENABLE_ADD_NEURONS_15
                   or config.ACTIONS_ENABLE_ADD_NEURONS_20)
    del_neurons = (config.ACTIONS_ENABLE_DEL_NEURONS_01 or config.ACTIONS_ENABLE_DEL_NEURONS_05
                   or config.ACTIONS_ENABLE_DEL_NEURONS_09)
    measured = (add_neurons or del_neurons or config.ACTIONS_ENABLE_WIDEN_CONV
                or config.ACTIONS_ENABLE_LOW_RANK_FACTORIZE)
    calibration = Calibration.from_config(config) if measured else None
    statistics = safe_layer_statistics(traced.gm, calibration)
    # A small batch still describes how full a layer is, but a cut fitted to it does not hold.
    cut_calibration = calibration if calibration is not None and calibration.enough_to_measure_cuts() else None
    if config.ACTIONS_ENABLE_WIDEN_CONV:
        actions.extend(WidenConv.generate_all_actions(
            traced, ratios=(growingnn_config.DEFAULT_WIDEN_CONV_RATIO,), statistics=statistics))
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
        actions.extend(AddNeurons.generate_all_actions(traced, statistics=statistics))
    if config.ACTIONS_ENABLE_DEL_LAYER:
        actions.extend(DelLayer.generate_all_actions(traced))
    if del_neurons:
        actions.extend(DelNeurons.generate_all_actions(
            traced, calibration=cut_calibration, statistics=statistics))
    if config.ACTIONS_ENABLE_LOW_RANK_FACTORIZE:
        actions.extend(LowRankFactorize.generate_all_actions(traced, calibration=cut_calibration))
    return actions
