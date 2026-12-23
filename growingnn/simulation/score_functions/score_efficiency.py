"""Efficiency-based simulation score terms."""

from __future__ import annotations

import math
import time

import torch.fx as fx
import torch.nn as nn

import growingnn.core.config as config
from growingnn.core.config import RunningConfig
from growingnn.simulation.score_functions.simulation_training import (
    run_simulation_scoring_gradient_descent,
)
from growingnn.utils.fx import GraphStructureQuery


def score_time(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> float:
    start = time.time()
    run_simulation_scoring_gradient_descent(model, running_config)
    elapsed = time.time() - start
    return 1.0 / (config.TIME_EFFICIENCY_WEIGHT * elapsed + 1.0)


def score_count_weights(
    model: nn.Module | fx.GraphModule,
    running_config: RunningConfig,
) -> float:
    """1 / (1 + log2(parameters after / parameters before)): how much larger the candidate is than the network the
    search started from (``running_config.parameters_before_search``), the same at every size of the network.

    A candidate of the same size scores 1, one twice as large 0.5, four times as large 0.33, eight times as large
    0.25. Going from 1,000 to 2,000 parameters scores the same as going from 100,000 to 200,000. A candidate with
    fewer parameters than before scores 1, as one of the same size.
    """
    if running_config.parameters_before_search is None:
        raise ValueError("score_count_weights needs running_config.parameters_before_search, the parameters of the "
                         "network the search starts from; the trainer sets it before every search.")
    parameters_after = max(GraphStructureQuery.get_amount_of_parameters(model), 1)
    parameters_before = max(running_config.parameters_before_search, 1)
    growth = max(0.0, math.log2(parameters_after / parameters_before))
    return 1.0 / (1.0 + growth)
