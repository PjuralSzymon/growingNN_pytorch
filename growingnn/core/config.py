"""Project-wide defaults for growingnn."""

from __future__ import annotations
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

FLOAT_TYPE = np.float32
from growingnn.simulation.simulation_schedulers import (
    NeverSimulationScheduler,
    SimulationScheduler,
)
from growingnn.training.lr_scheduler_action import (
    ActionLearningRateScheduler,
    LearningRateScheduler,
    ScheduleMode,
)
from growingnn.training.stoppers import StopperMode, TrainingStopper

RESHEPERS_CACHE_MAX_SIZE = 10
RESHEPERS_CACHE_MAX_MEMORY_MB = 100
RESHEPERS_CACHE_ENABLE_MONITORING = True

ADDING_RES_LAYERS_WEIGHT_INITIALIZATION_RANGE = (0.0, 0.01)
RES_CONV_TO_LINEAR_GLOBAL_POOL_TYPE = "max"  # "avg" | "max"

# Properties for neuron deletion action
EDITABLE_MODULES = [nn.Linear, nn.Conv2d, nn.Conv1d, nn.Conv3d]
DROPOUT_TYPES = (nn.Dropout, nn.Dropout2d)
PASSTHROUGH_MODULES = (nn.Dropout, nn.Dropout2d, nn.Identity, nn.ReLU, nn.LeakyReLU,
                       nn.GELU, nn.SiLU, nn.Tanh, nn.ELU, nn.Sigmoid,
                       nn.Flatten,
                       nn.MaxPool2d, nn.AvgPool2d,
                       nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d,
                       nn.MaxPool1d, nn.AvgPool1d,
                       nn.AdaptiveAvgPool1d, nn.AdaptiveMaxPool1d)
PASSTHROUGH_MODULES_TO_UPDATE = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)
PASSTHROUGH_FUNCTIONS = frozenset({
    F.relu, F.gelu, F.silu, F.tanh, F.elu, F.sigmoid,
    torch.relu, torch.sigmoid, torch.tanh,
    torch.squeeze, torch.unsqueeze, torch.flatten,
    "squeeze", "unsqueeze", "flatten",
})
# Modules neuron add/delete may resize during width propagation (not direct action targets).
PROPAGATION_RESIZABLE_MODULES = (nn.Linear, nn.Conv2d)

MINIMUM_MATRIX_SIZE_FOR_NEURONS_REMOVAL = 5
MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE = 1_000_000
DEFAULT_NEURONS_SHRINK_RATIO = 0.5
DEFAULT_NEURONS_GROW_RATIO = 1.5
DEFAULT_DROPOUT_RATE = 0.2

# One size per layer for the actions that change a layer's size (growingnn/actions/utils/factor_finder.py).
# Each of them offers one candidate per layer instead of one per fixed ratio. A value in [0, 1] from
# how much of the layer's width its outputs use is mapped into the action's range:
#     size = low + value * (high - low)
# Growing: the fuller the layer, the larger the factor. Shrinking: the less of its width the layer
# uses, the less it keeps. Without data the value is 0.5, the middle of the range.
# New width / old width. The fixed ratios before were x1.1, x1.5 and x2.0.
ADD_NEURONS_FACTOR_RANGE = (1.1, 2.0)
# New channels / old channels. The fixed ratios before were x2 and x4.
WIDEN_CONV_FACTOR_RANGE = (2.0, 4.0)
# Share of the layer's neurons kept. The fixed ratios before were 0.1, 0.5 and 0.9.
DEL_NEURONS_KEEP_RANGE = (0.1, 0.9)
# Share of the layer's parameters the two factorized layers keep (LowRankFactorize).
LOW_RANK_KEEP_RANGE = (0.25, 0.75)
# LowRankFactorize is offered only if it removes at least this share of the whole network's
# parameters (a 3 -> 32 input convolution saves a few hundred weights; such candidates only cost
# search time).
LOW_RANK_MIN_MODEL_SAVING = 0.01
# Measuring: one forward pass over this many training images. Usage = the share of the layer's
# width needed to keep FACTOR_FINDER_ENERGY of the variance of its (standardized) outputs. For a
# convolution, FACTOR_FINDER_POSITIONS random pixel positions per image are used.
FACTOR_FINDER_SAMPLES = 512
FACTOR_FINDER_POSITIONS = 8
FACTOR_FINDER_ENERGY = 0.99

TIME_EFFICIENCY_WEIGHT = 1.0
WEIGHT_COUNT_WEIGHT = 1e-6

# Monte Carlo tree search (architecture simulation)
MCTS_UCB1_C = 2
MCTS_ROLLOUT_DEPTH = 2
MCTS_ROLLOUT_WEIGHT_DECAY = 0.5
# Monte Carlo 2: measurements of a node's own score (each with a new training seed) before the
# search expands it; the node's value is their average. 1 measures once.
MCTS_MEASUREMENTS_BEFORE_EXPAND = 2
# Monte Carlo 2: after the search, the best MCTS_FINALISTS candidates are measured again with new training
# seeds on the whole validation set, and the best mean of these measurements is chosen. 0 finalists skips it.
MCTS_FINALISTS = 4
MCTS_FINALIST_MEASUREMENTS = 2
MCTS_ROLLOUT_EPOCHS = 1
MCTS_ROLLOUT_LR = ActionLearningRateScheduler(ScheduleMode.CONSTANT, alpha=0.0001)
#TODO: To be reaserched:
MCTS_UCB1_USE_SQRT = False  # False: legacy sum + log(N)/n; True: mean + sqrt(log(N)/n)
MCTS_PROPAGATE_ROLLOUT_VALUE = False  # montecarlo_alg only (False: return node.value; True: latest rollout); montecarlo_alg_2 always propagates the rollout

# Minimum sequential simulation algorithm iteration runs after the first pass.
# Complete these even if simulation_time is already gone.
SIMULATION_MIN_ALGORITHM_ITERATION_RUNS = 3

# LOGGING
ENABLE_LOGGING = True
LOG_LEVEL = "INFO"  # str: NOTSET | DEBUG | INFO | WARNING | WARN | ERROR | CRITICAL; or int
LOG_TO_FILE = True
LOG_FILE_NAME = "growingnn.log"
LOG_FILE_MAX_BYTES = 100 * 1024 * 1024  # 100 MB per rotated file
LOG_FILE_BACKUP_COUNT = 9  # 1 active + 9 backups => ~1 GB on disk total

# DataLoader: subprocess count for loading batches (0 = main process only)
DATALOADER_NUM_WORKERS = 0


def default_training_device() -> str:
    """Pick CUDA when available, otherwise CPU."""
    return "cuda" if torch.cuda.is_available() else "cpu"


class RunningConfig:
    def __init__(self, 
        generations: int,
        epochs: int,
        lr_scheduler: LearningRateScheduler = ActionLearningRateScheduler(
            ScheduleMode.CONSTANT, alpha=0.01
        ),
        stopper: TrainingStopper = TrainingStopper(StopperMode.EMPTY),
        #TODO: simualtion algs should also have parent type
        simulation_alg: Any | None = None,
        simulation_scheduler: SimulationScheduler = NeverSimulationScheduler(),
        simulation_score: Any | None = None,
        simulation_set_size: int = 32,
        simulation_set: str = "moderate",
        criterion: nn.Module | None = None,
        quiet: bool = False,
        print_every: int = 1,
        enable_experiment_board: bool = False,
        experiment_board: Any | None = None,
        device: str | torch.device | None = None,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
        max_grad_norm: float | None = None,
        seq_conv_insert_before_global_pool: bool = True,
    ):
        self.generations = generations
        self.epochs = epochs
        self.lr_scheduler = lr_scheduler
        self.stopper = stopper
        self.simulation_alg = simulation_alg
        self.simulation_scheduler = simulation_scheduler
        self.simulation_score = simulation_score
        self.simulation_set_size = simulation_set_size
        self.simulation_set = simulation_set  # simulation-set method, see growingnn.simulation.simulation_set
        self.criterion = criterion
        self.quiet = quiet
        self.print_every = print_every
        self.enable_experiment_board = enable_experiment_board
        self.experiment_board = experiment_board if enable_experiment_board else None
        self.device = str(device) if device is not None else default_training_device()
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.max_grad_norm = None if max_grad_norm is None else float(max_grad_norm)
        self.seq_conv_insert_before_global_pool = bool(seq_conv_insert_before_global_pool)
        self.ACTIONS_ENABLE_ADD_SEQ_LAYER = True
        self.ACTIONS_ENABLE_ADD_RES_LAYER = True
        self.ACTIONS_ENABLE_ADD_SEQ_CONV_LAYER = True
        self.ACTIONS_ENABLE_ADD_RES_CONV_LAYER = True
        self.ACTIONS_ENABLE_RESIDUAL_BLOCK_GROW = True
        self.ACTIONS_ENABLE_RESIDUAL_BLOCK_SHRINK = True
        self.ACTIONS_ENABLE_DEL_LAYER = True
        self.ACTIONS_ENABLE_DEL_NEURONS_01 = True
        self.ACTIONS_ENABLE_DEL_NEURONS_05 = True
        self.ACTIONS_ENABLE_DEL_NEURONS_09 = True
        self.ACTIONS_ENABLE_LOW_RANK_FACTORIZE = True
        self.ACTIONS_ENABLE_ADD_NEURONS_11 = True
        self.ACTIONS_ENABLE_ADD_NEURONS_15 = True
        self.ACTIONS_ENABLE_ADD_NEURONS_20 = True
        self.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01 = True
        self.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_02 = True
        self.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05 = True
        self.ACTIONS_ENABLE_WIDEN_CONV = True
        self.ACTIONS_ENABLE_ADD_NORMALIZATION = True

        self.finalist_val_loader: DataLoader | None = None  # None: finalists use the simulation validation set
        self.sim_train_loader: DataLoader | None = None
        self.sim_val_loader: DataLoader | None = None
        # Training data the factor finder samples to size actions; None: the simulation training set.
        self.calibration_loader: DataLoader | None = None
        self.factor_finder_sample: tuple[DataLoader, Any] | None = None  # (loader, its cached sample)

    def set_simulation_loaders(self, sim_train_loader: DataLoader, sim_val_loader: DataLoader):
        self.sim_train_loader = sim_train_loader
        self.sim_val_loader = sim_val_loader

    def set_calibration_loader(self, loader: DataLoader):
        """Training data the factor finder samples to size actions (actions/utils/factor_finder.py).

        The simulation set is often too small (32 to 128 images) to describe a dense layer's outputs.
        """
        self.calibration_loader = loader

    def update_grow_actions(self, is_enabled: bool):
        self.ACTIONS_ENABLE_ADD_SEQ_LAYER = is_enabled
        self.ACTIONS_ENABLE_ADD_RES_LAYER = is_enabled
        self.ACTIONS_ENABLE_ADD_SEQ_CONV_LAYER = is_enabled
        self.ACTIONS_ENABLE_ADD_RES_CONV_LAYER = is_enabled
        self.ACTIONS_ENABLE_RESIDUAL_BLOCK_GROW = is_enabled
        self.ACTIONS_ENABLE_ADD_NEURONS_11 = is_enabled
        self.ACTIONS_ENABLE_ADD_NEURONS_15 = is_enabled
        self.ACTIONS_ENABLE_ADD_NEURONS_20 = is_enabled
        self.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01 = is_enabled
        self.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_02 = is_enabled
        self.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05 = is_enabled
        self.ACTIONS_ENABLE_WIDEN_CONV = is_enabled
        self.ACTIONS_ENABLE_ADD_NORMALIZATION = is_enabled

    def update_shrink_actions(self, is_enabled: bool):
        self.ACTIONS_ENABLE_DEL_LAYER = is_enabled
        self.ACTIONS_ENABLE_RESIDUAL_BLOCK_SHRINK = is_enabled
        self.ACTIONS_ENABLE_DEL_NEURONS_01 = is_enabled
        self.ACTIONS_ENABLE_DEL_NEURONS_05 = is_enabled
        self.ACTIONS_ENABLE_DEL_NEURONS_09 = is_enabled
        self.ACTIONS_ENABLE_LOW_RANK_FACTORIZE = is_enabled
