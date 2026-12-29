"""Project-wide defaults for growingnn."""

from __future__ import annotations
import inspect
from typing import Any

import numpy as np
import torch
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
from growingnn.training.task import Task

RESHEPERS_CACHE_MAX_SIZE = 10
RESHEPERS_CACHE_MAX_MEMORY_MB = 100
RESHEPERS_CACHE_ENABLE_MONITORING = True

RES_CONV_TO_LINEAR_GLOBAL_POOL_TYPE = "max"  # "avg" | "max"


MINIMUM_MATRIX_SIZE_FOR_NEURONS_REMOVAL = 5
MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE = 1_000_000
WIDEN_CONV_MAX_KERNEL_SIZE = 7  # the largest kernel side WidenConv grows a kernel to
MAX_POSITIONS_FOR_ATTENTION = 1024  # attention computes positions x positions weights for every example
ATTENTION_HEAD_WIDTH = 16  # width of the query and key of a new attention head; a head keeps it
FEED_FORWARD_WIDTH_RATIO = 4  # the layer in the middle of a new feed-forward step, as a multiple of what it reads
DEFAULT_NEURONS_SHRINK_RATIO = 0.5
DEFAULT_NEURONS_GROW_RATIO = 1.5
# AddNeurons copies neurons and gives every copy a random change. The difference is the length of this change as a part
# of the neuron. It is calculated for every layer from a small test on validation data (actions/utils/best_difference.py).
ADD_NEURONS_TEST_DIFFERENCE = 0.1  # the difference of the small test
ADD_NEURONS_TEST_ANSWERS = 100  # the small test compares the answers to the first examples of the first validation batch, this many at least
ADD_NEURONS_LEARNING_CONSTANT = 150  # how much new neurons learn: the loss x new neurons / old neurons, divided by this
ADD_NEURONS_LARGEST_DIFFERENCE = 1.0  # a change is never longer than the neuron itself
ADD_NEURONS_DIFFERENCE_WITHOUT_DATA = 0.1  # for an action made without validation data
DEFAULT_DROPOUT_RATE = 0.2

TIME_EFFICIENCY_WEIGHT = 1.0
# score_accuracy_difference_log: the change d of the accuracy during the scoring training becomes
# 0.5 + 0.5 x sign(d) x log(1 + SCALE x |d|) / log(1 + SCALE). With 100 a rise of 1 point scores 0.575, 2 points 0.619,
# 5 points 0.694, 10 points 0.760, and no change 0.5. A larger scale spreads the small changes further apart.
# score_accuracy_gain_log smooths its difference the same way, and score_accuracy_log uses the same scale for the
# accuracy itself: log(1 + SCALE x accuracy) / log(1 + SCALE).
ACCURACY_DIFFERENCE_LOGARITHM_SCALE = 100.0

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

# Boltzmann search (BS, growingnn/simulation/simulation_algorithms/boltzmann_search_alg.py), the default search.
# The values are those of report 023 (Experiment 033); the scoring epochs are the growing ones of report 024.
# A rollout measures one action. A search does BS_ROLLOUTS_PER_ACTION times as many as there are possible
# actions, at most BS_MAX_ROLLOUTS; the CIFAR-10 searches of report 023 needed at most 540.
BS_MAX_ROLLOUTS = 1000
BS_ROLLOUTS_PER_ACTION = 7.0
# A measured action keeps its full chance for BS_VISIT_PATIENCE measurements; every further one multiplies its
# chance by BS_VISIT_DECAY. So the search moves on to other actions, but a good one can always be measured again.
BS_VISIT_PATIENCE = 3
BS_VISIT_DECAY = 0.5
# How strongly a better action is preferred: the lower, the more strongly. It has to be well below the score
# differences of the task; the mean scores of the ten best actions of a CIFAR-10 search lie within about 0.01.
BS_TEMPERATURE = 0.0025
# All actions that are not measured yet count together like this many measured ones of average score.
BS_EXPLORE_WEIGHT = 30.0
# How much the ranks of an action's type and layers in the previous search count; about the temperature.
BS_PRESCORE_WEIGHT = 0.004
# Epochs an action trains on the simulation set before it is scored: the first measurements of a search train the
# first number, the last ones the second, and in between they grow by one epoch at a time.
BS_SCORING_EPOCHS = (3, 17)

# Minimum sequential simulation algorithm iteration runs after the first pass.
# Complete these even if simulation_time is already gone.
SIMULATION_MIN_ALGORITHM_ITERATION_RUNS = 3

# Training examples in the simulation set when no size is given.
SIMULATION_SET_SIZE = 32

# Architecture PDFs drawn by the experiment board and experiment scripts. Drawing takes time and needs
# the Graphviz program `dot`; a run that does not want them sets this to False.
DRAW_ARCHITECTURE_PDFS = True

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
        simulation_set_size: int = SIMULATION_SET_SIZE,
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
        task: Task | None = None,
        mcts_ucb1_c: float | None = None,
        mcts_rollout_depth: int | None = None,
        optimizer: torch.optim.Optimizer | None = None,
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
        if optimizer is not None and len(optimizer.param_groups) > 1:
            raise ValueError("The optimizer has several parameter groups. growingnn builds the optimizer again "
                             "for every grown network, so it can keep only one group of settings.")
        # The optimizer the user sent (see optimizer_built_for); None: SGD with the momentum and
        # weight decay above.
        self.optimizer = optimizer
        self.task = task  # None: classification (see growingnn.training.task)
        # Monte Carlo search tree settings; None reads the module value (MCTS_UCB1_C, ...) when used.
        self._mcts_ucb1_c = None if mcts_ucb1_c is None else float(mcts_ucb1_c)
        self._mcts_rollout_depth = None if mcts_rollout_depth is None else int(mcts_rollout_depth)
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
        self.ACTIONS_ENABLE_ADD_NEURONS_11 = True
        self.ACTIONS_ENABLE_ADD_NEURONS_15 = True
        self.ACTIONS_ENABLE_ADD_NEURONS_20 = True
        self.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01 = True
        self.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_02 = True
        self.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05 = True
        self.ACTIONS_ENABLE_WIDEN_CONV = True
        self.ACTIONS_ENABLE_WIDEN_CONV_GROUPS = True  # fewer groups: depthwise -> grouped -> full
        self.ACTIONS_ENABLE_WIDEN_CONV_KERNEL = True  # a larger kernel
        self.ACTIONS_ENABLE_ADD_NORMALIZATION = True
        # New actions, off until an experiment shows what they bring (gnn.Actions turns them on).
        self.ACTIONS_ENABLE_ADD_RES_ATTENTION = False
        self.ACTIONS_ENABLE_ADD_RES_FEED_FORWARD = False

        self.finalist_val_loader: DataLoader | None = None  # None: finalists use the simulation validation set
        # AddNeurons calculates how different the copies of a neuron should be from two separate things
        # (actions/utils/best_difference.py). Without them: ADD_NEURONS_DIFFERENCE_WITHOUT_DATA.
        # 1. The loss: the last validation loss of the training. It is not measured again.
        self.loss_before_search: float | None = None
        # 2. The Change: how much the answers of the network to these examples (model inputs and targets) change
        #    in a small test. No loss is calculated on them.
        self.examples_to_measure_change: tuple | None = None
        # The parameters of the network a search starts from. The parameter score of every candidate of the search
        # compares the candidate's parameters with these (score_efficiency.score_count_weights).
        self.parameters_before_search: int | None = None
        # The loss and the accuracy of the network a search starts from, on the simulation examples the scores read
        # (score_by_learning.loss_and_accuracy_on_scored_examples). The scores that compare a candidate with that
        # network use them (score_loss_gain_log, score_accuracy_gain_log). The trainer measures them before a search
        # only when such a score has a weight. Not the same as loss_before_search above, which is the validation
        # loss of the training.
        self.simulation_loss_before_search: float | None = None
        self.simulation_accuracy_before_search: float | None = None

    def optimizer_built_for(self, model: nn.Module) -> torch.optim.Optimizer | None:
        """The optimizer the user sent, built again for *model*: the same class with the same settings.

        A torch optimizer holds the parameter tensors of one network. Every growth action and every
        candidate of the search is a network with other tensors, so each training gets its own
        optimizer, with no state from the one before. None when the user sent no optimizer.
        """
        if self.optimizer is None:
            return None
        optimizer_class = type(self.optimizer)
        # AdamW keeps decoupled_weight_decay in its defaults, but sets it itself.
        constructor_arguments = inspect.signature(optimizer_class).parameters
        settings = {name: value for name, value in self.optimizer.defaults.items() if name in constructor_arguments}
        return optimizer_class(model.parameters(), **settings)

    def set_simulation_loaders(self, sim_train_loader: DataLoader, sim_val_loader: DataLoader):
        self.sim_train_loader = sim_train_loader
        self.sim_val_loader = sim_val_loader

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
        self.ACTIONS_ENABLE_WIDEN_CONV_GROUPS = is_enabled
        self.ACTIONS_ENABLE_WIDEN_CONV_KERNEL = is_enabled
        self.ACTIONS_ENABLE_ADD_NORMALIZATION = is_enabled
        if not is_enabled:  # the actions that are off by default are turned on only by their own switch
            self.ACTIONS_ENABLE_ADD_RES_ATTENTION = False
            self.ACTIONS_ENABLE_ADD_RES_FEED_FORWARD = False

    @property
    def mcts_ucb1_c(self) -> float:
        """Exploration weight of the Monte Carlo search's UCB1."""
        return MCTS_UCB1_C if self._mcts_ucb1_c is None else self._mcts_ucb1_c

    @property
    def mcts_rollout_depth(self) -> int:
        """Random follow-up actions after a Monte Carlo candidate is scored (0: score it alone)."""
        return MCTS_ROLLOUT_DEPTH if self._mcts_rollout_depth is None else self._mcts_rollout_depth

    def update_shrink_actions(self, is_enabled: bool):
        self.ACTIONS_ENABLE_DEL_LAYER = is_enabled
        self.ACTIONS_ENABLE_RESIDUAL_BLOCK_SHRINK = is_enabled
        self.ACTIONS_ENABLE_DEL_NEURONS_01 = is_enabled
        self.ACTIONS_ENABLE_DEL_NEURONS_05 = is_enabled
        self.ACTIONS_ENABLE_DEL_NEURONS_09 = is_enabled
