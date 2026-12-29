"""The user API: train a network while growth actions change its architecture.

    import growingnn as gnn

    gnn.seed_all(0)
    model, history = gnn.train_generations(model, train_loader, val_loader, generations=10, epochs=30)

Every setting after ``epochs`` is optional. Settings that belong together are one small object:

- ``Cosine``: a learning rate that falls from ``start`` to ``end`` along a cosine;
- ``BoltzmannSearch`` with ``Score``: how the search picks the growth action after each generation;
- ``MonteCarlo``: the earlier search, a Monte Carlo tree search with a time budget;
- ``SimulationSet``: the small part of the data the search trains candidates on;
- ``Actions``: which kinds of actions the search may use;
- ``Board``: the live experiment board, written to a folder.

The optimizer is any torch optimizer made for the model, for example
``optimizer=torch.optim.AdamW(model.parameters())``; plain SGD when none is sent.

To look at what growingnn can do to a model without training it, ``capture_model`` reads the model
and ``list_candidate_actions`` lists every action the search could choose for it. ``draw_architecture``
draws a model's layers and how they connect.

The task (``ClassificationTask``, ``NextTokenTask``) says what the model reads and how loss and
accuracy are measured; classification is the default.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import fx, nn
from torch.utils.data import DataLoader

from growingnn.actions.action import Action
from growingnn.actions.registry import generate_all_actions
from growingnn.board.experiment_board import ExperimentBoard
import growingnn.core.config as project_config
from growingnn.core.config import SIMULATION_SET_SIZE, RunningConfig, default_training_device
from growingnn.core.traced_model import TracedModel
from growingnn.simulation.score_functions.simulation_score import SimulationScore
from growingnn.simulation.simulation_algorithms import boltzmann_search_alg, montecarlo_alg_2
from growingnn.simulation.simulation_schedulers import AlwaysSimulationScheduler
from growingnn.simulation.simulation_set import DEFAULT_SIMULATION_SET, sample_loaders
from growingnn.training import trainer
from growingnn.training.lr_scheduler_action import ActionLearningRateScheduler, ScheduleMode
from growingnn.training.lr_scheduler_global import (
    ComposedLearningRateScheduler,
    ConstantLearningRate,
    CosineAnnealingLearningRate,
)
from growingnn.training.stoppers import BaseStopper
from growingnn.training.task import ClassificationTask, Task
from growingnn.utils.fx_graph_drawer import filtered_fx_graph


@dataclass(frozen=True)
class Cosine:
    """A learning rate falling from *start* to *end* along a cosine over *epochs* epochs (the whole
    run when None). Growth actions do not change it."""

    start: float
    end: float = 0.0
    epochs: int | None = None

    def scheduler(self, run_epochs: int) -> ComposedLearningRateScheduler:
        epochs = self.epochs or run_epochs
        curve = CosineAnnealingLearningRate(t_max=max(epochs - 1, 1), eta_min=self.end, initial_lr=self.start)
        return _without_action_recovery(curve, epochs)


@dataclass(frozen=True)
class Score:
    """How the search scores a candidate after training it on the simulation set: the weighted mean of the parts
    below, each between 0 and 1, with the weight 0 leaving a part out.

    - *accuracy*: the validation accuracy after the scoring training;
    - *loss*: 1 / (validation loss + 1) after the scoring training;
    - *accuracy_difference_log*: how much the validation accuracy changes during the scoring training, smoothed by
      a logarithm, which spreads the small changes: 0.5 for no change, 0.575 for a rise of 1 point, 0.760 for 10.
      It counts from the accuracy right after the action, so an action that lowers the accuracy first scores its way
      back as a rise (report 026); *accuracy_gain_log* does not have this fault;
    - *accuracy_log*: the validation accuracy after the scoring training, smoothed by the same logarithm: 0 for 0%,
      0.52 for 10%, 0.85 for 50%, 1 for 100%;
    - *accuracy_gain_log*: how much higher that accuracy is than the accuracy of the network before the action,
      smoothed by the same logarithm: 0.5 when the candidate ends where the network was, 0.575 one point above it,
      0.425 one point below;
    - *loss_log*: 1 / (1 + log2(1 + validation loss)) after the scoring training: 1 for a loss of 0, 0.5 for 1,
      0.33 for 3;
    - *loss_gain_log*: how many times lower that loss is than the loss of the network before the action, on a
      logarithmic scale: 0.5 for the same loss, 1 for half the loss or less, 0 for twice the loss or more;
    - *parameters*: 1 / (1 + log2(parameters after the action / parameters before it)): 1 for a candidate that adds
      nothing, 0.5 for one twice as large, the same at every size of the network. Even a small weight makes the
      networks much smaller: on CIFAR-10 a weight of 0.1 next to the accuracy stopped the growth (Experiment 038).

    Accuracies and losses after the training are the mean of the last *average_last_epochs* scoring epochs.
    """

    accuracy: float = 1.0
    loss: float = 0.0
    accuracy_difference_log: float = 0.0
    parameters: float = 0.0
    average_last_epochs: int = 1
    accuracy_log: float = 0.0
    accuracy_gain_log: float = 0.0
    loss_log: float = 0.0
    loss_gain_log: float = 0.0

    def simulation_score(self) -> SimulationScore:
        return SimulationScore(weight_acc=self.accuracy, weight_loss=self.loss,
                               weight_acc_difference_log=self.accuracy_difference_log, weight_countW=self.parameters,
                               average_last_epochs=self.average_last_epochs, weight_acc_log=self.accuracy_log,
                               weight_acc_gain_log=self.accuracy_gain_log, weight_loss_log=self.loss_log,
                               weight_loss_gain_log=self.loss_gain_log)


@dataclass(frozen=True)
class MonteCarlo:
    """The Monte Carlo tree search that picks one growth action after every generation.

    *seconds* is each search's time budget, *scoring_epochs* how long each candidate trains on the
    simulation set. *ucb_c* weighs exploring less-measured candidates, *rollout_depth* is the number
    of random follow-up actions after a candidate (0 scores the candidate alone); None keeps the
    library defaults (``MCTS_UCB1_C``, ``MCTS_ROLLOUT_DEPTH`` in ``growingnn.core.config``).
    """

    seconds: float = 60.0
    scoring_epochs: int = 20
    ucb_c: float | None = None
    rollout_depth: int | None = None
    score: Score = field(default_factory=Score)

    def _running_config_settings(self) -> dict[str, Any]:
        """What this search sets in the run's configuration."""
        return {
            "simulation_alg": montecarlo_alg_2,
            "simulation_scheduler": AlwaysSimulationScheduler(self.seconds, self.scoring_epochs),
            "simulation_score": self.score.simulation_score(),
            "mcts_ucb1_c": self.ucb_c,
            "mcts_rollout_depth": self.rollout_depth,
        }


@dataclass(frozen=True)
class BoltzmannSearch:
    """The default search: it measures the possible actions, the good ones several times, and picks the best one.

    Measuring an action means: apply it to a copy of the network, train that shortly on the simulation set and score
    it with *score*. The same action gets another score with another training seed, so one high score
    can be luck. That is why the search returns to good actions and compares the means. It measures
    *rollouts_per_action* times as often as there are possible actions, at most *max_rollouts* times. Unlike
    ``MonteCarlo`` it has no time budget: a search takes as long as its measurements, so it gets longer as the network
    grows (on CIFAR-10, from minutes for a small network to about two hours for a network of a million parameters).

    An action keeps its full chance for *visit_patience* measurements, and every further one multiplies it by
    *visit_decay*. So the search moves on to other actions, but a good one can always be measured again.

    *temperature* says how strongly a better action is preferred: the lower, the more strongly. Set it well below
    the score differences between the actions of your task; the default fits CIFAR-10 accuracies, where the best
    actions of a search lie within about 0.01. *explore_weight* says how often a new action is tried instead of a
    measured one. *prescore_weight* says how strongly the action types and layers that did well in the previous
    search are tried first; 0 switches it off.

    *scoring_epochs* says how long a measurement trains: the first and the last number of epochs. With ``(3, 17)`` the
    first measurements of a search train for 3 epochs, and later ones longer and longer, up to 17. A longer training
    gives a higher score, so the search estimates how much and compares all scores on one scale.
    """

    max_rollouts: int = project_config.BS_MAX_ROLLOUTS
    rollouts_per_action: float = project_config.BS_ROLLOUTS_PER_ACTION
    visit_patience: int = project_config.BS_VISIT_PATIENCE
    visit_decay: float = project_config.BS_VISIT_DECAY
    scoring_epochs: tuple[int, int] = project_config.BS_SCORING_EPOCHS
    score: Score = field(default_factory=Score)
    temperature: float = project_config.BS_TEMPERATURE
    explore_weight: float = project_config.BS_EXPLORE_WEIGHT
    prescore_weight: float = project_config.BS_PRESCORE_WEIGHT

    def _running_config_settings(self) -> dict[str, Any]:
        """What this search sets in the run's configuration; a new search object for every run."""
        return {
            "simulation_alg": boltzmann_search_alg.BoltzmannSearchAlgorithm(
                max_rollouts=self.max_rollouts,
                rollouts_per_action=self.rollouts_per_action,
                visit_patience=self.visit_patience,
                visit_decay=self.visit_decay,
                temperature=self.temperature,
                explore_weight=self.explore_weight,
                prescore_weight=self.prescore_weight,
                scoring_epochs=self.scoring_epochs,
            ),
            # The search counts rollouts and does not read the time. It sets the epochs of every measurement itself.
            "simulation_scheduler": AlwaysSimulationScheduler(0.0, self.scoring_epochs[1]),
            "simulation_score": self.score.simulation_score(),
        }


@dataclass(frozen=True)
class SimulationSet:
    """The small training and validation sets the search scores candidates on.

    *method* is how examples are picked (``"moderate"``, ``"ccs"``, ``"stratified_random"``,
    ``"el2n"``); *size* is the number of training examples, or *fraction* of *source* (the
    training loader when None). *source* lets the set come from un-augmented training data.
    """

    method: str = DEFAULT_SIMULATION_SET
    size: int | None = None
    fraction: float | None = None
    source: DataLoader | None = None
    seed: int = 0

    def examples(self, train_loader: DataLoader) -> int:
        if self.size is not None:
            return self.size
        if self.fraction is not None:
            return round(self.fraction * len((self.source or train_loader).dataset))
        return SIMULATION_SET_SIZE

    def loaders(self, train_loader: DataLoader, val_loader: DataLoader, task: Task,
                model: nn.Module) -> tuple[DataLoader, DataLoader]:
        return sample_loaders(self.source or train_loader, val_loader, self.examples(train_loader),
                              seed=self.seed, method=self.method, task=task, model=model)


@dataclass(frozen=True)
class Actions:
    """Which kinds of actions the search may use: *shrink* (deleting layers and neurons, shrinking
    residual blocks), *dropout* (inserting dropout layers), *attention* (a residual step of attention
    with one head, for networks that read a sequence such as a language model) and *feed_forward* (a
    residual step of a wide layer, an activation and a layer back). The other growth actions are
    always on. *attention* and *feed_forward* are new and off until they are asked for."""

    shrink: bool = True
    dropout: bool = True
    attention: bool = False
    feed_forward: bool = False

    def apply(self, config: RunningConfig) -> None:
        config.update_shrink_actions(self.shrink)
        config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01 = self.dropout
        config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_02 = self.dropout
        config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05 = self.dropout
        config.ACTIONS_ENABLE_ADD_RES_ATTENTION = self.attention
        config.ACTIONS_ENABLE_ADD_RES_FEED_FORWARD = self.feed_forward


@dataclass(frozen=True)
class Board:
    """The live experiment board, written to *folder* while the run trains."""

    folder: Path | str
    name: str = "GrowingNN experiment"
    dataset: str = ""
    experiment_id: str | None = None

    def create(self, device: str) -> ExperimentBoard:
        return ExperimentBoard(self.folder, experiment_id=self.experiment_id, experiment_name=self.name,
                               dataset=self.dataset, device=device)


def train_generations(
    model: nn.Module,
    train: DataLoader,
    val: DataLoader,
    *,
    generations: int,
    epochs: int,
    test: DataLoader | None = None,
    task: Task | None = None,
    criterion: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    max_grad_norm: float | None = None,
    learning_rate: float | Cosine | None = None,
    search: BoltzmannSearch | MonteCarlo = BoltzmannSearch(),
    simulation_set: SimulationSet = SimulationSet(),
    actions: Actions = Actions(),
    stop: BaseStopper | None = None,
    board: Board | None = None,
    device: str | None = None,
    quiet: bool = False,
) -> tuple[nn.Module, dict[str, list[Any]]]:
    """Train *model* for *generations* generations of *epochs* epochs; after each generation the
    search picks one action that changes the architecture. Returns the grown model and the
    training history (per epoch: ``train_loss``, ``val_acc``, ``param_count``, the actions, ...).

    *optimizer* is a torch optimizer made for *model*, for example
    ``torch.optim.AdamW(model.parameters(), weight_decay=0.01)``; plain SGD when None. Growth gives
    the network new parameter tensors, so the same optimizer (its class and settings) is built
    again for every generation and for every candidate the search scores, and its state starts
    again each time. *max_grad_norm* clips gradients when set.

    *learning_rate* is a constant (a float), a ``Cosine``, or None for the library default. It
    replaces the optimizer's own learning rate.
    *criterion* is the loss (cross-entropy when None). *stop* ends training early (for example
    ``AccuracyStopper(0.99)``).
    *search* is ``BoltzmannSearch`` (the default) or ``MonteCarlo``.
    """
    task = task or ClassificationTask()
    device = device or default_training_device()
    settings: dict[str, Any] = {}
    if learning_rate is not None:
        settings["lr_scheduler"] = _learning_rate_scheduler(learning_rate, generations * epochs)
    if stop is not None:
        settings["stopper"] = stop
    config = RunningConfig(
        generations=generations,
        epochs=epochs,
        simulation_set_size=simulation_set.examples(train),
        simulation_set=simulation_set.method,
        quiet=quiet,
        enable_experiment_board=board is not None,
        experiment_board=board.create(device) if board is not None else None,
        device=device,
        optimizer=optimizer,
        max_grad_norm=max_grad_norm,
        task=task,
        criterion=criterion or nn.CrossEntropyLoss(),
        **search._running_config_settings(),
        **settings,
    )
    actions.apply(config)
    sim_train, sim_val = simulation_set.loaders(train, val, task, model)
    return trainer.train_generations(model, train, val, config, sim_train_loader=sim_train,
                                     sim_val_loader=sim_val, test_loader=test)


def capture_model(model: nn.Module, input_shape: tuple[int, ...],
                  input_dtype: torch.dtype = torch.float32) -> TracedModel:
    """Read *model* with ``torch.export`` as ``train_generations`` does, for inputs of *input_shape*
    (batch first) and *input_dtype* (``torch.long`` for token ids). Actions change the result in place;
    ``captured.gm`` is the network it holds."""
    return TracedModel.create(model, input_shape, input_dtype)


def list_candidate_actions(captured: TracedModel, actions: Actions = Actions()) -> list[Action]:
    """Every action the search could choose for *captured* now, with the same kinds and limits as
    ``train_generations``. ``action.execute(captured)`` applies one; apply it to a copy to keep the
    original.

    One thing is different here. New neurons are copies that differ a little from the old ones.
    ``train_generations`` calculates how much from the validation data. This function has no data, so it
    always uses 0.1 (10% of the size of a neuron)."""
    config = RunningConfig(generations=1, epochs=1)  # only its action settings are read
    actions.apply(config)
    return generate_all_actions(captured, config)


def draw_architecture(model: nn.Module | TracedModel, path: str | Path,
                      colors: dict[str, str] | None = None) -> Path:
    """Draw the layers and functions of *model* and how they connect, top to bottom, as the experiment
    board draws its simplified graphs, to *path*. The suffix of *path* gives the format: ``.pdf``,
    ``.png`` or ``.svg``. *colors* fills some nodes, by name (``{"lm_head": "lightblue"}``).

    *model* is what ``train_generations`` returned, a network captured with ``capture_model``, or any
    other module, which is then read with ``torch.fx.symbolic_trace``. Needs Graphviz's ``dot``
    program. Returns the path of the drawing."""
    if isinstance(model, TracedModel):
        graph_module = model.gm
    elif isinstance(model, fx.GraphModule):
        graph_module = model
    else:
        graph_module = fx.symbolic_trace(model)
    path = Path(path)
    drawing = filtered_fx_graph(graph_module, colors, rankdir="TB")
    drawing.attr(dpi="150")  # a sharp picture when the format is an image, no effect on .pdf and .svg
    path.write_bytes(drawing.pipe(format=path.suffix.lstrip(".").lower()))
    return path


def _learning_rate_scheduler(learning_rate: float | Cosine, run_epochs: int) -> ComposedLearningRateScheduler:
    if isinstance(learning_rate, Cosine):
        return learning_rate.scheduler(run_epochs)
    return _without_action_recovery(ConstantLearningRate(float(learning_rate)), run_epochs)


def _without_action_recovery(curve, epochs: int) -> ComposedLearningRateScheduler:
    """The trainer's scheduler for *curve* alone: the factor that lowers the learning rate after a
    growth action stays 1.0."""
    no_recovery = ActionLearningRateScheduler(ScheduleMode.CONSTANT, alpha=1.0)
    return ComposedLearningRateScheduler(curve, no_recovery, total_epochs=epochs)
