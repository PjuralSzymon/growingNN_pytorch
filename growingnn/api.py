"""The user API: train a network while growth actions change its architecture.

    import growingnn as gnn

    gnn.seed_all(0)
    model, history = gnn.train_generations(model, train_loader, val_loader, generations=10, epochs=30)

Every setting after ``epochs`` is optional. Settings that belong together are one small object:

- ``Cosine``: a learning rate that falls from ``start`` to ``end`` along a cosine;
- ``MonteCarlo`` with ``Score``: how the search picks the growth action after each generation;
- ``BoltzmannTreeSearch`` with ``Prescore``: another search, which scores only a part of the actions;
- ``SimulationSet``: the small part of the data the search trains candidates on;
- ``Actions``: which kinds of actions the search may use;
- ``Board``: the live experiment board, written to a folder.

The optimizer is any torch optimizer made for the model, for example
``optimizer=torch.optim.AdamW(model.parameters())``; plain SGD when none is sent.

To look at what growingnn can do to a model without training it, ``capture_model`` reads the model
and ``list_candidate_actions`` lists every action the search could choose for it. ``choose_action``
runs one search for a model as it is and returns the action the search picks.

The task (``ClassificationTask``, ``NextTokenTask``) says what the model reads and how loss and
accuracy are measured; classification is the default.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from growingnn.actions.action import Action
from growingnn.actions.registry import generate_all_actions
from growingnn.board.experiment_board import ExperimentBoard
from growingnn.core.config import SIMULATION_SET_SIZE, RunningConfig, default_training_device
from growingnn.core.traced_model import TracedModel
from growingnn.simulation.score_functions.simulation_score import SimulationScore
from growingnn.simulation.simulation_action_filters import SimulationActionFilter
from growingnn.simulation.simulation_algorithms import boltzmann_tree_search_alg, montecarlo_alg_2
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
    """How the search scores a candidate after training it on the simulation set: a weighted sum
    of its validation accuracy, its validation loss and its parameter count, averaged over the
    last *average_last_epochs* scoring epochs."""

    accuracy: float = 1.0
    loss: float = 0.0
    parameters: float = 0.5
    average_last_epochs: int = 1

    def simulation_score(self) -> SimulationScore:
        return SimulationScore(weight_acc=self.accuracy, weight_loss=self.loss, weight_countW=self.parameters,
                               average_last_epochs=self.average_last_epochs)


@dataclass(frozen=True)
class MonteCarlo:
    """The Monte Carlo tree search that picks one growth action after every generation.

    *seconds* is each search's time budget, *scoring_epochs* how long each candidate trains on the
    simulation set. *ucb_c* weighs exploring less-measured candidates, *rollout_depth* is the number
    of random follow-up actions after a candidate (0 scores the candidate alone); None keeps the
    library defaults (``MCTS_UCB1_C``, ``MCTS_ROLLOUT_DEPTH`` in ``growingnn.core.config``).
    *action_filter* shortens the list of root actions of each search with what the previous searches
    measured: ``PlaceBanWithinTypeFilter()`` leaves out the places that scored worst,
    ``ActionBudgetFilter()`` keeps at most a fixed number of actions; None searches every action.
    Each run starts from a fresh copy of it.
    """

    seconds: float = 60.0
    scoring_epochs: int = 20
    ucb_c: float | None = None
    rollout_depth: int | None = None
    score: Score = field(default_factory=Score)
    action_filter: SimulationActionFilter | None = None

    def running_config_settings(self) -> dict[str, Any]:
        """What this search sets in the run's configuration; a fresh copy of the filter for every run."""
        return {
            "simulation_alg": montecarlo_alg_2,
            "simulation_scheduler": AlwaysSimulationScheduler(self.seconds, self.scoring_epochs),
            "simulation_score": self.score.simulation_score(),
            "mcts_ucb1_c": self.ucb_c,
            "mcts_rollout_depth": self.rollout_depth,
            "simulation_action_filter": copy.deepcopy(self.action_filter),
        }


@dataclass(frozen=True)
class Prescore:
    """How strongly the previous search steers which new candidates ``BoltzmannTreeSearch`` tries.

    A candidate that is not scored yet gets a prescore, a weighted sum of four numbers between 0 and
    1; candidates with a higher prescore are tried first. *action_type* weighs how well the action's
    type scored in the previous search, *layer* how well actions on the same layers scored, *random*
    a random number (so the choice does not repeat itself), and *parameters* how many parameters the
    action adds (it lowers the prescore, and only when ``Score.parameters`` is above 0). None keeps
    the library default (``BTS_PRESCORE_*`` in ``growingnn.core.config``); 0 switches a part off.
    The weights should sum to a few times the search's *temperature*.
    """

    action_type: float | None = None
    layer: float | None = None
    random: float | None = None
    parameters: float | None = None


@dataclass(frozen=True)
class BoltzmannTreeSearch:
    """A search that scores only a part of the possible actions and picks the best one it scored.

    ``MonteCarlo`` trains every action the network allows at least once, so its searches get longer
    as the network grows. This search does a fixed number of rollouts. Each rollout trains one
    candidate for *scoring_epochs* on the simulation set and scores it with *score*. A search does
    at most *max_rollouts* of them, and for a short list of actions *rollouts_per_action* times the
    number of actions.

    Which candidates it trains: it remembers how action types and layers scored in the previous
    search and tries those first (*prescore*). It also returns to candidates it has scored and
    tries a further action after them; *child_score_weight* says how much that score changes the
    score of the action before it (0: not at all, 1: it replaces it). *child_score_rule* says which
    of those scores count: with ``"newest"`` every new score moves the action towards it, up or down;
    with ``"best"`` only a score higher than the action's own raises it.

    *temperature* says how strongly a better candidate is preferred. Set it to the size of the
    score differences between the candidates of your task; a start value is the best score of a
    search minus a typical one. *explore_weight* says how often a new candidate is tried instead of
    a scored one (higher: more different actions, each visited less). A scored candidate keeps its
    full chance for *visit_patience* visits, and every further visit multiplies it by *visit_decay*.
    *level_influence* makes the search try fewer new candidates when the scores are high; it reads
    the score as an accuracy, so use 0 when the score is not the accuracy alone.

    None keeps the library default (``BTS_*`` in ``growingnn.core.config``). Each run starts with an
    empty memory. No experiment has compared this search with ``MonteCarlo`` yet.
    """

    max_rollouts: int | None = None
    rollouts_per_action: float | None = None
    scoring_epochs: int = 20
    score: Score = field(default_factory=Score)
    temperature: float | None = None
    prescore: Prescore = field(default_factory=Prescore)
    explore_weight: float | None = None
    visit_patience: int | None = None
    visit_decay: float | None = None
    level_influence: float | None = None
    child_score_weight: float | None = None
    child_score_rule: str | None = None

    def running_config_settings(self) -> dict[str, Any]:
        """What this search sets in the run's configuration; a new search object for every run."""
        return {
            "simulation_alg": boltzmann_tree_search_alg.BoltzmannTreeSearchAlgorithm(
                max_rollouts=self.max_rollouts,
                rollouts_per_root_action=self.rollouts_per_action,
                temperature=self.temperature,
                child_score_weight=self.child_score_weight,
                child_score_rule=self.child_score_rule,
                visit_patience=self.visit_patience,
                visit_decay=self.visit_decay,
                explore_weight=self.explore_weight,
                level_influence=self.level_influence,
                prescore_action_type=self.prescore.action_type,
                prescore_layer=self.prescore.layer,
                prescore_random=self.prescore.random,
                prescore_parameters=self.prescore.parameters,
            ),
            # The search counts rollouts and does not read the time.
            "simulation_scheduler": AlwaysSimulationScheduler(0.0, self.scoring_epochs),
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
    residual blocks) and *dropout* (inserting dropout layers). Growth actions are always on."""

    shrink: bool = True
    dropout: bool = True

    def apply(self, config: RunningConfig) -> None:
        config.update_shrink_actions(self.shrink)
        config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01 = self.dropout
        config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_02 = self.dropout
        config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05 = self.dropout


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
    search: MonteCarlo | BoltzmannTreeSearch = MonteCarlo(),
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
    *search* is ``MonteCarlo`` (the default), which scores every action the network allows, or
    ``BoltzmannTreeSearch``, which scores only a part of them.
    """
    task = task or ClassificationTask()
    config = _running_config(
        train, generations=generations, epochs=epochs, task=task, criterion=criterion, optimizer=optimizer,
        max_grad_norm=max_grad_norm, learning_rate=learning_rate, search=search, simulation_set=simulation_set,
        actions=actions, stop=stop, board=board, device=device, quiet=quiet)
    sim_train, sim_val = simulation_set.loaders(train, val, task, model)
    return trainer.train_generations(model, train, val, config, sim_train_loader=sim_train,
                                     sim_val_loader=sim_val, test_loader=test)


def choose_action(
    model: nn.Module,
    train: DataLoader,
    val: DataLoader,
    *,
    task: Task | None = None,
    criterion: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    max_grad_norm: float | None = None,
    learning_rate: float | Cosine | None = None,
    search: MonteCarlo | BoltzmannTreeSearch = MonteCarlo(),
    simulation_set: SimulationSet = SimulationSet(),
    actions: Actions = Actions(),
    board: Board | None = None,
    device: str | None = None,
) -> Action | None:
    """Run one search for *model* as it is now, without training it, and return the action the search
    chooses; None when the model allows no action.

    Every setting means what it means in ``train_generations``. *optimizer*, *criterion*,
    *max_grad_norm* and *learning_rate* say how the search trains its candidates; each candidate
    starts the learning rate from its beginning, so a ``Cosine`` needs its *epochs* here. The search
    has no memory of an earlier search.

    *model* is not changed. To apply the action: ``action.execute(gnn.capture_model(model, input_shape))``.
    With *board*, what the search scored is written to the board's folder.
    """
    if isinstance(learning_rate, Cosine) and learning_rate.epochs is None:
        raise ValueError("choose_action needs Cosine(..., epochs=...): there is no run whose length the "
                         "learning rate could take.")
    task = task or ClassificationTask()
    config = _running_config(
        train, generations=1, epochs=1, task=task, criterion=criterion, optimizer=optimizer,
        max_grad_norm=max_grad_norm, learning_rate=learning_rate, search=search, simulation_set=simulation_set,
        actions=actions, stop=None, board=board, device=device, quiet=True)
    sim_train, sim_val = simulation_set.loaders(train, val, task, model)
    return trainer.choose_action(model, train, val, config, sim_train_loader=sim_train, sim_val_loader=sim_val)


def _running_config(
    train: DataLoader,
    *,
    generations: int,
    epochs: int,
    task: Task,
    criterion: nn.Module | None,
    optimizer: torch.optim.Optimizer | None,
    max_grad_norm: float | None,
    learning_rate: float | Cosine | None,
    search: MonteCarlo | BoltzmannTreeSearch,
    simulation_set: SimulationSet,
    actions: Actions,
    stop: BaseStopper | None,
    board: Board | None,
    device: str | None,
    quiet: bool,
) -> RunningConfig:
    """The trainer's configuration for what the user sent to ``train_generations`` or ``choose_action``."""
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
        **search.running_config_settings(),
        **settings,
    )
    actions.apply(config)
    return config


def capture_model(model: nn.Module, input_shape: tuple[int, ...],
                  input_dtype: torch.dtype = torch.float32) -> TracedModel:
    """Read *model* with ``torch.export`` as ``train_generations`` does, for inputs of *input_shape*
    (batch first) and *input_dtype* (``torch.long`` for token ids). Actions change the result in place;
    ``captured.gm`` is the network it holds."""
    return TracedModel.create(model, input_shape, input_dtype)


def list_candidate_actions(captured: TracedModel, actions: Actions = Actions()) -> list[Action]:
    """Every action the search could choose for *captured* now, with the same kinds and limits as
    ``train_generations``. ``action.execute(captured)`` applies one; apply it to a copy to keep the
    original."""
    config = RunningConfig(generations=1, epochs=1)  # only its action settings are read
    actions.apply(config)
    return generate_all_actions(captured, config)


def _learning_rate_scheduler(learning_rate: float | Cosine, run_epochs: int) -> ComposedLearningRateScheduler:
    if isinstance(learning_rate, Cosine):
        return learning_rate.scheduler(run_epochs)
    return _without_action_recovery(ConstantLearningRate(float(learning_rate)), run_epochs)


def _without_action_recovery(curve, epochs: int) -> ComposedLearningRateScheduler:
    """The trainer's scheduler for *curve* alone: the factor that lowers the learning rate after a
    growth action stays 1.0."""
    no_recovery = ActionLearningRateScheduler(ScheduleMode.CONSTANT, alpha=1.0)
    return ComposedLearningRateScheduler(curve, no_recovery, total_epochs=epochs)
