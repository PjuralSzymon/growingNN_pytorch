"""Growing neural networks — PyTorch.

    import growingnn as gnn

    model, history = gnn.train_generations(model, train_loader, val_loader, generations=10, epochs=30)

See ``growingnn.api`` for the settings.
"""

from growingnn.api import (
    SGD,
    Actions,
    Board,
    Cosine,
    MonteCarlo,
    Score,
    SimulationSet,
    capture_model,
    list_candidate_actions,
    train_generations,
)
from growingnn.simulation.sim_action_filters import GroupBanFilter, SimActionFilter
from growingnn.training.stoppers import AccuracyStopper
from growingnn.training.task import ClassificationTask, NextTokenTask
from growingnn.utils.seed import seed_all

__version__ = "0.1.0"

__all__ = [
    "AccuracyStopper",
    "Actions",
    "Board",
    "ClassificationTask",
    "Cosine",
    "GroupBanFilter",
    "MonteCarlo",
    "NextTokenTask",
    "SGD",
    "Score",
    "SimActionFilter",
    "SimulationSet",
    "capture_model",
    "list_candidate_actions",
    "seed_all",
    "train_generations",
]
