"""Integration tests for architecture simulation algorithms."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.fx as fx
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import resnet18

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import growingnn.core.config

growingnn.core.config.ENABLE_LOGGING = False

from growingnn.core.config import RunningConfig
import growingnn.simulation.simulation_algorithms.greedy_alg as greedy_alg
import growingnn.simulation.simulation_algorithms.random_alg as random_alg
from growingnn.utils.fx import GraphStructureQuery
from growingnn.core.traced_model import TracedModel


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, 3, padding=1)
        self.fc = nn.Linear(4 * 8 * 8, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv(x))
        x = torch.nn.functional.adaptive_avg_pool2d(x, (8, 8))
        return self.fc(x.flatten(1))


def _running_config(*, simulation_time: float = 1.0, simulation_score=None):
    x = torch.randn(32, 3, 32, 32)
    y = torch.randint(0, 2, (32,))
    train = DataLoader(TensorDataset(x[:24], y[:24]), batch_size=8, shuffle=True)
    val = DataLoader(TensorDataset(x[24:], y[24:]), batch_size=8)
    cfg = RunningConfig(
        generations=1,
        epochs=1,
        criterion=nn.CrossEntropyLoss(),
    )
    cfg.set_simulation_loaders(train, val)
    cfg.simulation_scheduler.simulation_time = simulation_time
    cfg.simulation_score = simulation_score
    return cfg


def test_random_alg_returns_executable_action():
    """
    random_alg should pick an action that can mutate a traced ResNet-18.
    """
    # Arrange
    gm = fx.symbolic_trace(resnet18(weights=None, num_classes=2))
    traced = TracedModel.create(gm, (1, 3, 32, 32))
    params_before = GraphStructureQuery.get_amount_of_parameters(gm)
    cfg = _running_config()
    cfg.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01 = False
    cfg.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_02 = False
    cfg.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05 = False

    # Act
    action, _, _ = random_alg.get_action(traced, cfg)

    # Assert
    assert action is not None
    action.execute(traced)
    assert GraphStructureQuery.get_amount_of_parameters(gm) != params_before


def test_greedy_alg_returns_action_after_scoring_remaining_roots():
    """
    greedy_alg should score remaining root actions and return one of them.
    """
    # Arrange
    gm = fx.symbolic_trace(_TinyNet())
    traced = TracedModel.create(gm, (1, 3, 8, 8))
    cfg = _running_config(
        simulation_time=0.0,
        simulation_score=SimpleNamespace(score=lambda _gm, _cfg: 0.5),
    )
    cfg.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01 = False
    cfg.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_02 = False
    cfg.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05 = False
    cfg.ACTIONS_ENABLE_ADD_NEURONS_11 = False
    cfg.ACTIONS_ENABLE_ADD_NEURONS_15 = False
    cfg.ACTIONS_ENABLE_ADD_NEURONS_20 = False
    cfg.ACTIONS_ENABLE_DEL_NEURONS_01 = False
    cfg.ACTIONS_ENABLE_DEL_NEURONS_05 = False
    cfg.ACTIONS_ENABLE_DEL_NEURONS_09 = False

    # Act
    action, _, rollouts = greedy_alg.get_action(traced, cfg)

    # Assert
    assert action is not None
    assert rollouts >= 1


def test_boltzmann_search_grows_a_network_through_the_public_api(tmp_path, monkeypatch):
    """The default search, with short trainings: it picks an action in every search, the network grows, and the
    board holds every measurement."""
    import json

    import growingnn as gnn

    monkeypatch.setattr(growingnn.core.config, "DRAW_ARCHITECTURE_PDFS", False)  # the test needs no Graphviz
    gnn.seed_all(0)
    x = torch.randn(48, 3, 8, 8)
    y = torch.randint(0, 2, (48,))
    train = DataLoader(TensorDataset(x[:32], y[:32]), batch_size=8, shuffle=True)
    val = DataLoader(TensorDataset(x[32:], y[32:]), batch_size=8)

    grown, history = gnn.train_generations(
        _TinyNet(), train, val, generations=3, epochs=1, device="cpu", quiet=True, learning_rate=0.01,
        search=gnn.BoltzmannSearch(rollouts_per_action=2.0, scoring_epochs=1),
        simulation_set=gnn.SimulationSet("stratified_random", size=16),
        actions=gnn.Actions(shrink=False, dropout=False),
        board=gnn.Board(tmp_path / "board"),
    )

    assert len(history["action_name"]) == 2
    assert history["param_count"][-1] > history["param_count"][0]
    assert grown(torch.randn(3, 3, 8, 8)).shape == (3, 2)
    first_search = json.loads((tmp_path / "board" / "simulations" / "simulation_gen_0.json").read_text())
    assert first_search["rollouts"] == 10  # the network allows 5 actions
    assert sum(len(row["measuredScores"]) for row in first_search["candidates"]) == 10
    assert [row["chosen"] for row in first_search["candidates"]].count(True) == 1


def test_boltzmann_tree_search_grows_a_network_through_the_public_api(tmp_path, monkeypatch):
    """
    A short run with gnn.BoltzmannTreeSearch should train, pick an action in every search and grow
    the network; the second search uses what the first one remembered.
    """
    import json

    import growingnn as gnn

    # Arrange
    monkeypatch.setattr(growingnn.core.config, "DRAW_ARCHITECTURE_PDFS", False)  # the test needs no Graphviz
    gnn.seed_all(0)
    x = torch.randn(48, 3, 8, 8)
    y = torch.randint(0, 2, (48,))
    train = DataLoader(TensorDataset(x[:32], y[:32]), batch_size=8, shuffle=True)
    val = DataLoader(TensorDataset(x[32:], y[32:]), batch_size=8)
    model = _TinyNet()
    parameters_before = sum(parameter.numel() for parameter in model.parameters())

    # Act
    grown, history = gnn.train_generations(
        model, train, val, generations=3, epochs=1, device="cpu", quiet=True, learning_rate=0.01,
        search=gnn.BoltzmannTreeSearch(max_rollouts=6, rollouts_per_action=2.0, scoring_epochs=1,
                                       temperature=0.05, score=gnn.Score(accuracy=1.0, parameters=0.0)),
        simulation_set=gnn.SimulationSet("stratified_random", size=16),
        actions=gnn.Actions(shrink=False, dropout=False),
        board=gnn.Board(tmp_path / "board", name="BTS integration"),
    )

    # Assert
    assert len(history["action_name"]) >= 2
    assert history["param_count"][-1] > parameters_before
    assert grown(torch.randn(3, 3, 8, 8)).shape == (3, 2)
    first_search = json.loads((tmp_path / "board" / "simulations" / "simulation_gen_0.json").read_text())
    # The network allows 5 growth actions, so 6 rollouts score at least one candidate below a root action.
    assert first_search["rollouts"] == 6
    assert first_search["maxDepth"] >= 2
    assert 1 <= len(first_search["candidates"]) <= 5
    assert sum(1 for row in first_search["candidates"] if row["chosen"]) == 1
    assert {"prescore", "ownScore", "closed"} <= set(first_search["candidates"][0])
