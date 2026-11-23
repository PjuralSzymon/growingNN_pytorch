"""
Regression: the full generation loop (train, MCTS simulation, action) on a pretrained CIFAR-10 ResNet18.

Checks that the loop runs end to end on a real model, that at least one action changes the network,
and that every recorded metric is finite with validation accuracy above chance. Training uses a fixed
CIFAR-10 subset and few generations so the script finishes in minutes; each MCTS simulation still
scores every candidate action at least once.
"""

import math
import os
import sys
import urllib.error
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.fx as fx
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import resnet18

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from growingnn.core.config import RunningConfig
from growingnn.simulation.score_functions.simulation_score import SimulationScore
import growingnn.simulation.simulation_algorithms.montecarlo_alg as montecarlo_alg
from growingnn.simulation.simulation_schedulers import AlwaysSimulationScheduler
from growingnn.training.lr_scheduler_action import ActionLearningRateScheduler, LearningRateScheduler, ScheduleMode
from growingnn.training.trainer import train_generations
from growingnn.utils.fx import GraphStructureQuery
from growingnn.utils.fx_graph_drawer import draw_filtered_fx_graph, draw_torch_fx_graph
from growingnn.core.logger import logger

from tests.regression.regression_utils import (
    FOLDER_NAME,
    clear_regression_folder,
    parse_regression_cli,
    regression_cifar_dir,
)

OUT_DIR = FOLDER_NAME + "/training"
DATA_DIR = regression_cifar_dir()
WEIGHTS_PATH = "testResults/regression_cache/resnet18_cifar10_baseline.pt"
WEIGHTS_URL = (
    "https://huggingface.co/Phoenix21/resnet18-cifar10-baseline/resolve/main/"
    "resnet18_cifar10_baseline.pth"
)
NUM_CLASSES = 10
TRAIN_SAMPLES = 5_000
VAL_SAMPLES = 1_000
GENERATIONS = 2
EPOCHS = 2
METRIC_KEYS = ("train_loss", "train_acc", "val_loss", "val_acc", "lr", "param_count")


def _load_cifar10_resnet18(num_classes: int = NUM_CLASSES) -> nn.Module:
    model = resnet18(weights=None, num_classes=num_classes)
    if os.path.exists(WEIGHTS_PATH):
        state_dict = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
        logger.info("Loaded CIFAR-10 pretrained ResNet18 weights")
        return model
    try:
        logger.info("Downloading CIFAR-10 ResNet18 weights from %s", WEIGHTS_URL)
        os.makedirs(os.path.dirname(WEIGHTS_PATH) or ".", exist_ok=True)
        state_dict = torch.hub.load_state_dict_from_url(
            WEIGHTS_URL, progress=True, map_location="cpu"
        )
        torch.save(state_dict, WEIGHTS_PATH)
        model.load_state_dict(state_dict)
        logger.info("Loaded CIFAR-10 pretrained ResNet18 weights")
    except (urllib.error.URLError, OSError) as err:
        logger.warning("Could not download weights (%s); using random init", err)
    return model


def _loaders(batch_size: int = 128):
    logger.info(f"Loading CIFAR10 subset ({TRAIN_SAMPLES} train, {VAL_SAMPLES} val), batch_size {batch_size}")
    os.makedirs(DATA_DIR, exist_ok=True)
    transform = transforms.ToTensor()
    has_cifar = os.path.isdir(os.path.join(DATA_DIR, "cifar-10-batches-py"))
    train = datasets.CIFAR10(DATA_DIR, train=True, download=not has_cifar, transform=transform)
    val = datasets.CIFAR10(DATA_DIR, train=False, download=not has_cifar, transform=transform)

    train = Subset(train, range(TRAIN_SAMPLES))
    val = Subset(val, range(VAL_SAMPLES))
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val, batch_size=batch_size)
    logger.info(f"Loaded CIFAR10: {len(train)} train, {len(val)} val samples")
    return train_loader, val_loader


def _draw_generation_graphs(generation: int, gm: fx.GraphModule) -> None:
    draw_filtered_fx_graph(gm, FOLDER_NAME + "/" + "fx_graph_simplified" + str(generation), fmt="pdf")
    draw_torch_fx_graph(gm, FOLDER_NAME + "/" + "fx_graph" + str(generation), fmt="pdf")


def _plot_metric(values: list[float], name: str, save_path: str) -> None:
    steps = range(1, len(values) + 1)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(steps, values)
    ax.set_xlabel("step")
    ax.set_ylabel(name)
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    args = parse_regression_cli()
    torch.manual_seed(0)
    gm = fx.symbolic_trace(_load_cifar10_resnet18())
    params_before = GraphStructureQuery.get_amount_of_parameters(gm)
    _draw_generation_graphs(0, gm)
    cfg = RunningConfig(
        generations=GENERATIONS,
        epochs=EPOCHS,
        lr_scheduler=ActionLearningRateScheduler(ScheduleMode.PROGRESSIVE, alpha=0.01, steepness=0.5),
        print_every=1,
        simulation_alg=montecarlo_alg,
        simulation_scheduler=AlwaysSimulationScheduler(
            simulation_time=10.0, simulation_epochs=10
        ),
        simulation_score=SimulationScore(weight_acc=0.0, weight_countW=1.0),
        simulation_set_size=100,
        criterion=nn.CrossEntropyLoss(),
        quiet=False,
    )
    cfg.update_shrink_actions(False)
    for flag in (
        "ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01",
        "ACTIONS_ENABLE_ADD_SEQ_DROPOUT_02",
        "ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05",
    ):
        setattr(cfg, flag, False)
    gm, summary = train_generations(gm, *_loaders(), cfg)
    _draw_generation_graphs(summary["generation"][-1], gm)
    assert GraphStructureQuery.get_amount_of_parameters(gm) != params_before

    step_history = {key: summary[key] for key in METRIC_KEYS}
    os.makedirs(OUT_DIR, exist_ok=True)
    for key in METRIC_KEYS:
        _plot_metric(step_history[key], key, OUT_DIR + f"/{key}.png")

    assert len(step_history["val_acc"]) == GENERATIONS * EPOCHS
    assert all(math.isfinite(value) for key in METRIC_KEYS for value in step_history[key])
    assert step_history["val_acc"][-1] > 1 / NUM_CLASSES, "validation accuracy at chance level"

    if not args.save_output:
        clear_regression_folder()
