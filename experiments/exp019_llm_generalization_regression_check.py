"""Experiment 019: regression check of the LLM-generalization branch on CIFAR-10 (Phase 18 rerun).

Does the current code (``torch.export`` capture, width groups) grow CIFAR-10 networks as well as the
code that produced Experiment 013 Phase 18 (Monte Carlo 2)? This script reruns Phase 18's settings and
is written as a user of growingnn would write it: it imports only ``growingnn``, ``torch`` and
``torchvision``, nothing from other experiment scripts.

Seed 1 of the rerun was trained earlier by the previous script (``train_cifar10_exp019_phase18_rerun.py``,
in git history up to 3e3284f), so this script trains seeds 2 and 3 by default.

* CIFAR-10: 45,000 training images (random crop, flip, cutout), 5,000 validation images, the official
  10,000 test images for reporting only.
* Start: a small residual network with 904 parameters.
* 10 generations of 30 epochs. The learning rate falls from 0.1 to 0.001 on a cosine over 450 epochs
  (Phase 18 had 15 generations; its chart and this run stop after 300 epochs).
* After every generation a Monte Carlo 2 search picks one growth action. Each candidate is scored by
  10 epochs of training on a CCS simulation set (10% of the training images); each search gets 25
  minutes, and Monte Carlo 2 scores every candidate at least once even when that takes longer.

Two differences from Phase 18:

* Phase 18 gave each search 60 s per candidate, at least 5 and at most 25 minutes. The library has no
  such setting, so this script gives every search the 25-minute cap. In the Phase 18 rerun (seed 1)
  only the first two searches had less (14 and 20 candidates: 840 s and 1,200 s); from generation 2 on
  every search was capped at 1,500 s.
* Phase 18's data stayed on the GPU and was augmented there, while this script uses ordinary
  torchvision loaders. The images and augmentations are the same, but epochs are slower, and since the
  search budget is wall-clock time, each search measures fewer candidates.

Results are written as each seed ends: ``seed_<n>/run.json`` and ``history.pt``, ``progress.json`` and
``summary.json``. The experiment board in ``seed_<n>/board`` shows a running seed epoch by epoch.

Run from the repository root (one training at a time on the GPU):

    python -u -m experiments.exp019_llm_generalization_regression_check --seeds 2 3
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

import growingnn as gnn
# growingnn/__init__.py does not export these yet, so each module used below is imported once; that
# makes it reachable as gnn.<package>.<module>.
import growingnn.board.experiment_board
import growingnn.core.config
import growingnn.simulation.score_functions.simulation_score
import growingnn.simulation.simulation_algorithms.montecarlo_alg_2
import growingnn.simulation.simulation_schedulers
import growingnn.simulation.simulation_set
import growingnn.training.lr_scheduler_action
import growingnn.training.lr_scheduler_global
import growingnn.training.stoppers
import growingnn.training.trainer
import growingnn.utils.seed

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "experiments/data/cifar10"
OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp019_export_regression/phase18_rerun/regression_check"
SEEDS = [2, 3]

GENERATIONS = 10
EPOCHS = 30
SCHEDULE_EPOCHS = 450  # the learning rate decays as if the run had 15 generations
BATCH_SIZE = 128
SIMULATION_SET_FRACTION = 0.10
SCORING_EPOCHS = 10
SEARCH_SECONDS = 25 * 60.0

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


# Data -------------------------------------------------------------------------------------------

def cifar10_loaders() -> tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    """Augmented training, validation, un-augmented training (to draw the simulation set from) and test."""
    normalize = [transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)]
    augment = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        *normalize,
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0),
    ])
    plain = transforms.Compose(normalize)
    download = not (DATA_DIR / "cifar-10-batches-py").is_dir()
    augmented = datasets.CIFAR10(DATA_DIR, train=True, download=download, transform=augment)
    clean = datasets.CIFAR10(DATA_DIR, train=True, transform=plain)
    test = datasets.CIFAR10(DATA_DIR, train=False, transform=plain)
    clean_train, val = random_split(clean, [45_000, 5_000], generator=torch.Generator().manual_seed(0))
    train = Subset(augmented, clean_train.indices)

    def loader(dataset, shuffle=False):
        return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=4,
                          persistent_workers=True, pin_memory=torch.cuda.is_available())

    return loader(train, shuffle=True), loader(val), loader(clean_train), loader(test)


# Starting network -------------------------------------------------------------------------------

class ResidualStarter(nn.Module):
    """conv -> BatchNorm -> ReLU, one residual block relu(x + BN(conv(x))), global pooling, linear: 904 parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False)
        self.conv1_bn = nn.BatchNorm2d(8)
        self.block_conv = nn.Conv2d(8, 8, kernel_size=3, padding=1, bias=False)
        self.block_bn = nn.BatchNorm2d(8)
        self.linear2 = nn.Linear(8, 10, bias=False)

    def forward(self, x):
        x = torch.relu(self.conv1_bn(self.conv1(x)))
        x = torch.relu(x + self.block_bn(self.block_conv(x)))
        x = F.adaptive_avg_pool2d(x, 1)
        return self.linear2(x.flatten(1))


# Search -----------------------------------------------------------------------------------------

def use_growth_actions_only(config: gnn.core.config.RunningConfig) -> None:
    """No dropout, no deleting layers or neurons, no shrinking residual blocks."""
    config.update_shrink_actions(False)
    config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01 = False
    config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_02 = False
    config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05 = False


# The search's tree settings are module-level values in growingnn.core.config.
gnn.core.config.MCTS_UCB1_C = 1.0
gnn.core.config.MCTS_ROLLOUT_DEPTH = 0  # score each candidate itself, no random follow-up actions


# Training ---------------------------------------------------------------------------------------

def cosine_learning_rate() -> gnn.training.lr_scheduler_global.ComposedLearningRateScheduler:
    """Cosine from 0.1 down to 0.001 over SCHEDULE_EPOCHS, not changed by growth actions.

    Only the cosine matters. The trainer needs a LearningRateScheduler (``alpha_scheduler``,
    ``restarted``, ``structure_changed``), while ``CosineAnnealingLearningRate`` is only a curve
    (``lr_at``). ``ComposedLearningRateScheduler`` is the library's one adapter from a curve to a
    scheduler, and it always multiplies by a factor that recovers after growth actions; a constant
    factor of 1.0 turns that recovery off.
    """
    schedules = gnn.training.lr_scheduler_global
    no_recovery = gnn.training.lr_scheduler_action.ActionLearningRateScheduler(
        gnn.training.lr_scheduler_action.ScheduleMode.CONSTANT, alpha=1.0)
    return schedules.ComposedLearningRateScheduler(
        schedules.CosineAnnealingLearningRate(t_max=SCHEDULE_EPOCHS - 1, eta_min=0.001, initial_lr=0.1),
        no_recovery,
        total_epochs=SCHEDULE_EPOCHS,
    )


def train_seed(seed: int, folder: Path) -> dict:
    gnn.utils.seed.seed_all(seed)
    model = ResidualStarter()
    train, val, clean_train, test = cifar10_loaders()
    simulation_size = round(SIMULATION_SET_FRACTION * len(clean_train.dataset))
    sim_train, sim_val = gnn.simulation.simulation_set.sample_loaders(
        clean_train, val, simulation_size, seed=seed, method="ccs")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    config = gnn.core.config.RunningConfig(
        generations=GENERATIONS,
        epochs=EPOCHS,
        lr_scheduler=cosine_learning_rate(),
        stopper=gnn.training.stoppers.AccuracyStopper(target_accuracy=0.999),
        simulation_alg=gnn.simulation.simulation_algorithms.montecarlo_alg_2,
        simulation_scheduler=gnn.simulation.simulation_schedulers.AlwaysSimulationScheduler(
            SEARCH_SECONDS, SCORING_EPOCHS),
        simulation_score=gnn.simulation.score_functions.simulation_score.SimulationScore(
            weight_acc=1.0, weight_countW=0.0, average_last_epochs=2),
        simulation_set_size=simulation_size,
        criterion=nn.CrossEntropyLoss(label_smoothing=0.1),
        device=device,
        momentum=0.9,
        weight_decay=0.0001,
        max_grad_norm=1.0,
        enable_experiment_board=True,
        experiment_board=gnn.board.experiment_board.ExperimentBoard(
            folder / "board", experiment_id=f"exp019_regression_check_seed{seed}",
            experiment_name="Experiment 019 (Phase 18 rerun, regression check)", dataset="cifar10",
            device=device),
    )
    use_growth_actions_only(config)

    _grown, history = gnn.training.trainer.train_generations(
        model, train, val, config, sim_train_loader=sim_train, sim_val_loader=sim_val, test_loader=test)
    torch.save(history, folder / "history.pt")
    return {
        "seed": seed,
        "final_validation_accuracy": history["val_acc"][-1],
        "best_validation_accuracy": max(history["val_acc"]),
        "final_test_accuracy": history["test_acc"][-1],
        "parameters": history["param_count"][-1],
        "actions": [f"{name} {source} -> {target}".strip() for name, source, target
                    in zip(history["action_name"], history["action_from"], history["action_to"])],
    }


# Results ----------------------------------------------------------------------------------------

def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def finished_runs(output: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("seed_*/run.json"))]


def write_summary(output: Path, status: str, seeds: list[int], running: int | None, started: float) -> None:
    runs = finished_runs(output)
    done = sum(run["seed"] in seeds for run in runs)
    progress = {"status": status, "done": done, "total": len(seeds), "running": running,
                "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "elapsed_seconds": round(time.time() - started)}
    write_json(output / "progress.json", progress)
    test = [run["final_test_accuracy"] for run in runs]
    write_json(output / "summary.json", {
        **progress, "runs": runs,
        "mean_final_test_accuracy": statistics.mean(test) if test else None,
        "stdev_final_test_accuracy": statistics.stdev(test) if len(test) > 1 else None,
    })


def log(message: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    started = time.time()
    status = "failed"
    try:
        for seed in args.seeds:
            folder = args.output / f"seed_{seed}"
            if (folder / "run.json").is_file():
                log(f"SKIP seed {seed}: already finished")
                continue
            write_summary(args.output, "running", args.seeds, seed, started)
            log(f"START seed {seed}")
            result = train_seed(seed, folder)
            write_json(folder / "run.json", result)
            log(f"DONE seed {seed}: test {result['final_test_accuracy']:.4f}, "
                f"{result['parameters']} parameters, {len(result['actions'])} actions")
        status = "complete"
    finally:
        write_summary(args.output, status, args.seeds, None, started)


if __name__ == "__main__":
    main()
