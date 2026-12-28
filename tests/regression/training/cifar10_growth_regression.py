"""Regression: does growingnn still grow a CIFAR-10 network as well as before?

Run it when a feature is finished and its branch is ready to merge (experiments and reports done, PR
comments answered), and compare the result with the reference below. It trains the
setup that first learned CIFAR-10 well (Experiment 013 Phase 18) and uses growingnn only through its
public API, as a user would.

* CIFAR-10: 45,000 training images (random crop, flip, cutout), 5,000 validation images, the official
  10,000 test images for reporting only.
* Start: a small residual network with 904 parameters.
* 10 generations of 30 epochs. The learning rate falls from 0.1 to 0.001 on a cosine over 450 epochs.
* After every generation a Monte Carlo 2 search picks one growth action. Each candidate is scored by
  10 epochs of training on a CCS simulation set (10% of the training images); each search gets 25
  minutes, and Monte Carlo 2 scores every candidate at least once even when that takes longer.

One seed takes about 5 hours on one GPU. The search budget is wall-clock time, so run nothing else on
the GPU meanwhile, and run it from a git worktree of the branch so edits to the checkout do not change
a running seed.

Results are written as each seed ends: ``seed_<n>/run.json`` and ``history.pt``, ``progress.json`` and
``summary.json``. The experiment board in ``seed_<n>/board`` shows a running seed epoch by epoch.

Run from the repository root:

    python -u -m tests.regression.training.cifar10_growth_regression --seeds 1 2 3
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

ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "experiments/data/cifar10"
OUTPUT = ROOT / "testResults/regression/cifar10_growth"
SEEDS = [1]

# Validation accuracy after 10 generations in Experiment 017 (report: experiment-017-tinystories-growth).
REFERENCE_VALIDATION_ACCURACY = {"old code (Experiment 013 Phase 18), seed 1": 0.809,
                                 "Experiment 017, seed 1": 0.707, "Experiment 017, seed 2": 0.623,
                                 "Experiment 017, seed 3": 0.816}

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

    def __init__(self, classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False)
        self.conv1_bn = nn.BatchNorm2d(8)
        self.block_conv = nn.Conv2d(8, 8, kernel_size=3, padding=1, bias=False)
        self.block_bn = nn.BatchNorm2d(8)
        self.linear2 = nn.Linear(8, classes, bias=False)

    def forward(self, x):
        x = torch.relu(self.conv1_bn(self.conv1(x)))
        x = torch.relu(x + self.block_bn(self.block_conv(x)))
        x = F.adaptive_avg_pool2d(x, 1)
        return self.linear2(x.flatten(1))


# Training ---------------------------------------------------------------------------------------

def regression_search() -> gnn.MonteCarlo:
    return gnn.MonteCarlo(seconds=SEARCH_SECONDS, scoring_epochs=SCORING_EPOCHS, ucb_c=1.0,
                          rollout_depth=0,  # score each candidate itself, no random follow-up actions
                          score=candidate_score())


def candidate_score() -> gnn.Score:
    return gnn.Score(accuracy=1.0, parameters=0.0, average_last_epochs=2)


def train_seed(seed: int, folder: Path, search: gnn.MonteCarlo | gnn.BoltzmannSearch | None = None,
               name: str = "CIFAR-10 growth regression", experiment_id: str = "cifar10_growth_regression",
               save_graphs: bool = True, classes: int = 10, dataset: str = "cifar10") -> dict:
    """Train one seed. An experiment that compares with the regression passes its own *search*; the
    data, the network, the training and the simulation set stay those of the regression. *save_graphs* False
    leaves the network drawings out of the board (they need Graphviz). On another dataset, which the experiment gives
    by replacing ``cifar10_loaders``, *classes* is its number of classes and *dataset* its name on the board."""
    gnn.seed_all(seed)
    model = ResidualStarter(classes)
    train, val, clean_train, test = cifar10_loaders()
    _grown, history = gnn.train_generations(
        model, train, val, test=test,
        generations=GENERATIONS,
        epochs=EPOCHS,
        criterion=nn.CrossEntropyLoss(label_smoothing=0.1),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0001),
        max_grad_norm=1.0,
        learning_rate=gnn.Cosine(start=0.1, end=0.001, epochs=SCHEDULE_EPOCHS),
        search=search if search is not None else regression_search(),
        # Drawn from the un-augmented training images.
        simulation_set=gnn.SimulationSet("ccs", fraction=SIMULATION_SET_FRACTION, source=clean_train, seed=seed),
        actions=gnn.Actions(shrink=False, dropout=False),
        stop=gnn.AccuracyStopper(target_accuracy=0.999),
        board=gnn.Board(folder / "board", name=name, dataset=dataset,
                        experiment_id=f"{experiment_id}_seed{seed}", save_graphs=save_graphs),
    )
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
        **progress, "runs": runs, "reference_validation_accuracy": REFERENCE_VALIDATION_ACCURACY,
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
            log(f"DONE seed {seed}: validation {result['final_validation_accuracy']:.4f}, "
                f"test {result['final_test_accuracy']:.4f}, {result['parameters']} parameters, "
                f"{len(result['actions'])} actions")
        status = "complete"
    finally:
        write_summary(args.output, status, args.seeds, None, started)
    for name, accuracy in REFERENCE_VALIDATION_ACCURACY.items():
        log(f"reference, {name}: validation {accuracy:.3f}")


if __name__ == "__main__":
    main()
