"""Experiment 025.1: the best growingnn can do on MNIST, Fashion-MNIST and CIFAR-10.

Nothing is compared here. Every dataset gets the one configuration our earlier experiments support
best, and is trained with three seeds. How a run trains (grow, then finish) is in
``experiments/exp025_common.py``; this file holds what differs between the datasets.

    dataset         start                          growth            finish      growth ends early at
    MNIST           2 stages, 16 and 32 wide       up to 6 x 10      30 epochs   99.5% validation accuracy
    Fashion-MNIST   3 stages, 16, 32 and 64 wide   up to 10 x 10     60 epochs   95%
    CIFAR-10        3 stages, 32, 64 and 128 wide  up to 15 x 10     100 epochs  93%

The targets are above 90% on purpose. MNIST passes 90% in its first epochs, before anything has grown
(in Experiment 012 runs that stopped there ended at 91 to 93% on the test images), and our best CIFAR-10
runs already reach 91% (Experiment 008).

Augmentation:

* MNIST: small rotations and shifts, as in Experiment 009. No mirroring, a mirrored digit is not a digit.
* Fashion-MNIST: shifts, mirroring and random erasing. With them a ResNet-20 goes from 4.39% to 4.02%
  error in the random erasing paper (arXiv 1708.04896). We have no own runs on this dataset.
* CIFAR-10: the same three, which gave our best runs. Without augmentation the networks of our
  experiments learn the training images by heart and end 11 points lower.

One job, started from the repository root (the datasets are downloaded when missing). The probe takes minutes
and only checks that everything works:

    python -u -m experiments.exp025_1_images --probe
    python -u -m experiments.exp025_1_images
    python -u -m experiments.exp025_1_images --datasets cifar10 --seeds 1
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torchvision import datasets, transforms

# So that "python experiments/<this file>" finds the repository too.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import growingnn.core.config as growingnn_config
from experiments.exp025_common import (
    DATA_DIR,
    ImageDataset,
    ImageTransforms,
    Run,
    Settings,
    accuracy_table,
    cifar_images,
    image_search,
    run_from_command_line,
    train_on_images,
)

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

SEEDS = (1, 2, 3)
HELD_OUT = 5_000  # training images kept for validation


def load_mnist(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    mnist = datasets.MNIST(str(DATA_DIR / "mnist"), train=train, download=True)
    return mnist.data.unsqueeze(1), mnist.targets


def load_fashion_mnist(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    fashion = datasets.FashionMNIST(str(DATA_DIR / "fashion_mnist"), train=train, download=True)
    return fashion.data.unsqueeze(1), fashion.targets


def load_cifar10(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    return cifar_images(datasets.CIFAR10(str(DATA_DIR / "cifar10"), train=train, download=True))


DATASETS = {
    "mnist": ImageDataset(
        load_mnist, HELD_OUT,
        ImageTransforms(mean=(0.1307,), std=(0.3081,),
                        augmentation=(transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),)),
        Settings(widths=(16, 32), generations=6, epochs=10, finish_epochs=30, stop_at=0.995,
                 search=image_search(minutes=5, scoring_epochs=10),
                 simulation_set="ccs", simulation_fraction=0.1),  # the best set for MNIST in Experiment 011
    ),
    "fashion_mnist": ImageDataset(
        load_fashion_mnist, HELD_OUT,
        ImageTransforms(mean=(0.2860,), std=(0.3530,), erase=True,
                        augmentation=(transforms.RandomCrop(28, padding=4), transforms.RandomHorizontalFlip())),
        Settings(widths=(16, 32, 64), generations=10, epochs=10, finish_epochs=60, stop_at=0.95,
                 search=image_search(minutes=10, scoring_epochs=10),
                 simulation_set="ccs", simulation_fraction=0.1),  # as for MNIST, the most similar dataset
    ),
    "cifar10": ImageDataset(
        load_cifar10, HELD_OUT,
        ImageTransforms(mean=(0.4914, 0.4822, 0.4465), std=(0.2023, 0.1994, 0.2010), erase=True,
                        augmentation=(transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip())),
        Settings(widths=(32, 64, 128), generations=15, epochs=10, finish_epochs=100, stop_at=0.93,
                 search=image_search(minutes=20, scoring_epochs=10),
                 simulation_set="moderate", simulation_fraction=0.1),  # the best set for CIFAR-10 in Experiment 011
    ),
}


def train_run(run: Run, folder: Path, probe: bool, workers: int) -> dict:
    return train_on_images(DATASETS[run.dataset], run, folder, probe, workers)


if __name__ == "__main__":
    run_from_command_line(__doc__.split("\n")[0], "exp025_1_images", list(DATASETS), SEEDS, workers=8,
                          train_run=train_run, results_table=accuracy_table)
