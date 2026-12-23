"""Experiment 025.3: the best growingnn can do on CIFAR-100, Tiny ImageNet and ImageNet.

Nothing is compared here. Every dataset gets the one configuration our earlier experiments support
best, and is trained with two seeds. How a run trains (grow, then finish) is in
``experiments/exp025_common.py``; this file holds what differs between the datasets.

    dataset        images       start                                       growth          finish
    CIFAR-100      32 x 32      3 stages, 32 to 128 wide                    up to 30 x 10   100 epochs
    Tiny ImageNet  64 x 64      4 stages, 32 to 256 wide, starts with       up to 20 x 10   60 epochs
                                stride 2 as in Experiment 014
    ImageNet       128 x 128    the same                                    up to 8 x 4     30 epochs

Growth ends early at 90% validation accuracy. Our networks never came near it on these datasets (the best
reached 68% on CIFAR-100 and 43% on Tiny ImageNet), so expect every planned generation to run.

CIFAR-100 gets the most generations: they are cheap with images this small, and 20 of them ended at 54
to 68% in Experiment 009. ImageNet gets few, because one of its epochs has 14 times as many images as
one of Tiny ImageNet.

Augmentation. A network that learns its training images by heart needs more of it, a network that is too
small for its data needs less:

* CIFAR-100: shifts, mirroring, random erasing and TrivialAugment. In Experiment 015 the largest networks
  learned the training images far better than new ones (80% against 62%). TrivialAugment adds one random
  change of color or shape; its paper (arXiv 2103.10158) gives 79.9% with it against 78.4% without for a
  small network, and 84.3% against 82.2% for a large one.
* Tiny ImageNet: the same, with shifts of up to 8 pixels because the images are twice as large. Our earlier
  networks were too small to learn it by heart, but this start has 70 times as many parameters as
  theirs, and there are only 450 training images per class.
* ImageNet: random crops and mirroring only. It has 1.2 million images, and networks of this size are too
  small to learn them by heart. A crop shows at least a quarter of the image: smaller ones mostly
  help large networks.

ImageNet cannot be downloaded by a script. Get ``ILSVRC2012_img_train.tar``,
``ILSVRC2012_img_val.tar`` and ``ILSVRC2012_devkit_t12.tar.gz`` from image-net.org and put them in
``experiments/data/imagenet``. Unpacking them needs ``scipy`` (``pip install scipy``), which is not in
``requirements.txt``. The first start unpacks them and writes every image at 144 x 144
pixels into two files (83 GB together). Training reads only those two, so afterwards the archives and
the unpacked images can be deleted. The official validation images are our test set, since the real
test labels are not public; our own validation set is taken from the training images.

One job, started from the repository root (CIFAR-100 and Tiny ImageNet are downloaded when missing). The probe takes
minutes and only checks that everything works:

    python -u -m experiments.exp025_3_hard_images --probe --datasets cifar100 tiny_imagenet
    python -u -m experiments.exp025_3_hard_images
    python -u -m experiments.exp025_3_hard_images --datasets cifar100 tiny_imagenet
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.datasets.utils import download_and_extract_archive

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
    log,
    run_from_command_line,
    train_on_images,
)

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

SEEDS = (1, 2)
WORKERS = 8
IMAGENET_STORED_SIZE = 144  # pixels; training crops 128 x 128 out of it
IMAGENET_SIZE = 128


# Data -------------------------------------------------------------------------------------------

def load_cifar100(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    return cifar_images(datasets.CIFAR100(str(DATA_DIR / "cifar100"), train=train, download=True))


def load_tiny_imagenet(train: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """The 100,000 training or 10,000 official validation images, our test set. Decoded once, then read
    from one file."""
    folder = DATA_DIR / "tiny-imagenet-200"
    decoded_file = DATA_DIR / f"tiny_imagenet_{'train' if train else 'val'}.pt"
    if not decoded_file.is_file():
        if not (folder / "val").is_dir():
            log("DATA downloading Tiny ImageNet")
            download_and_extract_archive(
                "https://zenodo.org/records/10720917/files/tiny-imagenet-200.zip?download=1", str(DATA_DIR),
                filename="tiny-imagenet-200.zip", md5="90528d7ca1a48142e341f4ef8d21d0de", remove_finished=True)
        log(f"DATA decoding the images for {decoded_file.name}")
        class_numbers = datasets.ImageFolder(str(folder / "train")).class_to_idx
        images = datasets.ImageFolder(str(folder / ("train" if train else "val")), transforms.PILToTensor())
        if not train:  # its images are in one folder, their classes in a text file
            class_of_file = dict(line.split("\t")[:2] for line in
                                 (folder / "val/val_annotations.txt").read_text(encoding="utf-8").splitlines())
            images.samples = [(path, class_numbers[class_of_file[Path(path).name]]) for path, _ in images.samples]
        batches = list(DataLoader(images, batch_size=256, num_workers=WORKERS))
        temporary = decoded_file.with_suffix(".tmp")
        torch.save({"pixels": torch.cat([pixels for pixels, _ in batches]),
                    "labels": torch.cat([labels for _, labels in batches])}, temporary)
        os.replace(temporary, decoded_file)
    decoded = torch.load(decoded_file)
    return decoded["pixels"], decoded["labels"]


class ImageFile:
    """Byte images of one size, stored one after another in a file. ``images[i]`` reads image *i*."""

    def __init__(self, path: Path, size: int) -> None:
        self.path, self.size = path, size

    def __getitem__(self, index: int) -> torch.Tensor:
        image_bytes = 3 * self.size * self.size
        pixels = np.fromfile(self.path, dtype=np.uint8, count=image_bytes, offset=index * image_bytes)
        return torch.from_numpy(pixels).view(3, self.size, self.size)


def load_imagenet(train: bool) -> tuple[ImageFile, torch.Tensor]:
    """The 1.28 million training or 50,000 official validation images, our test set. Resized once and
    written to one file: decoding the original images in every epoch would take longer than training."""
    split = "train" if train else "val"
    pixel_file = DATA_DIR / f"imagenet_{IMAGENET_STORED_SIZE}_{split}.bytes"
    label_file = DATA_DIR / f"imagenet_{IMAGENET_STORED_SIZE}_{split}_labels.pt"
    if not label_file.is_file():  # written last, so its presence says that the pixels are complete
        if not (DATA_DIR / "imagenet").is_dir():  # asked here, because torchvision needs scipy before it looks for the files
            raise FileNotFoundError(f"{DATA_DIR / 'imagenet'} does not exist; the top of this script says which files to put there")
        resize = transforms.Compose([transforms.Resize(IMAGENET_STORED_SIZE),
                                     transforms.CenterCrop(IMAGENET_STORED_SIZE), transforms.PILToTensor()])
        try:
            images = datasets.ImageNet(str(DATA_DIR / "imagenet"), split=split, transform=resize)
        except (RuntimeError, FileNotFoundError) as error:
            raise FileNotFoundError(f"ImageNet is not in {DATA_DIR / 'imagenet'}; the top of this script says "
                                    f"which files to put there ({error})") from error
        log(f"DATA writing {len(images):,} ImageNet images to {pixel_file}")
        with pixel_file.open("wb") as file:
            for batch, (pixels, _) in enumerate(DataLoader(images, batch_size=256, num_workers=WORKERS)):
                file.write(pixels.numpy().tobytes())
                if batch % 500 == 0:
                    log(f"DATA {batch * 256:,} images written")
        torch.save(torch.tensor(images.targets), label_file)
    return ImageFile(pixel_file, IMAGENET_STORED_SIZE), torch.load(label_file)


# Runs -------------------------------------------------------------------------------------------

DATASETS = {
    "cifar100": ImageDataset(
        load_cifar100, held_out=5_000,
        transforms=ImageTransforms(
            mean=(0.5071, 0.4867, 0.4408), std=(0.2675, 0.2565, 0.2761), erase=True,
            augmentation=(transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
                          transforms.TrivialAugmentWide())),
        settings=Settings(
            widths=(32, 64, 128), generations=30, epochs=10, finish_epochs=100, stop_at=0.9,
            search=image_search(minutes=20, scoring_epochs=5),
            simulation_set="moderate", simulation_fraction=0.1),  # the best set for CIFAR-100 in Experiment 015
    ),
    "tiny_imagenet": ImageDataset(
        load_tiny_imagenet, held_out=10_000,
        transforms=ImageTransforms(
            mean=(0.4802, 0.4481, 0.3975), std=(0.2302, 0.2265, 0.2262), erase=True,
            augmentation=(transforms.RandomCrop(64, padding=8), transforms.RandomHorizontalFlip(),
                          transforms.TrivialAugmentWide())),
        settings=Settings(
            widths=(32, 64, 128, 256), first_stride=2, generations=20, epochs=10, finish_epochs=60, stop_at=0.9,
            search=image_search(minutes=30, scoring_epochs=5),
            simulation_set="stratified_random", simulation_fraction=0.1),  # the others need all pixels in memory
    ),
    "imagenet": ImageDataset(
        load_imagenet, held_out=25_000,
        transforms=ImageTransforms(
            mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
            augmentation=(transforms.RandomResizedCrop(IMAGENET_SIZE, scale=(0.25, 1.0), antialias=True),
                          transforms.RandomHorizontalFlip()),
            evaluation=(transforms.CenterCrop(IMAGENET_SIZE),)),
        settings=Settings(
            widths=(32, 64, 128, 256), first_stride=2, generations=8, epochs=4, finish_epochs=30, stop_at=0.9,
            search=image_search(minutes=30, scoring_epochs=5),
            simulation_set="stratified_random", simulation_fraction=0.01,  # 12 images of each class
            batch_size=256),
    ),
}


def train_run(run: Run, folder: Path, probe: bool, workers: int) -> dict:
    return train_on_images(DATASETS[run.dataset], run, folder, probe, workers)


if __name__ == "__main__":
    run_from_command_line(__doc__.split("\n")[0], "exp025_3_hard_images", list(DATASETS), SEEDS, workers=WORKERS,
                          train_run=train_run, results_table=accuracy_table)
