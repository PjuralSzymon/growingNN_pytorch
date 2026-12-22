"""The CIFAR-10 loaders of the growth regression, kept in memory and augmented in whole batches on the GPU.

The loaders of tests/regression/training/cifar10_growth_regression.py read and change every image alone, in up to
16 helper processes for each training. On Windows every one of them reserves about 1.7 GB of memory, and the GPU
waits for them most of the time. These give the same images with the same random changes (crop, flip, erase, with
the same probabilities and sizes), so trainings are faster and several of them fit on one machine. The random
numbers are drawn in another order, so a run is not number for number the one of the old loaders.

Use: ``regression.cifar10_loaders = partial(cifar10_loaders_in_memory, regression)`` before ``regression.train_seed``.
``loaders_in_memory`` makes the same loaders from other images of 32 x 32 pixels with three colours.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
from torch.utils.data import Dataset, random_split
from torchvision import datasets

IMAGE_SIZE = 32
CROP_PADDING = 4
ERASE_PROBABILITY = 0.5
ERASED_SHARE_OF_IMAGE = (0.02, 0.33)
ERASED_HEIGHT_TO_WIDTH = (0.3, 3.3)
VALIDATION_IMAGES = 5_000  # held out of the training images
ERASE_TRIES = 10  # as torchvision: a rectangle that does not fit is drawn again, at most this often


class NormalizedImages(Dataset):
    """Images that are not augmented, one by one: the simulation set is drawn from them."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor) -> None:
        self.images = images
        self.labels = labels.tolist()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.images[index], self.labels[index]


class BatchesInMemory:
    """Gives the batches of one epoch, as a ``DataLoader`` does; ``dataset`` holds the same images without augmentation."""

    def __init__(self, pixels: torch.Tensor, labels: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
                 batch_size: int, device: str, augment_and_shuffle: bool = False) -> None:
        self.dataset = NormalizedImages(normalized(pixels, mean, std), labels)
        self.batch_size = batch_size
        self.augment_and_shuffle = augment_and_shuffle
        self.mean, self.std = mean.to(device), std.to(device)
        self.pixels, self.labels = pixels.to(device), labels.to(device)

    def __len__(self) -> int:
        return math.ceil(len(self.labels) / self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        count = len(self.labels)
        device = self.pixels.device
        order = torch.randperm(count, device=device) if self.augment_and_shuffle else torch.arange(count, device=device)
        for chosen in order.split(self.batch_size):
            pixels = self.pixels[chosen]
            if self.augment_and_shuffle:
                images = randomly_erased(normalized(randomly_cropped_and_flipped(pixels), self.mean, self.std))
            else:
                images = normalized(pixels, self.mean, self.std)
            yield images, self.labels[chosen]


def normalized(pixels: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (pixels.float() / 255.0 - mean) / std


def randomly_cropped_and_flipped(pixels: torch.Tensor) -> torch.Tensor:
    """Each image moved by up to 4 pixels in both directions (black comes in at the border) and mirrored half the time."""
    count, device = len(pixels), pixels.device
    padded = torch.nn.functional.pad(pixels, (CROP_PADDING,) * 4)
    positions = torch.arange(IMAGE_SIZE, device=device)
    top = torch.randint(0, 2 * CROP_PADDING + 1, (count, 1), device=device)
    left = torch.randint(0, 2 * CROP_PADDING + 1, (count, 1), device=device)
    mirrored = torch.rand(count, 1, device=device) < 0.5
    rows = top + positions
    columns = left + torch.where(mirrored, IMAGE_SIZE - 1 - positions, positions)
    image = torch.arange(count, device=device)[:, None, None]
    return padded.permute(0, 2, 3, 1)[image, rows[:, :, None], columns[:, None, :]].permute(0, 3, 1, 2)


def randomly_erased(images: torch.Tensor) -> torch.Tensor:
    """Half of the images with one random rectangle set to 0, as torchvision's ``RandomErasing``."""
    count, device = len(images), images.device
    area = torch.empty(count, ERASE_TRIES, device=device).uniform_(*ERASED_SHARE_OF_IMAGE) * IMAGE_SIZE ** 2
    log_ratio = torch.empty(count, ERASE_TRIES, device=device).uniform_(*map(math.log, ERASED_HEIGHT_TO_WIDTH))
    heights, widths = (area * log_ratio.exp()).sqrt().round(), (area / log_ratio.exp()).sqrt().round()
    fits = (heights < IMAGE_SIZE) & (widths < IMAGE_SIZE)
    first_that_fits = fits.float().argmax(dim=1, keepdim=True)
    height, width = heights.gather(1, first_that_fits), widths.gather(1, first_that_fits)
    top = (torch.rand(count, 1, device=device) * (IMAGE_SIZE - height + 1)).floor()
    left = (torch.rand(count, 1, device=device) * (IMAGE_SIZE - width + 1)).floor()
    positions = torch.arange(IMAGE_SIZE, device=device)
    in_rows = (positions >= top) & (positions < top + height)
    in_columns = (positions >= left) & (positions < left + width)
    erased = (torch.rand(count, 1, device=device) < ERASE_PROBABILITY) & fits.any(dim=1, keepdim=True)
    rectangle = in_rows[:, :, None] & in_columns[:, None, :] & erased[:, :, None]
    return images.masked_fill(rectangle[:, None], 0.0)


def cifar10_loaders_in_memory(regression, device: str | None = None) -> tuple[BatchesInMemory, ...]:
    """Training (augmented), validation, training without augmentation and test: the same images in the same roles
    as ``regression.cifar10_loaders()``."""
    download = not (regression.DATA_DIR / "cifar-10-batches-py").is_dir()
    train_and_validation = datasets.CIFAR10(regression.DATA_DIR, train=True, download=download)
    test = datasets.CIFAR10(regression.DATA_DIR, train=False)
    return loaders_in_memory(pixels_and_labels(train_and_validation), pixels_and_labels(test), regression.CIFAR10_MEAN,
                             regression.CIFAR10_STD, regression.BATCH_SIZE, device)


def loaders_in_memory(train_and_validation: tuple[torch.Tensor, torch.Tensor], test: tuple[torch.Tensor, torch.Tensor],
                      mean: tuple[float, ...], std: tuple[float, ...], batch_size: int,
                      device: str | None = None) -> tuple[BatchesInMemory, ...]:
    """Training (augmented), validation, training without augmentation and test, from byte images and their labels."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    pixels, labels = train_and_validation
    train_indices, validation_indices = (part.indices for part in random_split(
        range(len(labels)), [len(labels) - VALIDATION_IMAGES, VALIDATION_IMAGES],
        generator=torch.Generator().manual_seed(0)))
    settings = {"mean": torch.tensor(mean).view(3, 1, 1), "std": torch.tensor(std).view(3, 1, 1),
                "batch_size": batch_size, "device": device}
    train = BatchesInMemory(pixels[train_indices], labels[train_indices], augment_and_shuffle=True, **settings)
    validation = BatchesInMemory(pixels[validation_indices], labels[validation_indices], **settings)
    return train, validation, train, BatchesInMemory(*test, **settings)


def pixels_and_labels(dataset: datasets.CIFAR10) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.from_numpy(dataset.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(dataset.targets)
