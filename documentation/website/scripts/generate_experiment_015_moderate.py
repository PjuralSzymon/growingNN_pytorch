"""Picture of how the Moderate simulation set picks the images of one CIFAR-100 class (Experiment 015).

The images, the training/validation split (45,000 / 5,000, split seed 0) and the normalization are the
ones the experiment used. Moderate's rule is applied here step by step, as the report describes it:
the class center is the mean image vector, and the kept images are those whose distance to the center
is closest to the median distance.
"""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import random_split
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'experiments/data/cifar100'
OUTPUT = ROOT / 'documentation/website/app/public/assets/experiments/015-moderate.png'
MEAN, STD = np.array((0.5071, 0.4867, 0.4408)), np.array((0.2675, 0.2565, 0.2761))
TRAIN_SIZE, VAL_SIZE = 45_000, 5_000
CLASSES, SIMULATION_SET_SIZE = 100, 4_500
CLASS_NAME = 'apple'
THUMBNAILS = 10
KEPT, OTHER, CENTER = '#eb6834', '#9aa3ad', '#222222'


def class_images(dataset, train_indices, label):
    """The raw images (N, 32, 32, 3) of one class in the training part of the split."""
    rows = [i for i in train_indices if dataset.targets[i] == label]
    return dataset.data[rows]


def moderate_selection(vectors, quota):
    """Moderate's rule: distance of each vector to the class mean, keep the quota closest to the median."""
    center = vectors.mean(axis=0)
    distances = np.linalg.norm(vectors - center, axis=1)
    median = np.sort(distances)[(len(distances) - 1) // 2]  # the lower middle value, as torch.median gives
    kept = np.argsort(np.abs(distances - median), kind='stable')[:quota]
    return center, distances, median, kept


def thumbnail_row(figure, cell, images, title, color, columns=THUMBNAILS):
    """A label line, then one row of thumbnails with a colored frame."""
    rows = cell.subgridspec(2, columns, height_ratios=(.16, 1), hspace=0)
    label = figure.add_subplot(rows[0, :])
    label.axis('off')
    label.text(0, 0, title, fontsize=9, va='bottom', color=color if color != OTHER else 'black')
    for i, image in enumerate(images):
        axis = figure.add_subplot(rows[1, i])
        axis.imshow(image, interpolation='nearest')
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)


class ClassSelection:
    """The training images of one CIFAR-100 class and the ones Moderate keeps, as in the experiment."""

    def __init__(self, class_name=CLASS_NAME):
        dataset = datasets.CIFAR100(str(DATA), train=True, download=False)
        train_part, _ = random_split(range(len(dataset)), [TRAIN_SIZE, VAL_SIZE],
                                     generator=torch.Generator().manual_seed(0))
        self.class_name = class_name
        self.quota = SIMULATION_SET_SIZE // CLASSES
        self.images = class_images(dataset, train_part.indices, dataset.class_to_idx[class_name])
        normalized = (self.images / 255.0 - MEAN) / STD
        self.vectors = normalized.reshape(len(self.images), -1).astype(np.float32)  # float32, as in training
        self.center, self.distances, self.median, self.kept = moderate_selection(self.vectors, self.quota)
        self.is_kept = np.zeros(len(self.images), bool)
        self.is_kept[self.kept] = True

    def mean_image(self):
        return self.images.mean(axis=0).astype(np.uint8)

    def closest(self, count):
        return self.images[np.argsort(self.distances)[:count]]

    def farthest(self, count):
        return self.images[np.argsort(self.distances)[-count:]]

    def kept_examples(self, count):
        """Evenly spaced examples of the kept images, from the smallest to the largest distance."""
        by_distance = self.kept[np.argsort(self.distances[self.kept])]
        return self.images[by_distance[np.linspace(0, self.quota - 1, count).astype(int)]]

    def draw_distances_around_center(self, axis):
        """2D view: the radius is the true distance to the center, the angle comes from the class's
        two main directions of variation (PCA), so similar images sit next to each other."""
        centered = self.vectors - self.center
        _, _, components = np.linalg.svd(centered, full_matrices=False)
        angle = np.arctan2(centered @ components[1], centered @ components[0])
        x, y = self.distances * np.cos(angle), self.distances * np.sin(angle)
        axis.scatter(x[~self.is_kept], y[~self.is_kept], s=10, color=OTHER, alpha=.7,
                     label='other images of the class')
        axis.scatter(x[self.is_kept], y[self.is_kept], s=22, color=KEPT, edgecolor='white', lw=.5,
                     label=f'kept by Moderate ({self.quota})')
        ring = np.linspace(0, 2 * np.pi, 400)
        axis.plot(self.median * np.cos(ring), self.median * np.sin(ring), color=KEPT, ls='--', lw=1.2,
                  label=f'median distance ({self.median:.0f})')
        axis.scatter([0], [0], marker='+', s=180, color=CENTER, lw=2, label='class center (mean image)', zorder=4)
        axis.set_aspect('equal')
        axis.grid(alpha=.2)

    def draw_histogram(self, axis):
        bins = np.linspace(self.distances.min(), self.distances.max(), 40)
        axis.hist(self.distances, bins=bins, color=OTHER, label='all images of the class')
        axis.hist(self.distances[self.is_kept], bins=bins, color=KEPT, label=f'kept by Moderate ({self.quota})')
        axis.axvline(self.median, color=KEPT, ls='--', lw=1.2, label=f'median ({self.median:.0f})')
        axis.set_ylabel('Images')
        axis.grid(alpha=.2, axis='y')

    def describe(self):
        kept = self.distances[self.kept]
        return (f'{self.class_name}: {len(self.images)} images, median {self.median:.1f}, kept distances '
                f'{kept.min():.1f}-{kept.max():.1f}, all {self.distances.min():.1f}-{self.distances.max():.1f}')


def main():
    selection = ClassSelection()
    figure = plt.figure(figsize=(12, 10.5), layout='constrained')
    grid = figure.add_gridspec(5, 2, height_ratios=(4.2, 1.15, 1.15, 1.15, 1.15), width_ratios=(1, 1.15))
    target = figure.add_subplot(grid[0, 0])
    selection.draw_distances_around_center(target)
    target.set_xlabel("along the class's 1st main direction of variation")
    target.set_ylabel('along the 2nd main direction')
    target.set_title('Each image at its true distance from the center', fontsize=10)
    target.legend(fontsize=8, loc='upper right', frameon=True)

    histogram = figure.add_subplot(grid[0, 1])
    selection.draw_histogram(histogram)
    histogram.set_xlabel('Distance to the class center (normalized pixel values)')
    histogram.set_title(f'How far the {len(selection.images)} training images of "{CLASS_NAME}" are from their center',
                        fontsize=10)
    histogram.legend(fontsize=8)

    rows = (
        ([selection.mean_image()], 'Class center: the mean of all images', CENTER),
        (selection.closest(THUMBNAILS), 'Closest to the center: most typical, not kept', OTHER),
        (selection.kept_examples(THUMBNAILS), 'At the median distance: kept by Moderate', KEPT),
        (selection.farthest(THUMBNAILS), 'Farthest from the center: most unusual, not kept', OTHER),
    )
    for row, (row_images, title, color) in zip(range(1, 5), rows):
        thumbnail_row(figure, grid[row, :], row_images, title, color)
    figure.savefig(OUTPUT, dpi=150)
    plt.close(figure)
    print(selection.describe())


if __name__ == '__main__':
    main()
