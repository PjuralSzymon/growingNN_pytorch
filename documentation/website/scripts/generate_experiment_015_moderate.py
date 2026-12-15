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


def thumbnail_row(figure, cell, images, title, color):
    """A label line, then one row of thumbnails with a colored frame."""
    rows = cell.subgridspec(2, THUMBNAILS, height_ratios=(.16, 1), hspace=0)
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


def main():
    dataset = datasets.CIFAR100(str(DATA), train=True, download=False)
    train_part, _ = random_split(range(len(dataset)), [TRAIN_SIZE, VAL_SIZE],
                                 generator=torch.Generator().manual_seed(0))
    label = dataset.class_to_idx[CLASS_NAME]
    images = class_images(dataset, train_part.indices, label)
    vectors = ((images / 255.0 - MEAN) / STD).reshape(len(images), -1).astype(np.float32)  # float32, as in training
    quota = SIMULATION_SET_SIZE // CLASSES
    center, distances, median, kept = moderate_selection(vectors, quota)
    is_kept = np.zeros(len(images), bool)
    is_kept[kept] = True

    # 2D view: the radius is the true distance to the center, the angle comes from the class's
    # two main directions of variation (PCA), so similar images sit next to each other.
    centered = vectors - center
    _, _, components = np.linalg.svd(centered, full_matrices=False)
    angle = np.arctan2(centered @ components[1], centered @ components[0])
    x, y = distances * np.cos(angle), distances * np.sin(angle)

    figure = plt.figure(figsize=(12, 10.5), layout='constrained')
    grid = figure.add_gridspec(5, 2, height_ratios=(4.2, 1.15, 1.15, 1.15, 1.15), width_ratios=(1, 1.15))
    target = figure.add_subplot(grid[0, 0])
    target.scatter(x[~is_kept], y[~is_kept], s=10, color=OTHER, alpha=.7, label='other images of the class')
    target.scatter(x[is_kept], y[is_kept], s=22, color=KEPT, edgecolor='white', lw=.5,
                   label=f'kept by Moderate ({quota})')
    ring = np.linspace(0, 2 * np.pi, 400)
    target.plot(median * np.cos(ring), median * np.sin(ring), color=KEPT, ls='--', lw=1.2,
                label=f'median distance ({median:.0f})')
    target.scatter([0], [0], marker='+', s=180, color=CENTER, lw=2, label='class center (mean image)', zorder=4)
    target.set_aspect('equal')
    target.set_xlabel("along the class's 1st main direction of variation")
    target.set_ylabel('along the 2nd main direction')
    target.set_title('Each image at its true distance from the center', fontsize=10)
    target.legend(fontsize=8, loc='upper right', frameon=True)
    target.grid(alpha=.2)

    histogram = figure.add_subplot(grid[0, 1])
    bins = np.linspace(distances.min(), distances.max(), 40)
    histogram.hist(distances, bins=bins, color=OTHER, label='all images of the class')
    histogram.hist(distances[is_kept], bins=bins, color=KEPT, label=f'kept by Moderate ({quota})')
    histogram.axvline(median, color=KEPT, ls='--', lw=1.2, label=f'median ({median:.0f})')
    histogram.set_xlabel('Distance to the class center (normalized pixel values)')
    histogram.set_ylabel('Images')
    histogram.set_title(f'How far the {len(images)} training images of "{CLASS_NAME}" are from their center',
                        fontsize=10)
    histogram.legend(fontsize=8)
    histogram.grid(alpha=.2, axis='y')

    order = np.argsort(distances)
    middle = kept[np.argsort(distances[kept])][np.linspace(0, quota - 1, THUMBNAILS).astype(int)]
    mean_image = images.mean(axis=0).astype(np.uint8)
    rows = (
        ([mean_image], 'Class center: the mean of all images', CENTER),
        (images[order[:THUMBNAILS]], 'Closest to the center: most typical, not kept', OTHER),
        (images[middle], 'At the median distance: kept by Moderate', KEPT),
        (images[order[-THUMBNAILS:]], 'Farthest from the center: most unusual, not kept', OTHER),
    )
    for row, (row_images, title, color) in zip(range(1, 5), rows):
        thumbnail_row(figure, grid[row, :], row_images, title, color)
    figure.savefig(OUTPUT, dpi=150)
    plt.close(figure)
    print(f'{CLASS_NAME}: {len(images)} images, median {median:.1f}, kept distances '
          f'{distances[kept].min():.1f}-{distances[kept].max():.1f}, all {distances.min():.1f}-{distances.max():.1f}')


if __name__ == '__main__':
    main()
