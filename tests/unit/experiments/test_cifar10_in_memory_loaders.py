"""The loaders that keep CIFAR-10 in memory give the images of the regression's loaders, changed in the same random way."""

import torch
from torchvision import transforms

import experiments.cifar10_in_memory_loaders as loaders

MEAN, STD = torch.zeros(3, 1, 1), torch.ones(3, 1, 1)


def _batches(pixels, labels, batch_size=4, augment_and_shuffle=False):
    return loaders.BatchesInMemory(pixels, labels, MEAN, STD, batch_size, "cpu", augment_and_shuffle)


def test_without_augmentation_the_images_are_torchvisions_in_the_same_order():
    pixels = torch.randint(0, 256, (10, 3, 32, 32), dtype=torch.uint8)
    labels = torch.arange(10)
    mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    expected = transforms.Normalize(mean, std)(pixels.float() / 255)
    batches = loaders.BatchesInMemory(pixels, labels, torch.tensor(mean).view(3, 1, 1),
                                      torch.tensor(std).view(3, 1, 1), 4, "cpu")

    images, targets = (torch.cat(part) for part in zip(*batches))

    torch.testing.assert_close(images, expected)
    assert torch.equal(targets, labels)
    assert len(batches) == 3
    torch.testing.assert_close(batches.dataset[7][0], expected[7])
    assert batches.dataset[7][1] == 7


def test_an_augmented_epoch_has_every_image_once():
    labels = torch.arange(50)
    batches = _batches(torch.zeros(50, 3, 32, 32, dtype=torch.uint8), labels, 16, augment_and_shuffle=True)

    targets = torch.cat([target for _, target in batches])

    assert not torch.equal(targets, labels)
    assert torch.equal(targets.sort().values, labels)


def test_a_cropped_image_is_a_moved_and_sometimes_mirrored_window_of_the_padded_image():
    torch.manual_seed(0)
    pixels = torch.randint(1, 256, (1, 3, 32, 32), dtype=torch.uint8)
    padded = torch.nn.functional.pad(pixels[0], (4, 4, 4, 4))
    windows = {}
    for top in range(9):
        for left in range(9):
            window = padded[:, top:top + 32, left:left + 32]
            windows[window.numpy().tobytes()] = (top, left, False)
            windows[window.flip(2).contiguous().numpy().tobytes()] = (top, left, True)

    cropped = loaders.randomly_cropped_and_flipped(pixels.expand(4000, -1, -1, -1))
    found = [windows[image.contiguous().numpy().tobytes()] for image in cropped]

    assert len(set(found)) == 2 * 81
    assert abs(sum(mirrored for _, _, mirrored in found) / len(found) - 0.5) < 0.04


def test_erased_rectangles_have_the_sizes_of_torchvisions():
    torch.manual_seed(0)
    images = torch.ones(4000, 1, 32, 32)
    theirs = transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0)

    our_share = (loaders.randomly_erased(images) == 0).float().mean(dim=(1, 2, 3))
    their_share = torch.stack([(theirs(image) == 0).float().mean() for image in images])

    assert abs((our_share > 0).float().mean() - (their_share > 0).float().mean()) < 0.04
    for part in (0.25, 0.5, 0.75):
        ours, expected = (torch.quantile(share[share > 0], part) for share in (our_share, their_share))
        assert abs(ours - expected) < 0.02, part
