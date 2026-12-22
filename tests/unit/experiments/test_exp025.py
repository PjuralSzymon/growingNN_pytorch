"""Experiment 025 trains every dataset in two phases, grow and finish, and publishes every run as it ends.
These tests use random data and fakes: they download nothing and need neither a GPU nor ``aeon``."""

import sys

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import Subset

import experiments.exp025_1_images as images
import experiments.exp025_2_time_series as time_series
import experiments.exp025_3_hard_images as hard_images
import experiments.exp025_common as shared
import growingnn as gnn

IMAGE_DATASETS = {**images.DATASETS, **hard_images.DATASETS}
# channels, stored size and classes of each image dataset
IMAGE_SHAPES = {"mnist": (1, 28, 10), "fashion_mnist": (1, 28, 10), "cifar10": (3, 32, 10), "cifar100": (3, 32, 100),
                "tiny_imagenet": (3, 64, 200), "imagenet": (3, hard_images.IMAGENET_STORED_SIZE, 1000)}


def _random_images(count, channels, size, classes):
    generator = torch.Generator().manual_seed(0)
    return (torch.randint(0, 256, (count, channels, size, size), dtype=torch.uint8, generator=generator),
            torch.arange(count) % classes)


def _random_series(per_class, variables=2, steps=40):
    classes = np.repeat(np.arange(len(per_class)), per_class)
    return np.random.default_rng(0).normal(3.0, 2.0, (len(classes), variables, steps)), classes


def _fake_result(accuracy, **more):
    return {"test_accuracy": accuracy, "test_accuracy_before_growth": 0.1, "test_accuracy_after_growth": 0.2,
            "growth_actions": 2, "parameters": 1000, "seconds": 60, **more}


class SwitchedOff(BaseException):
    """The computer is switched off in the middle of a run."""


class FakeTraining:
    """Takes the place of a script's ``train_run`` and remembers the runs it was asked for. The dataset
    *broken* fails; at *switched_off_at* it keeps the published progress and stops everything."""

    def __init__(self, broken=None, switched_off_at=None):
        self.broken, self.switched_off_at = broken, switched_off_at
        self.trained, self.published = [], None

    def __call__(self, run, folder, probe, workers):
        self.trained.append((run.name, probe))
        if run.name == self.switched_off_at:
            self.published = [shared.read_json(folder.parent / name) for name in ("progress.json", "summary.json")]
            raise SwitchedOff
        if run.dataset == self.broken:
            raise RuntimeError("out of memory")
        return _fake_result(run.seed / 10)


def _experiment(output, datasets, seeds, training):
    return shared.Experiment(output, datasets, seeds, False, 0, training, shared.accuracy_table)


# Starting networks ------------------------------------------------------------------------------

@pytest.mark.parametrize("name", IMAGE_DATASETS)
def test_starter_fits_the_augmented_and_the_plain_images(name):
    channels, size, classes = IMAGE_SHAPES[name]
    dataset = IMAGE_DATASETS[name]
    pixels, _ = _random_images(2, channels, size, classes)
    model = shared.ResidualStarter(channels, dataset.settings.widths, classes,
                                   first_stride=dataset.settings.first_stride)

    trained_on = torch.stack([dataset.transforms.for_training()(image) for image in pixels])
    measured_on = torch.stack([dataset.transforms.for_evaluation()(image) for image in pixels])

    assert trained_on.shape == measured_on.shape
    assert trained_on.dtype == measured_on.dtype == torch.float32
    assert model(trained_on).shape == (2, classes)


@pytest.mark.parametrize("inputs, kernel, shape", [(3, (3, 3), (2, 3, 32, 32)), (2, (1, 7), (2, 2, 1, 40))])
def test_search_can_deepen_widen_and_copy_the_starter(inputs, kernel, shape):
    captured = gnn.capture_model(shared.ResidualStarter(inputs, (8, 16), 5, kernel), shape)

    kinds = {type(action).__name__ for action in
             gnn.list_candidate_actions(captured, gnn.Actions(shrink=False, dropout=False))}

    assert {"WidenConv", "AddSeqConvLayer", "AddResConvLayer", "ResidualBlockAction"} <= kinds


# Image data -------------------------------------------------------------------------------------

def test_image_data_keeps_validation_images_out_of_training():
    train, test = _random_images(60, 3, 32, 10), _random_images(20, 3, 32, 10)

    data = shared.image_data(train, test, images.DATASETS["cifar10"].transforms, held_out=12, batch_size=16, workers=0)

    training, validation = set(data.train.dataset.indices), set(data.val.dataset.indices)
    assert (len(training), len(validation), len(data.test.dataset)) == (48, 12, 20)
    assert not training & validation
    assert set(data.simulation_source.dataset.indices) == training
    assert data.simulation_source.batch_size == data.train.batch_size == 16
    assert (data.inputs, data.classes) == (3, 10)


def test_only_the_training_images_are_augmented():
    train, test = _random_images(60, 3, 32, 10), _random_images(20, 3, 32, 10)
    data = shared.image_data(train, test, images.DATASETS["cifar10"].transforms, held_out=12, batch_size=16, workers=0)

    for loader in (data.val, data.test, data.simulation_source):
        assert torch.equal(loader.dataset[0][0], loader.dataset[0][0])
    assert any(not torch.equal(data.train.dataset[0][0], data.train.dataset[0][0]) for _ in range(5))


def test_growingnn_reads_the_labels_without_opening_the_images():
    labels = torch.arange(30) % 3
    unreadable = Subset(shared.Images(pixels=None, targets=labels, transform=None), range(5, 30))
    loader = shared.training_loader(unreadable, batch_size=4)

    train, val = gnn.SimulationSet("stratified_random", size=12).loaders(loader, loader, gnn.ClassificationTask(), None)

    assert len(train.dataset) == 12 and len(val.dataset) == 3


def test_image_file_reads_every_image_back(tmp_path):
    pixels, _ = _random_images(5, 3, 8, 10)
    (tmp_path / "images.bytes").write_bytes(pixels.numpy().tobytes())

    stored = hard_images.ImageFile(tmp_path / "images.bytes", size=8)

    assert all(torch.equal(stored[index], pixels[index]) for index in range(5))


def test_tiny_imagenet_takes_the_validation_classes_from_the_text_file(tmp_path, monkeypatch):
    folder = tmp_path / "tiny-imagenet-200"
    colors = {"n01": 10, "n02": 200}
    for name, color in colors.items():
        (folder / "train" / name / "images").mkdir(parents=True)
        Image.new("RGB", (64, 64), (color,) * 3).save(folder / "train" / name / "images" / f"{name}_0.JPEG")
    (folder / "val/images").mkdir(parents=True)
    Image.new("RGB", (64, 64), (200,) * 3).save(folder / "val/images/val_0.JPEG")
    Image.new("RGB", (64, 64), (10,) * 3).save(folder / "val/images/val_1.JPEG")
    (folder / "val/val_annotations.txt").write_text("val_0.JPEG\tn02\t0\t0\t9\t9\nval_1.JPEG\tn01\t0\t0\t9\t9\n")
    monkeypatch.setattr(hard_images, "DATA_DIR", tmp_path)
    monkeypatch.setattr(hard_images, "WORKERS", 0)

    pixels, labels = hard_images.load_tiny_imagenet(train=False)

    assert pixels.shape == (2, 3, 64, 64) and pixels.dtype == torch.uint8
    assert labels.tolist() == [1, 0]
    assert hard_images.load_tiny_imagenet(train=True)[1].tolist() == [0, 1]


def test_missing_imagenet_says_where_its_files_belong(tmp_path, monkeypatch):
    monkeypatch.setattr(hard_images, "DATA_DIR", tmp_path)

    with pytest.raises(FileNotFoundError, match="imagenet"):
        hard_images.load_imagenet(train=True)


# Time series ------------------------------------------------------------------------------------

def test_every_class_is_held_out_unless_it_has_a_single_series():
    _, classes = _random_series((1, 2, 9))

    kept, held_out = time_series.hold_out_of_every_class(classes, 1 / 3, seed=1)

    assert sorted(kept + held_out) == list(range(12))
    assert np.bincount(classes[held_out], minlength=3).tolist() == [0, 1, 3]
    assert np.bincount(classes[kept], minlength=3).tolist() == [1, 1, 6]


def test_network_finishes_on_all_training_series_and_grows_on_a_part():
    train, classes = _random_series((6, 6))
    data = time_series.series_data("GunPoint", train, classes, *_random_series((4, 4)), seed=1, batch_size=32)

    assert len(data.train.dataset.series) == 8 and len(data.val.dataset) == 4
    assert len(data.finish_train.dataset.series) == len(data.finish_val.dataset) == 12
    assert len(data.test.dataset) == 8
    assert len(data.train.dataset) >= time_series.EPOCH_SERIES
    assert data.train.dataset[0][0].shape == (2, 1, 40)


def test_test_series_are_normalized_with_the_training_series():
    train, classes = _random_series((6, 6))
    data = time_series.series_data("GunPoint", train, classes, train + 100.0, classes, seed=1, batch_size=32)

    everything = data.finish_val.dataset.series
    assert everything.mean(dim=(0, 2, 3)).abs().max() < 1e-5
    assert data.test.dataset.series.mean() > 10  # not normalized by its own mean


@pytest.mark.parametrize("steps", [8, 30, 151])
def test_warping_a_window_keeps_the_shape_and_changes_the_series(steps):
    torch.manual_seed(0)
    series = torch.randn(3, 1, steps)

    warped = [time_series.warp_random_window(series) for _ in range(10)]

    assert all(result.shape == series.shape for result in warped)
    assert not any(torch.allclose(result, series) for result in warped)


def test_spectra_are_scaled_but_never_warped(monkeypatch):
    monkeypatch.setattr(time_series, "warp_random_window", None)  # calling it would fail
    series = torch.randn(2, 1, 50)
    augmentation = time_series.SeriesAugmentation(warp=False)

    for _ in range(20):
        factors = augmentation(series) / series
        assert torch.allclose(factors, factors[..., :1].expand_as(factors), atol=1e-4)


def test_time_series_table_compares_the_means_with_rocket():
    results = {
        "Coffee_seed1": {"dataset": "Coffee", **_fake_result(0.9, rocket_test_accuracy=1.0)},
        "Coffee_seed2": {"dataset": "Coffee", **_fake_result(1.0, rocket_test_accuracy=1.0)},
        "Computers_seed1": {"dataset": "Computers", **_fake_result(0.8, rocket_test_accuracy=0.7)},
        "NATOPS_seed1": {"dataset": "NATOPS", **_fake_result(0.5, rocket_test_accuracy=0.5)},
    }

    table = time_series.comparison_table(results, [])

    assert "| Coffee | 95.00% | 100.00% | -5.00 pp | 100.00% | 2.0 |" in table
    assert "| **Mean accuracy** | 87.50% | 85.00% | +2.50 pp | 88.06% |  |" in table
    assert "better on 1, equal on 0 and worse on 1 of 2" in table
    assert "| NATOPS | 50.00% | 50.00% | +0.00 pp |  | 2.0 |" in table


# Training ---------------------------------------------------------------------------------------

def _tiny_run(tmp_path, stop_at=2.0):
    """A run of the real training on 48 random images, on the processor."""
    settings = shared.Settings(
        widths=(2,), generations=2, epochs=1, finish_epochs=1, stop_at=stop_at,
        search=gnn.MonteCarlo(seconds=0.0, scoring_epochs=1, rollout_depth=0, score=gnn.Score(parameters=0.0)),
        simulation_set="stratified_random", simulation_fraction=0.25, batch_size=16)
    data = shared.image_data(_random_images(60, 1, 8, 2), _random_images(8, 1, 8, 2),
                             shared.ImageTransforms((0.5,), (0.5,), augmentation=()), held_out=12, batch_size=16,
                             workers=0)
    run, folder = shared.Run("tiny", 1), tmp_path / "tiny_seed1"
    folder.mkdir(exist_ok=True)
    gnn.seed_all(1)
    return shared.grow_then_finish(shared.ResidualStarter(1, (2,), 2), data, settings, run, folder), folder


def test_a_run_grows_then_finishes_and_saves_both_networks(tmp_path):
    result, folder = _tiny_run(tmp_path)

    assert result["generations"] == 2 and len(result["actions"]) == 1
    assert result["parameters"] > result["starting_parameters"]
    assert len(shared.read_json(folder / "finish.json")["train_loss"]) == 1
    for name in ("grown.pt", "final.pt"):
        network = torch.load(folder / name, weights_only=False, map_location="cpu")
        assert shared.parameter_count(network) == result["parameters"]
        assert network(torch.zeros(2, 1, 8, 8)).shape == (2, 2)
    assert (folder / "board_growth/main.json").is_file() and (folder / "board_finish/main.json").is_file()


def test_a_saved_grown_network_computes_the_same_and_can_grow_further(tmp_path):
    captured = gnn.capture_model(shared.ResidualStarter(1, (4,), 3), (2, 1, 8, 8))
    actions = gnn.Actions(shrink=False, dropout=False)
    gnn.list_candidate_actions(captured, actions)[0].execute(captured)
    grown, example = captured.gm.eval(), torch.randn(2, 1, 8, 8)

    shared.save_network(grown, tmp_path / "grown.pt")
    loaded = torch.load(tmp_path / "grown.pt", weights_only=False)

    assert torch.equal(loaded(example), grown(example))
    assert gnn.list_candidate_actions(gnn.capture_model(loaded, (2, 1, 8, 8)), actions)


def test_growth_stops_at_the_validation_target(tmp_path):
    result, _ = _tiny_run(tmp_path, stop_at=0.0)

    assert result["generations"] == 1 and result["growth_actions"] == 0


def test_a_finished_growth_is_not_repeated(tmp_path, monkeypatch):
    first, _ = _tiny_run(tmp_path)
    monkeypatch.setattr(shared, "grow", None)  # calling it would fail

    second, _ = _tiny_run(tmp_path)

    assert second["actions"] == first["actions"] and second["parameters"] == first["parameters"]
    assert second["test_accuracy"] == first["test_accuracy"]


# Results ----------------------------------------------------------------------------------------

def test_results_are_published_while_the_experiment_runs(tmp_path):
    training = FakeTraining(switched_off_at="mnist_seed2")

    with pytest.raises(SwitchedOff):
        _experiment(tmp_path, ["mnist"], [1, 2], training).run()

    progress, summary = training.published
    assert (progress["status"], progress["done"], progress["total"]) == ("running", 1, 2)
    assert progress["running"] == "mnist_seed2"
    assert summary["runs"]["mnist_seed1"]["test_accuracy"] == 0.1
    assert shared.read_json(tmp_path / "progress.json")["status"] == "failed"


def test_a_failed_run_does_not_stop_the_others_and_is_the_only_one_repeated(tmp_path):
    first = _experiment(tmp_path, ["cifar10", "mnist"], [1], FakeTraining(broken="cifar10"))
    assert not first.run()
    progress = shared.read_json(tmp_path / "progress.json")
    assert progress["status"] == "failed" and "out of memory" in progress["failed"]["cifar10_seed1"]
    assert list(first.results) == ["mnist_seed1"]

    repaired = FakeTraining()
    assert _experiment(tmp_path, ["cifar10", "mnist"], [1], repaired).run()
    assert repaired.trained == [("cifar10_seed1", False)]
    assert shared.read_json(tmp_path / "progress.json")["status"] == "complete"


def test_accuracy_table_has_the_mean_and_every_seed(tmp_path):
    _experiment(tmp_path, ["mnist"], [1, 2], FakeTraining()).run()

    table = (tmp_path / "results.md").read_text(encoding="utf-8")

    assert "| mnist | 2 | **15.00%** | 10.00%, 20.00% | 10.00% | 20.00% | 2.0 | 1,000 |" in table


@pytest.mark.parametrize("options, planned", [
    ([], [("mnist_seed1", False), ("mnist_seed2", False)]), (["--probe"], [("mnist_seed1", True)])])
def test_command_line_plans_the_runs(monkeypatch, tmp_path, options, planned):
    monkeypatch.setattr(sys, "argv", ["experiment", "--output", str(tmp_path), *options])
    training = FakeTraining()

    shared.run_from_command_line("", "experiment", ["mnist"], (1, 2), 0, training, shared.accuracy_table)

    assert training.trained == planned


def test_a_probe_goes_through_every_step_quickly():
    for dataset in IMAGE_DATASETS.values():
        probe = shared.probe_settings(dataset.settings)
        assert (probe.generations, probe.epochs, probe.finish_epochs) == (2, 1, 1)
        assert probe.search.scoring_epochs == 1 and probe.widths == dataset.settings.widths
