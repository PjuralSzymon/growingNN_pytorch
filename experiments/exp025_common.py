"""Code the three parts of Experiment 025 share. This file is not an experiment: there is nothing to run here.

``exp025_1_images.py``, ``exp025_2_time_series.py`` and ``exp025_3_hard_images.py`` are the experiments.
Each is a job of its own, for example on its own computer: it imports this file, reads its own datasets and
writes to its own output folder. The three never need each other.

Every dataset is trained the same way, in two calls of ``gnn.train_generations``:

1. **Grow** (``grow``): the network trains for some generations, and after each one the search picks
   one action that makes it bigger. Growth ends when the validation accuracy reaches the dataset's
   target, or after the last planned generation.
2. **Finish** (``finish``): the grown network trains on, without growing, while the learning rate
   falls to its lowest value. In Experiment 024 the same networks trained from scratch ended better
   than the grown ones, probably because a grown network has its final size only for the last
   epochs. This phase gives it more of them. It also means that a target reached early, at a high
   learning rate, costs no accuracy.

What the parts choose for each dataset is in ``Settings``; what is the same everywhere comes from our
earlier experiments and is written in ``grow``.

Results, in the output folder of the part: ``<dataset>_seed<seed>/`` holds the boards of both phases
(live), ``growth.json`` and ``grown.pt`` after the growth, ``finish.json``, ``final.pt`` and
``run.json`` at the end; ``progress.json``, ``summary.json`` and ``results.md`` are rewritten after
every run. Started again after a stop, an experiment keeps every finished run and every finished
growth. Only the phase that was stopped starts from its beginning.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

import growingnn as gnn

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "experiments/data"
OUTPUT_DIR = ROOT / "experiments/output"
EVALUATION_BATCH_SIZE = 256
LOWEST_LEARNING_RATE = 0.001  # the trainer never goes below it
PROBE_EXAMPLES = 2_000  # training examples of a probe run


# Starting network -------------------------------------------------------------------------------

class ResidualBlock(nn.Module):
    """relu(x + norm(conv(x))): the block of the CIFAR-10 growth regression. Its input and output have
    the same shape, so the search can copy the whole block."""

    def __init__(self, width: int, kernel: tuple[int, int]) -> None:
        super().__init__()
        self.conv = nn.Conv2d(width, width, kernel, padding=(kernel[0] // 2, kernel[1] // 2), bias=False)
        self.norm = nn.BatchNorm2d(width)

    def forward(self, x):
        return F.relu(x + self.norm(self.conv(x)))


class ResidualStarter(nn.Module):
    """A small residual network for the search to grow.

    Each width in *widths* is one stage: a convolution to that width and one residual block. The
    first convolution has stride *first_stride*, the others halve the resolution, because no action
    of growingnn can do that later. Time series are images of height 1, with a kernel of height 1:
    growingnn offers more actions for two-dimensional convolutions than for one-dimensional ones.
    """

    def __init__(self, inputs: int, widths: tuple[int, ...], classes: int,
                 kernel: tuple[int, int] = (3, 3), first_stride: int = 1) -> None:
        super().__init__()
        self.convs, self.norms, self.blocks = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for stage, width in enumerate(widths):
            stride = first_stride if stage == 0 else 2
            self.convs.append(nn.Conv2d(
                inputs if stage == 0 else widths[stage - 1], width, kernel,
                stride=(1 if kernel[0] == 1 else stride, stride),
                padding=(kernel[0] // 2, kernel[1] // 2), bias=False))
            self.norms.append(nn.BatchNorm2d(width))
            self.blocks.append(ResidualBlock(width, kernel))
        self.head = nn.Linear(widths[-1], classes)

    def forward(self, x):
        for conv, norm, block in zip(self.convs, self.norms, self.blocks):
            x = block(F.relu(norm(conv(x))))
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


# Data -------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Data:
    """The loaders of one dataset. The search draws the examples it trains candidates on from
    *simulation_source*. The test data is only measured, never used to choose anything."""

    train: DataLoader
    val: DataLoader
    test: DataLoader
    simulation_source: DataLoader
    finish_train: DataLoader
    finish_val: DataLoader
    inputs: int  # channels of one example
    classes: int


def training_loader(dataset: Dataset, batch_size: int, workers: int = 0) -> DataLoader:
    return DataLoader(dataset, batch_size, shuffle=True, num_workers=workers, persistent_workers=workers > 0,
                      pin_memory=torch.cuda.is_available())


def evaluation_loader(dataset: Dataset) -> DataLoader:
    return DataLoader(dataset, EVALUATION_BATCH_SIZE, pin_memory=torch.cuda.is_available())


def cifar_images(cifar) -> tuple[torch.Tensor, torch.Tensor]:
    """The byte images, (count, channels, height, width), and labels of a torchvision CIFAR dataset."""
    return torch.from_numpy(cifar.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(cifar.targets)


class Images(Dataset):
    """Images kept as bytes, their labels, and the transform an image goes through when it is read.
    ``pixels[i]`` is image *i* as a (channels, height, width) byte tensor. growingnn reads the labels
    from ``targets``, so it does not have to open every image to know its class."""

    def __init__(self, pixels, targets: torch.Tensor, transform) -> None:
        self.pixels, self.targets, self.transform = pixels, targets, transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        return self.transform(self.pixels[index]), int(self.targets[index])


@dataclass(frozen=True)
class ImageTransforms:
    """The normalization of one image dataset and its augmentation: *augmentation* works on the byte
    image, *erase* then replaces a random rectangle by the mean color in half of the images.
    *evaluation* is what every image needs that is not augmented, for example a center crop."""

    mean: tuple[float, ...]
    std: tuple[float, ...]
    augmentation: tuple[nn.Module, ...]
    erase: bool = False
    evaluation: tuple[nn.Module, ...] = ()

    def for_training(self) -> transforms.Compose:
        erasing = (transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0),)
        return transforms.Compose([*self.augmentation, *self._normalized(), *(erasing if self.erase else ())])

    def for_evaluation(self) -> transforms.Compose:
        return transforms.Compose([*self.evaluation, *self._normalized()])

    def _normalized(self) -> tuple[nn.Module, ...]:
        return transforms.ConvertImageDtype(torch.float32), transforms.Normalize(self.mean, self.std)


def image_data(train: tuple, test: tuple, image_transforms: ImageTransforms, held_out: int, batch_size: int,
               workers: int, probe: bool = False) -> Data:
    """The loaders of an image dataset. *train* and *test* are (byte images, labels); *held_out*
    training images, the same ones for every seed, are the validation set."""
    pixels, labels = train
    order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(0)).tolist()
    val_images, train_images, test_images = order[:held_out], order[held_out:], range(len(test[1]))
    if probe:
        train_images, val_images = train_images[:PROBE_EXAMPLES], val_images[:PROBE_EXAMPLES // 4]
        test_images = range(min(PROBE_EXAMPLES // 4, len(test_images)))
    plain = Images(pixels, labels, image_transforms.for_evaluation())
    train_loader = training_loader(
        Subset(Images(pixels, labels, image_transforms.for_training()), train_images), batch_size, workers)
    val_loader = evaluation_loader(Subset(plain, val_images))
    return Data(
        train=train_loader,
        val=val_loader,
        test=evaluation_loader(Subset(Images(*test, image_transforms.for_evaluation()), test_images)),
        # Without augmentation, and in batches of the same size: the candidates train in its batches.
        simulation_source=training_loader(Subset(plain, train_images), batch_size),
        finish_train=train_loader,
        finish_val=val_loader,
        inputs=pixels[0].shape[0],
        classes=int(labels.max()) + 1,
    )


# Training ---------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Settings:
    """What one dataset needs. *stop_at* is the validation accuracy that ends the growth early."""

    widths: tuple[int, ...]  # of the starting network, one stage each
    generations: int
    epochs: int  # of each generation
    finish_epochs: int
    stop_at: float
    search: gnn.MonteCarlo
    simulation_set: str  # how the examples the search trains candidates on are picked
    simulation_fraction: float  # of the training data
    batch_size: int = 128
    learning_rate: float = 0.1
    first_stride: int = 1


def probe_settings(settings: Settings) -> Settings:
    """The shortest settings that still go through every step: training, a search, an action, the finish."""
    return replace(settings, generations=2, epochs=1, finish_epochs=1, stop_at=2.0,  # 2.0: never stop early
                   search=replace(settings.search, seconds=1.0, scoring_epochs=1))


def image_search(minutes: float, scoring_epochs: int) -> gnn.MonteCarlo:
    """The search of the image datasets: candidates are scored by validation accuracy alone. A search
    takes longer than *minutes* when it has not measured every candidate once by then."""
    return gnn.MonteCarlo(seconds=60 * minutes, scoring_epochs=scoring_epochs, ucb_c=1.0, rollout_depth=0,
                          score=gnn.Score(accuracy=1.0, parameters=0.0, average_last_epochs=2))


def sgd(model: nn.Module, settings: Settings) -> torch.optim.SGD:
    return torch.optim.SGD(model.parameters(), lr=settings.learning_rate, momentum=0.9, weight_decay=0.0001)


def grow(model: nn.Module, data: Data, settings: Settings, seed: int, board: gnn.Board) -> tuple[nn.Module, dict]:
    """Train *model* and let the search make it bigger after every generation."""
    return gnn.train_generations(
        model, data.train, data.val, test=data.test,
        generations=settings.generations,
        epochs=settings.epochs,
        criterion=nn.CrossEntropyLoss(label_smoothing=0.1),
        optimizer=sgd(model, settings),
        max_grad_norm=1.0,
        # Half as long again as the growth, so that the last actions still get a useful learning rate.
        learning_rate=gnn.Cosine(settings.learning_rate, LOWEST_LEARNING_RATE,
                                 epochs=round(1.5 * settings.generations * settings.epochs)),
        search=settings.search,
        simulation_set=gnn.SimulationSet(settings.simulation_set, fraction=settings.simulation_fraction,
                                         source=data.simulation_source, seed=seed),
        actions=gnn.Actions(shrink=False, dropout=False),
        stop=gnn.AccuracyStopper(settings.stop_at, metric_name="validation accuracy", metric_key="val_acc"),
        board=board,
    )


def finish(model: nn.Module, data: Data, settings: Settings, seed: int, board: gnn.Board) -> tuple[nn.Module, dict]:
    """Train the grown *model* on without changing it: one generation has no search after it."""
    return gnn.train_generations(
        model, data.finish_train, data.finish_val, test=data.test,
        generations=1,
        epochs=settings.finish_epochs,
        criterion=nn.CrossEntropyLoss(label_smoothing=0.1),
        optimizer=sgd(model, settings),
        max_grad_norm=1.0,
        learning_rate=gnn.Cosine(settings.learning_rate / 2, LOWEST_LEARNING_RATE),
        # Not used without a search; this method is the one that does not read every image to make it.
        simulation_set=gnn.SimulationSet("stratified_random", source=data.simulation_source, seed=seed),
        board=board,
    )


@dataclass(frozen=True)
class Run:
    """One training: a dataset and a seed."""

    dataset: str
    seed: int

    @property
    def name(self) -> str:
        return f"{self.dataset}_seed{self.seed}"


def grow_then_finish(model: nn.Module, data: Data, settings: Settings, run: Run, folder: Path) -> dict:
    """Both phases of *run*, saved in *folder*; returns its results. A growth that is already saved is
    not repeated."""
    starting_parameters = parameter_count(model)
    if (folder / "growth.json").is_file():
        log(f"REUSE the growth of {run.name}")
        grown = torch.load(folder / "grown.pt", weights_only=False)
        growth = read_json(folder / "growth.json")
    else:
        started = time.time()
        grown, growth = grow(model, data, settings, run.seed, phase_board("growth", run, folder))
        growth["seconds"] = round(time.time() - started)
        save_network(grown, folder / "grown.pt")
        write_json(folder / "growth.json", growth)
        log(f"GROWN {run.name}: {len(growth['test_acc'])} generations, {parameter_count(grown):,} parameters, "
            f"validation accuracy {growth['val_acc'][-1]:.4f}")

    gnn.seed_all(run.seed)  # the same finish whether the growth was just trained or loaded
    started = time.time()
    final, finished = finish(grown, data, settings, run.seed, phase_board("finish", run, folder))
    finished["seconds"] = round(time.time() - started)
    save_network(final, folder / "final.pt")
    write_json(folder / "finish.json", finished)
    return {
        "test_accuracy": finished["test_acc"][-1],
        "test_accuracy_before_growth": growth["test_acc"][0],
        "test_accuracy_after_growth": growth["test_acc"][-1],
        "validation_accuracy_after_growth": growth["val_acc"][-1],
        "training_accuracy": finished["train_acc"][-1],
        "generations": len(growth["test_acc"]),
        "actions": [" ".join(action) for action in
                    zip(growth["action_name"], growth["action_from"], growth["action_to"])],
        "growth_actions": len(growth["action_name"]),
        "starting_parameters": starting_parameters,
        "parameters": parameter_count(final),
        "seconds": growth["seconds"] + finished["seconds"],
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def phase_board(phase: str, run: Run, folder: Path) -> gnn.Board:
    return gnn.Board(folder / f"board_{phase}", name=f"{run.name} {phase}", dataset=run.dataset,
                     experiment_id=f"{folder.parent.name}_{run.name}_{phase}")


@dataclass(frozen=True)
class ImageDataset:
    """One image dataset. ``load(True)`` gives its byte images and labels for training, ``load(False)``
    those for the test; *held_out* training images are kept for validation."""

    load: Callable[[bool], tuple]
    held_out: int
    transforms: ImageTransforms
    settings: Settings


def train_on_images(dataset: ImageDataset, run: Run, folder: Path, probe: bool, workers: int) -> dict:
    settings = probe_settings(dataset.settings) if probe else dataset.settings
    data = image_data(dataset.load(True), dataset.load(False), dataset.transforms, dataset.held_out,
                      settings.batch_size, workers, probe)
    gnn.seed_all(run.seed)
    model = ResidualStarter(data.inputs, settings.widths, data.classes, first_stride=settings.first_stride)
    return grow_then_finish(model, data, settings, run, folder)


# Results ----------------------------------------------------------------------------------------

def log(message: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


def write_text(path: Path, text: str) -> None:
    """Write *text* so that a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def write_json(path: Path, data) -> None:
    write_text(path, json.dumps(data, indent=2))


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_network(model: nn.Module, path: Path) -> None:
    """Save the whole network: after growth its layers are not those of the class it started from.
    Read it with ``torch.load(path, weights_only=False)``."""
    saved = copy.deepcopy(model)
    # A grown network remembers the tracer of torch.export, with which torch.load cannot build it again.
    saved._tracer_cls = None
    temporary = path.with_name(path.name + ".tmp")
    torch.save(saved, temporary)
    os.replace(temporary, path)


def mean_over_seeds(results: dict[str, dict], dataset: str, value: str) -> float | None:
    """The mean of *value* over the finished runs of *dataset*; None when there is none."""
    values = [result[value] for result in results.values() if result["dataset"] == dataset]
    return statistics.mean(values) if values else None


def percent(share: float | None) -> str:
    return "" if share is None else f"{100 * share:.2f}%"


def accuracy_table(results: dict[str, dict], datasets: list[str]) -> str:
    """A Markdown table with one row for each dataset that has a finished run."""
    lines = ["| Dataset | Seeds | Test accuracy | Every seed | Before growth | After growth | Actions | Parameters |",
             "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for dataset in datasets:
        runs = [result for result in results.values() if result["dataset"] == dataset]
        if not runs:
            continue
        lines.append(" | ".join([
            f"| {dataset}", str(len(runs)), f"**{percent(mean_over_seeds(results, dataset, 'test_accuracy'))}**",
            ", ".join(percent(result["test_accuracy"]) for result in runs),
            percent(mean_over_seeds(results, dataset, "test_accuracy_before_growth")),
            percent(mean_over_seeds(results, dataset, "test_accuracy_after_growth")),
            f"{mean_over_seeds(results, dataset, 'growth_actions'):.1f}",
            f"{mean_over_seeds(results, dataset, 'parameters'):,.0f} |"]))
    return "\n".join(lines) + "\n"


class Experiment:
    """Trains the planned runs one after another and publishes the results after each one. A run that
    fails is written down and the next one starts; starting the experiment again repeats only it."""

    def __init__(self, output: Path, datasets: list[str], seeds: list[int], probe: bool, workers: int,
                 train_run: Callable[[Run, Path, bool, int], dict],
                 results_table: Callable[[dict[str, dict], list[str]], str]) -> None:
        self.output, self.datasets, self.probe, self.workers = output, datasets, probe, workers
        self.train_run, self.results_table = train_run, results_table
        self.runs = [Run(dataset, seed) for seed in seeds for dataset in datasets]
        self.started = time.time()
        self.results: dict[str, dict] = {}
        self.failures: dict[str, str] = {}

    def run(self) -> bool:
        """Train every planned run; True when none failed."""
        status = "failed"
        try:
            for run in self.runs:
                self._train(run)
            status = "failed" if self.failures else "complete"
        finally:
            self._publish(status)
        return not self.failures

    def _train(self, run: Run) -> None:
        folder = self.output / run.name
        if (folder / "run.json").is_file():
            log(f"REUSE {run.name}: already trained")
            self.results[run.name] = read_json(folder / "run.json")
            return
        self._publish("running", run.name)
        log(f"START {run.name}")
        folder.mkdir(parents=True, exist_ok=True)
        try:
            result = {"dataset": run.dataset, "seed": run.seed,
                      **self.train_run(run, folder, self.probe, self.workers)}
        except Exception as error:  # noqa: BLE001 - one broken run must not stop the ones after it
            traceback.print_exc()
            self.failures[run.name] = repr(error)
            log(f"FAILED {run.name}: {error!r}")
            return
        write_json(folder / "run.json", result)
        self.results[run.name] = result
        log(f"DONE {run.name}: test accuracy {result['test_accuracy']:.4f}, {result['parameters']:,} parameters, "
            f"{result['seconds'] / 60:.0f} minutes")
        self._publish("running")

    def _publish(self, status: str, running: str | None = None) -> None:
        progress = {"status": status, "done": len(self.results), "total": len(self.runs), "running": running,
                    "failed": self.failures, "probe": self.probe,
                    "started_at": datetime.fromtimestamp(self.started).isoformat(timespec="seconds"),
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                    "elapsed_seconds": round(time.time() - self.started)}
        write_json(self.output / "progress.json", progress)
        write_json(self.output / "summary.json", {
            **progress, "planned_runs": [run.name for run in self.runs], "runs": self.results})
        write_text(self.output / "results.md", self.results_table(self.results, self.datasets))


def run_from_command_line(description: str, name: str, datasets: list[str], seeds: tuple[int, ...], workers: int,
                          train_run: Callable[[Run, Path, bool, int], dict],
                          results_table: Callable[[dict[str, dict], list[str]], str]) -> None:
    """Read the options every part has and run the part *name*."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--datasets", nargs="+", choices=datasets, default=datasets)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(seeds))
    parser.add_argument("--workers", type=int, default=workers, help="processes that prepare the training examples")
    parser.add_argument("--output", type=Path, help=f"default: {OUTPUT_DIR.name}/{name} (or {name}_probe)")
    parser.add_argument("--probe", action="store_true",
                        help="check that everything works: a few examples, two generations of one epoch, seed 1")
    args = parser.parse_args()
    output = args.output or OUTPUT_DIR / (f"{name}_probe" if args.probe else name)
    experiment = Experiment(output, args.datasets, [1] if args.probe else args.seeds, args.probe, args.workers,
                            train_run, results_table)
    succeeded = experiment.run()
    log(f"RESULTS in {output}\n{(output / 'results.md').read_text(encoding='utf-8')}")
    if not succeeded:
        raise SystemExit(f"{len(experiment.failures)} runs failed: {', '.join(experiment.failures)}")
