"""Experiment 026: does scoring how much a candidate learns, with a small weight for its size, grow small networks that
are still good, on images, text and time series?

The goal of growingnn is a network as small as possible that still learns its task well, grown from a very small
start. The search picks the action whose candidate scores best after a short training, and until now that score was
the accuracy (or the loss) at the end of the training, with no weight for the size. Experiment 038 (CIFAR-10 only)
tried two other parts of the score:

* ``accuracy_difference_log``: how much the validation accuracy rises during the short training, smoothed by a
  logarithm: 0.5 for no rise, 0.575 for 1 point, 0.760 for 10 points. With the Boltzmann search it ended at 77.5%
  with 88 thousand parameters, against 76.6% with 257 thousand for the accuracy alone (3 seeds).
* ``parameters``: 1 / (1 + log2(parameters after the action / parameters before it)), the same at every size. Next
  to the accuracy alone, every weight from 0.1 up stopped the growth (about 1,500 parameters, 50%). Next to the
  accuracy difference, 0.25 gave networks of 7 to 9 thousand parameters at about 60%.

So the interesting weights lie between 0 and 0.25. This experiment probes them, next to the log accuracy difference,
and compares them with the score we had, on four kinds of data. The new actions of Experiment 020 (attention and
feed-forward steps) are on in every run; the search offers them only where the data is a sequence of vectors, which
here means TinyStories.

The scorings (every run uses one):

    | scoring                      | part with weight 1                  | parameters |
    | reference                    | accuracy (images) or loss (others)  | 0          |
    | log_difference_parameters_0  | accuracy_difference_log             | 0          |
    | log_difference_parameters_0.05 | accuracy_difference_log           | 0.05       |
    | log_difference_parameters_0.1  | accuracy_difference_log           | 0.1        |
    | log_difference_parameters_0.15 | accuracy_difference_log           | 0.15       |

The datasets, each from a start network that is clearly too small:

    cifar10      the CIFAR-10 growth regression: 904 parameters, 10 generations of 30 epochs, SGD at 0.1 with one
                 cosine over 450 epochs, a CCS simulation set of 10% of the training images
    cifar100     the same with 100 classes (1,624 parameters at the start)
    tinystories  the 4-wide convolution start of Experiment 020 (8,328 parameters) on all of TinyStories, 10
                 generations of 10 epochs of 100,000 windows, AdamW at 0.01 with one cosine to 0.0001
    strawberry, ecg5000, epilepsy  time series of Experiment 025.2 (two classes of spectra; 5 classes of heart
                 beats; 4 classes of movements measured in 3 directions), a start network with widths (4, 8, 16), 10
                 generations of 15 epochs, SGD at 0.025, every series in the simulation set

The search is the Boltzmann search, the default of growingnn, with its defaults on the images and the time series. On
TinyStories it scores a candidate after 2 epochs on 5,000 windows (78 steps), as Experiment 020, and makes at most 400
measurements in one search: its default of 1,000 would take hours for every search.

The rule, fixed before the first run. A run counts by its validation accuracy as the mean of the last 10 epochs (on
TinyStories its validation loss, lower is better), its size by the parameters at the end. Every log scoring is
compared with ``reference`` and the weighted ones also with ``log_difference_parameters_0``, on the same dataset and
seed. A scoring makes the networks smaller when they are smaller with every seed. It costs (gains) accuracy when the
mean of the differences of the seeds is worse (better) by more than twice its standard error. Nothing limits the size
of a network. Three seeds are weak evidence, so the summary shows every seed.

Results: <output>/<dataset>/<scoring>/seed_<n>/ with run.json (the result, the parameters and the measure of every
epoch, the action of every generation), history.pt, board (shows a running run epoch by epoch), progress.json and
code_version.txt (the commit and the uncommitted changes). <output>/summary.json is rewritten after every finished
run of every job: every finished run and, for every dataset and scoring, the means and the comparisons of the rule so
far. A finished run is not trained again, so a stopped job continues with the same command.

Run from the repository root. One job trains the runs it is given one after the other on one GPU; jobs that are
given different runs can run at the same time:

    python -u -m experiments.exp026_score_normalization_probe --datasets cifar10 --seeds 1
    python -u -m experiments.exp026_score_normalization_probe --datasets tinystories --scorings reference --seeds 1
    python -u -m experiments.exp026_score_normalization_probe --jobs
    python -u -m experiments.exp026_score_normalization_probe --quick-check

``--jobs`` prints one command per dataset and seed. ``--quick-check`` trains every chosen run for 3 generations of
1 epoch with searches of 24 short measurements, into <output>/quick_check, to see that everything works; run it once
before the long jobs, since it also downloads the data. The time series need the ``aeon`` package (pip install aeon).
TinyStories needs the tokenized data of Experiment 020 in experiments/data/tinystories; when it is missing, the first
TinyStories run downloads and tokenizes it, so start one TinyStories job alone first.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402
from experiments import exp025_2_time_series as time_series  # noqa: E402
from experiments import exp025_common as growth_of_exp025  # noqa: E402
from experiments import exp020_tinystories_attention_and_feed_forward_actions as exp020  # noqa: E402

DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`
growingnn_config.DRAW_ARCHITECTURE_PDFS = DRAW_ARCHITECTURE_PDFS

OUTPUT = ROOT / "experiments/output/exp046_score_normalization_probe"
SEEDS = (1, 2, 3)
LAST_EPOCHS = 10  # a run counts by the mean of this many last epochs
STANDARD_ERRORS = 2
ACTIONS = gnn.Actions(shrink=False, dropout=False, attention=True, feed_forward=True)

REFERENCE = "reference"
LOG_DIFFERENCE_WITHOUT_PARAMETERS = "log_difference_parameters_0"


@dataclass(frozen=True)
class Scoring:
    """One setting of the score. *log_difference* gives the log accuracy difference the weight 1 in place of the part
    the dataset is usually scored by; *parameters* is ``gnn.Score(parameters=...)``. *compared_with* are the scorings
    it is judged against."""

    log_difference: bool
    parameters: float
    compared_with: tuple[str, ...]


SCORINGS = {
    REFERENCE: Scoring(log_difference=False, parameters=0.0, compared_with=()),
    LOG_DIFFERENCE_WITHOUT_PARAMETERS: Scoring(log_difference=True, parameters=0.0, compared_with=(REFERENCE,)),
    "log_difference_parameters_0.05": Scoring(True, 0.05, (REFERENCE, LOG_DIFFERENCE_WITHOUT_PARAMETERS)),
    "log_difference_parameters_0.1": Scoring(True, 0.1, (REFERENCE, LOG_DIFFERENCE_WITHOUT_PARAMETERS)),
    "log_difference_parameters_0.15": Scoring(True, 0.15, (REFERENCE, LOG_DIFFERENCE_WITHOUT_PARAMETERS)),
}


@dataclass(frozen=True)
class Training:
    """How long a run trains and how long its searches are."""

    generations: int
    epochs: int  # of a generation
    boltzmann_measurements: int | None  # at most in one search; None keeps the search's default
    scoring_epochs: tuple[int, int] | None  # first and last of a search; None keeps the search's default


def quick_check_training(training: Training) -> Training:
    """Three generations of one epoch and searches of a few short measurements: every step runs, nothing learns."""
    return replace(training, generations=3, epochs=1, boltzmann_measurements=24, scoring_epochs=(1, 1))


@dataclass(frozen=True)
class Job:
    """One run: a dataset, a scoring and a seed."""

    dataset: str
    scoring: str
    seed: int

    @property
    def name(self) -> str:
        return f"{self.dataset}_{self.scoring}_seed{self.seed}"

    def folder(self, output: Path) -> Path:
        return output / self.dataset / self.scoring / f"seed_{self.seed}"


@dataclass(frozen=True)
class Dataset:
    """What differs between the datasets. *train* trains one job and returns its history; it gets the job, the
    search, the training, the run's board and whether it is a quick check. *own_part* is the ``gnn.Score`` part the
    dataset is usually scored by, *judged_by* the history a run is judged by."""

    train: Callable[[Job, gnn.BoltzmannSearch, Training, gnn.Board, bool], dict]
    training: Training
    own_part: str
    judged_by: str
    average_last_epochs: int
    eden_hours: float  # of one run, estimated


# The images ------------------------------------------------------------------------------------

IMAGE_DATA = ROOT / "experiments/data"
IMAGE_SIMULATION_FRACTION = 0.10
IMAGE_SCHEDULE_EPOCHS = 450  # the learning rate falls as if the run had 15 generations, as in the regression
IMAGE_BATCH_SIZE = 128
HELD_OUT_IMAGES = 5_000  # training images kept for validation


@dataclass(frozen=True)
class Images:
    """One image dataset: its torchvision class, folder, statistics, classes, channels and augmentation.

    *augmentation* is applied before the image becomes a tensor; the default is that of the CIFAR-10 growth
    regression. *erase* adds random erasing after the normalization."""

    dataset: type
    folder: str
    downloaded: str
    mean: tuple[float, ...]
    std: tuple[float, ...]
    classes: int
    channels: int = 3
    augmentation: tuple = (transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip())
    erase: bool = True


IMAGES = {
    "cifar10": Images(datasets.CIFAR10, "cifar10", "cifar-10-batches-py", (0.4914, 0.4822, 0.4465),
                      (0.2023, 0.1994, 0.2010), 10),
    "cifar100": Images(datasets.CIFAR100, "cifar100", "cifar-100-python", (0.5071, 0.4865, 0.4409),
                       (0.2673, 0.2564, 0.2762), 100),
    # Not a dataset of this experiment; Experiment 027 trains it. Small rotations and shifts as in Experiment 009,
    # and no mirroring: a mirrored digit is not a digit.
    "mnist": Images(datasets.MNIST, "mnist", "MNIST", (0.1307,), (0.3081,), 10, channels=1,
                    augmentation=(transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),), erase=False),
}


def image_loaders(images: Images, quick_check: bool) -> tuple[DataLoader, DataLoader, DataLoader, DataLoader]:
    """As the CIFAR-10 growth regression: augmented training, validation, un-augmented training (to draw the
    simulation set from) and test. A quick check uses a tenth of the training images."""
    normalize = [transforms.ToTensor(), transforms.Normalize(images.mean, images.std)]
    erasing = [transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value=0)] if images.erase else []
    augment = transforms.Compose([*images.augmentation, *normalize, *erasing])
    folder = IMAGE_DATA / images.folder
    download = not (folder / images.downloaded).is_dir()
    augmented = images.dataset(folder, train=True, download=download, transform=augment)
    clean = images.dataset(folder, train=True, transform=transforms.Compose(normalize))
    test = images.dataset(folder, train=False, transform=transforms.Compose(normalize))
    clean_train, val = random_split(clean, [len(clean) - HELD_OUT_IMAGES, HELD_OUT_IMAGES],
                                    generator=torch.Generator().manual_seed(0))
    kept = clean_train.indices[:4_500] if quick_check else clean_train.indices
    clean_train = Subset(clean, kept)
    return (image_loader(Subset(augmented, kept), shuffle=True), image_loader(val), image_loader(clean_train),
            image_loader(test))


def image_loader(dataset, shuffle: bool = False) -> DataLoader:
    return DataLoader(dataset, batch_size=IMAGE_BATCH_SIZE, shuffle=shuffle, num_workers=4, persistent_workers=True,
                      pin_memory=torch.cuda.is_available())


class ImageStarter(nn.Module):
    """The start network of the CIFAR-10 growth regression with *classes* outputs: conv -> BatchNorm -> ReLU, one
    residual block relu(x + BN(conv(x))), global pooling, linear. 904 parameters with 10 classes, 1,624 with 100,
    and 760 with 10 classes on images of one channel."""

    def __init__(self, classes: int, channels: int = 3) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, 8, kernel_size=3, padding=1, bias=False)
        self.conv1_bn = nn.BatchNorm2d(8)
        self.block_conv = nn.Conv2d(8, 8, kernel_size=3, padding=1, bias=False)
        self.block_bn = nn.BatchNorm2d(8)
        self.linear2 = nn.Linear(8, classes, bias=False)

    def forward(self, x):
        x = torch.relu(self.conv1_bn(self.conv1(x)))
        x = torch.relu(x + self.block_bn(self.block_conv(x)))
        x = F.adaptive_avg_pool2d(x, 1)
        return self.linear2(x.flatten(1))


def train_images(job: Job, search: gnn.BoltzmannSearch, training: Training, board: gnn.Board,
                 quick_check: bool) -> dict:
    images = IMAGES[job.dataset]
    gnn.seed_all(job.seed)
    model = ImageStarter(images.classes, images.channels)
    train, val, clean_train, test = image_loaders(images, quick_check)
    _grown, history = gnn.train_generations(
        model, train, val, test=test,
        generations=training.generations,
        epochs=training.epochs,
        criterion=nn.CrossEntropyLoss(label_smoothing=0.1),
        optimizer=torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0001),
        max_grad_norm=1.0,
        learning_rate=gnn.Cosine(start=0.1, end=0.001,
                                 epochs=training.generations * training.epochs if quick_check else IMAGE_SCHEDULE_EPOCHS),
        search=search,
        simulation_set=gnn.SimulationSet("ccs", fraction=IMAGE_SIMULATION_FRACTION, source=clean_train, seed=job.seed),
        actions=ACTIONS,
        board=board,
    )
    return history


# TinyStories -----------------------------------------------------------------------------------

TINYSTORIES_START = "convolution_width4"  # of Experiment 020, 8,328 parameters


def train_tinystories(job: Job, search: gnn.BoltzmannSearch, training: Training, board: gnn.Board,
                      quick_check: bool) -> dict:
    settings = exp020.QUICK_CHECK if quick_check else exp020.FULL_LENGTH
    gnn.seed_all(job.seed)
    model = exp020.STARTS[TINYSTORIES_START].build()
    train, val, test = exp020.tinystories_loaders(exp020.tinystories_tokens(), job.seed, settings.epoch_windows)
    _grown, history = gnn.train_generations(
        model, train, val, test=test,
        generations=training.generations,
        epochs=training.epochs,
        task=gnn.NextTokenTask(exp020.VOCABULARY_SIZE),
        criterion=nn.CrossEntropyLoss(),
        optimizer=torch.optim.AdamW(model.parameters(), lr=exp020.LEARNING_RATE, weight_decay=0.0),
        max_grad_norm=exp020.MAX_GRADIENT_NORM,
        learning_rate=gnn.Cosine(start=exp020.LEARNING_RATE, end=exp020.LEARNING_RATE / exp020.LEARNING_RATE_FALL),
        search=search,
        simulation_set=gnn.SimulationSet("stratified_random", size=settings.simulation_set_windows, seed=job.seed),
        actions=ACTIONS,
        board=board,
    )
    return history


# Time series -----------------------------------------------------------------------------------

SERIES = {"strawberry": "Strawberry", "ecg5000": "ECG5000", "epilepsy": "Epilepsy"}  # the names in aeon
SERIES_WIDTHS = (4, 8, 16)  # Experiment 025.2 started with (32, 64, 128)
SERIES_LEARNING_RATE = 0.025
SERIES_BATCH_SIZE = 32


def train_time_series(job: Job, search: gnn.BoltzmannSearch, training: Training, board: gnn.Board,
                      quick_check: bool) -> dict:
    name = SERIES[job.dataset]
    data = time_series.series_data(name, *time_series.load_series(name), job.seed, SERIES_BATCH_SIZE)
    gnn.seed_all(job.seed)
    model = growth_of_exp025.ResidualStarter(data.inputs, SERIES_WIDTHS, data.classes, time_series.KERNEL)
    _grown, history = gnn.train_generations(
        model, data.train, data.val, test=data.test,
        generations=training.generations,
        epochs=training.epochs,
        criterion=nn.CrossEntropyLoss(label_smoothing=0.1),
        optimizer=torch.optim.SGD(model.parameters(), lr=SERIES_LEARNING_RATE, momentum=0.9, weight_decay=0.0001),
        max_grad_norm=1.0,
        # Half as long again as the growth, so that the last actions still get a useful learning rate (025.2).
        learning_rate=gnn.Cosine(SERIES_LEARNING_RATE, growth_of_exp025.LOWEST_LEARNING_RATE,
                                 epochs=round(1.5 * training.generations * training.epochs)),
        search=search,
        simulation_set=gnn.SimulationSet("stratified_random", fraction=1.0, source=data.simulation_source,
                                         seed=job.seed),
        actions=ACTIONS,
        board=board,
    )
    return history


SERIES_TRAINING = Training(generations=10, epochs=15, boltzmann_measurements=None, scoring_epochs=None)
DATASETS = {
    "cifar10": Dataset(train_images, Training(10, 30, None, None), own_part="accuracy", judged_by="val_acc",
                       average_last_epochs=2, eden_hours=1.5),
    "cifar100": Dataset(train_images, Training(10, 30, None, None), own_part="accuracy", judged_by="val_acc",
                        average_last_epochs=2, eden_hours=1.5),
    "tinystories": Dataset(train_tinystories, Training(10, 10, boltzmann_measurements=400, scoring_epochs=(2, 2)),
                           own_part="loss", judged_by="val_loss", average_last_epochs=1, eden_hours=3.0),
    **{name: Dataset(train_time_series, SERIES_TRAINING, own_part="loss", judged_by="val_acc", average_last_epochs=2,
                     eden_hours=1.0) for name in SERIES},
}


# One run ---------------------------------------------------------------------------------------

def score_of(job: Job) -> gnn.Score:
    """The dataset's own part, or the log accuracy difference in its place, and the scoring's weight of the size."""
    dataset, scoring = DATASETS[job.dataset], SCORINGS[job.scoring]
    part = "accuracy_difference_log" if scoring.log_difference else dataset.own_part
    parts = {"accuracy": 0.0, "loss": 0.0, "accuracy_difference_log": 0.0, part: 1.0}
    return gnn.Score(**parts, parameters=scoring.parameters, average_last_epochs=dataset.average_last_epochs)


def search_of(job: Job, training: Training) -> gnn.BoltzmannSearch:
    limits = {}
    if training.boltzmann_measurements is not None:
        limits["max_rollouts"] = training.boltzmann_measurements
    if training.scoring_epochs is not None:
        limits["scoring_epochs"] = training.scoring_epochs
    return gnn.BoltzmannSearch(score=score_of(job), **limits)


def board_of(job: Job, folder: Path) -> gnn.Board:
    return gnn.Board(folder / "board", name=f"Experiment 026, {job.name}", dataset=job.dataset,
                     experiment_id=f"exp026_{job.name}")


def train(job: Job, folder: Path, quick_check: bool) -> dict:
    """Trains *job* into *folder* and returns what run.json holds."""
    dataset = DATASETS[job.dataset]
    training = quick_check_training(dataset.training) if quick_check else dataset.training
    started = time.time()
    history = dataset.train(job, search_of(job, training), training, board_of(job, folder), quick_check)
    torch.save(history, folder / "history.pt")
    measure = history[dataset.judged_by]
    return {
        "dataset": job.dataset, "scoring": job.scoring, "seed": job.seed,
        "weight_of_parameters": SCORINGS[job.scoring].parameters,
        "log_difference": SCORINGS[job.scoring].log_difference,
        "judged_by": dataset.judged_by,
        "measure_of_the_last_epochs": statistics.fmean(measure[-LAST_EPOCHS:]),
        "final_validation_accuracy": history["val_acc"][-1],
        "final_validation_loss": history["val_loss"][-1],
        "final_test_accuracy": history["test_acc"][-1] if history.get("test_acc") else None,
        "final_test_loss": history["test_loss"][-1] if history.get("test_loss") else None,
        "starting_parameters": history["param_count"][0],
        "parameters": history["param_count"][-1],
        "parameters_of_every_epoch": history["param_count"],
        "measure_of_every_epoch": measure,
        "actions": [f"{name} {source} -> {target}".strip() for name, source, target
                    in zip(history["action_name"], history["action_from"], history["action_to"])],
        "seconds": round(time.time() - started),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


# Results ---------------------------------------------------------------------------------------

def temporary_file_of_this_process(path: Path) -> Path:
    """Where this process writes *path* before it renames the file into place. The name carries the number of the
    process: two jobs that write the same file at the same moment each have their own temporary file, and neither
    finds its file gone (Experiment 035 failed that way on a shared progress.tmp)."""
    return path.with_name(f"{path.name}.{os.getpid()}.tmp")


def write_json(path: Path, data) -> None:
    """Writes *data* through a temporary file and a rename, so a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = temporary_file_of_this_process(path)
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def finished_runs(output: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("*/*/seed_*/run.json"))]


def comparison(runs: list[dict], against: list[dict], judged_by: str) -> dict | None:
    """The rule of the docstring for one scoring against another, over the seeds both have."""
    by_seed = {run["seed"]: run for run in against}
    pairs = [(run, by_seed[run["seed"]]) for run in runs if run["seed"] in by_seed]
    if not pairs:
        return None
    better = 1 if judged_by == "val_acc" else -1  # a higher accuracy, a lower loss
    differences = [better * (run["measure_of_the_last_epochs"] - other["measure_of_the_last_epochs"])
                   for run, other in pairs]
    mean = statistics.fmean(differences)
    error = statistics.stdev(differences) / len(differences) ** 0.5 if len(differences) > 1 else None
    verdict = None
    if error is not None:
        verdict = "gains" if mean > STANDARD_ERRORS * error else "costs" if mean < -STANDARD_ERRORS * error else "same"
    return {"seeds": [run["seed"] for run, _ in pairs], "better_by_seed": differences, "better_on_average": mean,
            "standard_error": error, "measure": verdict,
            "smaller_with_every_seed": all(run["parameters"] < other["parameters"] for run, other in pairs)}


def summary(output: Path) -> dict:
    """Every finished run and, for every dataset and scoring, the means and the comparisons of the rule."""
    runs = finished_runs(output)
    groups: dict[str, dict] = {}
    for dataset in DATASETS:
        of_dataset = [run for run in runs if run["dataset"] == dataset]
        if not of_dataset:
            continue
        judged_by = DATASETS[dataset].judged_by
        groups[dataset] = {}
        for name, scoring in SCORINGS.items():
            of_scoring = [run for run in of_dataset if run["scoring"] == name]
            if not of_scoring:
                continue
            groups[dataset][name] = {
                "seeds": [run["seed"] for run in of_scoring],
                "measure_of_the_last_epochs": statistics.fmean(run["measure_of_the_last_epochs"] for run in of_scoring),
                "parameters": statistics.fmean(run["parameters"] for run in of_scoring),
                "compared_with": {other: comparison(of_scoring, [run for run in of_dataset if run["scoring"] == other],
                                                    judged_by) for other in scoring.compared_with},
            }
    return {"updated_at": datetime.now().isoformat(timespec="seconds"), "done": len(runs), "by_dataset": groups,
            "runs": runs}


def git_output(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True).stdout


def code_version() -> str:
    """The branch, the commit and the uncommitted changes, so a result can be traced to its code."""
    return (f"branch {git_output('branch', '--show-current').strip()}\n"
            f"commit {git_output('rev-parse', 'HEAD').strip()}\n\n{git_output('diff', 'HEAD')}")


def log(message: str) -> None:
    print(f"{datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


def run_jobs(jobs: list[Job], output: Path, quick_check: bool) -> None:
    for job in jobs:
        folder = job.folder(output)
        if (folder / "run.json").exists():
            log(f"{job.name}: finished before, skipped")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "code_version.txt").write_text(code_version(), encoding="utf-8")
        started = time.time()
        write_json(folder / "progress.json", {"status": "running", "started_at": datetime.now().isoformat(timespec="seconds")})
        log(f"{job.name}: started")
        result = train(job, folder, quick_check)
        write_json(folder / "run.json", result)
        write_json(folder / "progress.json", {"status": "finished", "seconds": round(time.time() - started)})
        write_json(output / "summary.json", summary(output))
        log(f"{job.name}: {result['judged_by']} {result['measure_of_the_last_epochs']:.4f}, "
            f"{result['parameters']:,} parameters, {result['seconds']} s")


def planned_jobs(datasets: list[str], scorings: list[str], seeds: list[int]) -> list[Job]:
    """Seed by seed, so the scorings that are compared come one after the other."""
    return [Job(dataset, scoring, seed) for seed in seeds for dataset in datasets for scoring in scorings]


def job_commands() -> list[str]:
    """One command per dataset and seed, with its estimated hours on Eden."""
    lines = []
    for dataset, settings in DATASETS.items():
        for seed in SEEDS:
            hours = settings.eden_hours * len(SCORINGS)
            lines.append(f"python -u -m experiments.exp026_score_normalization_probe --datasets {dataset} "
                         f"--seeds {seed}    # about {hours:.0f} h")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--scorings", nargs="+", choices=list(SCORINGS), default=list(SCORINGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--quick-check", action="store_true",
                        help="3 generations of 1 epoch and tiny searches, into <output>/quick_check")
    parser.add_argument("--jobs", action="store_true", help="print one launch command per dataset and seed")
    parser.add_argument("--summary", action="store_true", help="rewrite summary.json from the finished runs")
    arguments = parser.parse_args()
    if arguments.jobs:
        print("\n".join(job_commands()))
        return
    output = arguments.output / "quick_check" if arguments.quick_check else arguments.output
    if arguments.summary:
        write_json(output / "summary.json", summary(output))
        return
    run_jobs(planned_jobs(arguments.datasets, arguments.scorings, arguments.seeds), output, arguments.quick_check)


if __name__ == "__main__":
    main()
