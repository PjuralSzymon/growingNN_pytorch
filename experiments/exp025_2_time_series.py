"""Experiment 025.2: the best growingnn can do on time series, next to ROCKET.

ROCKET (Dempster et al., arXiv 1910.13051) turns a series into features with 10,000 random
convolutions and trains a linear classifier on them. It is fast and hard to beat. The goal here is a
higher accuracy, not a shorter training.

Datasets: the twelve univariate ones of the UCR archive we are interested in, and six multivariate ones
of the UEA archive. The six were picked before any run: small, all series of one length, and different
kinds of signals (articulation, motion, heart sounds).

Both methods get the same data, the official training series of each dataset, and are measured on the
official test series with the same three seeds. ROCKET is the version of the ``aeon`` package with its
default settings. The table also shows the accuracy its authors published for the twelve univariate
datasets (``results/results_ucr.csv`` in github.com/angus924/rocket), to check our ROCKET runs.

How growingnn trains (grow, then finish) is in ``experiments/exp025_common.py``. What is special
for time series:

* **Network.** A series is an image of height 1 with one channel for each variable, and the
  convolutions read 7 time steps.
* **Little data.** Some datasets have fewer than 40 training series. A third of them is held out while the
  network grows, to choose the actions. The finish then trains on all of them, like ROCKET does, so it has
  no validation data, and the "validation accuracy" in its history is that of the training series.
* **Epochs.** An epoch visits every training series several times, about 512 in total, each time
  augmented in another way. So a small dataset gets as many training steps as a bigger one.
* **Score.** Candidates are scored by validation loss. With ten validation series the accuracy has only
  eleven possible values, and most candidates would be equal.
* **Stopping.** Growth ends early when every validation series is classified correctly: the search has
  nothing left to choose by. On an easy dataset this can happen before the first action; the column
  "Actions" of the results shows how many actions a network got on average.
* **Augmentation.** Random scaling, and stretching or squeezing a short window of the series, as strong as
  in a survey on 128 datasets (Iwana and Uchida, arXiv 2007.15951). There they were two of the three
  methods that helped a ResNet most: 81.39% without augmentation, 82.32% with window warping, 81.92%
  with scaling. The three spectra (Coffee, OliveOil, Strawberry) are only scaled, because there a
  position is a wavelength and must not move.

One job, started from the repository root. Needs the ``aeon`` package (``pip install aeon``) for the datasets, which it
downloads when they are missing, and for ROCKET. The probe takes minutes and only checks that
everything works:

    python -u -m experiments.exp025_2_time_series --probe
    python -u -m experiments.exp025_2_time_series
    python -u -m experiments.exp025_2_time_series --datasets GunPoint NATOPS --seeds 1
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

# So that "python experiments/<this file>" finds the repository too.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import growingnn as gnn
import growingnn.core.config as growingnn_config
from experiments.exp025_common import (
    DATA_DIR,
    Data,
    ResidualStarter,
    Run,
    Settings,
    evaluation_loader,
    grow_then_finish,
    mean_over_seeds,
    percent,
    probe_settings,
    run_from_command_line,
    training_loader,
    write_json,
)

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

SEEDS = (1, 2, 3)
UNIVARIATE = {  # and the accuracy the authors of ROCKET published
    "Coffee": 1.0, "Computers": 0.7612, "DiatomSizeReduction": 0.9699, "DistalPhalanxTW": 0.7187,
    "Earthquakes": 0.7482, "ECG5000": 0.9472, "GunPoint": 1.0, "MiddlePhalanxOutlineCorrect": 0.8385,
    "OliveOil": 0.9167, "Plane": 1.0, "Strawberry": 0.9814, "ToeSegmentation2": 0.9238,
}
MULTIVARIATE = ("ArticularyWordRecognition", "Epilepsy", "Heartbeat", "NATOPS", "RacketSports", "UWaveGestureLibrary")
SPECTRA = ("Coffee", "OliveOil", "Strawberry")

KERNEL = (1, 7)
EPOCH_SERIES = 512
HELD_OUT_SHARE = 1 / 3  # of the training series, while the network grows
SETTINGS = Settings(
    widths=(32, 64, 128), generations=6, epochs=15, finish_epochs=150, stop_at=1.0,
    search=gnn.MonteCarlo(seconds=120, scoring_epochs=5, ucb_c=1.0, rollout_depth=0,
                          score=gnn.Score(accuracy=0.0, loss=1.0, parameters=0.0, average_last_epochs=2)),
    simulation_set="stratified_random", simulation_fraction=1.0,  # every series: there are few
    batch_size=32, learning_rate=0.025,  # the 0.1 of our image runs, for batches four times smaller
)


# Data -------------------------------------------------------------------------------------------

def aeon_package():
    """The ``aeon`` functions this experiment uses: the dataset loader and ROCKET."""
    try:
        from aeon.classification.convolution_based import RocketClassifier
        from aeon.datasets import load_classification
    except ImportError as error:
        raise SystemExit(f"{error}. Install the time series package: pip install aeon") from error
    return load_classification, RocketClassifier


def load_series(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The official training series, their classes (0, 1, ...), the test series and theirs. Series are
    (cases, variables, time steps)."""
    load_classification, _ = aeon_package()
    folder = str(DATA_DIR / "time_series")
    train, train_labels = load_classification(name, split="train", extract_path=folder)
    test, test_labels = load_classification(name, split="test", extract_path=folder)
    _, classes = np.unique(np.concatenate([train_labels, test_labels]), return_inverse=True)
    return train, classes[:len(train)], test, classes[len(train):]


class SeriesAugmentation:
    """Changes one (variables, 1, time steps) series at random, each change in half of the cases: every
    variable is multiplied by its own factor, and with *warp* a window of a tenth of the series is made
    twice as long or half as long, after which the series is brought back to its length."""

    def __init__(self, warp: bool) -> None:
        self.warp = warp

    def __call__(self, series: torch.Tensor) -> torch.Tensor:
        if torch.rand(()) < 0.5:
            series = series * (1 + 0.2 * torch.randn(len(series), 1, 1))
        if self.warp and torch.rand(()) < 0.5:
            series = warp_random_window(series)
        return series


def warp_random_window(series: torch.Tensor) -> torch.Tensor:
    steps = series.shape[-1]
    window = max(2, steps // 10)
    start = int(torch.randint(0, steps - window + 1, ()))
    new_window = 2 * window if torch.rand(()) < 0.5 else window // 2
    values = series.transpose(0, 1)  # (1, variables, time steps), what F.interpolate reads
    warped = F.interpolate(values[..., start:start + window], size=new_window, mode="linear")
    values = torch.cat((values[..., :start], warped, values[..., start + window:]), dim=-1)
    return F.interpolate(values, size=steps, mode="linear").transpose(0, 1)


class Series(Dataset):
    """Time series kept in memory. An epoch visits each one *visits* times, augmented anew each time."""

    def __init__(self, series: torch.Tensor, classes: torch.Tensor, visits: int = 1,
                 augmentation: SeriesAugmentation | None = None) -> None:
        self.series, self.augmentation = series, augmentation
        self.targets = classes.repeat(visits)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int):
        series = self.series[index % len(self.series)]
        return self.augmentation(series) if self.augmentation else series, int(self.targets[index])


def hold_out_of_every_class(classes: np.ndarray, share: float, seed: int) -> tuple[list[int], list[int]]:
    """The series to train on and those held out: *share* of every class, at least one. A class with a
    single series stays in the training part."""
    random = np.random.default_rng(seed)
    kept, held_out = [], []
    for label in np.unique(classes):
        series = random.permutation(np.flatnonzero(classes == label)).tolist()
        count = max(1, round(share * len(series))) if len(series) > 1 else 0
        held_out += series[:count]
        kept += series[count:]
    return kept, held_out


def series_data(name: str, train: np.ndarray, train_classes: np.ndarray, test: np.ndarray, test_classes: np.ndarray,
                seed: int, batch_size: int) -> Data:
    """The loaders of one dataset. Every variable is normalized with its mean and deviation over the
    training series."""
    mean, deviation = train.mean(axis=(0, 2), keepdims=True), train.std(axis=(0, 2), keepdims=True) + 1e-8
    train_series = torch.tensor((train - mean) / deviation, dtype=torch.float32).unsqueeze(2)
    test_series = torch.tensor((test - mean) / deviation, dtype=torch.float32).unsqueeze(2)
    train_classes, test_classes = torch.tensor(train_classes), torch.tensor(test_classes)
    kept, held_out = hold_out_of_every_class(train_classes.numpy(), HELD_OUT_SHARE, seed)
    augmentation = SeriesAugmentation(warp=name not in SPECTRA)
    growing = training_loader(Series(train_series[kept], train_classes[kept], math.ceil(EPOCH_SERIES / len(kept)),
                                     augmentation), batch_size)
    return Data(
        train=growing,
        val=evaluation_loader(Series(train_series[held_out], train_classes[held_out])),
        test=evaluation_loader(Series(test_series, test_classes)),
        simulation_source=growing,  # augmented too: the few series alone would be learned by heart at once
        finish_train=training_loader(Series(train_series, train_classes, math.ceil(EPOCH_SERIES / len(train_series)),
                                            augmentation), batch_size),
        finish_val=evaluation_loader(Series(train_series, train_classes)),
        inputs=train_series.shape[1],
        classes=int(max(train_classes.max(), test_classes.max())) + 1,
    )


# Runs -------------------------------------------------------------------------------------------

def rocket_result(train: np.ndarray, train_classes: np.ndarray, test: np.ndarray, test_classes: np.ndarray,
                  seed: int) -> dict:
    """ROCKET with its default settings (10,000 kernels) on the processor."""
    _, RocketClassifier = aeon_package()
    started = time.time()
    rocket = RocketClassifier(random_state=seed, n_jobs=-1)
    rocket.fit(train, train_classes)
    accuracy = float(np.mean(rocket.predict(test) == test_classes))
    return {"rocket_test_accuracy": accuracy, "rocket_seconds": round(time.time() - started, 1)}


def train_run(run: Run, folder: Path, probe: bool, workers: int) -> dict:
    settings = probe_settings(SETTINGS) if probe else SETTINGS
    series = load_series(run.dataset)
    rocket = rocket_result(*series, run.seed)
    write_json(folder / "rocket.json", rocket)
    data = series_data(run.dataset, *series, run.seed, settings.batch_size)
    gnn.seed_all(run.seed)
    model = ResidualStarter(data.inputs, settings.widths, data.classes, KERNEL)
    return {**grow_then_finish(model, data, settings, run, folder), **rocket,
            "training_series": len(series[0]), "test_series": len(series[2]), "steps": series[0].shape[2]}


def comparison_table(results: dict[str, dict], datasets: list[str]) -> str:
    """Two Markdown tables, univariate and multivariate, each ending with the mean over its datasets."""
    tables = []
    for title, names in (("Univariate", UNIVARIATE), ("Multivariate", MULTIVARIATE)):
        rows = []
        for name in names:
            grown = mean_over_seeds(results, name, "test_accuracy")
            if grown is not None:
                rows.append((name, grown, mean_over_seeds(results, name, "rocket_test_accuracy"),
                             UNIVARIATE.get(name), f"{mean_over_seeds(results, name, 'growth_actions'):.1f}"))
        if not rows:
            continue
        published = [row[3] for row in rows if row[3] is not None]
        rows.append(("**Mean accuracy**", np.mean([row[1] for row in rows]), np.mean([row[2] for row in rows]),
                     np.mean(published) if published else None, ""))
        lines = [f"## {title}", "",
                 "| Dataset | growingnn | ROCKET | Difference | ROCKET, published | Actions |",
                 "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for name, grown, rocket, published_accuracy, actions in rows:
            lines.append(f"| {name} | {percent(grown)} | {percent(rocket)} | {100 * (grown - rocket):+.2f} pp | "
                         f"{percent(published_accuracy)} | {actions} |")
        wins, ties = (sum(sign == np.sign(row[1] - row[2]) for row in rows[:-1]) for sign in (1, 0))
        lines.append(f"\ngrowingnn is better on {wins}, equal on {ties} and worse on "
                     f"{len(rows) - 1 - wins - ties} of {len(rows) - 1} datasets.\n")
        tables.append("\n".join(lines))
    return "\n".join(tables)


if __name__ == "__main__":
    run_from_command_line(__doc__.split("\n")[0], "exp025_2_time_series", [*UNIVARIATE, *MULTIVARIATE], SEEDS,
                          workers=0,  # the series are in memory and small: no processes needed
                          train_run=train_run, results_table=comparison_table)
