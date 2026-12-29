"""Experiment 027: which score, which weight of the size and which temperature grow small networks that are still
good?

The goal of growingnn is a network as small as possible that still learns its task well, grown from a very small
start. After every generation the Boltzmann search trains every candidate shortly and scores it; the score has a part
for how well the candidate learns and a part for its size. Report 026 (Experiments 038 and 026) left three things
open, and this experiment tests them together:

* **The learning part.** The accuracy is what growingnn used so far. The log accuracy difference rewarded actions
  that break the network, because it counts from the accuracy right after the action. Report 026 proposed parts that
  are compared with the network before the action, or that use the loss.
* **The weight of the size.** Every weight from 0.1 up stopped the growth on CIFAR-10. The weights worth testing lie
  below it.
* **The temperature of the search.** One fixed temperature (0.0025) was used for every score and task, although their
  candidates lie very differently far apart.

The scores. Every run gives one of these parts of ``gnn.Score`` the weight 1; the name in report 026 is in brackets:

    accuracy                  the validation accuracy after the scoring training (the baseline)
    accuracy_log              that accuracy on a logarithmic scale [log accuracy]
    accuracy_difference_log   the change of the accuracy during the scoring training, counted from the accuracy
                              right after the action [log accuracy difference]
    accuracy_gain_log         the same difference, counted from the network before the action
                              [log accuracy difference from the root]
    loss                      1 / (validation loss + 1) after the scoring training
    loss_log                  1 / (1 + log2(1 + loss)) [log loss]
    loss_gain_log             how many times lower the loss is than that of the network before the action, on a
                              logarithmic scale [log loss difference]

The weight of the size (``gnn.Score(parameters=...)``): 0, 0.005, 0.01, 0.02 and 0.05. 0 is the reference of every
score. 0.005 and 0.01 lie just below and just above the weight that asks as much accuracy for a network twice as large
as a scoring training showed for it in Experiment 038 (about 0.007). 0.02 stands between 0.01 and 0.05, so that the
weight at which the growth stops is not missed between them, as it was missed below 0.1 in Experiment 038. 0.1 and
more are known to stop the growth.

The datasets, each from a start network that is clearly too small, each for 15 generations, so that a network has
the time to stop growing by itself:

    cifar10      the CIFAR-10 growth regression: 904 parameters, 15 generations of 30 epochs, SGD at 0.1 with one
                 cosine over the 450 epochs, a CCS simulation set of 10% of the training images, crops, mirroring
                 and random erasing
    cifar100     the same with 100 classes (1,624 parameters at the start)
    tinystories  the one-token start of Experiment 020 (8,196 parameters: a token vector 4 wide, a norm and the
                 output layer; it reads only the current token) on all of TinyStories, 15 generations of 10 epochs
                 of 100,000 windows, AdamW at 0.01 with one cosine to 0.0001

The one-token start is the smallest start network of Experiment 020 and the one that grew the most there: with the
attention and feed-forward actions, which are on here too, it went from 8,196 to 81 thousand parameters on average
and to a validation loss of 2.71 (3.94 without them). Experiment 026 started TinyStories from the 4-wide convolution
start instead, so its TinyStories runs are not the reference of these.

The search is the Boltzmann search with its defaults on the images. On TinyStories it scores a candidate after 2
epochs on 5,000 windows and makes at most 400 measurements in one search, as in Experiments 020 and 026.

The temperatures. Every dataset runs with 0.0025, the temperature of every experiment so far, and with one other:

    cifar10, cifar100    0.0025 and 0.005
    tinystories          0.0025 and 0.0005

0.005 is the only other temperature with whole trainings behind it (report 023), and a temperature that is too high
is the mild mistake: in the replays of Experiment 032 the search gained 1.86 points over a random action at 0.0025
and 1.71 at 0.005. On TinyStories the loss scores lie 0.3 to 1.6 temperatures apart at 0.0025, so there the lower
0.0005 is not a greedy search; this was measured from the convolution start of Experiment 026, not from the one-token
start. The temperature also divides the prescore, so ``prescore_weight`` follows it (1.6
times the temperature, which is the default at 0.0025): only the temperature changes.

    630 runs = 7 scores x 5 weights of the size x 3 datasets x 2 temperatures x 3 seeds

The rule, fixed before the first run. A run counts by its validation accuracy as the mean of the last 10 epochs (on
TinyStories its validation loss, lower is better), its size by the parameters at the end. Three comparisons, each
on the same dataset and seed with everything else the same:

* a weight of the size above 0 against the weight 0 of the same score and temperature;
* a score against the accuracy, at the same weight of the size and temperature;
* the second temperature against 0.0025, for the same score and weight of the size.

A setting makes the networks smaller when they are smaller with every seed. It costs (gains) accuracy when the mean of
the differences of the seeds is worse (better) by more than twice its standard error. Nothing limits the size of a
network. Three seeds are weak evidence: the summary shows every seed, a score is judged by all its weights of the size
together and not by one of them, and the settings that look best have to be confirmed on new seeds.

Results: <output>/<dataset>/<score>/parameters_<weight>/temperature_<temperature>/seed_<n>/ with run.json (the
result, every epoch of the training and the validation, the parameters of every epoch, every action with the accuracy
before and after it), history.pt, board (shows a running run epoch by epoch and keeps every measurement of every
search), progress.json and code_version.txt (the commit and the uncommitted changes): 35 files for a run of 15
generations. Every job writes only into the folders of its own runs, so jobs that run at the same time share no
file. A finished run is not trained again, so a stopped job continues with the same command.

<output>/summary.json is built on request, with ``--summary``, at any time during the experiment or after it: how
many of the 630 runs are done, every finished run, and for every setting the means and the comparisons of the rule
so far. The jobs do not write it: it is one file for all of them, and building it reads every finished run.

Run from the repository root. One job trains the runs it is given one after the other on one GPU; jobs that are
given different runs can run at the same time:

    python -u -m experiments.exp027_scores_size_weights_temperatures --jobs
    python -u -m experiments.exp027_scores_size_weights_temperatures --quick-check
    python -u -m experiments.exp027_scores_size_weights_temperatures --first-generation
    python -u -m experiments.exp027_scores_size_weights_temperatures --datasets cifar10 --scores accuracy --seeds 1
    python -u -m experiments.exp027_scores_size_weights_temperatures --summary

``--jobs`` prints one command per run, seed by seed, so that every finished seed is a whole grid. A command with
fewer filters trains more runs in one job. ``--quick-check`` trains every chosen run for 3 generations of 1 epoch
with searches of 24 short measurements, into <output>/quick_check, to see that everything works; with no filters it
trains one run of every score on every dataset. ``--first-generation`` trains only the first generation of every
chosen dataset, without a search, into <output>/first_generation, and says how far the start network gets and
whether its curve is flat at the end: run it before the long jobs and look at the numbers. Both also download the
images. TinyStories needs the tokenized data of Experiment 020 in experiments/data/tinystories; when it is missing,
the first TinyStories run downloads and tokenizes it, so start one TinyStories job alone first.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402
from experiments import exp026_score_normalization_probe as exp026  # noqa: E402

DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`
growingnn_config.DRAW_ARCHITECTURE_PDFS = DRAW_ARCHITECTURE_PDFS

OUTPUT = ROOT / "experiments/output/exp027_scores_size_weights_temperatures"
SEEDS = (1, 2, 3)
LAST_EPOCHS = 10  # a run counts by the mean of this many last epochs
EPOCHS_THAT_SHOULD_BE_FLAT = 5  # the first-generation check says how much the last epochs of the generation added

# Every score is one part of gnn.Score, which gets the weight 1.
BASELINE_SCORE = "accuracy"
SCORES = (BASELINE_SCORE, "accuracy_log", "accuracy_difference_log", "accuracy_gain_log", "loss", "loss_log",
          "loss_gain_log")
SIZE_WEIGHTS = (0.0, 0.005, 0.01, 0.02, 0.05)

DEFAULT_SEARCH = gnn.BoltzmannSearch()
DEFAULT_TEMPERATURE = DEFAULT_SEARCH.temperature


@dataclass(frozen=True)
class Job:
    """One run: a dataset, a score, a weight of the size, a temperature and a seed."""

    dataset: str
    score: str
    size_weight: float
    temperature: float
    seed: int

    @property
    def name(self) -> str:
        return (f"{self.dataset}_{self.score}_parameters_{self.size_weight:g}_temperature_{self.temperature:g}"
                f"_seed{self.seed}")

    def folder(self, output: Path) -> Path:
        return (output / self.dataset / self.score / f"parameters_{self.size_weight:g}"
                / f"temperature_{self.temperature:g}" / f"seed_{self.seed}")


@dataclass(frozen=True)
class Dataset:
    """What differs between the datasets. *train* trains one job and returns its history; it gets the job, the
    search, the training, the run's board and whether it is a quick check. *judged_by* is the history a run is judged
    by, *temperatures* the two temperatures of its searches."""

    train: Callable[[Job, gnn.BoltzmannSearch, exp026.Training, gnn.Board, bool], dict]
    training: exp026.Training
    judged_by: str
    average_last_epochs: int
    temperatures: tuple[float, float]
    eden_hours: float  # of one run, estimated; no run of 15 generations was timed yet


TINYSTORIES_START = "one_token_width4"  # of Experiment 020: 8,196 parameters, the smallest of its start networks


def train_tinystories(job: Job, search: gnn.BoltzmannSearch, training: exp026.Training, board: gnn.Board,
                      quick_check: bool) -> dict:
    """TinyStories as in Experiment 026, but from the one-token start of Experiment 020."""
    return exp026.train_tinystories(job, search, training, board, quick_check, start=TINYSTORIES_START)


IMAGE_TRAINING = exp026.Training(generations=15, epochs=30, boltzmann_measurements=None, scoring_epochs=None)
DATASETS = {
    "cifar10": Dataset(exp026.train_images, IMAGE_TRAINING, judged_by="val_acc", average_last_epochs=2,
                       temperatures=(DEFAULT_TEMPERATURE, 0.005), eden_hours=10.0),
    "cifar100": Dataset(exp026.train_images, IMAGE_TRAINING, judged_by="val_acc", average_last_epochs=2,
                        temperatures=(DEFAULT_TEMPERATURE, 0.005), eden_hours=10.0),
    "tinystories": Dataset(train_tinystories,
                           exp026.Training(generations=15, epochs=10, boltzmann_measurements=400,
                                           scoring_epochs=(2, 2)),
                           judged_by="val_loss", average_last_epochs=1,
                           temperatures=(DEFAULT_TEMPERATURE, 0.0005), eden_hours=1.5),
}


# One run ---------------------------------------------------------------------------------------

def score_of(job: Job) -> gnn.Score:
    """The job's part of the score with the weight 1, every other learning part with 0, and its weight of the size."""
    parts = {part: 0.0 for part in SCORES}
    parts[job.score] = 1.0
    return gnn.Score(**parts, parameters=job.size_weight,
                     average_last_epochs=DATASETS[job.dataset].average_last_epochs)


def search_of(job: Job, training: exp026.Training) -> gnn.BoltzmannSearch:
    """The Boltzmann search with the job's score and temperature. The temperature also divides the prescore, so the
    weight of the prescore follows it and only the temperature changes."""
    limits = {}
    if training.boltzmann_measurements is not None:
        limits["max_rollouts"] = training.boltzmann_measurements
    if training.scoring_epochs is not None:
        limits["scoring_epochs"] = training.scoring_epochs
    return gnn.BoltzmannSearch(score=score_of(job), temperature=job.temperature,
                               prescore_weight=DEFAULT_SEARCH.prescore_weight * (job.temperature / DEFAULT_TEMPERATURE),
                               **limits)


def board_of(job: Job, folder: Path) -> gnn.Board:
    return gnn.Board(folder / "board", name=f"Experiment 027, {job.name}", dataset=job.dataset,
                     experiment_id=f"exp027_{job.name}")


def train(job: Job, folder: Path, training: exp026.Training, quick_check: bool) -> dict:
    """Trains *job* into *folder* and returns what run.json holds."""
    dataset = DATASETS[job.dataset]
    started = time.time()
    history = dataset.train(job, search_of(job, training), training, board_of(job, folder), quick_check)
    torch.save(history, folder / "history.pt")
    measure = history[dataset.judged_by]
    return {
        "dataset": job.dataset, "score": job.score, "size_weight": job.size_weight, "temperature": job.temperature,
        "seed": job.seed,
        "judged_by": dataset.judged_by,
        "measure_of_the_last_epochs": statistics.fmean(measure[-LAST_EPOCHS:]),
        "final_validation_accuracy": history["val_acc"][-1],
        "final_validation_loss": history["val_loss"][-1],
        "final_test_accuracy": history["test_acc"][-1] if history.get("test_acc") else None,
        "final_test_loss": history["test_loss"][-1] if history.get("test_loss") else None,
        "starting_parameters": history["param_count"][0],
        "parameters": history["param_count"][-1],
        "generations": training.generations,
        "epochs_per_generation": training.epochs,
        "parameters_of_every_epoch": history["param_count"],
        "training_accuracy_of_every_epoch": history["train_acc"],
        "validation_accuracy_of_every_epoch": history["val_acc"],
        "training_loss_of_every_epoch": history["train_loss"],
        "validation_loss_of_every_epoch": history["val_loss"],
        "actions": [
            {"name": name, "from": source, "to": target, "after_generation": generation,
             "validation_accuracy_before": before, "validation_accuracy_after": after}
            for name, source, target, generation, before, after
            in zip(history["action_name"], history["action_from"], history["action_to"], history["action_generation"],
                   history["action_val_acc_before"], history["action_val_acc_after"])
        ],
        "seconds": round(time.time() - started),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


# Results ---------------------------------------------------------------------------------------

def finished_runs(output: Path) -> list[dict]:
    paths = sorted(output.glob("*/*/parameters_*/temperature_*/seed_*/run.json"))
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def setting_of(run: dict) -> tuple[str, str, float, float]:
    """What the seeds of one setting share: dataset, score, weight of the size and temperature."""
    return run["dataset"], run["score"], run["size_weight"], run["temperature"]


def summary_of_setting(setting: tuple[str, str, float, float], runs_of_setting: dict) -> dict:
    """The means of one setting over its finished seeds and the three comparisons of the rule in the docstring.
    A comparison is None when the setting is its own reference, or when the two share no finished seed yet."""
    dataset, score, size_weight, temperature = setting
    runs = runs_of_setting[setting]
    judged_by = DATASETS[dataset].judged_by
    references = {
        "against_no_size_weight": (dataset, score, 0.0, temperature),
        "against_accuracy": (dataset, BASELINE_SCORE, size_weight, temperature),
        "against_default_temperature": (dataset, score, size_weight, DEFAULT_TEMPERATURE),
    }
    comparisons = {name: None if reference == setting else
                   exp026.comparison(runs, runs_of_setting.get(reference, []), judged_by)
                   for name, reference in references.items()}
    return {
        "dataset": dataset, "score": score, "size_weight": size_weight, "temperature": temperature,
        "seeds": [run["seed"] for run in runs],
        "measure_of_the_last_epochs": statistics.fmean(run["measure_of_the_last_epochs"] for run in runs),
        "measure_by_seed": [run["measure_of_the_last_epochs"] for run in runs],
        "parameters": statistics.fmean(run["parameters"] for run in runs),
        "parameters_by_seed": [run["parameters"] for run in runs],
        **comparisons,
    }


def summary(output: Path) -> dict:
    """How far the experiment is, every finished run and, for every setting that has one, its means and the
    comparisons of the rule. It can be read at any time: what is missing is simply not in it yet."""
    runs = finished_runs(output)
    runs_of_setting: dict[tuple, list[dict]] = {}
    for run in runs:
        runs_of_setting.setdefault(setting_of(run), []).append(run)
    total = len(planned_jobs(list(DATASETS), list(SCORES), list(SIZE_WEIGHTS), None, list(SEEDS)))
    return {
        "status": "complete" if len(runs) >= total else "running",
        "done": len(runs), "total": total,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "settings": [summary_of_setting(setting, runs_of_setting) for setting in sorted(runs_of_setting)],
        "runs": runs,
    }


def run_jobs(jobs: list[Job], output: Path, quick_check: bool) -> None:
    """Trains *jobs* one after the other. Everything a run writes goes into its own folder: jobs that run at the
    same time must not share a file, so the summary of all runs is not written here (``--summary`` builds it)."""
    for job in jobs:
        folder = job.folder(output)
        if (folder / "run.json").exists():
            exp026.log(f"{job.name}: finished before, skipped")
            continue
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "code_version.txt").write_text(exp026.code_version(), encoding="utf-8")
        started = datetime.now().isoformat(timespec="seconds")
        exp026.write_json(folder / "progress.json", {"status": "running", "run": job.name, "started_at": started})
        exp026.log(f"{job.name}: started")
        dataset = DATASETS[job.dataset]
        training = exp026.quick_check_training(dataset.training) if quick_check else dataset.training
        result = train(job, folder, training, quick_check)
        exp026.write_json(folder / "run.json", result)
        exp026.write_json(folder / "progress.json", {"status": "finished", "run": job.name, "started_at": started,
                                                     "seconds": result["seconds"]})
        exp026.log(f"{job.name}: {result['judged_by']} {result['measure_of_the_last_epochs']:.4f}, "
                   f"{result['parameters']:,} parameters, {result['seconds']} s")


# The check before the long runs ------------------------------------------------------------------

def first_generation_check(history: dict, dataset: str, epochs: int) -> dict:
    """What the first generation of a dataset says about its start network and its generation length: how far the
    start network gets alone, and how much the last epochs of the generation still added."""
    training_accuracy = history["train_acc"]
    return {
        "dataset": dataset, "epochs": epochs, "parameters": history["param_count"][0],
        "training_accuracy_at_the_end": training_accuracy[-1],
        "validation_accuracy_at_the_end": history["val_acc"][-1],
        "validation_loss_at_the_end": history["val_loss"][-1],
        "points_added_by_the_last_epochs":
            100 * (training_accuracy[-1] - training_accuracy[-1 - EPOCHS_THAT_SHOULD_BE_FLAT]),
        "last_epochs": EPOCHS_THAT_SHOULD_BE_FLAT,
        "training_accuracy_of_every_epoch": training_accuracy,
    }


def check_first_generations(datasets: list[str], output: Path) -> None:
    """Trains only the first generation of every dataset, with the baseline score and no search, and writes and
    prints what it says. Whether the start network is small enough and the generation long enough is for a person
    to judge from these numbers; nothing is decided here."""
    for name in datasets:
        dataset = DATASETS[name]
        job = Job(name, BASELINE_SCORE, 0.0, DEFAULT_TEMPERATURE, SEEDS[0])
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        training = replace(dataset.training, generations=1)
        exp026.log(f"{name}: first generation of {training.epochs} epochs started")
        history = dataset.train(job, search_of(job, training), training, board_of(job, folder), False)
        check = first_generation_check(history, name, training.epochs)
        exp026.write_json(folder / "check.json", check)
        exp026.log(f"{name}: {check['parameters']:,} parameters, "
                   f"training accuracy {check['training_accuracy_at_the_end']:.4f}, "
                   f"validation accuracy {check['validation_accuracy_at_the_end']:.4f}, "
                   f"the last {check['last_epochs']} epochs added "
                   f"{check['points_added_by_the_last_epochs']:+.2f} points")


# Which runs --------------------------------------------------------------------------------------

def planned_jobs(datasets: list[str], scores: list[str], size_weights: list[float], temperatures: list[float] | None,
                 seeds: list[int]) -> list[Job]:
    """Seed by seed, so that every finished seed is a whole grid; within a seed the settings that are compared come
    one after the other. *temperatures* keeps only these of a dataset's two; None keeps both."""
    return [Job(dataset, score, size_weight, temperature, seed)
            for seed in seeds for dataset in datasets for score in scores for size_weight in size_weights
            for temperature in DATASETS[dataset].temperatures if temperatures is None or temperature in temperatures]


def quick_check_jobs(datasets: list[str], scores: list[str], size_weights: list[float],
                     temperatures: list[float] | None) -> list[Job]:
    """One run of every chosen score on every chosen dataset: enough to see that every part of the score and every
    dataset works. Each uses the last chosen weight of the size, so that the size is scored too, and the first
    chosen temperature of its dataset."""
    jobs = []
    for dataset in datasets:
        temperature = next(value for value in DATASETS[dataset].temperatures
                           if temperatures is None or value in temperatures)
        jobs += [Job(dataset, score, size_weights[-1], temperature, SEEDS[0]) for score in scores]
    return jobs


def job_commands() -> list[str]:
    """One command per run, seed by seed, with its estimated hours on Eden."""
    jobs = planned_jobs(list(DATASETS), list(SCORES), list(SIZE_WEIGHTS), None, list(SEEDS))
    return [f"python -u -m experiments.exp027_scores_size_weights_temperatures --datasets {job.dataset} "
            f"--scores {job.score} --size-weights {job.size_weight:g} --temperatures {job.temperature:g} "
            f"--seeds {job.seed}    # about {DATASETS[job.dataset].eden_hours:g} h"
            for job in jobs]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--scores", nargs="+", choices=list(SCORES), default=list(SCORES))
    parser.add_argument("--size-weights", nargs="+", type=float, choices=list(SIZE_WEIGHTS),
                        default=list(SIZE_WEIGHTS))
    parser.add_argument("--temperatures", nargs="+", type=float, default=None,
                        help="only these of a dataset's two temperatures; both when left out")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--quick-check", action="store_true",
                        help="3 generations of 1 epoch and tiny searches, into <output>/quick_check")
    parser.add_argument("--first-generation", action="store_true",
                        help="only the first generation of every chosen dataset, into <output>/first_generation")
    parser.add_argument("--jobs", action="store_true", help="print one launch command per run")
    parser.add_argument("--summary", action="store_true",
                        help="build summary.json from the runs finished so far; the jobs do not write it")
    arguments = parser.parse_args()
    known_temperatures = {temperature for name in arguments.datasets for temperature in DATASETS[name].temperatures}
    if arguments.temperatures is not None and not set(arguments.temperatures) <= known_temperatures:
        parser.error(f"--temperatures: the chosen datasets run with {sorted(known_temperatures)}")
    if arguments.jobs:
        print("\n".join(job_commands()))
    elif arguments.summary:
        exp026.write_json(arguments.output / "summary.json", summary(arguments.output))
    elif arguments.first_generation:
        check_first_generations(arguments.datasets, arguments.output / "first_generation")
    elif arguments.quick_check:
        jobs = quick_check_jobs(arguments.datasets, arguments.scores, arguments.size_weights, arguments.temperatures)
        run_jobs(jobs, arguments.output / "quick_check", quick_check=True)
    else:
        jobs = planned_jobs(arguments.datasets, arguments.scores, arguments.size_weights, arguments.temperatures,
                            arguments.seeds)
        run_jobs(jobs, arguments.output, quick_check=False)


if __name__ == "__main__":
    main()
