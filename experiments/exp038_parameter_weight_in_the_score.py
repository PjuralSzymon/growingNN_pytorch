"""Experiment 038: how much should the parameters weigh in the score of a search, and does scoring the change of the
accuracy, on a straight line or smoothed by a logarithm, grow better networks than scoring the accuracy?

The networks growingnn grows are not small (report 020). The score of a search has a part for that, the parameters.
Until December 2026 it was 1 / (parameters / 1,000,000 + 1), so its weight did not mean the same at every size: in the
saved CIFAR-10 searches the parameter parts of the actions of one search lay 0.3 points apart when the network had
1,000 parameters and 5 to 6 points apart when it had 100,000 or more, while their accuracies lay about 2 points apart
at every size. A weight that changed nothing early decided alone late.

The score of a candidate is the weighted mean of score functions, each between 0 and 1 (``gnn.Score``, which sets the
weights of ``SimulationScore``). The runs use these:

    gnn.Score                SimulationScore              score function: what it gives
    accuracy                 weight_acc                   score_acc: the validation accuracy after the scoring
                                                          training
    loss                     weight_loss                  score_loss: 1 / (validation loss + 1) after the scoring
                                                          training
    accuracy_difference      weight_acc_difference        score_accuracy_difference (new): the validation accuracy
                                                          right before the scoring training and after it, their
                                                          difference d on a straight line, 0.5 + 0.5 x d: 0.5 for no
                                                          change, 0.505 for a rise of 1 point, 0.525 for 5 points
    accuracy_difference_log  weight_acc_difference_log    score_accuracy_difference_log (new): the same d smoothed by
                                                          a logarithm, 0.5 + 0.5 x sign(d) x log(1 + 100 |d|) /
                                                          log(101): 0.575 for a rise of 1 point, 0.694 for 5 points
    parameters               weight_countW                score_count_weights (new formula): 1 / (1 + log2(parameters
                                                          after the action / parameters before the search)): 1 for
                                                          an action that adds nothing, 0.5 for one that makes the
                                                          network twice as large, 0.33 for four times; the same at
                                                          every size

The scorings (a scoring is one setting of these weights; every run uses one). In every row one learning part has the
weight 1 and the others 0:

    | #  | scoring                                 | learning part with weight 1 | parameters | compared with |
    | 1  | parameters_0 (reference)                | accuracy or loss            | 0          | -             |
    | 2  | parameters_0.1                          | accuracy or loss            | 0.1        | row 1         |
    | 3  | parameters_0.25                         | accuracy or loss            | 0.25       | row 1         |
    | 4  | parameters_0.5 (library default)        | accuracy or loss            | 0.5        | row 1         |
    | 5  | parameters_1                            | accuracy or loss            | 1          | row 1         |
    | 6  | accuracy_difference_log_parameters_0    | accuracy_difference_log     | 0          | rows 1 and 9  |
    | 7  | accuracy_difference_log_parameters_0.25 | accuracy_difference_log     | 0.25       | rows 6 and 10 |
    | 8  | accuracy_difference_log_parameters_1    | accuracy_difference_log     | 1          | rows 6 and 11 |
    | 9  | accuracy_difference_parameters_0        | accuracy_difference         | 0          | row 1         |
    | 10 | accuracy_difference_parameters_0.25     | accuracy_difference         | 0.25       | row 9         |
    | 11 | accuracy_difference_parameters_1        | accuracy_difference         | 1          | row 9         |

"accuracy or loss" is the part each dataset is usually scored by: ``accuracy`` on CIFAR-10 and CIFAR-100, ``loss`` on
Strawberry and TinyStories. Fixed in every scoring: ``average_last_epochs`` of the dataset (2, and 1 on TinyStories),
the weight of the time 0.

11 scorings x 4 datasets (cifar10, cifar100, strawberry, tinystories) x 2 searches (boltzmann, monte_carlo_2) x 3 seeds
= 264 runs.

The questions:

    1. Rows 2 to 5 against row 1: how much smaller does each weight of the parameters make the networks, and what does
       it cost? The accuracies of the actions of one search lie about 2 points apart on CIFAR-10, while the parameter
       part of an action that makes the network twice as large is 0.5 lower than that of one that adds nothing. So
       already a small weight may decide most choices.
    2. Rows 9 and 6 against row 1: does scoring how much the accuracy rises in the scoring training grow better
       networks than scoring the accuracy (or the loss) at its end? A risk for both: the accuracy before is measured
       right after the action, so an action that breaks the network and recovers in the scoring training gets a large
       rise. On Strawberry the accuracy takes few values (Experiment 025.2 scores by the loss there for that reason),
       so its rises are coarse.
    3. Row 6 against row 9: does the logarithm help? It keeps the order of single measurements and changes how far
       apart the scores lie: a rise of 1 and one of 5 points score 0.505 and 0.525 on the straight line, 0.02 apart,
       and 0.575 and 0.694 with the logarithm, 0.12 apart. That changes what the Boltzmann search draws, how much
       Monte Carlo 2 explores (its bonus is added to the score), and the means of actions measured several times.
       Next to the parameters it changes the choice itself: rows 7 and 8 against rows 10 and 11.
    4. Rows 7 and 8 against row 6, rows 10 and 11 against row 9: the weight of the parameters next to the accuracy
       difference. On the straight line the rises of the actions lie closer together than their accuracies do, so
       there the parameters weigh even more.

The searches:

    monte_carlo_2    the search of the regression: 25 minutes for each search (2 on the time series), ucb_c 1.0
    boltzmann        the Boltzmann search with its defaults: 7 rollouts per action, temperature 0.0025

The temperature of the Boltzmann search was chosen for scores that are accuracies of one search, about 2 points apart.
The parameter part and the accuracy difference spread the scores further, so with them the search draws the best
actions more often. The experiment keeps the defaults: it measures the score as a user gets it.

For CIFAR-10 the saved runs of the growth regression and of Experiments 035 and 037 are a comparison with the old
parameter formula at the weight 0: the same start network and training, accuracy alone in the score, as row 1.

The datasets, all with a start network that is clearly too small:

    cifar10       the growth regression (tests/regression/training/cifar10_growth_regression.py): 904 parameters at
                  the start, 10 generations of 30 epochs, score by accuracy after 10 scoring epochs
    cifar100      the same growth with 100 classes (1,624 parameters at the start), as in Experiment 037: a harder
                  task, where the accuracies of the actions lie closer together
    strawberry    the time series dataset of Figure 10 in report 020 (613 training series, 2 classes), with the
                  setup of Experiment 025.2 but a start network of 3,646 parameters instead of 220,000, 10
                  generations of 15 epochs that never end early, and no finish: very little data, and the score is
                  1 / (loss + 1)
    tinystories   a language model: stage 4 of Experiment 021 (report 018), where growing lost to a network trained
                  from scratch. A start network with one convolution step and one feed-forward step, 4 wide (8,328
                  parameters), all of TinyStories with the 1,024-token tokenizer, AdamW at 0.01 with one cosine to
                  0.0001, 10 generations of 10 epochs, a simulation set of 5,000 windows, 2 scoring epochs, and the
                  score is 1 / (loss + 1) of the last scoring epoch. Monte Carlo 2 gets 5 minutes for each search,
                  the Boltzmann search at most 400 measurements. Eden only: it takes the whole computer.

With the old parameter formula the weights 0.1 and 0.5 made the TinyStories networks smaller and worse in Experiment
021: 28,047 parameters became 19,366 and 12,876, the validation loss 3.366 became 3.569 and 3.832.

How the results are judged, fixed before the first run. The accuracy of a run is its validation accuracy as the mean of
the last 10 epochs (on Strawberry too; on TinyStories its validation loss, where lower is better), its size the
parameters at the end. Every scoring is compared with the scoring of its "compared with" column, on the same dataset,
search and seed. It makes the network smaller when the size is lower in every seed. It costs accuracy (gains accuracy)
when the mean of the differences is below (above) zero by more than twice its standard error. Nothing limits the size
of a network: the weight is part of the score, and what it does is read from the runs. Three seeds are weak evidence,
so the table shows every seed.

One job trains one dataset, search, scoring and seed, and writes only into its own folder. Run from the repository
root:

    python experiments/exp038_parameter_weight_in_the_score.py --queue core
    python experiments/exp038_parameter_weight_in_the_score.py --dataset cifar10 --search boltzmann \
        --scoring parameters_0.5 --seed 1
    python experiments/exp038_parameter_weight_in_the_score.py --dataset cifar10 --search boltzmann \
        --scoring parameters_0.5 --seed 1 --quick-check
    python experiments/exp038_parameter_weight_in_the_score.py --results

``--queue core`` and ``--queue second`` print the launch commands in their order, with the hours on Eden.
``--quick-check`` trains a job for three generations of one epoch with tiny searches, into a folder of its own. Run it
once for every dataset before its jobs: it also downloads the dataset, which several jobs must not do at the same time.
The time series need the ``aeon`` package (``pip install aeon``). Monte Carlo 2 is limited by time, so each of its runs
needs a GPU for itself, and all of them the same kind of GPU. TinyStories jobs and their quick checks run on Eden only;
``--tinystories-dry-run`` builds the network and the searches on the processor and trains nothing. The tokenized
TinyStories of Experiment 021 in ``experiments/data/tinystories`` is used; when it is missing, the first job downloads
and tokenizes it (needs ``datasets`` and ``tokenizers``), so start one job alone first.

Results: <output>/<dataset>/<search>/<scoring>/seed_<n>/ with run.json (accuracies, parameters and accuracy of every
epoch, the action of every generation, what every search did), history.pt, board (shows a running job epoch by epoch
and keeps every score), progress.json, output.log, and code_version.txt with the branch, the commit and the uncommitted
changes. A rerun skips a finished job. ``--results`` reads the folders of all finished jobs and prints the table; no
job writes a file outside its folder.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import shutil
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402
from experiments import exp021_tinystories_growth_settings as exp021  # noqa: E402
from experiments import exp024_tinystories_fixed_action_lists as exp024  # noqa: E402
from experiments import exp025_2_time_series as time_series  # noqa: E402
from experiments import exp025_common as growth_of_exp025  # noqa: E402
from experiments import exp037_which_search_for_the_final_runs as exp037  # noqa: E402

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

regression = exp037.regression
SCRIPT = "experiments/exp038_parameter_weight_in_the_score.py"
OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp038_parameter_weight_in_the_score"
BASELINE = "parameters_0"
SEEDS = (1, 2, 3)
LAST_EPOCHS = 10  # a run's validation accuracy (or loss) is the mean of this many last epochs
JUDGED_BY = {"val_acc": "accuracy", "val_loss": "loss"}  # the history a run is judged by, and its name in run.json
STANDARD_ERRORS = 2
SEARCHES = ("boltzmann", "monte_carlo_2")
MONTE_CARLO_EXPLORATION = 1.0  # as in the regression and in Experiment 025
QUICK_CHECK_TRAINING = {"GENERATIONS": 3, "EPOCHS": 1, "SCHEDULE_EPOCHS": 3}
QUICK_CHECK_ROLLOUTS = 24
QUICK_CHECK_SEARCH_SECONDS = 5.0

SERIES_WIDTHS = (4, 8, 16)  # three stages as in Experiment 025.2, which started with (32, 64, 128)
NEVER = 2.0  # as the validation accuracy that ends a growth early: every run has all its generations
SERIES_SETTINGS = replace(time_series.SETTINGS, widths=SERIES_WIDTHS, generations=10, epochs=15, stop_at=NEVER)

TINYSTORIES_NETWORK = "width4"  # of Experiment 021: one convolution step and one feed-forward step, 8,328 parameters
TINYSTORIES_GENERATIONS = 10
TINYSTORIES_MEASUREMENTS = 400  # at most, in one Boltzmann search: the default of 1,000 would take about 6 hours a run
TINYSTORIES_ACTIONS = gnn.Actions(shrink=False, dropout=False)  # the actions of Experiment 021


@dataclass(frozen=True)
class Scoring:
    """One setting of the weights of the score (a row of the table in the docstring).

    *learning_part* is the ``gnn.Score`` field that gets the weight 1 in place of the part the dataset is usually
    scored by (accuracy or loss); None keeps that part. *parameters* is ``gnn.Score(parameters=...)``,
    ``weight_countW``. *compared_with* are the scorings it is judged against; none for the reference.
    """

    learning_part: str | None
    parameters: float
    compared_with: tuple[str, ...]


DATASETS_OWN_PART = None  # accuracy on the images, loss on Strawberry and TinyStories
LOG_REFERENCE = "accuracy_difference_log_parameters_0"
STRAIGHT_REFERENCE = "accuracy_difference_parameters_0"
SCORINGS = {
    BASELINE: Scoring(DATASETS_OWN_PART, parameters=0.0, compared_with=()),
    "parameters_0.1": Scoring(DATASETS_OWN_PART, parameters=0.1, compared_with=(BASELINE,)),
    "parameters_0.25": Scoring(DATASETS_OWN_PART, parameters=0.25, compared_with=(BASELINE,)),
    "parameters_0.5": Scoring(DATASETS_OWN_PART, parameters=0.5, compared_with=(BASELINE,)),
    "parameters_1": Scoring(DATASETS_OWN_PART, parameters=1.0, compared_with=(BASELINE,)),
    LOG_REFERENCE: Scoring("accuracy_difference_log", parameters=0.0, compared_with=(BASELINE, STRAIGHT_REFERENCE)),
    "accuracy_difference_log_parameters_0.25": Scoring(
        "accuracy_difference_log", parameters=0.25,
        compared_with=(LOG_REFERENCE, "accuracy_difference_parameters_0.25")),
    "accuracy_difference_log_parameters_1": Scoring(
        "accuracy_difference_log", parameters=1.0, compared_with=(LOG_REFERENCE, "accuracy_difference_parameters_1")),
    STRAIGHT_REFERENCE: Scoring("accuracy_difference", parameters=0.0, compared_with=(BASELINE,)),
    "accuracy_difference_parameters_0.25": Scoring("accuracy_difference", parameters=0.25,
                                                   compared_with=(STRAIGHT_REFERENCE,)),
    "accuracy_difference_parameters_1": Scoring("accuracy_difference", parameters=1.0,
                                                compared_with=(STRAIGHT_REFERENCE,)),
}


@dataclass(frozen=True)
class Job:
    """One training."""

    dataset: str
    search: str
    scoring: str
    seed: int

    @property
    def name(self) -> str:
        return f"{self.dataset}_{self.search}_{self.scoring}_seed{self.seed}"

    def folder(self, output: Path) -> Path:
        return output / self.dataset / self.search / self.scoring / f"seed_{self.seed}"

    def command(self) -> str:
        return (f"python {SCRIPT} --dataset {self.dataset} --search {self.search} --scoring {self.scoring} "
                f"--seed {self.seed}")


@dataclass(frozen=True)
class Dataset:
    """What differs between the datasets. *train* trains one job with the given search into a folder (the last
    argument asks for the short training of a quick check) and returns the test accuracy and the chosen actions."""

    train: Callable[[Job, object, Path, bool], dict]
    measured_part: dict[str, float]  # what the training of a candidate is measured by
    monte_carlo_seconds: float  # for one search
    scoring_epochs: int
    eden_hours: dict[str, float]  # of one run, by search
    judged_by: str = "val_acc"  # the history a run is judged by: its validation accuracy, or "val_loss"
    boltzmann_measurements: int | None = None  # at most in one Boltzmann search; None is the search's default


# One run ----------------------------------------------------------------------------------------

def search_of(job: Job, quick_check: bool = False) -> gnn.MonteCarlo | gnn.BoltzmannSearch:
    """The search of *job*: the dataset's usual search of that kind, with the job's score."""
    dataset = DATASETS[job.dataset]
    score = score_of(job)
    seconds, epochs = dataset.monte_carlo_seconds, dataset.scoring_epochs
    if quick_check:
        seconds, epochs = QUICK_CHECK_SEARCH_SECONDS, 1
    if job.search == "monte_carlo_2":
        return gnn.MonteCarlo(seconds=seconds, scoring_epochs=epochs, ucb_c=MONTE_CARLO_EXPLORATION,
                              rollout_depth=0,  # score each candidate itself, no random follow-up actions
                              score=score)
    measurements = QUICK_CHECK_ROLLOUTS if quick_check else dataset.boltzmann_measurements
    limits = {"max_rollouts": measurements} if measurements else {}
    return gnn.BoltzmannSearch(scoring_epochs=epochs, score=score, **limits)


def score_of(job: Job) -> gnn.Score:
    """The score of *job*: the part its dataset is usually scored by, or the learning part of its scoring in its place,
    and the weight of the parameters of its scoring."""
    measured_part = dict(DATASETS[job.dataset].measured_part)
    scoring = SCORINGS[job.scoring]
    if scoring.learning_part is not DATASETS_OWN_PART:
        measured_part.update({"accuracy": 0.0, "loss": 0.0, scoring.learning_part: 1.0})
    return gnn.Score(**measured_part, parameters=scoring.parameters)


def train_images(job: Job, search: object, folder: Path, quick_check: bool) -> dict:
    """The regression's training of the job's seed on CIFAR-10 or CIFAR-100, with the loaders in memory."""
    for name, value in QUICK_CHECK_TRAINING.items() if quick_check else ():
        setattr(regression, name, value)
    images = exp037.DATASETS[job.dataset]
    regression.cifar10_loaders = images.loaders
    result = regression.train_seed(job.seed, folder, search=search, name=f"Experiment 038, {job.name}",
                                   experiment_id=f"exp038_{job.name}", save_graphs=False, classes=images.classes,
                                   dataset=job.dataset)
    return {"final_test_accuracy": result["final_test_accuracy"], "actions": result["actions"]}


def train_time_series(job: Job, search: object, folder: Path, quick_check: bool) -> dict:
    """The growth of Experiment 025.2 on the Strawberry series, from the small start network and without the finish."""
    settings = replace(SERIES_SETTINGS, search=search)
    if quick_check:
        settings = replace(settings, generations=3, epochs=1)
    series = time_series.load_series("Strawberry")
    data = time_series.series_data("Strawberry", *series, job.seed, settings.batch_size)
    gnn.seed_all(job.seed)
    model = growth_of_exp025.ResidualStarter(data.inputs, settings.widths, data.classes, time_series.KERNEL)
    board = gnn.Board(folder / "board", name=f"Experiment 038, {job.name}", dataset=job.dataset,
                      experiment_id=f"exp038_{job.name}", save_graphs=False)
    _grown, history = growth_of_exp025.grow(model, data, settings, job.seed, board)
    torch.save(history, folder / "history.pt")
    actions = [" ".join(action) for action in
               zip(history["action_name"], history["action_from"], history["action_to"])]
    return {"final_test_accuracy": history["test_acc"][-1], "actions": actions}


def tinystories_network() -> nn.Module:
    return exp021.GrowableLFM(**exp021.NETWORKS[TINYSTORIES_NETWORK])


def train_tinystories(job: Job, search: object, folder: Path, quick_check: bool) -> dict:
    """Stage 4 of Experiment 021: the small language model on all of TinyStories, with AdamW and one cosine."""
    generations = QUICK_CHECK_TRAINING["GENERATIONS"] if quick_check else TINYSTORIES_GENERATIONS
    epochs = 1 if quick_check else exp021.GENERATION_EPOCHS
    gnn.seed_all(job.seed)
    model = tinystories_network()
    train_windows, val, test = exp024.tinystories_loaders(exp024.tinystories_tokens(), job.seed)
    learning_rate = exp024.LEARNING_RATE
    _grown, history = gnn.train_generations(
        model, train_windows, val, test=test,
        generations=generations,
        epochs=epochs,
        task=gnn.NextTokenTask(exp021.VOCABULARY_SIZE),
        criterion=nn.CrossEntropyLoss(),
        optimizer=exp021.OPTIMIZERS["adamw"](model.parameters(), lr=learning_rate),
        max_grad_norm=exp021.MAX_GRADIENT_NORM,
        learning_rate=gnn.Cosine(start=learning_rate, end=learning_rate / exp021.LEARNING_RATE_FALL,
                                 epochs=generations * epochs),
        search=search,
        simulation_set=gnn.SimulationSet("stratified_random", size=exp021.SIMULATION_SET_WINDOWS, seed=job.seed),
        actions=TINYSTORIES_ACTIONS,
        board=gnn.Board(folder / "board", name=f"Experiment 038, {job.name}", dataset=job.dataset,
                        experiment_id=f"exp038_{job.name}", save_graphs=False),
    )
    torch.save(history, folder / "history.pt")
    actions = [" ".join(action) for action in
               zip(history["action_name"], history["action_from"], history["action_to"])]
    return {"final_test_loss": history["test_loss"][-1], "actions": actions}


ACCURACY_OF_THE_LAST_TWO_EPOCHS = {"accuracy": 1.0, "average_last_epochs": 2}
DATASETS = {
    "cifar10": Dataset(train_images, ACCURACY_OF_THE_LAST_TWO_EPOCHS, regression.SEARCH_SECONDS,
                       regression.SCORING_EPOCHS, eden_hours={"boltzmann": 1.5, "monte_carlo_2": 4.0}),
    "cifar100": Dataset(train_images, ACCURACY_OF_THE_LAST_TWO_EPOCHS, regression.SEARCH_SECONDS,
                        regression.SCORING_EPOCHS,
                        eden_hours={"boltzmann": 1.5, "monte_carlo_2": 4.0}),  # taken from CIFAR-10, not measured
    "strawberry": Dataset(train_time_series, {"accuracy": 0.0, "loss": 1.0, "average_last_epochs": 2},
                          time_series.SETTINGS.search.seconds, time_series.SETTINGS.search.scoring_epochs,
                          eden_hours={"boltzmann": 1.25, "monte_carlo_2": 0.5}),  # estimated, never measured
    "tinystories": Dataset(train_tinystories, {"accuracy": 0.0, "loss": 1.0},  # the last scoring epoch alone
                           exp021.SEARCH_SECONDS, exp021.SCORING_EPOCHS,
                           eden_hours={"boltzmann": 2.5, "monte_carlo_2": 2.5},  # estimated, never measured
                           judged_by="val_loss", boltzmann_measurements=TINYSTORIES_MEASUREMENTS),
}


def train(job: Job, folder: Path, quick_check: bool = False) -> dict:
    """The training of *job* and what it ended with."""
    started = time.time()
    trained = DATASETS[job.dataset].train(job, search_of(job, quick_check), folder, quick_check)
    history = torch.load(folder / "history.pt", weights_only=False)
    searches = searches_of_a_run(folder / "board")
    judged_by = DATASETS[job.dataset].judged_by
    judged = JUDGED_BY[judged_by]
    return {
        "dataset": job.dataset, "search": job.search, "scoring": job.scoring, "seed": job.seed,
        "weight_of_parameters": SCORINGS[job.scoring].parameters,
        "learning_part": SCORINGS[job.scoring].learning_part or "accuracy or loss of the dataset",
        f"validation_{judged}_of_the_last_epochs": round(statistics.fmean(history[judged_by][-LAST_EPOCHS:]), 5),
        f"final_validation_{judged}": history[judged_by][-1],
        **trained,
        "starting_parameters": history["param_count"][0],
        "parameters": history["param_count"][-1],
        "parameters_of_every_epoch": history["param_count"],
        f"validation_{judged}_of_every_epoch": history[judged_by],
        "searches": searches,
        "search_seconds": round(sum(search["seconds"] for search in searches)),
        "seconds": round(time.time() - started),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "none",
    }


def searches_of_a_run(board: Path) -> list[dict]:
    """What every search of a run did, from the files its board wrote, in the order of the generations."""
    saved = [json.loads(path.read_text(encoding="utf-8")) for path in board.glob("simulations/simulation_gen_*.json")]
    return [summary_of_a_search(search) for search in sorted(saved, key=lambda search: search["generation"])]


def summary_of_a_search(search: dict) -> dict:
    """The size of one search, how many times larger than before the chosen action and the largest measured one make
    the network, and the parts of the chosen action's score (of its last measurement)."""
    parameters_before = search["paramCountBefore"]
    measured = [candidate for candidate in search["candidates"] if candidate.get("paramCount")]
    summary = {"generation": search["generation"], "chosen_action": search["actionChosen"],
               "seconds": search["durationSec"], "actions_measured": len(search["candidates"]),
               "measurements": search["rollouts"], "parameters_before": parameters_before,
               "size_ratio_of_the_largest_action": None, "size_ratio_of_the_chosen_action": None}
    if measured:
        largest = max(candidate["paramCount"] for candidate in measured)
        summary["size_ratio_of_the_largest_action"] = round(largest / parameters_before, 3)
    chosen = next((candidate for candidate in measured if candidate["chosen"]), None)
    if chosen is not None:
        summary["size_ratio_of_the_chosen_action"] = round(chosen["paramCount"] / parameters_before, 3)
        terms = (chosen.get("scoreBreakdown") or {}).get("terms") or {}
        summary["chosen"] = {"parameters": chosen["paramCount"], "measurements": chosen["visits"],
                             "score": chosen["score"],
                             "score_parts": {name: term["raw"] for name, term in terms.items()}}
    return summary


class ConsoleAndFile:
    """Writes what a job prints to the console and into the log of its folder."""

    def __init__(self, console, log_file) -> None:
        self.console, self.log_file = console, log_file

    def write(self, text: str) -> int:
        self.log_file.write(text)
        self.log_file.flush()
        return self.console.write(text)

    def flush(self) -> None:
        self.console.flush()


def write_progress(folder: Path, job: Job, status: str, started: float) -> None:
    regression.write_json(folder / "progress.json", {
        "dataset": job.dataset, "search": job.search, "scoring": job.scoring, "seed": job.seed, "status": status,
        "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_seconds": round(time.time() - started)})


def train_and_save(job: Job, output: Path, quick_check: bool) -> None:
    folder = job.folder(output)
    if (folder / "run.json").is_file() and not quick_check:  # a quick check always tests the code as it is now
        regression.log(f"SKIP {job.name}: already finished")
        return
    shutil.rmtree(folder / "board", ignore_errors=True)  # what an interrupted run left
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "output.log", "a", encoding="utf-8") as log_file, \
            contextlib.redirect_stdout(ConsoleAndFile(sys.stdout, log_file)), \
            contextlib.redirect_stderr(ConsoleAndFile(sys.stderr, log_file)):
        train_with_progress(job, folder, quick_check)


def train_with_progress(job: Job, folder: Path, quick_check: bool) -> None:
    """Trains *job* and keeps the files of its folder up to date; the code version first, so no run is without it."""
    branch = exp037.git_output("rev-parse", "--abbrev-ref", "HEAD").strip()
    commit = exp037.git_output("rev-parse", "HEAD").strip()
    changes = exp037.git_output("status", "--short", "--untracked-files=no")
    (folder / "code_version.txt").write_text(
        f"branch {branch}\ncommit {commit}\n{changes}\n{exp037.git_output('diff', 'HEAD')}", encoding="utf-8")
    started, status = time.time(), "failed"
    write_progress(folder, job, "running", started)
    regression.log(f"START {job.name} on branch {branch}, commit {commit[:10]}")
    try:
        run = {**train(job, folder, quick_check), "branch": branch, "commit": commit,
               "uncommitted_changes": bool(changes)}
        regression.write_json(folder / "run.json", run)
        status = "complete"
        regression.log(f"DONE {job.name}: validation {judged_by(run)} {validation_of(run):.4f} "
                       f"(last {LAST_EPOCHS} epochs), test {test_of(run):.4f}, "
                       f"{run['parameters']:,} parameters, {run['seconds']} s")
    finally:
        write_progress(folder, job, status, started)


# Results ----------------------------------------------------------------------------------------

def finished_runs(output: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("*/*/*/seed_*/run.json"))]


def judged_by(run: dict) -> str:
    """What a run is judged by: "loss" on TinyStories, "accuracy" on the other datasets."""
    return "loss" if "validation_loss_of_the_last_epochs" in run else "accuracy"


def validation_of(run: dict) -> float:
    return run[f"validation_{judged_by(run)}_of_the_last_epochs"]


def test_of(run: dict) -> float:
    return run[f"final_test_{judged_by(run)}"]


def shown(run: dict, value: float) -> str:
    """An accuracy as a percentage, a loss with three decimals."""
    return f"{value:.3f}" if judged_by(run) == "loss" else f"{value:.1%}"


def how_good(run: dict) -> float:
    """The validation accuracy of a run, or minus its validation loss: higher is better on every dataset."""
    return -validation_of(run) if judged_by(run) == "loss" else validation_of(run)


def compared_with_its_reference(runs: list[dict], reference: list[dict]) -> dict:
    """One scoring next to the scoring it is compared with, for the seeds both have: the differences of the accuracy
    (of minus the loss on TinyStories), the sizes as a share of the reference's, and the verdicts by the rule of the
    module's docstring."""
    reference_of_seed = {run["seed"]: run for run in reference}
    pairs = [(run, reference_of_seed[run["seed"]]) for run in runs if run["seed"] in reference_of_seed]
    differences = [how_good(run) - how_good(other) for run, other in pairs]
    sizes = [run["parameters"] / other["parameters"] for run, other in pairs]
    result = {"seeds": [run["seed"] for run, _ in pairs], "accuracy_differences": differences,
              "judged_by": judged_by(runs[0]) if runs else "accuracy",
              "size_as_share_of_the_reference": sizes, "smaller_in_every_seed": bool(sizes) and max(sizes) < 1,
              "mean_accuracy_difference": None, "standard_error": None, "costs_accuracy": None,
              "gains_accuracy": None}
    if len(differences) < 2:
        return result
    mean = statistics.fmean(differences)
    standard_error = statistics.stdev(differences) / math.sqrt(len(differences))
    return {**result, "mean_accuracy_difference": mean, "standard_error": standard_error,
            "costs_accuracy": mean < -STANDARD_ERRORS * standard_error,
            "gains_accuracy": mean > STANDARD_ERRORS * standard_error}


def results_table(runs: list[dict]) -> str:
    """One line for every run, then every scoring next to the scoring it is compared with, by dataset and search."""
    lines = [f"{'dataset':<12}{'search':<15}{'scoring':<41}{'seed':<6}{'validation':>11}{'test':>8}{'parameters':>12}"
             f"{'search h':>10}{'total h':>9}"]
    groups: dict[tuple, list[dict]] = {}
    for run in sorted(runs, key=lambda run: (run["dataset"], run["search"], run["scoring"], run["seed"])):
        groups.setdefault((run["dataset"], run["search"], run["scoring"]), []).append(run)
        lines.append(f"{run['dataset']:<12}{run['search']:<15}{run['scoring']:<41}{run['seed']:<6}"
                     f"{shown(run, validation_of(run)):>11}{shown(run, test_of(run)):>8}"
                     f"{run['parameters']:>12,}{run['search_seconds'] / 3600:>10.1f}{run['seconds'] / 3600:>9.1f}")
    for (dataset, search, scoring), group in groups.items():
        for reference_name in SCORINGS[scoring].compared_with:
            reference = groups.get((dataset, search, reference_name))
            if not reference:
                continue
            lines.append(f"{dataset}, {search}, {scoring} against {reference_name}: "
                         + sentence_of_a_comparison(compared_with_its_reference(group, reference)))
    return "\n".join(lines)


def sentence_of_a_comparison(compared: dict) -> str:
    if not compared["seeds"]:
        return "no seed in common yet"
    sizes = ", ".join(f"{share:.2f}" for share in compared["size_as_share_of_the_reference"])
    seeds = f"(seeds {', '.join(map(str, compared['seeds']))})"
    smaller = "smaller in every seed" if compared["smaller_in_every_seed"] else "not smaller in every seed"
    if compared["judged_by"] == "loss":  # the differences are of minus the loss: shown as differences of the loss
        losses = ", ".join(f"{-difference:+.3f}" for difference in compared["accuracy_differences"])
        sentence = f"size x {sizes}; validation loss {losses} {seeds}"
        if compared["costs_accuracy"] is None:
            return sentence
        verdict = ("the loss is worse" if compared["costs_accuracy"] else
                   "the loss is better" if compared["gains_accuracy"] else "no difference in the loss shown")
        return (f"{sentence}; mean {-compared['mean_accuracy_difference']:+.3f} +- "
                f"{compared['standard_error']:.3f}: {smaller}, {verdict}")
    points = ", ".join(f"{100 * difference:+.1f}" for difference in compared["accuracy_differences"])
    sentence = f"size x {sizes}; accuracy {points} points {seeds}"
    if compared["costs_accuracy"] is None:
        return sentence
    verdict = ("costs accuracy" if compared["costs_accuracy"] else
               "gains accuracy" if compared["gains_accuracy"] else "no difference in accuracy shown")
    return (f"{sentence}; mean {100 * compared['mean_accuracy_difference']:+.1f} +- "
            f"{100 * compared['standard_error']:.1f}: {smaller}, {verdict}")


# The queues for Eden ------------------------------------------------------------------------------

ALL_SCORINGS = tuple(SCORINGS)
# The reference, a middle weight and the strongest one.
MOST_IMPORTANT_SCORINGS = (BASELINE, "parameters_0.25", "parameters_1")
OTHER_SCORINGS = ("parameters_0.1", "parameters_0.5")
# The accuracy difference with and without the logarithm, so that each pair of rows is trained side by side.
DIFFERENCE_SCORINGS = (LOG_REFERENCE, STRAIGHT_REFERENCE,
                       "accuracy_difference_log_parameters_0.25", "accuracy_difference_parameters_0.25",
                       "accuracy_difference_log_parameters_1", "accuracy_difference_parameters_1")
# (dataset, search, scorings), most important first; inside a line seed 1 of every scoring comes first. Together the
# queues hold every scoring of every dataset and search once.
QUEUES = {
    "core": (
        ("cifar10", "boltzmann", ALL_SCORINGS),
        ("cifar10", "monte_carlo_2", MOST_IMPORTANT_SCORINGS),
    ),
    "second": (
        ("cifar10", "monte_carlo_2", DIFFERENCE_SCORINGS),
        ("cifar100", "boltzmann", ALL_SCORINGS),
        ("tinystories", "boltzmann", MOST_IMPORTANT_SCORINGS),
        ("tinystories", "boltzmann", DIFFERENCE_SCORINGS),
        ("strawberry", "boltzmann", ALL_SCORINGS),
        ("strawberry", "monte_carlo_2", ALL_SCORINGS),
        ("tinystories", "monte_carlo_2", MOST_IMPORTANT_SCORINGS),
        ("cifar10", "monte_carlo_2", OTHER_SCORINGS),
        ("cifar100", "monte_carlo_2", MOST_IMPORTANT_SCORINGS),
        ("cifar100", "monte_carlo_2", DIFFERENCE_SCORINGS),
        ("tinystories", "boltzmann", OTHER_SCORINGS),
        ("cifar100", "monte_carlo_2", OTHER_SCORINGS),
        ("tinystories", "monte_carlo_2", OTHER_SCORINGS),
        ("tinystories", "monte_carlo_2", DIFFERENCE_SCORINGS),
    ),
}


def jobs_of_a_queue(queue: str) -> list[Job]:
    return [Job(dataset, search, scoring, seed) for dataset, search, scorings in QUEUES[queue]
            for seed in SEEDS for scoring in scorings]


def eden_hours(job: Job) -> float:
    return DATASETS[job.dataset].eden_hours[job.search]


def launch_commands(queue: str) -> str:
    """The commands of *queue* in their order; every block ends with its hours on Eden and the hours so far."""
    lines, hours_so_far = [], 0.0
    for dataset, search, scorings in QUEUES[queue]:
        jobs = [Job(dataset, search, scoring, seed) for seed in SEEDS for scoring in scorings]
        hours = sum(eden_hours(job) for job in jobs)
        hours_so_far += hours
        lines += [job.command() for job in jobs]
        lines.append(f"# {dataset}, {search}: {len(jobs)} jobs of {eden_hours(jobs[0]):g} h, {hours:g} h; "
                     f"{hours_so_far:g} h so far")
    return "\n".join(lines)


def tinystories_dry_run() -> str:
    """What a TinyStories job would start with, without training: the network, its possible actions, the searches
    and the data. TinyStories takes the whole computer, so on a PC only this runs."""
    model = tinystories_network()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    windows = torch.randint(exp021.VOCABULARY_SIZE, (2, exp021.SEQUENCE_LENGTH))
    captured = gnn.capture_model(model, (1, exp021.SEQUENCE_LENGTH), torch.long)
    actions = gnn.list_candidate_actions(captured, TINYSTORIES_ACTIONS)
    lines = [f"start network {TINYSTORIES_NETWORK}: {parameters:,} parameters, output {tuple(model(windows).shape)}, "
             f"{len(actions)} possible actions"]
    for search in SEARCHES:
        for scoring in SCORINGS:
            lines.append(f"{search} {scoring}: {search_of(Job('tinystories', search, scoring, 1))}")
    for split in exp024.SPLITS:
        file = exp024.token_file(split)
        size = f"{file.stat().st_size / 1e6:,.0f} MB" if file.is_file() else "missing, the first job downloads it"
        lines.append(f"tokens of the {split} split: {file} ({size})")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", choices=list(DATASETS))
    parser.add_argument("--search", choices=SEARCHES)
    parser.add_argument("--scoring", choices=list(SCORINGS))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--quick-check", action="store_true",
                        help="the job with very short training, into its own folder, to test the script")
    parser.add_argument("--tinystories-dry-run", action="store_true",
                        help="build the TinyStories network and its searches, train nothing, and stop")
    parser.add_argument("--queue", choices=list(QUEUES), help="print the launch commands of this queue and stop")
    parser.add_argument("--results", action="store_true", help="print the table of all finished jobs and stop")
    arguments = parser.parse_args()
    if arguments.tinystories_dry_run:
        print(tinystories_dry_run())
        return
    if arguments.queue:
        print(launch_commands(arguments.queue))
        return
    if arguments.results:
        print(results_table(finished_runs(OUTPUT)))
        return
    job_settings = (arguments.dataset, arguments.search, arguments.scoring, arguments.seed)
    if None in job_settings:
        parser.error("a job needs --dataset, --search, --scoring and --seed")
    output = OUTPUT.with_name(OUTPUT.name + "_quick_check") if arguments.quick_check else OUTPUT
    train_and_save(Job(*job_settings), output, arguments.quick_check)


if __name__ == "__main__":
    main()
