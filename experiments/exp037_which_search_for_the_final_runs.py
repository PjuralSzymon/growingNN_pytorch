"""Experiment 037: which search goes into the final runs, and do two changes make the Boltzmann search better?

Every arm trains the CIFAR-10 growth regression (tests/regression/training/cifar10_growth_regression.py) through its
own ``train_seed``, as Experiment 035 does: the start network with 904 parameters, 10 generations of 30 epochs, the
simulation set, the score of an action (accuracy as the mean of the last 2 scoring epochs) and the loaders in memory
(cifar10_in_memory_loaders.py). Only the search differs, and every arm trains the same seeds:

    A  Monte Carlo 2, the regression's own search: 25 minutes for each search, 10 scoring epochs.
    B  The Boltzmann search with its defaults: 7 rollouts per action, at most 1,000, temperature 0.0025, 10 scoring
       epochs.
    C  B, but the final choice takes the maximum of an action's scores instead of their mean. The chances during the
       search stay on the mean, and as in B only an action that was measured more than once can win. An action that is
       measured more often has more chances for a high maximum, so every run records how many measurements the chosen
       action had, with their mean and maximum.
    D  B, but the scoring trains longer in the later rollouts: every search is split into four equal parts with 5, 10,
       15 and 20 scoring epochs (12.5 on average, so about a quarter more training than B).

How D compares actions that were measured with different lengths. A longer training gives a higher score (from 5 to 10
epochs about one point in the first search of Experiment 033, four times the temperature), so a plain mean would favour
the actions that happened to be measured late. So every score is first moved to the scale of the longest training: the
search estimates the typical score of every length together with how good every action is (least squares), so it does
not matter that mostly good actions are measured late. Then everything is as in B, for the chances and for the final
choice: the mean of all measurements, among the actions with at least two.
The final choice does not use the 20 epoch measurements alone. Many actions have only two of those, and a lucky one
would often win: in simulated searches with the noise of Experiment 033 (2 points per score) that rule chose actions 0.6
to 0.8 points below the best one, the rule used here 0.2 to 0.55, and B 0.1 to 0.5. ``mean_with_the_most_epochs`` in
run.json keeps the 20 epoch mean of every chosen action, and the board every score, so it can be checked afterwards.

Launch order, the most important answer first; without arguments the script trains the first three one after another,
and with ``--dataset cifar100`` the fourth:

    1. A and B, CIFAR-10, seeds 1 to 5     which search goes into the final runs
    2. C, CIFAR-10, seeds 1 to 5           maximum against mean
    3. D, CIFAR-10, seeds 1 to 5           longer scoring late in a search
    4. A and B, CIFAR-100, seeds 1 to 3    does the answer to 1 hold beyond CIFAR-10

On CIFAR-100 only the images and the last layer differ (100 classes, so the start network has 1,624 parameters).

How the results are judged, fixed before the first run. An arm is compared with another one seed by seed, by the
validation accuracy as the mean of the last 10 epochs (single epochs jump by several points). It is better (worse) when
the mean of the differences is above (below) zero by more than twice its standard error; otherwise no difference is
shown. B is compared with A, and C and D are compared with B. The time of every arm is reported next to its accuracy.

The search of A is limited by time. So every run needs a GPU for itself, and all runs of A the same kind of GPU: on a
slower or shared one its searches measure less. The name of the GPU is saved with every run.

One job can train one arm and one seed, so many of them can run side by side. Run from the repository root:

    python experiments/exp037_which_search_for_the_final_runs.py --quick-check
    python experiments/exp037_which_search_for_the_final_runs.py --arms A --seeds 1
    python experiments/exp037_which_search_for_the_final_runs.py --arms A --seeds 1 --dataset cifar100

``--quick-check`` trains every arm for three generations of one epoch with tiny searches, into a folder of its own. Run
it once for every dataset before its jobs: it also downloads the dataset, which several jobs must not do at the same
time.

Results: <output>/<dataset>/<arm>/seed_<n>/ with run.json (accuracies, parameters, the action of every generation, and
for every search its measurements, time and scoring epochs), history.pt, board (shows a running seed epoch by epoch),
progress.json, and code_version.txt with the commit and the uncommitted changes. <output>/summary.json compares all runs
finished so far and is rewritten after each of them. A rerun skips the finished runs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

import torch
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402
from experiments.cifar10_in_memory_loaders import (  # noqa: E402
    cifar10_loaders_in_memory,
    loaders_in_memory,
    pixels_and_labels,
)

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`
torch.backends.cudnn.benchmark = True  # faster convolutions, the same calculation

OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp037_which_search_for_the_final_runs"
DATA_DIR = ROOT / "experiments/data"
ARMS = {
    "A": "Monte Carlo 2",
    "B": "Boltzmann search",
    "C": "Boltzmann search, final choice by the maximum",
    "D": "Boltzmann search, longer scoring in later rollouts",
}
FOLDERS = {"A": "A_monte_carlo_2", "B": "B_boltzmann", "C": "C_boltzmann_maximum", "D": "D_boltzmann_longer_scoring"}
LONGER_SCORING_EPOCHS = (5, 10, 15, 20)
# The arms of one group are trained seed by seed.
LAUNCH_ORDER = {"cifar10": (("A", "B"), ("C",), ("D",)), "cifar100": (("A", "B"),)}
COMPARISONS = (("B", "A"), ("C", "B"), ("D", "B"))  # (arm, the arm it is compared with)
SEEDS = {"cifar10": [1, 2, 3, 4, 5], "cifar100": [1, 2, 3]}
LAST_EPOCHS = 10  # a run's validation accuracy is the mean of this many last epochs
STANDARD_ERRORS = 2
QUICK_CHECK_TRAINING = {"GENERATIONS": 3, "EPOCHS": 1, "SCHEDULE_EPOCHS": 3, "SCORING_EPOCHS": 1, "SEARCH_SECONDS": 5.0}
QUICK_CHECK_ROLLOUTS = 24
QUICK_CHECK_LONGER_SCORING_EPOCHS = (1, 2, 3, 4)


def load_regression_script():
    """The regression script loaded from its file: tests/ is no package, and an installed package named ``tests``
    would win over it in a plain import."""
    path = ROOT / "tests/regression/training/cifar10_growth_regression.py"
    spec = importlib.util.spec_from_file_location("cifar10_growth_regression", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


regression = load_regression_script()


# Data -------------------------------------------------------------------------------------------

def cifar100_loaders() -> tuple:
    folder = DATA_DIR / "cifar100"
    download = not (folder / "cifar-100-python").is_dir()
    train = datasets.CIFAR100(folder, train=True, download=download)
    return loaders_in_memory(pixels_and_labels(train), pixels_and_labels(datasets.CIFAR100(folder, train=False)),
                             (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761), regression.BATCH_SIZE)


@dataclass(frozen=True)
class Images:
    loaders: Callable[[], tuple]
    classes: int


DATASETS = {
    "cifar10": Images(partial(cifar10_loaders_in_memory, regression), classes=10),
    "cifar100": Images(cifar100_loaders, classes=100),
}


# One run ----------------------------------------------------------------------------------------

def search_of(arm: str, quick_check: bool = False) -> gnn.MonteCarlo | gnn.BoltzmannSearch:
    """The search of *arm*; every one scores an action as the regression does."""
    if arm == "A":
        return regression.regression_search()
    settings = {"scoring_epochs": regression.SCORING_EPOCHS, "score": regression.candidate_score()}
    if quick_check:
        settings["max_rollouts"] = QUICK_CHECK_ROLLOUTS
    if arm == "C":
        settings["final_choice"] = "maximum"
    if arm == "D":
        settings["scoring_epochs"] = QUICK_CHECK_LONGER_SCORING_EPOCHS if quick_check else LONGER_SCORING_EPOCHS
    return gnn.BoltzmannSearch(**settings)


def train(arm: str, seed: int, dataset: str, folder: Path, quick_check: bool = False) -> dict:
    """The regression's training of *seed* with the search of *arm*, and what its searches did."""
    started = time.time()
    regression.cifar10_loaders = DATASETS[dataset].loaders
    result = regression.train_seed(seed, folder, search=search_of(arm, quick_check),
                                   name=f"Experiment 037, {ARMS[arm]}",
                                   experiment_id=f"exp037_{arm}_{dataset}", save_graphs=False,
                                   classes=DATASETS[dataset].classes, dataset=dataset)
    validation = torch.load(folder / "history.pt", weights_only=False)["val_acc"]
    searches = searches_of_a_run(folder / "board")
    return {**result, "arm": arm, "dataset": dataset,
            "validation_accuracy_of_the_last_epochs": round(statistics.fmean(validation[-LAST_EPOCHS:]), 5),
            "first_action": searches[0]["chosen_action"] if searches else None,
            "searches": searches,
            "search_seconds": round(sum(search["seconds"] for search in searches)),
            "seconds": round(time.time() - started),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "none"}


def searches_of_a_run(board: Path) -> list[dict]:
    """What every search of a run did, from the files its board wrote, in the order of the generations."""
    saved = [json.loads(path.read_text(encoding="utf-8")) for path in board.glob("simulations/simulation_gen_*.json")]
    return [summary_of_a_search(search) for search in sorted(saved, key=lambda search: search["generation"])]


def summary_of_a_search(search: dict) -> dict:
    """The measurements, time and scoring epochs of one search, and the measurements of the action it chose.

    Monte Carlo 2 measures its best actions again on all validation images at the end (``finalistScores``). The board
    does not keep the single scores of its other measurements, only their mean.
    """
    measurements = Counter()  # scoring epochs: number of measurements
    for candidate in search["candidates"]:
        if "scoringEpochs" in candidate:
            measurements.update(candidate["scoringEpochs"])
        else:
            measurements[regression.SCORING_EPOCHS] += candidate["visits"] + len(candidate.get("finalistScores", []))
    summary = {"generation": search["generation"], "chosen_action": search["actionChosen"],
               "seconds": search["durationSec"], "possible_actions_measured": len(search["candidates"]),
               "measurements": sum(measurements.values()),
               "measurements_by_scoring_epochs": {str(epochs): measurements[epochs] for epochs in sorted(measurements)},
               "scoring_epochs": sum(epochs * count for epochs, count in measurements.items())}
    chosen = next((candidate for candidate in search["candidates"] if candidate["chosen"]), None)
    if chosen is not None:
        summary["chosen"] = measurements_of_the_chosen_action(chosen)
    return summary


def measurements_of_the_chosen_action(chosen: dict) -> dict:
    if "measuredScores" not in chosen:
        return {"measurements": chosen["visits"], "mean": chosen["score"],
                "finalist_scores": chosen.get("finalistScores")}
    scores, epochs = chosen["measuredScores"], chosen["scoringEpochs"]
    longest = [score for score, trained_for in zip(scores, epochs) if trained_for == max(epochs)]
    return {"measurements": len(scores), "mean": statistics.fmean(scores), "maximum": max(scores),
            "scores": scores, "scoring_epochs_of_the_scores": epochs,
            "measurements_with_the_most_epochs": len(longest), "mean_with_the_most_epochs": statistics.fmean(longest),
            "score_of_the_final_choice": chosen["finalChoiceScore"]}


# Results ----------------------------------------------------------------------------------------

def finished_runs(output: Path) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("*/*/seed_*/run.json"))]


def accuracy_by_seed(runs: list[dict], dataset: str, arm: str) -> dict[int, float]:
    return {run["seed"]: run["validation_accuracy_of_the_last_epochs"] for run in runs
            if (run["dataset"], run["arm"]) == (dataset, arm)}


def compared_by_seed(arm: dict[int, float], other: dict[int, float]) -> dict:
    """The difference of the accuracy for every seed that both arms have, and the verdict by the module's rule."""
    differences = {seed: arm[seed] - other[seed] for seed in sorted(arm) if seed in other}
    result = {"differences": {str(seed): round(difference, 5) for seed, difference in differences.items()},
              "seeds_won": sum(difference > 0 for difference in differences.values()),
              "mean": None, "standard_error": None, "verdict": None}
    if len(differences) < 2:
        return result
    mean = statistics.fmean(differences.values())
    standard_error = statistics.stdev(differences.values()) / math.sqrt(len(differences))
    verdict = "no difference shown"
    if abs(mean) > STANDARD_ERRORS * standard_error:
        verdict = "better" if mean > 0 else "worse"
    return {**result, "mean": round(mean, 5), "standard_error": round(standard_error, 5), "verdict": verdict}


def comparisons(runs: list[dict]) -> list[dict]:
    """Every comparison of the docstring, on every dataset that has runs of both arms."""
    found = []
    for dataset in DATASETS:
        for arm, other in COMPARISONS:
            result = compared_by_seed(accuracy_by_seed(runs, dataset, arm), accuracy_by_seed(runs, dataset, other))
            if result["differences"]:
                found.append({"dataset": dataset, "arm": arm, "compared_with": other, **result})
    return found


def write_summary(output: Path) -> None:
    """All finished runs and their comparisons. Several jobs may write it at the same time, so each writes its own file
    first and then puts it in the place of the old one."""
    runs = finished_runs(output)
    states = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("*/*/seed_*/progress.json"))]
    own_file = output / f"summary_{platform.node()}_{os.getpid()}.json"
    regression.write_json(own_file, {
        "updated_at": datetime.now().isoformat(timespec="seconds"), "done": len(runs), "started": states,
        "commits": sorted({run["commit"] for run in runs}), "arms": ARMS, "comparisons": comparisons(runs),
        "runs": runs})
    os.replace(own_file, output / "summary.json")


def results_table(runs: list[dict]) -> str:
    """One line for every run, then the comparisons."""
    lines = [f"{'dataset':<14}{'arm':<5}{'seed':<6}{'validation':>11}{'test':>8}{'parameters':>12}{'measurements':>14}"
             f"{'search h':>10}{'total h':>9}  first action"]
    for run in sorted(runs, key=lambda run: (run["dataset"], run["arm"], run["seed"])):
        measurements = sum(search["measurements"] for search in run["searches"])
        lines.append(f"{run['dataset']:<14}{run['arm']:<5}{run['seed']:<6}"
                     f"{run['validation_accuracy_of_the_last_epochs']:>11.1%}{run['final_test_accuracy']:>8.1%}"
                     f"{run['parameters']:>12,}{measurements:>14,}{run['search_seconds'] / 3600:>10.1f}"
                     f"{run['seconds'] / 3600:>9.1f}  {(run['first_action'] or '-').strip()[:70]}")
    for result in comparisons(runs):
        name = f"{result['dataset']}, {result['arm']} against {result['compared_with']}"
        if result["verdict"] is None:
            lines.append(f"{name}: one seed so far, {100 * next(iter(result['differences'].values())):+.1f} points")
        else:
            lines.append(f"{name}: {100 * result['mean']:+.1f} +- {100 * result['standard_error']:.1f} points, wins "
                         f"{result['seeds_won']} of {len(result['differences'])} seeds: {result['verdict']}")
    return "\n".join(lines)


def git_output(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", check=True).stdout  # no run without knowing its commit


def write_progress(folder: Path, arm: str, seed: int, dataset: str, status: str, started: float) -> None:
    regression.write_json(folder / "progress.json", {
        "arm": arm, "seed": seed, "dataset": dataset, "status": status,
        "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_seconds": round(time.time() - started)})


def train_and_save(arm: str, seed: int, dataset: str, output: Path, quick_check: bool) -> None:
    folder = output / dataset / FOLDERS[arm] / f"seed_{seed}"
    if (folder / "run.json").is_file() and not quick_check:  # a quick check always tests the code as it is now
        regression.log(f"SKIP {arm}, {dataset}, seed {seed}: already finished")
        return
    shutil.rmtree(folder / "board", ignore_errors=True)  # what an interrupted run left
    folder.mkdir(parents=True, exist_ok=True)
    commit, changes = git_output("rev-parse", "HEAD").strip(), git_output("status", "--short", "--untracked-files=no")
    (folder / "code_version.txt").write_text(f"commit {commit}\n{changes}\n{git_output('diff', 'HEAD')}",
                                             encoding="utf-8")
    started, status = time.time(), "failed"
    write_progress(folder, arm, seed, dataset, "running", started)
    write_summary(output)
    regression.log(f"START {arm} ({ARMS[arm]}), {dataset}, seed {seed}")
    try:
        run = {**train(arm, seed, dataset, folder, quick_check), "commit": commit, "uncommitted_changes": bool(changes)}
        regression.write_json(folder / "run.json", run)
        status = "complete"
        regression.log(f"DONE {arm}, {dataset}, seed {seed}: validation "
                       f"{run['validation_accuracy_of_the_last_epochs']:.4f} (last {LAST_EPOCHS} epochs), "
                       f"test {run['final_test_accuracy']:.4f}, {run['parameters']:,} parameters, {run['seconds']} s")
    finally:
        write_progress(folder, arm, seed, dataset, status, started)
        write_summary(output)


def runs_in_launch_order(dataset: str, arms: list[str], seeds: list[int]) -> list[tuple[str, int]]:
    return [(arm, seed) for group in LAUNCH_ORDER[dataset] for seed in seeds for arm in group if arm in arms]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="1 to 5 on CIFAR-10 and 1 to 3 on CIFAR-100 when not given")
    parser.add_argument("--dataset", choices=list(DATASETS), default="cifar10")
    parser.add_argument("--quick-check", action="store_true",
                        help="seed 1 with very short training, into its own folder, to test the script")
    arguments = parser.parse_args()
    seeds, output = arguments.seeds or SEEDS[arguments.dataset], OUTPUT
    if arguments.quick_check:
        seeds, output = [1], OUTPUT.with_name(OUTPUT.name + "_quick_check")
        for name, value in QUICK_CHECK_TRAINING.items():
            setattr(regression, name, value)
    runs = runs_in_launch_order(arguments.dataset, arguments.arms, seeds)
    if not runs:
        parser.error(f"the experiment does not train {' '.join(arguments.arms)} on {arguments.dataset}")
    for arm, seed in runs:
        train_and_save(arm, seed, arguments.dataset, output, arguments.quick_check)
    print(results_table(finished_runs(output)))


if __name__ == "__main__":
    main()
