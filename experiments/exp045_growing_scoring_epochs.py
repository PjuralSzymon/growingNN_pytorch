"""Experiment 045: do scoring epochs that grow from 3 to 17 during a search grow better networks than 10 all the time?

The Boltzmann search measures an action by training it for some scoring epochs, 10 by default. The first rollouts of a
search only need a rough picture of the actions, and the last ones decide. So the scoring can start short and get
longer, with the same training in total. Both arms train the CIFAR-10 growth regression as Experiment 037 does (the
start network with 904 parameters, 10 generations of 30 epochs, the simulation set, the score of an action, the loaders
in memory), with the search of its arm B. Only ``scoring_epochs`` differs:

    arm  scoring_epochs    what a search does                                               seeds   runs
    B    10                10 epochs in every rollout: the default                          1 to 3  3
    E    (3, 4, ..., 17)   15 equal parts of its rollouts, 3 epochs in the first one and    1 to 3  3
                           17 in the last one: 10 on average

E needs no change in the library. With several ``scoring_epochs`` a search already splits its rollouts into equal parts
and compares the scores of different lengths on one scale (arm D of Experiment 037: 5, 10, 15 and 20 epochs, a quarter
more training than B). A search has 7 rollouts for every possible action, at most 1,000, and it always uses all of
them. With R rollouts, E trains (15 - gcd(15, R)) / 2 epochs less than the 10 x R of B: the same when R divides by 15,
and 7 epochs less at most. In the first search (16 possible actions, 112 rollouts) that is 1,113 epochs against 1,120
(tests/unit/simulation/test_boltzmann_search_alg.py). The two arms grow different networks, so their later searches
have different numbers of possible actions; the training of the arms is compared as scoring epochs for each
measurement.

B is trained again and not taken from Experiment 037: results differ between kinds of GPU by up to 0.1, so all runs
need the same kind of GPU. Its name is saved with every run.

How the results are judged, fixed before the first run, as in Experiment 037. E is compared with B seed by seed, by the
validation accuracy as the mean of the last 10 epochs. E is better (worse) when the mean of the differences is above
(below) zero by more than twice its standard error; otherwise no difference is shown. The time of the searches and of
the whole run is reported next to the parameters at the end, because a bigger network takes longer in both arms.

One job trains one seed: arm B and then arm E, on the same GPU, each into its own folder. So the jobs of different
seeds can run side by side. Run from the repository root:

    python experiments/exp045_growing_scoring_epochs.py --seed 1 --quick-check
    python experiments/exp045_growing_scoring_epochs.py --seed 1
    python experiments/exp045_growing_scoring_epochs.py --seed 1 --arm E
    python experiments/exp045_growing_scoring_epochs.py --results

``--arm`` trains one arm only, for example again after it failed. ``--quick-check`` trains the job for three generations
of one epoch with searches of 24 rollouts and the scoring epochs of every arm, into a folder of its own. Run it once
before the jobs: it also downloads CIFAR-10, which several jobs must not do at the same time.

Results: <output>/cifar10/<arm>/seed_<n>/, as in Experiment 037, with run.json (accuracies, parameters, the action of
every generation, and for every search its measurements by scoring epochs, its scoring epochs in total and its time),
history.pt, board, progress.json, output.log, and code_version.txt with the branch, the commit and the uncommitted
changes. A run that finds its folder stops the job and changes nothing; only a quick check trains into its folder
again. ``--results`` reads the folders of all finished runs and prints them with the comparison. No run writes a file
outside its folder.
"""

from __future__ import annotations

import argparse
import contextlib
import shutil
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402
from experiments import exp037_which_search_for_the_final_runs as exp037  # noqa: E402

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

regression = exp037.regression
OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp045_growing_scoring_epochs"
DATASET = "cifar10"
ARMS = {
    "B": "Boltzmann search, 10 scoring epochs in every rollout",
    "E": "Boltzmann search, scoring epochs growing from 3 to 17",
}
FOLDERS = {"B": "B_constant_scoring", "E": "E_growing_scoring"}
GROWING_SCORING_EPOCHS = tuple(range(3, 18))  # for 15 equal parts of a search's rollouts, 10 epochs on average
# The scoring epochs stay those of the real runs, so a quick check shows the training of both arms side by side.
QUICK_CHECK_TRAINING = {"GENERATIONS": 3, "EPOCHS": 1, "SCHEDULE_EPOCHS": 3}


# One run ----------------------------------------------------------------------------------------

def search_of(arm: str, quick_check: bool = False) -> gnn.BoltzmannSearch:
    """The search of arm B of Experiment 037; in arm E its scoring epochs grow."""
    search = exp037.search_of("B", quick_check)
    return replace(search, scoring_epochs=GROWING_SCORING_EPOCHS) if arm == "E" else search


def train(arm: str, seed: int, folder: Path, quick_check: bool = False) -> dict:
    """The regression's training of *seed* with the search of *arm*, and what its searches did; a run of Experiment
    037 has the same entries."""
    started = time.time()
    regression.cifar10_loaders = exp037.DATASETS[DATASET].loaders
    result = regression.train_seed(seed, folder, search=search_of(arm, quick_check),
                                   name=f"Experiment 045, {ARMS[arm]}", experiment_id=f"exp045_{arm}_{DATASET}",
                                   save_graphs=False)
    validation = torch.load(folder / "history.pt", weights_only=False)["val_acc"]
    searches = exp037.searches_of_a_run(folder / "board")
    return {**result, "arm": arm, "dataset": DATASET,
            "validation_accuracy_of_the_last_epochs": round(statistics.fmean(validation[-exp037.LAST_EPOCHS:]), 5),
            "first_action": searches[0]["chosen_action"] if searches else None,
            "searches": searches,
            "search_seconds": round(sum(search["seconds"] for search in searches)),
            "seconds": round(time.time() - started),
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "none"}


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


def train_and_save(arm: str, seed: int, output: Path, quick_check: bool) -> None:
    """Trains one run into its own folder. A folder that exists belongs to another run, so the job stops there."""
    folder = output / DATASET / FOLDERS[arm] / f"seed_{seed}"
    if quick_check:
        shutil.rmtree(folder, ignore_errors=True)  # a quick check always tests the code as it is now
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        raise SystemExit(f"STOP {arm}, seed {seed}: {folder} exists, so another run has this folder. "
                         "Nothing was changed.") from None
    with open(folder / "output.log", "w", encoding="utf-8") as log_file, \
            contextlib.redirect_stdout(ConsoleAndFile(sys.stdout, log_file)), \
            contextlib.redirect_stderr(ConsoleAndFile(sys.stderr, log_file)):
        train_with_progress(arm, seed, folder, quick_check)


def train_with_progress(arm: str, seed: int, folder: Path, quick_check: bool) -> None:
    """Trains the run and keeps the files of its folder up to date; the code version first, so no run is without it."""
    branch = exp037.git_output("rev-parse", "--abbrev-ref", "HEAD").strip()
    commit = exp037.git_output("rev-parse", "HEAD").strip()
    changes = exp037.git_output("status", "--short", "--untracked-files=no")
    (folder / "code_version.txt").write_text(
        f"branch {branch}\ncommit {commit}\n{changes}\n{exp037.git_output('diff', 'HEAD')}", encoding="utf-8")
    started, status = time.time(), "failed"
    exp037.write_progress(folder, arm, seed, DATASET, "running", started)
    regression.log(f"START {arm} ({ARMS[arm]}), seed {seed}, on branch {branch}, commit {commit[:10]}")
    try:
        run = {**train(arm, seed, folder, quick_check), "branch": branch, "commit": commit,
               "uncommitted_changes": bool(changes)}
        regression.write_json(folder / "run.json", run)
        status = "complete"
        regression.log(f"DONE {arm}, seed {seed}: validation {run['validation_accuracy_of_the_last_epochs']:.4f} "
                       f"(last {exp037.LAST_EPOCHS} epochs), test {run['final_test_accuracy']:.4f}, "
                       f"{run['parameters']:,} parameters, {run['seconds']} s")
    finally:
        exp037.write_progress(folder, arm, seed, DATASET, status, started)


# Results ----------------------------------------------------------------------------------------

def results_table(runs: list[dict]) -> str:
    """One line for every run as Experiment 037 prints it, the scoring epochs of every arm, and E compared with B."""
    lines = [exp037.results_table(runs)]
    for arm in ARMS:
        searches = [search for run in runs if run["arm"] == arm for search in run["searches"]]
        measurements = sum(search["measurements"] for search in searches)
        if measurements:
            scoring_epochs = sum(search["scoring_epochs"] for search in searches)
            lines.append(f"{arm}: {scoring_epochs:,} scoring epochs in {measurements:,} measurements, "
                         f"{scoring_epochs / measurements:.2f} for each")
    compared = exp037.compared_by_seed(exp037.accuracy_by_seed(runs, DATASET, "E"),
                                       exp037.accuracy_by_seed(runs, DATASET, "B"))
    if compared["verdict"] is not None:
        lines.append(f"E against B: {100 * compared['mean']:+.1f} +- {100 * compared['standard_error']:.1f} points, "
                     f"wins {compared['seeds_won']} of {len(compared['differences'])} seeds: {compared['verdict']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm", choices=list(ARMS), help="train this arm only; B and then E when not given")
    parser.add_argument("--quick-check", action="store_true",
                        help="the job with very short training, into its own folder, to test the script")
    parser.add_argument("--results", action="store_true",
                        help="print all finished runs with the comparison, and stop")
    arguments = parser.parse_args()
    output = OUTPUT.with_name(OUTPUT.name + "_quick_check") if arguments.quick_check else OUTPUT
    if arguments.results:
        print(results_table(exp037.finished_runs(output)))
        return
    if arguments.seed is None:
        parser.error("a job needs --seed")
    if arguments.quick_check:
        for name, value in QUICK_CHECK_TRAINING.items():
            setattr(regression, name, value)
    for arm in [arguments.arm] if arguments.arm else ARMS:
        train_and_save(arm, arguments.seed, output, arguments.quick_check)


if __name__ == "__main__":
    main()
