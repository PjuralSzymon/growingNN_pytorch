"""Experiment 044.1: does growingnn still grow a CIFAR-10 network as well, with the code of the attention branch?

The branch ``work/new-attention-actions`` adds two actions for language models (an attention step and a feed-forward
step, Experiment 044), ``gnn.draw_architecture``, and small guards in code that every network uses: the actions that
change layers leave the query and the key of an attention step alone. The two actions are off by default, and on
images they are not offered at all: on the regression's start network the search has the same candidates with them
on or off. So a user who does not turn them on should grow exactly as on main. This experiment checks that, as
AGENTS.md asks before a branch is merged.

It is the CIFAR-10 growth regression of main (tests/regression/training/cifar10_growth_regression.py), unchanged,
through its own ``train_seed``: CIFAR-10, the start network with 904 parameters, 10 generations of 30 epochs, the
default search (the Boltzmann search with scoring epochs growing from 3 to 17), growth actions only. Seeds 1, 2 and 3.

The rule, fixed before the first run. A run counts by its validation accuracy as the mean of the last 10 epochs,
because single epochs jump by several points (report 027). The reference is the same search on the same regression
in Experiment 045 (report 027): 78.8%, 75.0% and 81.9% on seeds 1 to 3, 78.6% on average. One run of this regression
varies by about 3.8 points, also with the same seed, so the mean of three runs against the mean of three others has a
standard error of 3.8 x sqrt(2/3) = 3.1 points. The branch passes when the mean of its three seeds is at least 72.4%:
the reference minus twice that standard error. So three seeds can show only a loss of about 6 points or more; a
smaller one is within the noise of this regression.

Every finished run is ``<job>/seed_<n>/run.json`` with ``history.pt``; the experiment board in ``seed_<n>/board``
shows a running seed epoch by epoch. ``<job>/progress.json`` says where a job is, and ``summary.json`` above the job
folders is rewritten after every finished seed of every job, with the verdict once all three seeds are there. A job
that was stopped continues with the same command: finished seeds are not trained again. ``code_version_<time>.txt``
in a job folder holds the commit and the uncommitted changes of every start.

The search of Experiment 045 took about 1 hour per seed on an NVIDIA H200, with the images in memory; the regression's
own loaders are slower, so a seed takes longer, by an amount not measured. Run from the repository root, one job per
seed:

    python -u -m experiments.exp044_1_cifar10_regression --job seed1 --seeds 1

``--quick-check`` trains seed 1 for 3 generations of one epoch with a simulation set of 1% of the images, into its own
folder, to see that everything works.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn.core.config as growingnn_config  # noqa: E402

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp044_1_cifar10_regression"
SEEDS = [1, 2, 3]
LAST_EPOCHS = 10  # a run counts by its mean validation accuracy of this many last epochs
# The same search on the same regression in Experiment 045 (report 027), validation accuracy as the mean of the last
# 10 epochs.
REFERENCE = {1: 0.788, 2: 0.750, 3: 0.819}
SPREAD_OF_ONE_RUN = 0.038  # standard deviation of the 12 runs of one search in report 027, Table 4 (3.79 points)
STANDARD_ERRORS = 2
NEW_ACTION_NAMES = ("AddResAttentionLayer", "AddResFeedForwardLayer")
QUICK_CHECK_TRAINING = {"GENERATIONS": 3, "EPOCHS": 1, "SCHEDULE_EPOCHS": 3, "SIMULATION_SET_FRACTION": 0.01}


def load_regression_script():
    """The regression script loaded from its file: tests/ is no package, and an installed package named ``tests``
    would win over it in a plain import."""
    path = ROOT / "tests/regression/training/cifar10_growth_regression.py"
    spec = importlib.util.spec_from_file_location("cifar10_growth_regression", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


regression = load_regression_script()


# ---------------------------------------------------------------- one seed

def train(seed: int, folder: Path) -> dict:
    """The regression's training of *seed*, unchanged, and what the rule needs of it."""
    started = time.time()
    shutil.rmtree(folder / "board", ignore_errors=True)  # what an interrupted run left
    folder.mkdir(parents=True, exist_ok=True)
    result = regression.train_seed(seed, folder)
    validation = torch.load(folder / "history.pt", weights_only=False)["val_acc"]
    return {**result,
            "mean_validation_accuracy_of_last_epochs": round(statistics.fmean(validation[-LAST_EPOCHS:]), 5),
            "new_actions_chosen": sum(action.split()[0] in NEW_ACTION_NAMES for action in result["actions"]),
            "seconds": round(time.time() - started)}


# ---------------------------------------------------------------- results

def allowed_loss() -> float:
    """Twice the standard error of the difference between the mean of three runs and the mean of three others."""
    return STANDARD_ERRORS * SPREAD_OF_ONE_RUN * math.sqrt(2 / len(SEEDS))


def lowest_passing_mean() -> float:
    return statistics.fmean(REFERENCE.values()) - allowed_loss()


def finished_runs(output: Path) -> dict[int, dict]:
    """Every finished seed of every job under *output*."""
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("*/seed_*/run.json"))]
    return {run["seed"]: run for run in runs}


def write_progress(job_folder: Path, status: str, seeds: list[int], started: float, running: int | None = None) -> None:
    done = sum((job_folder / f"seed_{seed}/run.json").is_file() for seed in seeds)
    regression.write_json(job_folder / "progress.json", {
        "status": status, "done": done, "total": len(seeds), "running_seed": running,
        "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "updated_at": datetime.now().isoformat(timespec="seconds"), "elapsed_seconds": round(time.time() - started)})


def write_summary(output: Path) -> dict:
    """summary.json above the job folders: every finished seed next to its reference, and the verdict over SEEDS."""
    runs = finished_runs(output)
    accuracy = {seed: runs[seed]["mean_validation_accuracy_of_last_epochs"] for seed in SEEDS if seed in runs}
    complete = len(accuracy) == len(SEEDS)
    mean = statistics.fmean(accuracy.values()) if complete else None
    summary = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "complete" if complete else "running", "done": len(accuracy), "total": len(SEEDS),
        "jobs": {path.parent.name: json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("*/progress.json"))},
        "runs": {str(seed): run for seed, run in sorted(runs.items())},
        "reference": {str(seed): value for seed, value in REFERENCE.items()},
        "difference_to_the_reference": {str(seed): round(value - REFERENCE[seed], 5) for seed, value in accuracy.items()},
        "mean_validation_accuracy": round(mean, 5) if complete else None,
        "reference_mean": round(statistics.fmean(REFERENCE.values()), 5),
        "lowest_passing_mean": round(lowest_passing_mean(), 5),
        "branch_passes": mean >= lowest_passing_mean() if complete else None,
    }
    regression.write_json(output / "summary.json", summary)
    return summary


def comparison_table(summary: dict) -> str:
    """Each seed: this branch next to Experiment 045, validation accuracy of the last 10 epochs."""
    lines = [f"{'Seed':<8}{'this branch':>14}{'Experiment 045':>17}{'difference':>13}"]
    for seed in SEEDS:
        run = summary["runs"].get(str(seed))
        now = f"{run['mean_validation_accuracy_of_last_epochs']:.1%}" if run else "-"
        difference = summary["difference_to_the_reference"].get(str(seed))
        lines.append(f"{seed:<8}{now:>14}{REFERENCE[seed]:>17.1%}{'-' if difference is None else f'{100 * difference:+.1f}':>13}")
    return "\n".join(lines)


def git_output(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace").stdout


def write_code_version(job_folder: Path) -> None:
    """The commit and the uncommitted changes of this start; one file per start, as a rerun may have other code."""
    job_folder.mkdir(parents=True, exist_ok=True)
    (job_folder / f"code_version_{datetime.now():%Y%m%d_%H%M%S}.txt").write_text(
        f"commit {git_output('rev-parse', 'HEAD')}\n{git_output('status', '--short')}\n{git_output('diff', 'HEAD')}",
        encoding="utf-8")


# ---------------------------------------------------------------- the job

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--job", default="all_seeds", help="the job's folder; jobs with other names may run at the same time")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--quick-check", action="store_true",
                        help="seed 1 with very short training, into its own folder, to test the script")
    arguments = parser.parse_args()
    seeds, output = arguments.seeds, OUTPUT
    if arguments.quick_check:
        seeds, output = [1], OUTPUT / "quick_check"
        for name, value in QUICK_CHECK_TRAINING.items():
            setattr(regression, name, value)
    job_folder = output / arguments.job
    write_code_version(job_folder)
    started, status = time.time(), "failed"
    try:
        for seed in seeds:
            folder = job_folder / f"seed_{seed}"
            if (folder / "run.json").is_file():
                regression.log(f"SKIP seed {seed}: already finished")
                continue
            write_progress(job_folder, "running", seeds, started, running=seed)
            regression.log(f"START seed {seed}")
            run = train(seed, folder)
            regression.write_json(folder / "run.json", run)
            write_summary(output)
            regression.log(f"DONE seed {seed}: validation {run['mean_validation_accuracy_of_last_epochs']:.4f} "
                           f"(last {LAST_EPOCHS} epochs), test {run['final_test_accuracy']:.4f}, "
                           f"{run['parameters']:,} parameters, {run['seconds']} s")
        status = "complete"
    finally:
        write_progress(job_folder, status, seeds, started)
        summary = write_summary(output)
    print(comparison_table(summary))
    regression.log(f"passes with a mean of at least {summary['lowest_passing_mean']:.1%}; "
                   f"branch passes: {summary['branch_passes']}")


if __name__ == "__main__":
    main()
