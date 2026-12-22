"""Experiment 035: how well does the Boltzmann search grow a CIFAR-10 network?

The CIFAR-10 growth regression (tests/regression/training/cifar10_growth_regression.py) with the default search,
``gnn.BoltzmannSearch()``: 7 rollouts per action and temperature 0.0025, the settings of the best growth so far
(report 025), with at most 1,000 rollouts per search (the searches of report 025 needed at most 315). Everything else is the regression, through its own ``train_seed``: CIFAR-10, the
start network with 904 parameters, 10 generations of 30 epochs, the learning rate, the simulation set, and the score
of an action (10 epochs on the simulation set, accuracy as the mean of the last 2). Seeds 1, 2 and 3.

The results are printed next to Monte Carlo 2 on the same regression (``MONTE_CARLO_2``, report 017; its seed 3 was
stopped and has no result). Accuracy is the validation accuracy as the mean of the last 10 epochs, because it changes
by several points from one epoch to the next.

The images stay in memory and are augmented on the GPU (cifar10_in_memory_loaders.py): the same changes as the
regression's loaders, in another random order. The runs of report 017 augmented them one by one on the processor.

Results: <output>/seed_<n>/run.json, history.pt and board (the board shows a running seed epoch by epoch), written as
each seed ends; progress.json and summary.json after every seed; code_version_<time>.txt with the commit and the
uncommitted changes of every start. A rerun skips the finished seeds. One seed takes about 7 hours on one GPU, most of
it in the searches of the last generations. Run from the repository root:

    python experiments/exp035_boltzmann_search_regression.py

``--seeds`` trains other seeds; ``--quick-check`` trains seed 1 for a few short generations into its own folder, to
see that everything works.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
from experiments.cifar10_in_memory_loaders import cifar10_loaders_in_memory  # noqa: E402

torch.backends.cudnn.benchmark = True  # faster convolutions, the same calculation

OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp035_boltzmann_search_regression"
SEEDS = [1, 2, 3]
LAST_EPOCHS = 10  # a run's validation accuracy is the mean of this many last epochs
# Monte Carlo 2 on the same regression (report 017), seed: (validation accuracy as the mean of the last 10 epochs,
# validation accuracy after the last epoch, parameters).
MONTE_CARLO_2 = {1: (0.8052, 0.8116, 307_928), 2: (0.8021, 0.8152, 271_792)}
QUICK_CHECK_TRAINING = {"GENERATIONS": 3, "EPOCHS": 1, "SCHEDULE_EPOCHS": 3, "SCORING_EPOCHS": 1}


def load_regression_script():
    """The regression script loaded from its file: tests/ is no package, and an installed package named ``tests``
    would win over it in a plain import."""
    path = ROOT / "tests/regression/training/cifar10_growth_regression.py"
    spec = importlib.util.spec_from_file_location("cifar10_growth_regression", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


regression = load_regression_script()
regression.cifar10_loaders = partial(cifar10_loaders_in_memory, regression)


def boltzmann_search() -> gnn.BoltzmannSearch:
    """The library's default search, scoring actions as the regression scores them."""
    return gnn.BoltzmannSearch(scoring_epochs=regression.SCORING_EPOCHS, score=regression.candidate_score())


def train(seed: int, folder: Path) -> dict:
    """The regression's training of *seed* with the Boltzmann search, and the accuracy of its last epochs."""
    started = time.time()
    shutil.rmtree(folder / "board", ignore_errors=True)  # what an interrupted run left
    folder.mkdir(parents=True, exist_ok=True)
    result = regression.train_seed(seed, folder, search=boltzmann_search(), name="Experiment 035 Boltzmann search",
                                   experiment_id="exp035_boltzmann_search_regression",
                                   save_graphs=False)  # the network drawings are not needed here
    validation = torch.load(folder / "history.pt", weights_only=False)["val_acc"]
    return {**result, "validation_accuracy_of_the_last_epochs": round(statistics.fmean(validation[-LAST_EPOCHS:]), 5),
            "seconds": round(time.time() - started)}


def finished_runs(output: Path) -> dict[int, dict]:
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("seed_*/run.json"))]
    return {run["seed"]: run for run in runs}


def write_summary(output: Path, status: str, seeds: list[int], started: float, running: int | None = None) -> None:
    """progress.json and summary.json: every finished seed, and the comparison with Monte Carlo 2 where it has the
    seed."""
    runs = finished_runs(output)
    progress = {"status": status, "done": sum(seed in runs for seed in seeds), "total": len(seeds),
                "running_seed": running, "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "elapsed_seconds": round(time.time() - started)}
    regression.write_json(output / "progress.json", progress)
    regression.write_json(output / "summary.json", {
        **progress, "search": str(boltzmann_search()), "runs": runs,
        "monte_carlo_2": {str(seed): dict(zip(("last_epochs", "last_epoch", "parameters"), result))
                          for seed, result in MONTE_CARLO_2.items()},
        "difference_to_monte_carlo_2": {
            str(seed): round(run["validation_accuracy_of_the_last_epochs"] - MONTE_CARLO_2[seed][0], 5)
            for seed, run in runs.items() if seed in MONTE_CARLO_2},
    })


def comparison_table(runs: dict[int, dict], seeds: list[int]) -> str:
    """Validation accuracy (mean of the last 10 epochs) and parameters of each seed, next to Monte Carlo 2."""
    rows = {"Monte Carlo 2 (report 017)": {seed: (accuracy, parameters)
                                            for seed, (accuracy, _, parameters) in MONTE_CARLO_2.items()},
            "Boltzmann search (this experiment)": {
                seed: (run["validation_accuracy_of_the_last_epochs"], run["parameters"]) for seed, run in runs.items()}}
    lines = [f"{'Validation accuracy, last 10 epochs (parameters)':<52}" + "".join(f"{f'seed {seed}':>20}"
                                                                            for seed in seeds)]
    for name, results in rows.items():
        cells = [f"{results[seed][0]:.1%} ({results[seed][1]:,})" if seed in results else "-" for seed in seeds]
        lines.append(f"{name:<52}" + "".join(f"{cell:>20}" for cell in cells))
    return "\n".join(lines)


def git_output(*arguments: str) -> str:
    return subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace").stdout


def write_code_version(output: Path) -> None:
    """The commit and the uncommitted changes of this start; one file per start, as a rerun may have other code."""
    output.mkdir(parents=True, exist_ok=True)
    (output / f"code_version_{datetime.now():%Y%m%d_%H%M%S}.txt").write_text(
        f"commit {git_output('rev-parse', 'HEAD')}\n{git_output('status', '--short')}\n{git_output('diff', 'HEAD')}",
        encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--quick-check", action="store_true",
                        help="seed 1 with very short training, into its own folder, to test the script")
    arguments = parser.parse_args()
    seeds, output = arguments.seeds, OUTPUT
    if arguments.quick_check:
        seeds, output = [1], OUTPUT.with_name(OUTPUT.name + "_quick_check")
        for name, value in QUICK_CHECK_TRAINING.items():
            setattr(regression, name, value)
    write_code_version(output)
    started, status = time.time(), "failed"
    try:
        for seed in seeds:
            folder = output / f"seed_{seed}"
            if (folder / "run.json").is_file():
                regression.log(f"SKIP seed {seed}: already finished")
                continue
            write_summary(output, "running", seeds, started, running=seed)
            regression.log(f"START seed {seed}")
            run = train(seed, folder)
            regression.write_json(folder / "run.json", run)
            regression.log(f"DONE seed {seed}: validation {run['validation_accuracy_of_the_last_epochs']:.4f} "
                           f"(last {LAST_EPOCHS} epochs), test {run['final_test_accuracy']:.4f}, "
                           f"{run['parameters']:,} parameters, {run['seconds']} s")
        status = "complete"
    finally:
        write_summary(output, status, seeds, started)
    print(comparison_table(finished_runs(output), seeds))


if __name__ == "__main__":
    main()
