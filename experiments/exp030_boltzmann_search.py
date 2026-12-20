"""Experiment 030: how well does the Boltzmann search grow a CIFAR-10 network?

The CIFAR-10 growth regression (tests/regression/training/cifar10_growth_regression.py) with the Boltzmann search and
its default settings, on seeds 1, 2 and 3: 10 generations of 30 epochs from a network with 904 parameters. Nothing
else is trained. The results are printed next to the older ones of the same regression (``OLD_RESULTS``): validation
accuracy after the last epoch, and the number of parameters.

The images stay in memory and are augmented on the GPU (cifar10_in_memory_loaders.py). The older runs augmented them
one by one on the processor, in the same way.

Results: <output>/seed_<n>/run.json, history.pt and board, written as each seed ends, and summary.json for all seeds.
A rerun skips the finished seeds. Run from the repository root:

    python experiments/exp030_boltzmann_search.py

``--quick-check`` trains one seed for a few epochs into its own folder, to see that everything works.

Experiment 031 runs the same with more rollouts, through ``run_experiment``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from functools import partial
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402
from experiments import exp024_boltzmann_tree_search_settings as exp024  # noqa: E402
from experiments.cifar10_in_memory_loaders import cifar10_loaders_in_memory  # noqa: E402

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`
torch.backends.cudnn.benchmark = True  # faster convolutions, the same calculation

regression = exp024.regression
regression.cifar10_loaders = partial(cifar10_loaders_in_memory, regression)

OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp030_boltzmann_search"
SEEDS = [1, 2, 3]
# Seed: (validation accuracy after the last epoch, parameters).
OLD_RESULTS = {
    "Monte Carlo 2 (report 017)": {1: (0.8116, 307_928), 2: (0.8152, 271_792)},
    "Boltzmann tree search, best settings (report 022)": {1: (0.8322, 802_624), 2: (0.7974, 327_040)},
}


def train(seed: int, folder: Path, search_settings: dict, experiment: str) -> dict:
    """The regression's training of *seed* with the Boltzmann search; *search_settings* replace its defaults and the
    regression's scoring."""
    started = time.time()
    shutil.rmtree(folder / "board", ignore_errors=True)  # what an interrupted run left
    folder.mkdir(parents=True, exist_ok=True)
    search = gnn.BoltzmannSearch(**{"scoring_epochs": regression.SCORING_EPOCHS, "score": regression.candidate_score(),
                                    **search_settings})
    result = regression.train_seed(seed, folder, search=search, name=f"Experiment {experiment} Boltzmann search",
                                   experiment_id=f"exp{experiment}_boltzmann_search")
    return {**result, "seconds": round(time.time() - started)}


def finished_runs(output: Path) -> dict[int, dict]:
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(output.glob("seed_*/run.json"))]
    return {run["seed"]: run for run in runs}


def write_summary(output: Path, status: str, seeds: list[int], running: int | None = None) -> None:
    runs = finished_runs(output)
    regression.write_json(output / "summary.json", {
        "status": status, "done": len(runs), "total": len(seeds), "running_seed": running,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "runs": runs, "old_results": OLD_RESULTS})


def accuracy_and_parameters(output: Path) -> dict[int, tuple[float, int]]:
    """The results of the finished seeds, in the form of ``OLD_RESULTS``."""
    return {seed: (run["final_validation_accuracy"], run["parameters"]) for seed, run in finished_runs(output).items()}


def print_comparison(output: Path, older_results: dict[str, dict]) -> None:
    print(f"\n{'Validation accuracy (parameters)':<58}" + "".join(f"{f'seed {seed}':>20}" for seed in SEEDS))
    for name, results in {**older_results, "Boltzmann search (this experiment)": accuracy_and_parameters(output)}.items():
        cells = [f"{results[seed][0]:.1%} ({results[seed][1]:,})" if seed in results else "-" for seed in SEEDS]
        print(f"{name:<58}" + "".join(f"{cell:>20}" for cell in cells))


def run_experiment(description: str, experiment: str, output: Path, search_settings: dict,
                   older_results: dict[str, dict]) -> None:
    """Train the seeds asked for on the command line and print the results next to *older_results*."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--quick-check", action="store_true", help="one seed and very short training, to test the script")
    arguments = parser.parse_args()
    seeds = arguments.seeds
    if arguments.quick_check:
        seeds, output = SEEDS[:1], output.with_name(output.name + "_quick_check")
        regression.GENERATIONS, regression.EPOCHS, regression.SCORING_EPOCHS = 3, 1, 1
    exp024.write_code_version(output)
    status = "failed"
    try:
        for seed in seeds:
            folder = output / f"seed_{seed}"
            if (folder / "run.json").is_file():
                regression.log(f"SKIP seed {seed}: already finished")
                continue
            write_summary(output, "running", seeds, running=seed)
            regression.log(f"START seed {seed}")
            run = train(seed, folder, search_settings, experiment)
            regression.write_json(folder / "run.json", run)
            regression.log(f"DONE seed {seed}: validation {run['final_validation_accuracy']:.4f}, "
                           f"test {run['final_test_accuracy']:.4f}, {run['parameters']} parameters, {run['seconds']} s")
        status = "complete"
    finally:
        write_summary(output, status, seeds)
    print_comparison(output, older_results)


if __name__ == "__main__":
    run_experiment(__doc__.split("\n")[0], "030", OUTPUT, search_settings={}, older_results=OLD_RESULTS)
