"""Experiment 025: does the Boltzmann tree search grow a better network when only the best score below an action counts?

The search scores an action and then also actions on top of it, its children. Until now every new child
score moved the score of the action up or down (``child_score_rule="newest"``). Most children score lower, so
the actions the search explored most lost the most (report 022). With ``child_score_rule="best"`` the action
keeps its own score, and only a better child raises it.

This experiment trains the CIFAR-10 growth regression with the new rule on three seeds. Every other setting
of the search is the one Experiment 024 (report 022) ended with. The data, the starting network, the training,
the simulation set and the scoring of a candidate are those of the regression
(tests/regression/training/cifar10_growth_regression.py, through its ``train_seed``).

How the results are read, fixed before any run: a run's result is its validation accuracy, the mean of its
last 3 epochs. It is put next to the two runs of Experiment 024 with the same settings and the old rule
(``OLD_RULE_VALIDATION_ACCURACY``). This is a first look and no proof: those two were the best of 31 runs, so
part of their accuracy is luck, and runs that differ only in the seed are 0.08 apart on average. To show that
one rule is better, both have to train on the same new seeds. Test accuracy is written down and decides nothing.

Results, written as each run ends: <output>/seed_<n>/run.json and history.pt, the board in seed_<n>/board
(with every scored candidate), and progress.json and summary.json for the whole experiment.
code_version_<time>.txt holds the commit and the uncommitted changes of each start. A rerun skips the
finished runs.

A run took 46 minutes on the server of Experiment 024, so the three take about 2 hours and 20 minutes there.

Run from the repository root (nothing else on the GPU):

    python experiments/exp025_best_child_score.py

``--quick-check`` trains one seed for a few epochs, into its own folder. It shows that the script works; its
accuracy says nothing about the rule.
"""

from __future__ import annotations

import argparse
import shutil
import statistics
import sys
import time
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402
from experiments import exp024_boltzmann_tree_search_settings as exp024  # noqa: E402

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

regression = exp024.regression

OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp025_best_child_score"
SEEDS = [1, 2, 3]
LAST_EPOCHS = 3  # a run's validation accuracy is the mean of this many last epochs

# Experiment 024, final settings, by seed (documentation/website/data/experiments/
# experiment-022-boltzmann-tree-search-settings.json). It did not run seed 3.
OLD_RULE_VALIDATION_ACCURACY = {"1": 0.8328, "2": 0.8082}

SEARCH = gnn.BoltzmannTreeSearch(
    max_rollouts=30,
    rollouts_per_action=1.0,
    scoring_epochs=regression.SCORING_EPOCHS,
    score=regression.candidate_score(),
    temperature=0.2,
    prescore=gnn.Prescore(action_type=0.1, layer=0.1, random=0.0, parameters=0.0),
    explore_weight=3.0,
    visit_patience=3,
    visit_decay=0.5,
    level_influence=2.0,
    child_score_weight=0.5,
    child_score_rule="best",
)

# The quick check: three generations, so there are two searches and the second one has a memory.
QUICK_CHECK_SEEDS = [1]
QUICK_CHECK_TRAINING = {"GENERATIONS": 3, "EPOCHS": 1, "SCHEDULE_EPOCHS": 5, "SCORING_EPOCHS": 1}


def train_run(seed: int, folder: Path, search: gnn.BoltzmannTreeSearch) -> dict:
    """The regression's training of *seed* with *search*."""
    started = time.time()
    shutil.rmtree(folder / "board", ignore_errors=True)  # what an interrupted run left
    result = regression.train_seed(seed, folder, search=search, name="Experiment 025 best child score",
                                   experiment_id="exp025_best_child_score")
    history = torch.load(folder / "history.pt")
    return {
        **result,
        "settings": asdict(search),
        "validation_accuracy": statistics.fmean(history["val_acc"][-LAST_EPOCHS:]),
        "seconds": round(time.time() - started),
        "searches": exp024.searches_of_run(folder),
    }


def publish(output: Path, status: str, seeds: list[int], running: int | None, started: float) -> None:
    """Write progress.json and summary.json from the runs finished so far."""
    runs = [run for run in regression.finished_runs(output) if run["seed"] in seeds]
    accuracy_of_seed = {str(run["seed"]): run["validation_accuracy"] for run in runs}
    progress = {"status": status, "done": len(runs), "total": len(seeds), "running": running,
                "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
                "elapsed_seconds": round(time.time() - started)}
    regression.write_json(output / "progress.json", progress)
    regression.write_json(output / "summary.json", {
        **progress,
        "validation_accuracy_of_seed": accuracy_of_seed,
        "mean_validation_accuracy": statistics.fmean(accuracy_of_seed.values()) if accuracy_of_seed else None,
        "old_rule_validation_accuracy_of_seed": OLD_RULE_VALIDATION_ACCURACY,
        "runs": runs,
    })


def train_all_seeds(output: Path, seeds: list[int], search: gnn.BoltzmannTreeSearch) -> None:
    """Train every seed that is not finished yet and publish the results after each."""
    started = time.time()
    status = "failed"
    try:
        for seed in seeds:
            folder = output / f"seed_{seed}"
            if (folder / "run.json").is_file():
                regression.log(f"SKIP seed {seed}: already finished")
                continue
            publish(output, "running", seeds, seed, started)
            regression.log(f"START seed {seed}")
            folder.mkdir(parents=True, exist_ok=True)
            run = train_run(seed, folder, search)
            regression.write_json(folder / "run.json", run)
            regression.log(f"DONE seed {seed}: validation {run['validation_accuracy']:.4f} "
                           f"(old rule: {OLD_RULE_VALIDATION_ACCURACY.get(str(seed), 'not run')}), "
                           f"test {run['final_test_accuracy']:.4f}, {run['parameters']} parameters, {run['seconds']} s")
        status = "complete"
    finally:
        publish(output, status, seeds, None, started)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quick-check", action="store_true", help="one seed and very short training, to test the script")
    args = parser.parse_args()
    seeds, output, search = SEEDS, OUTPUT, SEARCH
    if args.quick_check:
        for name, value in QUICK_CHECK_TRAINING.items():
            setattr(regression, name, value)
        seeds, output = QUICK_CHECK_SEEDS, OUTPUT.with_name(OUTPUT.name + "_quick_check")
        search = replace(SEARCH, scoring_epochs=regression.SCORING_EPOCHS)
    output = args.output or output
    exp024.write_code_version(output)
    train_all_seeds(output, args.seeds or seeds, search)


if __name__ == "__main__":
    main()
