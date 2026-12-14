"""Experiment 014.1: does the Monte Carlo 2 finalist step help? The CIFAR-10 growth regression with and without it.

Experiment 014 Part 2 added a finalist step to Monte Carlo 2: after the search's time budget, the 4
candidates with the best mean score are each trained 2 more times (new seeds, the same for all four) and
scored on the whole validation set, and the best of them is applied. Without it, the candidate with the
best mean score in the search is applied. The step came in with four other changes and one seed, and has
been on by default ever since, so nothing measured it alone.

This experiment runs the CIFAR-10 growth regression (tests/regression/training/cifar10_growth_regression.py)
unchanged except for the finalist step: 4 finalists (the default) against none, on seeds 1 and 2. Both arms
run on the same code, one after another: seed 1 with, seed 1 without, seed 2 with, seed 2 without, so a run
stopped early still has a pair. One training takes about 5 hours; the four take about 20.

Exception to the public-API rule: the finalist step has no public setting, so this script sets
``MCTS_FINALISTS`` in ``growingnn.core.config`` directly before each training (decided by the user,
14 December 2026, to run this check without changing the library).

Results, written as each training ends: <output>/<arm>/seed_<n>/run.json and history.pt, the board in
seed_<n>/board, a summary.json per arm, and progress.json and summary.json for the whole experiment.
code_version.txt holds the commit and the uncommitted changes the run started with. A rerun skips the
finished trainings.

Run from the repository root (nothing else on the GPU; the search budget is wall-clock time):

    python experiments/train_cifar10_exp014_1_regression_check_for_finalists.py
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn.core.config as growingnn_config  # noqa: E402  (exception, see the docstring)

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`


def load_regression_script():
    """The regression script loaded from its file: tests/ is no package, and an installed package named
    ``tests`` (as on Kaggle) would win over it in a plain import."""
    path = ROOT / 'tests/regression/training/cifar10_growth_regression.py'
    spec = importlib.util.spec_from_file_location('cifar10_growth_regression', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


regression = load_regression_script()

OUTPUT = ROOT / 'experiments/output/train_cifar10/runs/exp014_1_regression_check_for_finalists'
SEEDS = [1, 2]
ARMS = {'with_finalists': 4, 'without_finalists': 0}  # MCTS_FINALISTS for each arm


def units(seeds: list[int]) -> list[tuple[int, str]]:
    """Every (seed, arm), both arms of a seed next to each other."""
    return [(seed, arm) for seed in seeds for arm in ARMS]


def write_code_version(output: Path) -> None:
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout
    diff = subprocess.run(['git', 'diff', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout
    output.mkdir(parents=True, exist_ok=True)
    (output / 'code_version.txt').write_text(
        f'started {datetime.now().isoformat(timespec="seconds")}\ncommit {commit}\n{diff}', encoding='utf-8')


def write_summary(output: Path, status: str, seeds: list[int], running: str | None, started: float) -> None:
    runs = {arm: [run for run in regression.finished_runs(output / arm) if run['seed'] in seeds] for arm in ARMS}
    progress = {'status': status, 'done': sum(len(r) for r in runs.values()), 'total': len(units(seeds)),
                'running': running, 'started_at': datetime.fromtimestamp(started).isoformat(timespec='seconds'),
                'updated_at': datetime.now().isoformat(timespec='seconds'),
                'elapsed_seconds': round(time.time() - started)}
    regression.write_json(output / 'progress.json', progress)

    def mean(values):
        return statistics.mean(values) if values else None

    regression.write_json(output / 'summary.json', {
        **progress,
        'arms': {arm: {'finalists': ARMS[arm], 'runs': arm_runs,
                       'mean_final_validation_accuracy': mean([r['final_validation_accuracy'] for r in arm_runs]),
                       'mean_final_test_accuracy': mean([r['final_test_accuracy'] for r in arm_runs])}
                 for arm, arm_runs in runs.items()},
        'reference_validation_accuracy': regression.REFERENCE_VALIDATION_ACCURACY,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    started = time.time()
    write_code_version(args.output)
    status = 'failed'
    try:
        for seed, arm in units(args.seeds):
            folder = args.output / arm / f'seed_{seed}'
            if (folder / 'run.json').is_file():
                regression.log(f'SKIP {arm} seed {seed}: already finished')
                continue
            write_summary(args.output, 'running', args.seeds, f'{arm} seed {seed}', started)
            regression.write_summary(args.output / arm, 'running', args.seeds, seed, started)
            regression.log(f'START {arm} seed {seed}')
            growingnn_config.MCTS_FINALISTS = ARMS[arm]
            result = {**regression.train_seed(seed, folder), 'finalists': ARMS[arm]}
            regression.write_json(folder / 'run.json', result)
            regression.write_summary(args.output / arm, 'running', args.seeds, None, started)
            regression.log(f'DONE {arm} seed {seed}: validation {result["final_validation_accuracy"]:.4f}, '
                           f'test {result["final_test_accuracy"]:.4f}, {result["parameters"]} parameters, '
                           f'{len(result["actions"])} actions')
        status = 'complete'
    finally:
        for arm in ARMS:
            regression.write_summary(args.output / arm, status, args.seeds, None, started)
        write_summary(args.output, status, args.seeds, None, started)


if __name__ == '__main__':
    main()
