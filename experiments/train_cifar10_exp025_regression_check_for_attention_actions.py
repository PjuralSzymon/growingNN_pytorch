"""Experiment 025: do the three new actions make growing better? The CIFAR-10 growth regression with and without them.

The search got three new kinds of growth actions, all on by default and not yet compared with a run
without them: an activation between two layers, a residual layer that reads the average over all pixels,
and attention weights for that average (documentation/Designs/AttentionActions/detailed-design.md).

This experiment runs the CIFAR-10 growth regression (tests/regression/training/cifar10_growth_regression.py)
unchanged except for these three actions: all of them against none of them, on seeds 1, 2 and 3. The arms
run one after another: seed 1 with, seed 1 without, seed 2 with, and so on, so a run stopped early still
has pairs.

How the result is read, decided before the run: the number that counts is the test accuracy after the last
generation, as the difference within each seed (with minus without), and every seed is reported. The
new actions are better when the difference is positive in every seed. Anything else is "no difference
shown": in Experiment 017 the final validation accuracy of three seeds went from 0.62 to 0.82, so three
pairs can only show a large effect. ``new_actions_chosen`` says how often the search took each new action.
When it took none of them, the two arms differ only by chance and say nothing about the actions.

Time: the regression needs about 5 hours for one seed. The arm with the new actions can need much longer.
Attention compares every pixel with all 1,024 pixels of the image: one of them adds about 27 seconds to
an epoch that takes 1 second at the start (measured on an RTX 5050 laptop), and the search trains every
candidate with it too. The seconds of each training are recorded, because they are a part of the result.

Results, written as each training ends: <output>/<arm>/seed_<n>/run.json and history.pt, the board in
seed_<n>/board, a summary.json per arm, and progress.json and summary.json for the whole experiment.
code_version.txt holds the commit and the uncommitted changes the run started with. A rerun skips the
finished trainings.

Run from the repository root (nothing else on the GPU; the search budget is wall-clock time):

    python experiments/train_cifar10_exp025_regression_check_for_attention_actions.py
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402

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

OUTPUT = ROOT / 'experiments/output/train_cifar10/runs/exp025_regression_check_for_attention_actions'
SEEDS = [1, 2, 3]
WITH, WITHOUT = 'with_new_actions', 'without_new_actions'
ARMS = {
    WITH: regression.GROWTH_ACTIONS,
    WITHOUT: gnn.Actions(shrink=False, dropout=False, activation=False, position_average=False, attention=False),
}
NEW_ACTIONS = ('AddSeqActivationLayer', 'AddResPositionAverageLayer', 'AddAttentionWeights')
COMPARED = ('final_validation_accuracy', 'final_test_accuracy', 'parameters', 'seconds')


def units(seeds: list[int]) -> list[tuple[int, str]]:
    """Every (seed, arm), both arms of a seed next to each other."""
    return [(seed, arm) for seed in seeds for arm in ARMS]


def write_code_version(output: Path) -> None:
    commit, diff = (subprocess.run(['git', *command], cwd=ROOT, capture_output=True, encoding='utf-8',
                                   errors='replace').stdout for command in (['rev-parse', 'HEAD'], ['diff', 'HEAD']))
    output.mkdir(parents=True, exist_ok=True)
    (output / 'code_version.txt').write_text(
        f'started {datetime.now().isoformat(timespec="seconds")}\ncommit {commit}\n{diff}', encoding='utf-8')


def new_actions_chosen(actions: list[str]) -> dict[str, int]:
    """How often each new action is in the *actions* of a run (``"<action name> <from> -> <to>"``)."""
    chosen = Counter(action.split()[0] for action in actions)
    return {name: chosen[name] for name in NEW_ACTIONS}


def mean_or_none(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def differences_within_seeds(runs: dict[str, list[dict]]) -> list[dict]:
    """With minus without, for every seed that finished in both arms."""
    without = {run['seed']: run for run in runs[WITHOUT]}
    return [{'seed': run['seed'], **{name: run[name] - without[run['seed']][name] for name in COMPARED}}
            for run in runs[WITH] if run['seed'] in without]


def write_summary(output: Path, status: str, seeds: list[int], running: str | None, started: float) -> None:
    runs = {arm: [run for run in regression.finished_runs(output / arm) if run['seed'] in seeds] for arm in ARMS}
    progress = {'status': status, 'done': sum(len(arm_runs) for arm_runs in runs.values()),
                'total': len(units(seeds)), 'running': running,
                'started_at': datetime.fromtimestamp(started).isoformat(timespec='seconds'),
                'updated_at': datetime.now().isoformat(timespec='seconds'),
                'elapsed_seconds': round(time.time() - started)}
    regression.write_json(output / 'progress.json', progress)
    differences = differences_within_seeds(runs)
    regression.write_json(output / 'summary.json', {
        **progress,
        'arms': {arm: {'runs': arm_runs,
                       **{f'mean_{name}': mean_or_none([run[name] for run in arm_runs]) for name in COMPARED}}
                 for arm, arm_runs in runs.items()},
        'with_minus_without': {
            'seeds': differences,
            **{f'mean_{name}': mean_or_none([one[name] for one in differences]) for name in COMPARED}},
        'reference_validation_accuracy': regression.REFERENCE_VALIDATION_ACCURACY,
    })


def train_unit(seed: int, arm: str, folder: Path) -> dict:
    started = time.time()
    result = regression.train_seed(seed, folder, ARMS[arm])
    return {**result, 'arm': arm, 'seconds': round(time.time() - started),
            'new_actions_chosen': new_actions_chosen(result['actions'])}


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
            result = train_unit(seed, arm, folder)
            regression.write_json(folder / 'run.json', result)
            regression.write_summary(args.output / arm, 'running', args.seeds, None, started)
            regression.log(f'DONE {arm} seed {seed}: validation {result["final_validation_accuracy"]:.4f}, '
                           f'test {result["final_test_accuracy"]:.4f}, {result["parameters"]} parameters, '
                           f'{result["seconds"] / 3600:.1f} hours, new actions {result["new_actions_chosen"]}')
        status = 'complete'
    finally:
        for arm in ARMS:
            regression.write_summary(args.output / arm, status, args.seeds, None, started)
        write_summary(args.output, status, args.seeds, None, started)


if __name__ == '__main__':
    main()
