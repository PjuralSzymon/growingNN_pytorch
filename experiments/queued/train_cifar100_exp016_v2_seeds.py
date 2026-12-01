"""Experiment 016 version 2: seeds 2 and 3 for Moderate and CCS on CIFAR-100.

Version 1 (seed 1) gave Moderate 60.9% test against 47.9% for CCS (the Experiment 014 version 2 run) and 51.0%
for EL2N. With one seed the 13 pp gap cannot be told apart from seed variation, so this version trains Moderate
and CCS again on seeds 2 and 3, with exactly the version 1 / Experiment 014 version 2 Monte Carlo 2 setup: the
BatchNorm + residual-block starter at 8 channels, 10 generations of 30 epochs, 8 searches of 75 s per candidate,
10 scoring epochs on 10% of the training set (4,500 of 45,000). CCS has no seed 2 or 3 in Experiment 014, so it is
trained here.

Order: seed 2 Moderate, seed 2 CCS, seed 3 Moderate, seed 3 CCS, so every finished seed gives a pair. A training
that fails does not stop the others; an unfinished one is set aside and starts again on a rerun (finished ones are
skipped). progress.json and summary.json are rewritten after every training; summary.json also pools seed 1
(version 1 and Experiment 014 version 2) into a mean per method and the mean Moderate - CCS difference per seed.

Run (about 30 hours: Moderate about 8 h, CCS about 7 h per seed):
    python -u experiments/queued/train_cifar100_exp016_v2_seeds.py
EL2N can be added with --methods moderate ccs el2n (about 6 h more per seed).
"""

import argparse
import gc
import importlib.util
import statistics
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('exp016_v1', _HERE / 'train_cifar100_exp016_simulation_set_methods.py')
v1 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v1)

exp013, exp014 = v1.exp013, v1.exp014
ROOT, DATASET, LABELS = v1.ROOT, v1.DATASET, v1.LABELS
OUTPUT = ROOT / 'experiments/output/train_cifar10/runs/exp016_simulation_set_methods/v2'
SEEDS = (2, 3)
METHODS = ('moderate', 'ccs')
ALL_METHODS = ('moderate', 'ccs', 'el2n')


def seed_1_folders() -> dict:
    """Seed 1 of every method: CCS from Experiment 014 version 2, the others from version 1."""
    return {'ccs': v1.REFERENCE / DATASET / 'seed_1', 'moderate': v1.OUTPUT / 'moderate' / DATASET / 'seed_1',
            'el2n': v1.OUTPUT / 'el2n' / DATASET / 'seed_1'}


def spec(method: str) -> dict:
    values = v1.spec(method)
    return {**values, 'phase_name': f'exp016_v2_{method}_{DATASET}', 'label': f'016_v2_simulation_set_{method}_{DATASET}',
            'name': f'Experiment 016 version 2 ({LABELS[method]}, {DATASET})',
            'id_prefix': f'exp016_v2_{method}_{DATASET}'}


def units(seeds, methods) -> list:
    return [(seed, method) for seed in seeds for method in methods]


def folder(output: Path, method: str, seed: int) -> Path:
    return output / method / DATASET / f'seed_{seed}'


def summary(output: Path, seeds, methods, progress: dict) -> dict:
    rows = [{'method': method, 'seed': 1, 'source': 'Experiment 014 version 2' if method == 'ccs' else
             'Experiment 016 version 1', **(v1.run_result(path) or {})} for method, path in seed_1_folders().items()]
    rows += [{'method': method, 'seed': seed, 'source': 'Experiment 016 version 2',
              **(v1.run_result(folder(output, method, seed)) or {})} for seed, method in units(seeds, methods)]
    test = {(row['method'], row['seed']): row.get('final_test_accuracy') for row in rows}
    for row in rows:
        mine, ccs = row.get('final_test_accuracy'), test.get(('ccs', row['seed']))
        row['test_minus_ccs_same_seed_pp'] = None if mine is None or ccs is None else round(100 * (mine - ccs), 2)
    means = []
    for method in ALL_METHODS:
        done = [row for row in rows if row['method'] == method and row.get('final_test_accuracy') is not None]
        if not done:
            continue
        tests = [100 * row['final_test_accuracy'] for row in done]
        paired = [row['test_minus_ccs_same_seed_pp'] for row in done if row['test_minus_ccs_same_seed_pp'] is not None]
        parameters = [row['final_parameters'] for row in done if row.get('final_parameters')]
        means.append({'method': method, 'seeds': [row['seed'] for row in done], 'mean_test_pct': round(statistics.mean(tests), 2),
                      'min_test_pct': round(min(tests), 2), 'max_test_pct': round(max(tests), 2),
                      'std_test_pct': round(statistics.stdev(tests), 2) if len(tests) > 1 else None,
                      'mean_parameters': round(statistics.mean(parameters)) if parameters else None,
                      'mean_test_minus_ccs_same_seed_pp': round(statistics.mean(paired), 2) if paired else None,
                      'paired_seeds': len(paired)})
    return {'status': progress['status'], 'done': progress['done'], 'total': progress['total'],
            'updated_at': progress.get('updated_at'), 'dataset': DATASET, 'seeds': [1, *seeds],
            'same_source_as_ccs_run': progress.get('same_source_as_ccs_run'), 'means': means, 'runs': rows}


def run(seeds=SEEDS, methods=METHODS, output: Path = OUTPUT) -> dict:
    started = time.time()
    plan = units(seeds, methods)
    progress = {'status': 'running', 'done': 0, 'total': len(plan), 'finished': [], 'failed': [], 'skipped': [],
                'started_at': datetime.now().isoformat(timespec='seconds'),
                'same_source_as_ccs_run': v1.same_source_as_reference()}
    if progress['same_source_as_ccs_run'] is False:
        print('WARNING: the code changed since the seed 1 runs; seed 1 and seeds 2-3 mix code versions', flush=True)

    def publish(**changes):
        progress.update(changes, updated_at=datetime.now().isoformat(timespec='seconds'),
                        elapsed_seconds=round(time.time() - started))
        exp013.write_json(output / 'progress.json', progress)
        exp013.write_json(output / 'summary.json', summary(output, seeds, methods, progress))

    try:
        for seed, method in plan:
            name = f'{method}/{DATASET}/seed_{seed}'
            if v1.run_result(folder(output, method, seed)) is not None:
                publish(done=progress['done'] + 1, skipped=[*progress['skipped'], name])
                print(f'SKIP {name}: already finished', flush=True)
                continue
            publish(current=name)
            exp014.set_aside_unfinished(folder(output, method, seed))
            print(f'START {name}', flush=True)
            try:
                exp013.run_full_growth(output, [seed], spec=spec(method))
            except Exception:
                traceback.print_exc()
                publish(failed=[*progress['failed'], name])
                print(f'FAILED {name}', flush=True)
            else:
                publish(done=progress['done'] + 1, finished=[*progress['finished'], name])
                result = v1.run_result(folder(output, method, seed)) or {}
                print(f"DONE {name}: test {result.get('final_test_accuracy')}, "
                      f"parameters {result.get('final_parameters')}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    except BaseException:
        publish(status='stopped')
        raise
    publish(status='failed' if progress['failed'] else 'complete', current=None)
    return progress


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--seeds', type=int, nargs='+', default=list(SEEDS))
    parser.add_argument('--methods', choices=ALL_METHODS, nargs='+', default=list(METHODS))
    args = parser.parse_args()
    run(args.seeds, args.methods)


if __name__ == '__main__':
    main()
