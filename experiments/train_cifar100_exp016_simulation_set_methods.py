"""Experiment 016: simulation-set methods (Moderate, CCS, EL2N) on CIFAR-100, seeds 1-3.

Experiment 011 compared ways to choose the simulation set on CIFAR-10 and MNIST and kept CCS. This experiment
grows the CIFAR-100 network of Experiment 014 version 2 (Monte Carlo 2) again with only the simulation-set method
changed: the BatchNorm + residual-block starter at 8 channels, 10 generations of 30 epochs, 8 searches of 75 s per
candidate, 10 scoring epochs on 10% of the training set (4,500 of 45,000).

CCS seed 1 is the Experiment 014 version 2 run (exp014_bigger_datasets/v2/mc2/cifar100/seed_1); it is read, not
trained again. Every other method and seed is trained here, seed by seed. Finished trainings are skipped on a
rerun, an unfinished one is set aside and starts again, and a failed one does not stop the rest. progress.json and
summary.json (mean per method and the same-seed difference to CCS) are rewritten after every training.

Run (about 7 hours per training):
    python -u experiments/train_cifar100_exp016_simulation_set_methods.py
    python -u experiments/train_cifar100_exp016_simulation_set_methods.py --seeds 4 --methods moderate ccs
"""

import argparse
import gc
import json
import statistics
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import train_cifar10_exp014_bigger_datasets as exp014  # noqa: E402
from growingnn.simulation.simulation_sets.el2n import El2nSimulationSet  # noqa: E402

exp013 = exp014.exp013
exp013.GRID_SIMULATION_SETS.setdefault('el2n', El2nSimulationSet)

OUTPUT = ROOT / 'experiments/output/train_cifar10/runs/exp016_simulation_set_methods'
REFERENCE = ROOT / 'experiments/output/train_cifar10/runs/exp014_bigger_datasets/v2/mc2'
DATASET = 'cifar100'
METHODS = ('moderate', 'ccs', 'el2n')
SEEDS = (1, 2, 3)
REFERENCE_METHOD, REFERENCE_SEED = 'ccs', 1
LABELS = {'moderate': 'Moderate', 'el2n': 'EL2N', 'ccs': 'CCS'}


def spec(method: str) -> dict:
    """The Experiment 014 version 2 Monte Carlo 2 spec with only the simulation-set method changed."""
    base = exp014.spec(DATASET, 'mc2')
    if base['simulation_set'] != REFERENCE_METHOD:
        raise ValueError('the reference run no longer uses CCS')
    percent = exp014.DATASETS[DATASET]['simulation_percent']
    return {**base, 'simulation_set': method, 'folder': f'{method}/{DATASET}',
            'phase_name': f'exp016_{method}_{DATASET}', 'label': f'016_simulation_set_{method}_{DATASET}',
            'name': f'Experiment 016 ({LABELS[method]}, {DATASET})', 'id_prefix': f'exp016_{method}_{DATASET}',
            'note': f'Experiment 016: Monte Carlo 2 growth on {DATASET} with the {LABELS[method]} simulation set '
                    f'({percent:g}% of the training set); everything else as in Experiment 014 version 2.'}


def is_reference(method: str, seed: int) -> bool:
    return (method, seed) == (REFERENCE_METHOD, REFERENCE_SEED)


def folder(output: Path, method: str, seed: int) -> Path:
    if is_reference(method, seed):
        return REFERENCE / DATASET / f'seed_{seed}'
    return output / method / DATASET / f'seed_{seed}'


def units(seeds, methods) -> list:
    return [(seed, method) for seed in seeds for method in methods]


def run_result(path: Path) -> dict | None:
    """The numbers of one finished training, or None while it has not finished."""
    if not (path / 'run.json').is_file():
        return None
    run = json.loads((path / 'run.json').read_text(encoding='utf-8'))
    result = {key: run.get(key) for key in (
        'final_train_accuracy', 'final_validation_accuracy', 'best_validation_accuracy', 'final_test_accuracy',
        'best_test_accuracy', 'simulation_train_size_actual', 'simulation_val_size_actual')}
    epochs_file = path / 'board/metrics/training.json'
    epochs = json.loads(epochs_file.read_text(encoding='utf-8')).get('epochs', []) if epochs_file.is_file() else []
    result['final_parameters'] = epochs[-1].get('paramCount') if epochs else None
    return result


def summary(output: Path, seeds, methods, progress: dict) -> dict:
    rows = [{'method': method, 'seed': seed,
             'source': 'Experiment 014 version 2' if is_reference(method, seed) else 'Experiment 016',
             **(run_result(folder(output, method, seed)) or {})} for seed, method in units(seeds, methods)]
    test = {(row['method'], row['seed']): row.get('final_test_accuracy') for row in rows}
    for row in rows:
        mine, ccs = row.get('final_test_accuracy'), test.get(('ccs', row['seed']))
        row['test_minus_ccs_same_seed_pp'] = None if mine is None or ccs is None else round(100 * (mine - ccs), 2)
    means = []
    for method in methods:
        done = [row for row in rows if row['method'] == method and row.get('final_test_accuracy') is not None]
        if not done:
            continue
        tests = [100 * row['final_test_accuracy'] for row in done]
        paired = [row['test_minus_ccs_same_seed_pp'] for row in done if row['test_minus_ccs_same_seed_pp'] is not None]
        parameters = [row['final_parameters'] for row in done if row.get('final_parameters')]
        means.append({'method': method, 'seeds': [row['seed'] for row in done],
                      'mean_test_pct': round(statistics.mean(tests), 2),
                      'min_test_pct': round(min(tests), 2), 'max_test_pct': round(max(tests), 2),
                      'std_test_pct': round(statistics.stdev(tests), 2) if len(tests) > 1 else None,
                      'mean_parameters': round(statistics.mean(parameters)) if parameters else None,
                      'mean_test_minus_ccs_same_seed_pp': round(statistics.mean(paired), 2) if paired else None,
                      'paired_seeds': len(paired)})
    return {'status': progress['status'], 'done': progress['done'], 'total': progress['total'],
            'updated_at': progress.get('updated_at'), 'dataset': DATASET, 'seeds': list(seeds),
            'same_source_as_ccs_run': progress.get('same_source_as_ccs_run'), 'means': means, 'runs': rows}


def same_source_as_reference() -> bool | None:
    """True when growingnn/ and experiments/*.py are unchanged since the CCS reference run started."""
    manifest = REFERENCE / DATASET / 'manifest.json'
    if not manifest.is_file():
        return None
    return json.loads(manifest.read_text(encoding='utf-8')).get('source_sha256') == exp013.source_fingerprint()


def run(seeds=SEEDS, methods=METHODS, output: Path = OUTPUT) -> dict:
    started = time.time()
    plan = units(seeds, methods)
    progress = {'status': 'running', 'done': 0, 'total': len(plan), 'finished': [], 'failed': [], 'skipped': [],
                'started_at': datetime.now().isoformat(timespec='seconds'),
                'same_source_as_ccs_run': same_source_as_reference()}
    if progress['same_source_as_ccs_run'] is False:
        print('WARNING: the code changed since the CCS reference run; the comparison mixes code versions', flush=True)

    def publish(**changes):
        progress.update(changes, updated_at=datetime.now().isoformat(timespec='seconds'),
                        elapsed_seconds=round(time.time() - started))
        exp013.write_json(output / 'progress.json', progress)
        exp013.write_json(output / 'summary.json', summary(output, seeds, methods, progress))

    try:
        for seed, method in plan:
            name = f'{method}/{DATASET}/seed_{seed}'
            if run_result(folder(output, method, seed)) is not None:
                publish(done=progress['done'] + 1, skipped=[*progress['skipped'], name])
                print(f'SKIP {name}: already finished', flush=True)
                continue
            if is_reference(method, seed):
                publish(failed=[*progress['failed'], name])
                print(f'MISSING {name}: the Experiment 014 version 2 run is not finished', flush=True)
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
                result = run_result(folder(output, method, seed)) or {}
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
    parser.add_argument('--methods', choices=METHODS, nargs='+', default=list(METHODS))
    args = parser.parse_args()
    run(args.seeds, args.methods)


if __name__ == '__main__':
    main()
