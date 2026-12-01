"""Experiment 016: simulation-set selectors (Experiment 011) again, in the Experiment 014 version 2 setup on CIFAR-100.

Experiment 011 compared ways to choose the simulation set on CIFAR-10 and MNIST, with a 296-parameter starter
and the old search. On CIFAR-10 Moderate was best (58.4%), then EL2N (55.6%), then CCS (53.8%); CCS was kept
because it won the mean over both datasets, mostly on MNIST. Every run since uses CCS.

This experiment runs Moderate and EL2N on CIFAR-100 with everything else exactly as in the Experiment 014
version 2 Monte Carlo 2 run (seed 1): the BatchNorm + residual-block starter at 8 channels, 10 generations of 30
epochs, 8 searches of 75 s per candidate, 10 scoring epochs on 10% of the training set (4,500 of 45,000). The
CCS arm is that existing run (experiments/output/train_cifar10/runs/exp014_bigger_datasets/v2/mc2/cifar100/seed_1,
47.9% test); it is read, not trained again.

Moderate runs first (the Experiment 011 CIFAR-10 winner), then EL2N. A training that fails does not stop the
other; an unfinished one is set aside and starts again on a rerun. progress.json and summary.json are rewritten
after every finished run; the board of the running training is written live.

Run (about 13 hours, two trainings one after another):
    python -u experiments/queued/train_cifar100_exp016_simulation_set_methods.py
"""

import argparse
import gc
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments import train_cifar10_exp014_bigger_datasets as exp014  # noqa: E402
from growingnn.simulation.simulation_sets.el2n import El2nSimulationSet  # noqa: E402

exp013 = exp014.exp013
exp013.GRID_SIMULATION_SETS.setdefault('el2n', El2nSimulationSet)

OUTPUT = ROOT / 'experiments/output/train_cifar10/runs/exp016_simulation_set_methods/v1'
REFERENCE = ROOT / 'experiments/output/train_cifar10/runs/exp014_bigger_datasets/v2/mc2'
DATASET = 'cifar100'
METHODS = ('moderate', 'el2n')
REFERENCE_METHOD = 'ccs'
LABELS = {'moderate': 'Moderate', 'el2n': 'EL2N', 'ccs': 'CCS'}


def spec(method: str, dataset: str = DATASET) -> dict:
    """The Experiment 014 version 2 Monte Carlo 2 spec with only the simulation-set selector changed."""
    base = exp014.spec(dataset, 'mc2')
    if base['simulation_set'] != REFERENCE_METHOD:
        raise ValueError('the reference run no longer uses CCS')
    values = exp014.DATASETS[dataset]
    note = (f"Experiment 016: Monte Carlo 2 growth on {dataset} with the {LABELS[method]} simulation set "
            f"({values['simulation_percent']:g}% of the training set); everything else as in Experiment 014 "
            f"version 2.")
    return {**base, 'simulation_set': method, 'folder': f'{method}/{dataset}',
            'phase_name': f'exp016_{method}_{dataset}', 'label': f'016_simulation_set_{method}_{dataset}',
            'name': f'Experiment 016 ({LABELS[method]}, {dataset})', 'id_prefix': f'exp016_{method}_{dataset}',
            'note': note}


def run_result(folder: Path) -> dict | None:
    """The numbers of one finished training, or None while it has not finished."""
    path = folder / 'run.json'
    if not path.is_file():
        return None
    run = json.loads(path.read_text(encoding='utf-8'))
    result = {key: run.get(key) for key in (
        'final_train_accuracy', 'final_validation_accuracy', 'best_validation_accuracy', 'final_test_accuracy',
        'best_test_accuracy', 'simulation_train_size_actual', 'simulation_val_size_actual')}
    epochs_file = folder / 'board/metrics/training.json'
    epochs = json.loads(epochs_file.read_text(encoding='utf-8')).get('epochs', []) if epochs_file.is_file() else []
    result['final_parameters'] = epochs[-1].get('paramCount') if epochs else None
    return result


def summary(output: Path, seed: int, progress: dict) -> dict:
    rows = [{'method': REFERENCE_METHOD, 'source': 'Experiment 014 version 2',
             **(run_result(REFERENCE / DATASET / f'seed_{seed}') or {})}]
    rows += [{'method': method, 'source': 'Experiment 016',
              **(run_result(output / method / DATASET / f'seed_{seed}') or {})} for method in METHODS]
    reference = rows[0].get('final_test_accuracy')
    for row in rows:
        test = row.get('final_test_accuracy')
        row['test_minus_ccs_pp'] = None if test is None or reference is None else round(100 * (test - reference), 2)
    return {'status': progress['status'], 'done': progress['done'], 'total': progress['total'],
            'updated_at': progress.get('updated_at'), 'dataset': DATASET, 'seed': seed,
            'same_source_as_ccs_run': progress.get('same_source_as_ccs_run'), 'methods': rows}


def same_source_as_reference() -> bool | None:
    """True when growingnn/ and experiments/*.py are unchanged since the CCS reference run started."""
    manifest = REFERENCE / DATASET / 'manifest.json'
    if not manifest.is_file():
        return None
    return json.loads(manifest.read_text(encoding='utf-8')).get('source_sha256') == exp013.source_fingerprint()


def run(seed: int = 1, output: Path = OUTPUT, methods=METHODS) -> dict:
    started = time.time()
    progress = {'status': 'running', 'done': 0, 'total': len(methods), 'finished': [], 'failed': [],
                'started_at': datetime.now().isoformat(timespec='seconds'),
                'same_source_as_ccs_run': same_source_as_reference()}
    if progress['same_source_as_ccs_run'] is False:
        print('WARNING: the code changed since the CCS reference run; the comparison mixes code versions',
              flush=True)

    def publish(**changes):
        progress.update(changes, updated_at=datetime.now().isoformat(timespec='seconds'),
                        elapsed_seconds=round(time.time() - started))
        exp013.write_json(output / 'progress.json', progress)
        exp013.write_json(output / 'summary.json', summary(output, seed, progress))

    try:
        for method in methods:
            name = f'{method}/{DATASET}/seed_{seed}'
            publish(current=name)
            exp014.set_aside_unfinished(output / name)
            print(f'START {name}', flush=True)
            try:
                exp013.run_full_growth(output, [seed], spec=spec(method))
            except Exception:
                traceback.print_exc()
                publish(failed=[*progress['failed'], name])
                print(f'FAILED {name}', flush=True)
            else:
                publish(done=progress['done'] + 1, finished=[*progress['finished'], name])
                result = run_result(output / name) or {}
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
    parser.add_argument('--methods', choices=METHODS, nargs='+', default=list(METHODS))
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    run(args.seed, methods=args.methods)


if __name__ == '__main__':
    main()
