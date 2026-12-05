"""Experiment 014: Monte Carlo 2 growth on CIFAR-10, CIFAR-100 and Tiny ImageNet.

Everything learned in Experiments 010-013 is kept: the BatchNorm + residual-block starter at 8 channels,
Monte Carlo 2 with growth actions only (widening, convolutions with BatchNorm, the add-BatchNorm action and
the residual-block actions), 2 measurements' worth of time per candidate (60 s, 5-25 min per search) and
the score as the mean of the last 2 scoring epochs. Only the dataset-dependent settings change:

* CIFAR-10: the same settings as CIFAR-100, as the reference.
* CIFAR-100: 50,000 training images of 32x32, 100 classes. Same image count and size as CIFAR-10, so the
  Experiment 013 Phase 18 recipe that learned CIFAR-10 well is kept: 10 generations of 30 epochs, 10
  scoring epochs on the CCS 10% simulation set.
* Tiny ImageNet: 100,000 training images of 64x64, 200 classes (the 10,000 official validation images are
  the test set). The starter's first convolution has stride 2 (64x64 -> 32x32 feature maps) to keep an epoch
  affordable. The simulation set is stratified random, which avoids building the pixel-difficulty matrix of
  90,000 x 12,288 values that CCS would need.

Version 2, after the version 1 results (documentation/website/content/experiments/experiment-014-bigger-datasets.md):

* Tiny ImageNet starts with 32 channels, because version 1 stayed too small, and trains 300 epochs instead
  of 150: it has twice the images of CIFAR-100 and was still underfitting.
* Monte Carlo 2 measures its 4 best candidates again (2 new training seeds) on the whole validation set,
  because the best candidate led by less than 1 pp in 25 of 27 searches.
* Tiny ImageNet scores candidates like the CIFAR sets, 10 epochs on 10% of the data: version 1 used 5 epochs
  on about 22 images per class.
* A search may take 45 minutes instead of 25, because late CIFAR candidates were measured only once.
* The last action is applied after generation 7, not 8: the learning rate is almost zero after that and the
  final action was followed by at most +0.7 pp validation.
* Seeds 1 and 2, seed 1 first and the seed 2 controls last, so a run stopped early loses the least.
* A training that fails does not stop the others. An unfinished one is set aside and starts again on a rerun.
* Every dataset also gets a control run that grows by random actions from the same starter.

Run (one after another, Monte Carlo 2 then the random control for each dataset; results and the board are written live):
    python -u experiments/train_cifar10_exp014_bigger_datasets.py
"""

import argparse
import gc
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import train_cifar10_exp013_action_replay as exp013  # noqa: E402
import growingnn.core.config as project_config  # noqa: E402
from growingnn.simulation.simulation_algorithms import montecarlo_alg_2  # noqa: E402

OUTPUT = ROOT / 'experiments/output/train_cifar10/runs/exp014_bigger_datasets/v2'

ARMS = ('mc2', 'random')
SECONDS_PER_CANDIDATE, MINIMUM_SECONDS, MAXIMUM_SECONDS = 75.0, 300.0, 2700.0
SEARCHES = 8  # after generations 0-7
START_HOURS = 84.0  # no new training starts later than this; the longest one needs about 16 hours


class LimitedSearches:
    """Grow after the first ``searches`` generations only; make a new one for every run."""

    def __init__(self, search, searches=SEARCHES):
        self.search = search
        self.remaining = searches

    def get_action(self, traced, config):
        if self.remaining == 0:
            return None, 0, 0
        self.remaining -= 1
        return self.search.get_action(traced, config)


DATASETS = {
    'cifar10': {'classes': 10, 'channels': 8, 'stride': 1, 'generations': 10, 'epochs': 30, 'scoring_epochs': 10,
                'simulation_set': 'ccs', 'simulation_percent': 10.0},
    'cifar100': {'classes': 100, 'channels': 8, 'stride': 1, 'generations': 10, 'epochs': 30, 'scoring_epochs': 10,
                 'simulation_set': 'ccs', 'simulation_percent': 10.0},
    'tiny_imagenet': {'classes': 200, 'channels': 32, 'stride': 2, 'generations': 10, 'epochs': 30, 'scoring_epochs': 10,
                      'simulation_set': 'stratified', 'simulation_percent': 10.0},
}


class BiggerDatasetStarter(nn.Module):
    """The Experiment 013 starter (conv -> BatchNorm -> ReLU, then relu(x + BN(conv(x))), pool, linear) for any
    number of classes and channels; ``stride`` 2 halves the feature maps of 64x64 images."""

    def __init__(self, classes: int, stride: int = 1, channels: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.conv1_bn = nn.BatchNorm2d(channels)
        self.block_conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.block_bn = nn.BatchNorm2d(channels)
        self.linear2 = nn.Linear(channels, classes, bias=False)

    def forward(self, x):
        x = torch.relu(self.conv1_bn(self.conv1(x)))
        x = torch.relu(x + self.block_bn(self.block_conv(x)))
        x = torch.nn.functional.adaptive_avg_pool2d(x, 1)
        return self.linear2(x.flatten(1))


def spec(dataset: str, arm: str = 'mc2') -> dict:
    """The Experiment 013 Phase 18 Monte Carlo 2 spec, adapted to ``dataset``; ``arm`` 'random' replaces the search."""
    values = DATASETS[dataset]
    base = exp013.comparison_spec(montecarlo_alg_2)
    label = {'mc2': 'Monte Carlo 2', 'random': 'random'}[arm]
    note = (f"Experiment 014 version 2: {label} growth on {dataset}: {values['generations']} generations of "
            f"{values['epochs']} epochs, {values['scoring_epochs']} scoring epochs on a "
            f"{values['simulation_percent']:g}% {values['simulation_set']} simulation set, starter with "
            f"{values['channels']} channels and stride {values['stride']}.")
    result = {**base, 'dataset': dataset, 'folder': f'{arm}/{dataset}', 'phase_name': f'exp014_{arm}_{dataset}',
              'label': f'014_bigger_{arm}_{dataset}', 'name': f'Experiment 014 ({label}, {dataset})',
              'id_prefix': f'exp014_{arm}_{dataset}', 'note': note, 'generations': values['generations'],
              'epochs': values['epochs'], 'scoring_epochs': values['scoring_epochs'],
              'simulation_set': values['simulation_set'],
              'overrides': {**base.get('overrides', {}), 'simulation_set_percent': values['simulation_percent']},
              'starter': lambda: BiggerDatasetStarter(values['classes'], values['stride'], values['channels']),
              'starter_name': f"BatchNorm + residual-block starter, {values['channels']} channels, "
                              f"{values['classes']} classes, first-convolution stride {values['stride']}"}
    if arm == 'random':
        result['algorithm'] = 'random'
        result['search'] = LimitedSearches(exp013.RandomGrowth(0.0, 0.0, 0.0, None, score_last_epochs=2))
        result['search_budget'] = {'selection': 'random type, then random action of that type',
                                   'actions': base['search_budget']['actions'], 'searches': SEARCHES}
    else:
        result['search'] = LimitedSearches(exp013.LongRunMonteCarlo2(
            SECONDS_PER_CANDIDATE, MINIMUM_SECONDS, MAXIMUM_SECONDS, None, score_last_epochs=2))
        result['search_budget'] = {**base['search_budget'], 'seconds_per_candidate': SECONDS_PER_CANDIDATE,
                                   'minimum_seconds': MINIMUM_SECONDS, 'maximum_seconds': MAXIMUM_SECONDS,
                                   'searches': SEARCHES, 'finalists': project_config.MCTS_FINALISTS,
                                   'finalist_measurements': project_config.MCTS_FINALIST_MEASUREMENTS,
                                   'finalist_validation': 'whole validation set'}
    return result


def planned_units(datasets, arms, seeds):
    """(seed, dataset, arm) in order of importance: everything for the first seed, then the other seeds' searches."""
    first = [(seed, dataset, arm) for seed in seeds[:1] for dataset in datasets for arm in arms]
    others = [(seed, dataset, arm) for arm in arms for seed in seeds[1:] for dataset in datasets]
    return first + others


def set_aside_unfinished(folder):
    """Rename the folder of an interrupted training, so a rerun does not mix old and new files."""
    if folder.exists() and not (folder / 'run.json').is_file():
        folder.rename(folder.with_name(f"{folder.name}_interrupted_{datetime.now():%Y%m%d_%H%M%S}"))


def run(datasets, arms, seeds, output=OUTPUT, start_hours=START_HOURS):
    units = planned_units(datasets, arms, seeds)
    started = time.time()
    progress = {'status': 'running', 'done': 0, 'total': len(units), 'finished': [], 'failed': [], 'skipped': [],
                'started_at': datetime.now().isoformat(timespec='seconds')}

    def publish(**changes):
        progress.update(changes, updated_at=datetime.now().isoformat(timespec='seconds'),
                        elapsed_seconds=round(time.time() - started))
        exp013.write_json(output / 'progress.json', progress)

    try:
        for seed, dataset, arm in units:
            name = f'{arm}/{dataset}/seed_{seed}'
            if time.time() - started > 3600 * start_hours:
                publish(skipped=[*progress['skipped'], name])
                print(f'SKIP {name}: more than {start_hours:g} hours passed', flush=True)
                continue
            publish(current=name)
            set_aside_unfinished(output / name)
            try:
                exp013.run_full_growth(output, [seed], spec=spec(dataset, arm))
            except Exception:
                traceback.print_exc()
                publish(failed=[*progress['failed'], name])
                print(f'FAILED {name}', flush=True)
            else:
                publish(done=progress['done'] + 1, finished=[*progress['finished'], name])
                print(f'DONE {name}', flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    except BaseException:
        publish(status='stopped')
        raise
    publish(status='failed' if progress['failed'] else 'partial' if progress['skipped'] else 'complete', current=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--datasets', choices=list(DATASETS), nargs='+', default=list(DATASETS))
    parser.add_argument('--arms', choices=ARMS, nargs='+', default=list(ARMS))
    parser.add_argument('--seeds', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--start-hours', type=float, default=START_HOURS)
    args = parser.parse_args()
    run(args.datasets, args.arms, args.seeds, start_hours=args.start_hours)


if __name__ == '__main__':
    main()
