"""Charts and data snapshot of Experiment 014 version 2: Monte Carlo 2 against random growth (seed 1)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import FuncFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / 'experiments/output/train_cifar10/runs/exp014_bigger_datasets'
OUTPUT = ROOT / 'documentation/website/app/public/assets/experiments'
DATA = ROOT / 'documentation/website/data/experiments/experiment-014-v2-random-control.json'
DATASETS = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100', 'tiny_imagenet': 'Tiny ImageNet'}
ARMS = {'mc2': ('Monte Carlo 2', '#2a78d6'), 'random': ('Random growth', '#8a8986')}
GENERATIONS = 10


def action_name(name, target):
    """Short name of an action saved in history.pt (its class name and target)."""
    if name == 'WidenConv':
        return f'widen {target}'
    names = {'AddSeqConvLayer': 'seq. conv', 'AddResConvLayer': 'res. conv', 'AddSeqLinearLayer': 'seq. linear',
             'AddNeurons': 'add neurons', 'ResidualBlockAction': 'duplicate block', 'AddNormalization': 'BatchNorm'}
    return names.get(name, name)


def load(arm, dataset, version='v2'):
    folder = RUNS / version / (arm if version == 'v2' else '') / dataset / 'seed_1'
    manifest = json.loads((folder.parent / 'manifest.json').read_text(encoding='utf-8'))
    epochs = json.loads((folder / 'board/metrics/training.json').read_text(encoding='utf-8'))['epochs']
    run = json.loads((folder / 'run.json').read_text(encoding='utf-8'))
    saved = torch.load(folder / 'history.pt', weights_only=False)
    test = [100 * t for t in saved['test_acc']]
    actions = [action_name(name, target) for name, target in zip(saved['action_name'], saved['action_to'])]
    return {'arm': arm, 'dataset': dataset, 'folder': str(folder.relative_to(ROOT)).replace('\\', '/'),
            'epochs_per_generation': manifest['epochs_per_generation'],
            'test_pct': round(100 * run['final_test_accuracy'], 1),
            'train_pct': round(100 * run['final_train_accuracy'], 1),
            'validation_pct': round(100 * run['final_validation_accuracy'], 1),
            'parameters': epochs[-1]['paramCount'], 'test_per_generation': [round(t, 1) for t in test],
            'actions': actions, 'x': [e['globalEpoch'] + 1 for e in epochs],
            'train': [100 * e['trainAcc'] for e in epochs], 'val': [100 * e['valAcc'] for e in epochs],
            'params': [e['paramCount'] / 1000 for e in epochs]}


def mark_generations(axes, length, top_axis):
    total = length * GENERATIONS
    for axis in axes:
        axis.set_xlim(0, total)
        axis.xaxis.set_major_locator(MultipleLocator(2 * length))
        axis.xaxis.set_minor_locator(MultipleLocator(length))
        axis.grid(False, axis='x')
        axis.grid(True, axis='y', alpha=.25)
        for boundary in range(length, total, length):
            axis.axvline(boundary + .5, color='#cccccc', lw=.8, zorder=0)
    top = top_axis.secondary_xaxis('top')
    top.set_xticks([length * (g + .5) for g in range(GENERATIONS)], [str(g) for g in range(GENERATIONS)])
    top.tick_params(length=0, labelsize=7)
    top.set_xlabel('Generation', fontsize=8)


def save(figure, name):
    figure.savefig(OUTPUT / f'014-v2-{name}.png', dpi=160)
    plt.close(figure)


def history(runs):
    figure, axes = plt.subplots(2, 3, figsize=(15, 7.5), sharex='col', layout='constrained', height_ratios=(2, 1))
    for column, (dataset, name) in enumerate(DATASETS.items()):
        top, bottom = axes[0, column], axes[1, column]
        for arm, (label, color) in ARMS.items():
            run = runs[arm, dataset]
            top.plot(run['x'], run['train'], color=color, lw=2.2, label=f'{label} training')
            top.plot(run['x'], run['val'], color=color, lw=1.3, ls=':', zorder=4, label=f'{label} validation')
            length = run['epochs_per_generation']
            top.plot([length * (g + 1) for g in range(len(run['test_per_generation']))], run['test_per_generation'],
                     'o', color=color, ms=4, mec='white', zorder=5)
            bottom.plot(run['x'], run['params'], color=color, lw=2)
            bottom.annotate(f"{run['params'][-1]:,.0f}k", (run['x'][-1], run['params'][-1]),
                            xytext=(-2, 4 if arm == 'mc2' else -11), textcoords='offset points', ha='right', fontsize=8)
        mark_generations([top, bottom], runs['mc2', dataset]['epochs_per_generation'], top)
        top.set_title(name, loc='left', fontsize=10)
        top.set_ylim(0, 100)
        bottom.set_yscale('log')
        bottom.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}k'))
        bottom.set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].set_ylabel('Parameters (thousands, log)')
    axes[0, 0].legend(fontsize=8, frameon=False, loc='upper left')
    save(figure, 'history')


def results(runs):
    figure, (bars, lines) = plt.subplots(1, 2, figsize=(13, 4.8), layout='constrained', width_ratios=(1, 1.3))
    width = .36
    for i, dataset in enumerate(DATASETS):
        for j, (arm, (label, color)) in enumerate(ARMS.items()):
            run = runs[arm, dataset]
            x = i + (j - .5) * (width + .03)
            bars.bar(x, run['test_pct'], width, color=color, label=label if i == 0 else None)
            bars.text(x, run['test_pct'] + 1, f"{run['test_pct']:.1f}%\n{run['parameters'] / 1000:.0f}k",
                      ha='center', fontsize=8)
        gap = runs['mc2', dataset]['test_pct'] - runs['random', dataset]['test_pct']
        bars.text(i, -11, f'{gap:+.1f} pp', ha='center', fontsize=9, fontweight='bold')
    bars.set_xticks(range(3), list(DATASETS.values()))
    bars.set_ylim(0, 100)
    bars.set_ylabel('Final test accuracy (%)')
    bars.legend(frameon=False, loc='upper right')
    bars.grid(True, axis='y', alpha=.25)
    bars.set_axisbelow(True)
    styles = {'cifar10': '-', 'cifar100': '--', 'tiny_imagenet': '-.'}
    for dataset, name in DATASETS.items():
        for arm, (label, color) in ARMS.items():
            values = runs[arm, dataset]['test_per_generation']
            lines.plot(range(len(values)), values, styles[dataset], color=color, lw=2 if arm == 'mc2' else 1.6,
                       marker='o', ms=3.5)
            lines.annotate(f'{name}', (len(values) - 1, values[-1]), xytext=(4, 0), textcoords='offset points',
                           va='center', fontsize=7.5, color=color)
    lines.set_xticks(range(GENERATIONS))
    lines.set_xlim(-.3, GENERATIONS + 1.2)
    lines.set_xlabel('Generation (test after its last epoch)')
    lines.set_ylabel('Test accuracy (%)')
    lines.grid(True, alpha=.25)
    save(figure, 'results')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    runs = {(arm, dataset): load(arm, dataset) for arm in ARMS for dataset in DATASETS}
    history(runs)
    results(runs)
    keep = ('arm', 'dataset', 'folder', 'epochs_per_generation', 'test_pct', 'train_pct', 'validation_pct',
            'parameters', 'test_per_generation', 'actions')
    DATA.write_text(json.dumps({'runs': [{k: r[k] for k in keep} for r in runs.values()]}, indent=2), encoding='utf-8')
    for r in runs.values():
        print(r['arm'], r['dataset'], r['test_pct'], r['train_pct'], r['validation_pct'], r['parameters'],
              r['test_per_generation'], r['actions'])


if __name__ == '__main__':
    main()
