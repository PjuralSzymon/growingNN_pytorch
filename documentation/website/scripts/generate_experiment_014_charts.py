"""Charts of Experiment 014 (Monte Carlo 2 on CIFAR-10, CIFAR-100 and Tiny ImageNet), read from the run boards."""

import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / 'experiments/output/train_cifar10/runs/exp014_bigger_datasets'
OUTPUT = ROOT / 'documentation/website/app/public/assets/experiments'
DATASETS = {'cifar10': 'CIFAR-10', 'cifar100': 'CIFAR-100', 'tiny_imagenet': 'Tiny ImageNet'}
GENERATIONS = 10
ACTIONS = [('Add Seq Conv', 'Seq. conv'), ('Add Res Conv', 'Res. conv'), ('Add Seq Linear', 'Seq. linear'),
           ('Add Neurons', 'Add neurons'), ('Residual Block', 'Duplicate block')]


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


class Run:
    def __init__(self, dataset, version='v1'):
        folder = RUNS / version / dataset / 'seed_1'
        self.board = folder / 'board'
        self.name = DATASETS[dataset]
        self.epochs_per_generation = load(RUNS / version / dataset / 'manifest.json')['epochs_per_generation']
        self.epochs = load(self.board / 'metrics/training.json')['epochs']
        history_path = folder / 'history.pt'
        self.test = torch.load(history_path, weights_only=False)['test_acc'] if history_path.is_file() else []
        self.ends = {r['generation']: r for r in self.epochs
                     if r['epochInGeneration'] == self.epochs_per_generation - 1}
        self.searches = {}
        for generation in range(GENERATIONS):
            path = self.board / f'simulations/simulation_gen_{generation}.json'
            if path.is_file():
                self.searches[generation] = load(path)


def action_name(text):
    if 'Widen Conv' in text:
        return f"Widen to {text.split(',')[1].strip()} ch"
    for key, name in ACTIONS:
        if key in text:
            return name
    raise ValueError(text)


def mark_generations(axes, length):
    total = length * GENERATIONS
    for axis in axes:
        axis.set_xlim(0, total)
        axis.xaxis.set_major_locator(MultipleLocator(length))
        axis.grid(False, axis='x')
        axis.grid(True, axis='y', alpha=.25)
        for boundary in range(length, total, length):
            axis.axvline(boundary + .5, color='#cccccc', lw=.8, zorder=0)
    top = axes[0].secondary_xaxis('top')
    top.set_xticks([length * (g + .5) for g in range(GENERATIONS)], [str(g) for g in range(GENERATIONS)])
    top.tick_params(length=0, labelsize=7)
    top.set_xlabel('Generation')


def save(figure, name):
    figure.savefig(OUTPUT / f'014-{name}.png', dpi=160)
    plt.close(figure)


def history(dataset, run):
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout='constrained',
                                         height_ratios=(2, 1))
    x = [r['globalEpoch'] + 1 for r in run.epochs]
    length = run.epochs_per_generation
    top.plot(x, [100 * r['trainAcc'] for r in run.epochs], label='Training')
    top.plot(x, [100 * r['valAcc'] for r in run.epochs], label='Validation')
    top.plot([length * (g + 1) for g in range(len(run.test))], [100 * t for t in run.test], 'ko', ms=5,
             label='Test, after each generation', clip_on=False)
    top.set_ylabel('Accuracy (%)')
    top.legend(loc='lower right')
    top.set_title(f'{run.name}: accuracy and parameters')
    bottom.step(x, [r['paramCount'] / 1000 for r in run.epochs], where='post', color='C2')
    bottom.set_ylim(bottom=0)
    bottom.set_ylabel('Parameters (thousands)')
    bottom.set_xlabel('Epoch')
    mark_generations((top, bottom), length)
    save(figure, f'history-{dataset}')


def actions(runs):
    figure, axes = plt.subplots(3, 1, figsize=(12, 11), layout='constrained')
    for axis, run in zip(axes, runs.values()):
        width, labels = .38, []
        for g, search_data in run.searches.items():
            before, after = run.ends[g], run.ends[g + 1]
            changes = [100 * (after[key] - before[key]) for key in ('trainAcc', 'valAcc')]
            for i, (value, color) in enumerate(zip(changes, ('C0', 'C1'))):
                bar = axis.bar(g + (i - .5) * width, value, width, color=color,
                               label=('Training', 'Validation')[i] if g == 0 else None)
                axis.bar_label(bar, fmt='%+.1f', fontsize=7)
            added = (after['paramCount'] - before['paramCount']) / 1000
            name = action_name(search_data['actionChosen'])
            labels.append(f'after gen {g}\n{name}\n+{added:.1f}k')
            print(run.name, g, name, f'{added:.3f}k', [round(c, 1) for c in changes])
        axis.set_xticks(range(len(labels)), labels, fontsize=8)
        axis.set_ylabel('Change (pp)')
        axis.set_title(run.name)
        axis.margins(y=.15)
        axis.axhline(0, color='black', lw=.8)
        axis.grid(alpha=.25, axis='y')
        axis.legend(fontsize=8)
    save(figure, 'actions')


def search(runs):
    figure, axes = plt.subplots(2, 2, figsize=(11, 8), layout='constrained')
    axes = axes.flatten()
    total = close = 0
    for run, marker in zip(runs.values(), 'os^'):
        margin, candidates, once, measurements = [], [], [], []
        for data in run.searches.values():
            scores = sorted((c.get('selectionScore') or c['score'] for c in data['candidates']), reverse=True)
            margin.append(100 * (scores[0] - scores[1]))
            candidates.append(len(scores))
            once.append(100 * sum(c['visits'] == 1 for c in data['candidates']) / len(scores))
            measurements.append(sum(c['visits'] for c in data['candidates']) / len(scores))
        total, close = total + len(margin), close + sum(m < 1 for m in margin)
        print(run.name, 'margins', [round(m, 2) for m in margin], 'candidates', candidates,
              'once %', [round(o) for o in once], 'measurements', [round(m, 2) for m in measurements],
              'minutes', [round(s['durationSec'] / 60) for s in run.searches.values()])
        for axis, values in zip(axes, (margin, candidates, once, measurements)):
            axis.plot(list(run.searches), values, marker=marker, label=run.name)
    print('close', close, 'of', total)
    axes[0].axhline(1, color='black', ls='--', lw=1)
    axes[3].axhline(1, color='black', ls='--', lw=1)
    for axis, label in zip(axes, ('Lead of the best over the second\n(pp of validation accuracy)',
                                  'Candidates in the search', 'Candidates measured only once (%)',
                                  'Mean measurements per candidate')):
        axis.set_ylabel(label)
        axis.set_xlabel('Search after generation')
        axis.set_xticks(range(GENERATIONS - 1))
        axis.set_ylim(bottom=0)
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    save(figure, 'search')


def two_attempts(finished):
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout='constrained', height_ratios=(2, 1))
    for run, label in ((finished, 'Finished run'),
                       (Run('tiny_imagenet', 'v1_crashed'), 'Interrupted run (stopped by a blue screen)')):
        x = [r['globalEpoch'] + 1 for r in run.epochs]
        axes[0].plot(x, [100 * r['valAcc'] for r in run.epochs], label=label)
        axes[1].step(x, [r['paramCount'] / 1000 for r in run.epochs], where='post')
    axes[0].set_ylabel('Validation accuracy (%)')
    axes[0].set_title('Tiny ImageNet, seed 1: two attempts with the same settings')
    axes[0].legend()
    axes[1].set_ylim(bottom=0)
    axes[1].set_ylabel('Parameters (thousands)')
    axes[1].set_xlabel('Epoch')
    mark_generations(axes, finished.epochs_per_generation)
    save(figure, 'tiny-two-attempts')


def summary(runs):
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
    for run, marker in zip(runs.values(), 'os^'):
        axes[0].plot([100 * t for t in run.test], marker=marker, label=f'{run.name}: {100 * run.test[-1]:.1f}%')
        axes[1].plot([run.ends[g]['paramCount'] / 1000 for g in range(GENERATIONS)], marker=marker, label=run.name)
    for axis, label in zip(axes, ('Test accuracy (%)', 'Parameters (thousands)')):
        axis.set_ylabel(label)
        axis.set_xlabel('Generation')
        axis.set_xticks(range(GENERATIONS))
        axis.set_ylim(bottom=0)
        axis.grid(alpha=.25)
        axis.legend()
    save(figure, 'summary')


def main():
    runs = {dataset: Run(dataset) for dataset in DATASETS}
    for dataset, run in runs.items():
        history(dataset, run)
    actions(runs)
    search(runs)
    two_attempts(runs['tiny_imagenet'])
    summary(runs)


if __name__ == '__main__':
    main()
