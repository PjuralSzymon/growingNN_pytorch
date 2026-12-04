"""Charts and data snapshot of Experiment 016 (simulation-set method on CIFAR-100, 3 seeds), read from the run boards."""

import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / 'experiments/output/train_cifar10/runs'
OUTPUT = ROOT / 'documentation/website/app/public/assets/experiments'
DATA = ROOT / 'documentation/website/data/experiments/experiment-016-simulation-set-methods.json'
METHODS = {'moderate': ('Moderate', '#eb6834'), 'ccs': ('CCS', '#2a78d6'), 'el2n': ('EL2N', '#1baf7a')}
SEEDS = (1, 2, 3)
EPOCHS_PER_GENERATION, GENERATIONS = 30, 10
SEED_ALPHA = {1: .45, 2: .7, 3: 1.0}


def pct(value):
    """One decimal, rounded half up (0.5095 -> 51.0)."""
    return float(Decimal(str(round(100 * value, 2))).quantize(Decimal('0.1'), ROUND_HALF_UP))


def folder(method, seed):
    if seed == 1:
        if method == 'ccs':
            return RUNS / 'exp014_bigger_datasets/v2/mc2/cifar100/seed_1'
        return RUNS / f'exp016_simulation_set_methods/v1/{method}/cifar100/seed_1'
    return RUNS / f'exp016_simulation_set_methods/v2/{method}/cifar100/seed_{seed}'


def action_name(text):
    widen = re.search(r"Widen Conv Action: \['\w+', (\d+)", text)
    if widen:
        return f'Widen to {widen.group(1)}'
    for key, name in (('Add Seq Conv', 'Seq. conv'), ('Add Res Conv', 'Res. conv'), ('Add Seq Linear', 'Seq. linear'),
                      ('Residual Block', 'Duplicate block'), ('Normalization', 'BatchNorm')):
        if key in text:
            return name
    raise ValueError(text)


def load(method, seed):
    path = folder(method, seed)
    epochs = json.loads((path / 'board/metrics/training.json').read_text(encoding='utf-8'))['epochs']
    run = json.loads((path / 'run.json').read_text(encoding='utf-8'))
    actions = []
    for generation in range(GENERATIONS):
        search = path / f'board/simulations/simulation_gen_{generation}.json'
        if search.is_file():
            actions.append(action_name(json.loads(search.read_text(encoding='utf-8'))['actionChosen']))
    widest = [int(a.split()[-1]) for a in actions if a.startswith('Widen')]
    first_64 = next((g for g, a in enumerate(actions) if a.startswith('Widen') and int(a.split()[-1]) >= 64), None)
    return {'method': method, 'seed': seed, 'folder': str(path.relative_to(ROOT)).replace('\\', '/'),
            'test_pct': pct(run['final_test_accuracy']), 'train_pct': pct(run['final_train_accuracy']),
            'validation_pct': pct(run['final_validation_accuracy']), 'parameters': epochs[-1]['paramCount'],
            'actions': actions, 'widest_channels': max(widest, default=8), 'first_widen_to_64_after_generation': first_64,
            'x': [e['globalEpoch'] + 1 for e in epochs], 'train': [100 * e['trainAcc'] for e in epochs],
            'val': [100 * e['valAcc'] for e in epochs], 'params': [e['paramCount'] / 1000 for e in epochs]}


def mark_generations(axes):
    total = EPOCHS_PER_GENERATION * GENERATIONS
    for axis in axes:
        axis.set_xlim(0, total)
        axis.xaxis.set_major_locator(MultipleLocator(EPOCHS_PER_GENERATION))
        axis.grid(False, axis='x')
        axis.grid(True, axis='y', alpha=.25)
        for boundary in range(EPOCHS_PER_GENERATION, total, EPOCHS_PER_GENERATION):
            axis.axvline(boundary + .5, color='#cccccc', lw=.8, zorder=0)
    top = axes[0].secondary_xaxis('top')
    top.set_xticks([EPOCHS_PER_GENERATION * (g + .5) for g in range(GENERATIONS)], [str(g) for g in range(GENERATIONS)])
    top.tick_params(length=0, labelsize=7)
    top.set_xlabel('Generation')


def save(figure, name):
    figure.savefig(OUTPUT / f'016-{name}.png', dpi=160)
    plt.close(figure)


def history(seed, runs):
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout='constrained', height_ratios=(2, 1))
    for method, (label, color) in METHODS.items():
        run = runs[method, seed]
        top.plot(run['x'], run['train'], color=color, lw=2.2, label=f"{label} training")
        top.plot(run['x'], run['val'], color=color, lw=1.3, ls=':', zorder=4, label=f"{label} validation")
        bottom.plot(run['x'], run['params'], color=color, lw=2, label=label)
        bottom.annotate(f"{run['params'][-1]:,.0f}k", (run['x'][-1], run['params'][-1]), xytext=(-2, -11 if method == 'el2n' else 4),
                        textcoords='offset points', ha='right', fontsize=8)
    mark_generations([top, bottom])
    top.set_ylim(0, 85)
    top.set_ylabel('Accuracy (%)')
    top.legend(ncol=3, fontsize=8, frameon=False, loc='upper left')
    bottom.set_yscale('log')
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}k'))
    bottom.set_ylabel('Parameters (thousands, log)')
    bottom.set_xlabel('Epoch')
    save(figure, f'history-seed{seed}')


def history_all_seeds(runs):
    """Mean of the three seeds per method, with the band between the lowest and highest seed."""
    figure, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, layout='constrained')
    for axis, key, title in zip(axes, ('train', 'val'), ('Training accuracy', 'Validation accuracy')):
        for method, (label, color) in METHODS.items():
            curves = [runs[method, seed][key] for seed in SEEDS]
            x = runs[method, 1]['x']
            mean = [sum(values) / len(values) for values in zip(*curves)]
            axis.fill_between(x, [min(v) for v in zip(*curves)], [max(v) for v in zip(*curves)], color=color,
                              alpha=.15, lw=0)
            axis.plot(x, mean, color=color, lw=2.2 if key == 'train' else 1.6, ls='-' if key == 'train' else ':',
                      label=f'{label} (mean of 3 seeds, final {mean[-1]:.1f}%)')
        axis.set_ylim(0, 85)
        axis.set_ylabel(f'{title} (%)')
        axis.legend(fontsize=8, frameon=False, loc='upper left')
    mark_generations(list(axes))
    axes[1].set_xlabel('Epoch')
    save(figure, 'history-all-seeds')


def results(runs, means):
    figure, (acc, size) = plt.subplots(1, 2, figsize=(12, 5.2), width_ratios=(1.6, 1), layout='constrained')
    width = .2
    for i, (method, (label, color)) in enumerate(METHODS.items()):
        for j, seed in enumerate(SEEDS):
            run = runs[method, seed]
            x = i + (j - 1.5) * (width + .02)
            acc.bar(x, run['test_pct'], width, color=color, alpha=SEED_ALPHA[seed], edgecolor='white')
            acc.text(x, run['test_pct'] + .8, f"{run['test_pct']:.1f}", ha='center', fontsize=7.5)
            acc.text(x, 2, f'S{seed}', ha='center', fontsize=7.5, color='white', fontweight='bold')
            xs = i + (j - 1) * (width + .02)
            size.bar(xs, run['parameters'] / 1000, width, color=color, alpha=SEED_ALPHA[seed], edgecolor='white')
            size.text(xs, run['parameters'] / 1000 + 12, f"{run['parameters'] / 1000:.0f}k", ha='center', fontsize=7)
        mean = means[method]
        xm = i + 1.5 * (width + .02)
        acc.bar(xm, mean['mean_test_pct'], width, color=color, hatch='///', edgecolor='white')
        acc.errorbar(xm, mean['mean_test_pct'], yerr=mean['std_test_pct'], color='black', capsize=4, lw=1.2)
        acc.text(xm, mean['mean_test_pct'] + mean['std_test_pct'] + .8,
                 f"{mean['mean_test_pct']:.1f}\n±{mean['std_test_pct']:.1f}", ha='center', fontsize=7.5, fontweight='bold')
    for axis in (acc, size):
        axis.set_xticks(range(3), [label for label, _ in METHODS.values()])
        axis.grid(True, axis='y', alpha=.25)
        axis.set_axisbelow(True)
    acc.set_ylim(0, 70)
    acc.set_ylabel('Final test accuracy (%)')
    size.set_ylim(0, 1000)
    size.set_ylabel('Final parameters (thousands)')
    save(figure, 'results')


def widening(runs):
    figure, axis = plt.subplots(figsize=(8, 4.6), layout='constrained')
    for method, (label, color) in METHODS.items():
        for seed in SEEDS:
            run = runs[method, seed]
            generation = run['first_widen_to_64_after_generation']
            x = 8.5 if generation is None else generation
            axis.scatter(x, run['test_pct'], s=60 + run['parameters'] / 5000, color=color, edgecolor='white', lw=1.5,
                         zorder=3, label=label if seed == 1 else None)
            axis.annotate(f'S{seed}', (x, run['test_pct']), xytext=(7, -3), textcoords='offset points', fontsize=8)
    axis.set_xticks([0, 1, 2, 3, 4, 5, 6, 7, 8.5], [str(g) for g in range(8)] + ['never\n(≤ 32 ch)'])
    axis.set_xlabel('First widening to 64 channels, after generation')
    axis.set_ylabel('Final test accuracy (%)')
    axis.grid(True, alpha=.25)
    axis.legend(frameon=False)
    save(figure, 'widening')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    runs = {(m, s): load(m, s) for m in METHODS for s in SEEDS}
    summary = json.loads((RUNS / 'exp016_simulation_set_methods/v2/summary.json').read_text(encoding='utf-8'))
    means = {m['method']: m for m in summary['means']}
    for seed in SEEDS:
        history(seed, runs)
    history_all_seeds(runs)
    results(runs, means)
    widening(runs)
    keep = ('method', 'seed', 'folder', 'test_pct', 'train_pct', 'validation_pct', 'parameters', 'actions',
            'widest_channels', 'first_widen_to_64_after_generation')
    DATA.write_text(json.dumps({'source': 'experiments/output/train_cifar10/runs/exp016_simulation_set_methods/v2/summary.json',
                                'means': summary['means'], 'runs': [{k: r[k] for k in keep} for r in runs.values()]},
                               indent=2), encoding='utf-8')
    print('\n'.join(f"{m} {s}: {r['test_pct']} first64 {r['first_widen_to_64_after_generation']}"
                    for (m, s), r in runs.items()))


if __name__ == '__main__':
    main()
