"""Charts and data snapshot of Experiment 015 (decision replay of the CIFAR-100 generation-4 choice)."""

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
SUMMARY = ROOT / 'experiments/output/train_cifar10/runs/exp015_decision_replay/v1/gen_4/summary.json'
OUTPUT = ROOT / 'documentation/website/app/public/assets/experiments'
DATA = ROOT / 'documentation/website/data/experiments/experiment-015-decision-replay.json'
SETTINGS = {'recorded_search': 'Recorded search score', 'epochs_10': '10 scoring epochs (as in the run)',
            'epochs_20': '20 scoring epochs', 'epochs_30': '30 scoring epochs',
            'epochs_10_whole_validation': '10 epochs, whole validation set'}
CHOSEN, WIDEN, OTHER, CONTROL = '#d03b3b', '#2a78d6', '#8a8986', '#0b0b0b'
EPOCHS_PER_GENERATION, FIRST_GENERATION = 30, 5
LABELLED = {'candidate_23': 4, 'candidate_16': -4, 'control': 5}  # arm -> label offset in points


def short(arm):
    action = arm['action']
    if action is None:
        return 'no action (control)'
    widen = re.search(r"Widen Conv Action: \['(\w+)', (\d+)", action)
    if widen:
        return f'widen {widen.group(1)} to {widen.group(2)}'
    layer = re.search(r"Action: \['(\w+)', '(\w+)'", action)
    for key, name in (('Add Res Conv', 'res. conv'), ('Add Seq Conv', 'seq. conv')):
        if key in action:
            return f'{name} {layer.group(1)}->{layer.group(2)}'
    return 'duplicate block'


def color(arm):
    if arm['action'] is None:
        return CONTROL
    if arm.get('chosen'):
        return CHOSEN
    return WIDEN if 'Widen' in arm['action'] else OTHER


def save(figure, name):
    figure.savefig(OUTPUT / f'015-{name}.png', dpi=160)
    plt.close(figure)


def score(arm, setting):
    if setting == 'recorded_search':
        return None if arm.get('search_score') is None else 100 * arm['search_score']
    return 100 * arm['scoring'][setting]['mean']


def score_vs_real(arms, correlations):
    figure, axes = plt.subplots(2, 3, figsize=(14, 8.4), layout='constrained')
    for axis, (setting, title) in zip(axes.flat, SETTINGS.items()):
        for arm in arms:
            x = score(arm, setting)
            if x is None:
                continue
            axis.scatter(x, 100 * arm['real_validation_final'], s=55, color=color(arm), edgecolor='white', zorder=3)
            if arm.get('chosen') or arm['arm'] in ('candidate_23', 'candidate_16'):
                axis.annotate(short(arm), (x, 100 * arm['real_validation_final']), xytext=(5, -3),
                              textcoords='offset points', fontsize=7)
        rho = correlations[setting]['final']['value']
        axis.set_title(f'{title}\nSpearman ρ = {rho:+.2f}', loc='left', fontsize=9.5)
        axis.set_xlabel('Score (%)')
        axis.set_ylabel('Real validation after 150 epochs (%)')
        axis.grid(True, alpha=.25)
    last = axes.flat[-1]
    for arm in arms:
        last.scatter(arm['parameter_count'] / 1000, 100 * arm['real_validation_final'], s=55, color=color(arm),
                     edgecolor='white', zorder=3)
    last.set_title('Size after the action\n(not a score; for comparison)', loc='left', fontsize=9.5)
    last.set_xlabel('Parameters (thousands)')
    last.set_ylabel('Real validation after 150 epochs (%)')
    last.grid(True, alpha=.25)
    for label, value in (('chosen by the search', CHOSEN), ('widening', WIDEN), ('other action', OTHER),
                         ('no action (control)', CONTROL)):
        last.scatter([], [], color=value, s=55, label=label)
    last.legend(fontsize=8, frameon=False, loc='lower right')
    save(figure, 'score-vs-real')


def real_curves(arms):
    figure, axis = plt.subplots(figsize=(11, 5.6), layout='constrained')
    for arm in sorted(arms, key=lambda a: (a.get('chosen', False), a['action'] is None)):
        history = [100 * v for v in arm['real_validation_history']]
        width = 2.2 if arm.get('chosen') or arm['action'] is None else 1.1
        axis.plot(range(1, len(history) + 1), history, color=color(arm), lw=width, alpha=.9,
                  zorder=4 if arm.get('chosen') or arm['action'] is None else 2)
        if arm.get('chosen') or arm['arm'] in LABELLED:
            axis.annotate(f"{short(arm)} {100 * arm['real_validation_final']:.1f}%", (len(history), history[-1]),
                          xytext=(4, LABELLED.get(arm['arm'], 0)), textcoords='offset points', va='center',
                          fontsize=7.5, color=color(arm))
    total = len(arms[0]['real_validation_history'])
    axis.set_xlim(0, total + 42)
    axis.set_xticks(range(0, total + 1, EPOCHS_PER_GENERATION))
    axis.grid(False, axis='x')
    axis.grid(True, axis='y', alpha=.25)
    for boundary in range(EPOCHS_PER_GENERATION, total, EPOCHS_PER_GENERATION):
        axis.axvline(boundary + .5, color='#cccccc', lw=.8, zorder=0)
    top = axis.secondary_xaxis('top')
    generations = total // EPOCHS_PER_GENERATION
    top.set_xticks([EPOCHS_PER_GENERATION * (g + .5) for g in range(generations)],
                   [str(FIRST_GENERATION + g) for g in range(generations)])
    top.tick_params(length=0, labelsize=7)
    top.set_xlabel('Generation of the original run')
    for label, value in (('chosen by the search', CHOSEN), ('widening', WIDEN), ('other action', OTHER),
                         ('no action (control)', CONTROL)):
        axis.plot([], [], color=value, lw=2, label=label)
    axis.legend(fontsize=8, frameon=False, loc='lower right', bbox_to_anchor=(.86, 0))
    axis.set_xlabel('Epoch after the action (full training set)')
    axis.set_ylabel('Validation accuracy (%)')
    save(figure, 'real-curves')


def ranks(arms):
    candidates = [a for a in arms if a['action'] is not None]
    by_score = sorted(candidates, key=lambda a: -a['scoring']['epochs_10']['mean'])
    by_real = sorted(candidates, key=lambda a: -a['real_validation_final'])
    figure, axis = plt.subplots(figsize=(8.5, 6.2), layout='constrained')
    for arm in candidates:
        left, right = by_score.index(arm) + 1, by_real.index(arm) + 1
        width = 2.4 if arm.get('chosen') else 1.3
        axis.plot([0, 1], [left, right], color=color(arm), lw=width, marker='o', ms=5)
        axis.annotate(short(arm), (0, left), xytext=(-6, 0), textcoords='offset points', ha='right', va='center',
                      fontsize=7.5, color=color(arm))
        axis.annotate(f"{100 * arm['real_validation_final']:.1f}%", (1, right), xytext=(6, 0),
                      textcoords='offset points', va='center', fontsize=7.5, color=color(arm))
    axis.set_xlim(-.9, 1.2)
    axis.set_ylim(len(candidates) + .7, .3)
    axis.set_xticks([0, 1], ['Rank by score\n(10 epochs, mean of 3)', 'Rank by real validation\nafter 150 epochs'])
    axis.set_yticks(range(1, len(candidates) + 1))
    axis.set_ylabel('Rank (1 = best)')
    for side in ('top', 'right'):
        axis.spines[side].set_visible(False)
    save(figure, 'ranks')


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY.read_text(encoding='utf-8'))
    arms = summary['arms']
    score_vs_real(arms, summary['rank_correlation_with_real'])
    real_curves(arms)
    ranks(arms)
    rows = [{'arm': a['arm'], 'action': short(a), 'parameters': a['parameter_count'], 'chosen': bool(a.get('chosen')),
             'search_rank': a.get('search_rank'), 'search_score_pct': score(a, 'recorded_search'),
             **{f'score_{k}_pct': round(score(a, k), 2) for k in SETTINGS if k != 'recorded_search'},
             'real_validation_after_generation_pct': round(100 * a['real_validation_after_generation'], 2),
             'real_validation_final_pct': round(100 * a['real_validation_final'], 2),
             'real_training_final_pct': round(100 * a['real_training_final'], 2)} for a in arms]
    DATA.write_text(json.dumps({'source': str(SUMMARY.relative_to(ROOT)).replace('\\', '/'),
                                'rank_correlation_with_real': summary['rank_correlation_with_real'], 'arms': rows},
                               indent=2), encoding='utf-8')
    for row in sorted(rows, key=lambda r: -r['real_validation_final_pct']):
        print(row['action'], row['parameters'], row['search_rank'], row['score_epochs_10_pct'],
              row['real_validation_after_generation_pct'], row['real_validation_final_pct'], row['real_training_final_pct'])


if __name__ == '__main__':
    main()
