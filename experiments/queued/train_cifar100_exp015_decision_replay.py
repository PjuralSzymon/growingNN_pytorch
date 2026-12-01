"""Experiment 015: does the search score see the long-term value of an action?

Experiment 014 version 2 on CIFAR-100 (seed 1) kept up with version 1 until generation 4 and then stayed small:
version 1 widened a convolution to 128 channels there and ended at 57.9% test with 746 thousand parameters,
version 2 added a residual convolution and ended at 47.9% with 116 thousand. The same widening was offered to
version 2 and ranked 15 of 35. This experiment takes that one decision and measures both sides of it:

1. Rebuild the generation-4 model: the version 2 starter grown with the run's recorded choices and training
   recipe (the run saved no weights, so the architecture and recipe match, the weights do not).
2. Score 13 of its candidates and the unchanged model the way the search does, 3 measurements each, with 10
   scoring epochs (as in the run), 20 and 30 on the simulation set, and 10 epochs judged on the whole
   validation set (as the finalist step does).
3. Train the same 14 arms for real: 150 epochs on the full training set, which is the rest of the run's
   learning-rate schedule, with no further action.

The candidates are the search's 4 finalists, all 8 widenings and the residual-block duplicate. The summary
compares every scoring setting with the real validation accuracy after 30 epochs (one generation) and after
150 epochs (the end of the run).

Results are written after every finished unit (one file each, progress.json and summary.json), so a stopped
run continues where it was. About 17 hours on the Experiment 014 machine.

It lives in experiments/queued/ because Experiment 014 version 2 stops if a file directly in experiments/
changes while it runs. Start it after that run has finished:
    python experiments/queued/train_cifar100_exp015_decision_replay.py
"""

import argparse
import copy
import hashlib
import json
import sys
import time
import traceback
import zipfile
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

ROOT = next(parent for parent in Path(__file__).resolve().parents if (parent / 'growingnn').is_dir())
sys.path.insert(0, str(ROOT))
from experiments import train_cifar10_exp014_bigger_datasets as exp014  # noqa: E402
from growingnn.actions.registry import generate_all_actions  # noqa: E402
from growingnn.core.config import RunningConfig  # noqa: E402
from growingnn.core.traced_model import TracedModel  # noqa: E402
from growingnn.simulation.score_functions.simulation_score import SimulationScore  # noqa: E402
from growingnn.simulation.simulation_schedulers import AlwaysSimulationScheduler  # noqa: E402
from growingnn.training.gradient_descent import gradient_descent  # noqa: E402
from growingnn.training.trainer import train_generations  # noqa: E402
from growingnn.utils.seed import seed_all  # noqa: E402

exp013 = exp014.exp013
exp010 = exp013.exp010

DATASET = 'cifar100'
SOURCE_RUN = exp014.OUTPUT / 'mc2' / DATASET / 'seed_1'
GENERATION = 4
OUTPUT = ROOT / 'experiments/output/train_cifar10/runs/exp015_decision_replay/v1'
INPUT_SHAPE = (1, 3, 32, 32)
REAL_EPOCHS = 150  # generations 5-9 of the run
GENERATION_EPOCHS = exp014.DATASETS[DATASET]['epochs']
MEASUREMENTS = 3
SEARCH_SEED = 2026  # measurement i of every arm uses seed + i, as within one search
SCORE_LAST_EPOCHS = 2
# name -> (scoring epochs, validation images used for the score)
SCORING_SETTINGS = {'epochs_10': (10, 'simulation'), 'epochs_20': (20, 'simulation'),
                    'epochs_30': (30, 'simulation'), 'epochs_10_whole_validation': (10, 'whole')}
VERSION_1_CHOICE = "Widen Conv Action: ['block_conv', 128,"


def source_fingerprint():
    """The Experiment 013 fingerprint of growingnn/ and experiments/*.py, plus this file."""
    own = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return hashlib.sha256((exp013.source_fingerprint() + own).encode('utf-8')).hexdigest()


def write_source_snapshot(target):
    exp013.write_source_snapshot(target, exp013.source_fingerprint())
    own = Path(__file__).resolve()
    if own not in [path.resolve() for path in exp013.source_files()]:
        with zipfile.ZipFile(target, 'a', compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(own, own.relative_to(ROOT))


def recorded_searches(run=SOURCE_RUN, generation=GENERATION):
    return [json.loads((run / f'board/simulations/simulation_gen_{index}.json').read_text(encoding='utf-8'))
            for index in range(generation + 1)]


def select_arms(search):
    """The unchanged model, then the chosen action, version 1's widening, the other finalists, the other
    widenings and the residual-block duplicate. Candidates keep their position in the recorded search as name."""
    rows = list(enumerate(search['candidates']))
    ranks = {index: rank for rank, (index, _) in enumerate(sorted(rows, key=lambda item: -item[1]['score']), 1)}

    def group(index, row):
        if row['chosen']:
            return 0
        if VERSION_1_CHOICE in row['action']:
            return 1
        if row.get('finalistScores'):
            return 2
        if 'Widen Conv Action' in row['action']:
            return 3
        if row['action'].startswith('Residual Block Action') and "'duplicate'" in row['action']:
            return 4
        return None

    picked = sorted((item for item in rows if group(*item) is not None),
                    key=lambda item: (group(*item), -item[1]['score']))
    arms = [{'arm': 'control', 'action': None}]
    for index, row in picked:
        arms.append({'arm': f'candidate_{index:02d}', 'action': row['action'], 'search_score': row['score'],
                     'search_rank': ranks[index], 'search_visits': row['visits'],
                     'finalist_scores': row.get('finalistScores') or None, 'chosen': bool(row['chosen']),
                     'recorded_parameter_count': row['paramCount']})
    return arms


def replay_config(device, lr_scheduler, generations=10, simulation_alg=None, scoring_epochs=10):
    """The Experiment 014 version 2 training recipe and growth actions."""
    config = RunningConfig(generations=generations, epochs=GENERATION_EPOCHS, lr_scheduler=lr_scheduler,
                           simulation_alg=simulation_alg,
                           simulation_scheduler=AlwaysSimulationScheduler(0.0, scoring_epochs),
                           simulation_score=SimulationScore(weight_acc=1.0, weight_countW=0.0,
                                                            average_last_epochs=SCORE_LAST_EPOCHS),
                           criterion=nn.CrossEntropyLoss(label_smoothing=0.1), device=device,
                           momentum=0.9, weight_decay=0.0001, max_grad_norm=1.0,
                           seq_conv_insert_before_global_pool=True, quiet=True)
    config.update_shrink_actions(False)
    config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_01 = False
    config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_02 = False
    config.ACTIONS_ENABLE_ADD_SEQ_DROPOUT_05 = False
    config.ACTIONS_ENABLE_WIDEN_CONV = True
    config.ACTIONS_ENABLE_ADD_NORMALIZATION = True
    return config


def starter():
    values = exp014.DATASETS[DATASET]
    return exp014.BiggerDatasetStarter(values['classes'], values['stride'], values['channels'])


def decision_architecture(searches, generation, config):
    """The starter with the run's choices before *generation* applied, untrained."""
    traced = TracedModel.create(starter(), INPUT_SHAPE)
    for search in searches[:generation]:
        exp013.recorded_action(generate_all_actions(traced, config), search['actionChosen']).execute(traced)
    return traced


def train_decision_model(searches, generation, seed, data, device):
    """Grow the starter again with the recorded choices and stop where the search at *generation* ran."""
    seed_all(seed)
    train, val, _ = data.loaders(128)
    values = exp014.DATASETS[DATASET]
    scheduler = exp013.CosineDecayScheduler(total_epochs=values['generations'] * values['epochs'])
    config = replay_config(device, scheduler, generations=generation + 1, simulation_alg=exp013.RecordedChoices(
        search['actionChosen'] for search in searches[:generation]))
    model, history = train_generations(starter(), exp013.with_cutout(train), val, config,
                                       sim_train_loader=train, sim_val_loader=val)
    return model.state_dict(), config.lr_scheduler, history['val_acc'][-1]


def prepare(target, searches):
    """Everything the units share: data, the rebuilt generation-4 model and the simulation set."""
    exp010.apply_values(exp013.full_growth_settings(exp014.spec(DATASET)))
    seed = json.loads((SOURCE_RUN / 'run.json').read_text(encoding='utf-8'))['seed']
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = exp013.get_datasets(DATASET)
    checkpoint = target / 'decision_model.pt'
    if checkpoint.exists():
        payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    else:
        print(f'START rebuilding the generation-{GENERATION} model', flush=True)
        state, lr_scheduler, val_acc = train_decision_model(searches, GENERATION, seed, data, device)
        payload = {'state_dict': state, 'lr_scheduler': lr_scheduler, 'validation_accuracy': val_acc}
        torch.save(payload, checkpoint)
        print(f'DONE rebuilding: validation={val_acc:.4f}', flush=True)
    config = replay_config(device, payload['lr_scheduler'])
    traced = decision_architecture(searches, GENERATION, config)
    traced.gm.load_state_dict(payload['state_dict'])
    if traced.param_count() != searches[GENERATION]['paramCountBefore']:
        raise ValueError('Rebuilt model differs from the recorded architecture')
    _, val, clean = data.loaders(128)
    percent = exp014.DATASETS[DATASET]['simulation_percent']
    simulation = exp013.GRID_SIMULATION_SETS[exp014.DATASETS[DATASET]['simulation_set']]().sample_loaders(
        clean, val, round(len(clean.dataset) * percent / 100), seed=seed)
    return {'seed': seed, 'device': device, 'data': data, 'payload': payload, 'traced': traced,
            'available': generate_all_actions(traced, config), 'simulation': simulation, 'validation': val}


def candidate_model(context, arm):
    """A copy of the generation-4 model with the arm's action applied."""
    candidate = copy.deepcopy(context['traced'])
    if arm['action'] is not None:
        exp013.recorded_action(context['available'], arm['action']).execute(candidate)
        if candidate.param_count() != arm['recorded_parameter_count']:
            raise ValueError(f"Parameter mismatch for {arm['arm']}")
    return candidate


def measure_scores(context, arm, setting, measurements):
    """Score one arm the way the search does, *measurements* times with different training seeds."""
    epochs, validation = SCORING_SETTINGS[setting]
    config = replay_config(context['device'], context['payload']['lr_scheduler'], scoring_epochs=epochs)
    sim_train, sim_val = context['simulation']
    config.set_simulation_loaders(sim_train, sim_val if validation == 'simulation' else context['validation'])
    candidate = candidate_model(context, arm)
    started = time.monotonic()
    scores = []
    for measurement in range(measurements):
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            torch.manual_seed(SEARCH_SEED + measurement)
            score, _ = config.simulation_score.score_and_train(candidate.gm, config)
        scores.append(float(score))
    return {'arm': arm['arm'], 'setting': setting, 'scoring_epochs': epochs, 'validation_set': validation,
            'scores': scores, 'parameter_count': candidate.param_count(), 'seconds': time.monotonic() - started}


def train_for_real(context, arm, epochs):
    """Train one arm on the full training set for the rest of the run's learning-rate schedule."""
    config = replay_config(context['device'], context['payload']['lr_scheduler'])
    candidate = candidate_model(context, arm)
    seed_all(context['seed'])
    train, val, _ = context['data'].loaders(128)
    started = time.monotonic()
    _, history = gradient_descent(candidate.gm, epochs, exp013.with_cutout(train), val, config.criterion,
                                  copy.deepcopy(config.lr_scheduler), quiet=True, momentum=config.momentum,
                                  weight_decay=config.weight_decay, device=context['device'],
                                  max_grad_norm=config.max_grad_norm)
    return {'arm': arm['arm'], 'epochs': epochs, 'parameter_count': candidate.param_count(),
            'training_accuracy': history['train_acc'], 'validation_accuracy': history['val_acc'],
            'seconds': time.monotonic() - started}


def unit_path(target, kind, setting, arm):
    return target / ('real' if kind == 'real' else f'scoring/{setting}') / f"{arm['arm']}.json"


def planned_units(arms):
    """Scoring first (cheap), then real training in the arms' order of importance."""
    return ([('scoring', setting, arm) for arm in arms for setting in SCORING_SETTINGS]
            + [('real', None, arm) for arm in arms])


def _read(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def _correlation(arms, score, real):
    """Spearman rank correlation over the candidates that have both values; None with fewer than 3."""
    pairs = [(score(arm), real(arm)) for arm in arms if arm['action'] is not None]
    pairs = [pair for pair in pairs if None not in pair]
    if len(pairs) < 3:
        return {'value': None, 'arms': len(pairs)}
    return {'value': exp013._spearman([a for a, _ in pairs], [b for _, b in pairs]), 'arms': len(pairs)}


def build_summary(target, arms, progress):
    """Everything finished so far, with the agreement between each score and real training."""
    rows = []
    for arm in arms:
        real = _read(unit_path(target, 'real', None, arm))
        validation = real['validation_accuracy'] if real else None
        scoring = {}
        for setting in SCORING_SETTINGS:
            unit = _read(unit_path(target, 'scoring', setting, arm))
            if unit:
                scoring[setting] = {'scores': unit['scores'], 'mean': sum(unit['scores']) / len(unit['scores']),
                                    'seconds': unit['seconds']}
        counts = [unit['parameter_count'] for unit in (real, _read(unit_path(target, 'scoring', 'epochs_10', arm)))
                  if unit]
        rows.append({**arm, 'parameter_count': counts[0] if counts else arm.get('recorded_parameter_count'),
                     'scoring': scoring,
                     'real_validation_after_generation':
                         validation[GENERATION_EPOCHS - 1] if validation and len(validation) >= GENERATION_EPOCHS
                         else None,
                     'real_validation_final': validation[-1] if validation else None,
                     'real_training_final': real['training_accuracy'][-1] if real else None,
                     'real_validation_history': validation, 'real_seconds': real['seconds'] if real else None})
    scores = {'recorded_search': lambda row: row.get('search_score')}
    for setting in SCORING_SETTINGS:
        scores[setting] = lambda row, name=setting: row['scoring'].get(name, {}).get('mean')
    horizons = {'after_generation': lambda row: row['real_validation_after_generation'],
                'final': lambda row: row['real_validation_final']}
    agreement = {name: {horizon: _correlation(rows, score, real) for horizon, real in horizons.items()}
                 for name, score in scores.items()}
    return {'status': progress['status'], 'done': progress['done'], 'total': progress['total'],
            'updated_at': progress.get('updated_at'), 'generation': GENERATION,
            'real_epochs_per_generation': GENERATION_EPOCHS, 'arms': rows, 'rank_correlation_with_real': agreement}


def run(output=OUTPUT, real_epochs=REAL_EPOCHS, measurements=MEASUREMENTS):
    target = output / f'gen_{GENERATION}'
    searches = recorded_searches()
    arms = select_arms(searches[GENERATION])
    units = planned_units(arms)
    metadata = {'source_sha256': source_fingerprint(), 'run': SOURCE_RUN.relative_to(ROOT).as_posix(),
                'generation': GENERATION, 'real_epochs': real_epochs, 'measurements': measurements,
                'score_last_epochs': SCORE_LAST_EPOCHS, 'search_seed': SEARCH_SEED,
                'scoring_settings': {name: list(value) for name, value in SCORING_SETTINGS.items()},
                'arms': [arm['arm'] for arm in arms]}
    manifest = target / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text(encoding='utf-8')) != metadata:
            raise ValueError('Decision-replay settings or source changed; use a new output directory')
    else:
        target.mkdir(parents=True, exist_ok=True)
        write_source_snapshot(target / 'source_snapshot.zip')
        exp013.write_json(manifest, metadata)
    started = time.time()
    progress = {'status': 'running', 'done': 0, 'total': len(units), 'failed': [], 'current': None,
                'started_at': datetime.now().isoformat(timespec='seconds')}

    def publish(**changes):
        progress.update(changes, updated_at=datetime.now().isoformat(timespec='seconds'),
                        elapsed_seconds=round(time.time() - started))
        exp013.write_json(target / 'progress.json', progress)
        exp013.write_json(target / 'summary.json', {'manifest': metadata, **build_summary(target, arms, progress)})

    context = None
    try:
        for kind, setting, arm in units:
            path = unit_path(target, kind, setting, arm)
            name = path.relative_to(target).with_suffix('').as_posix()
            if path.exists():
                publish(done=progress['done'] + 1)
                print(f'SKIP {name}', flush=True)
                continue
            publish(current=name)
            context = context or prepare(target, searches)
            print(f"START {name}: {arm['action'] or 'unchanged'}", flush=True)
            try:
                if kind == 'real':
                    result = train_for_real(context, arm, real_epochs)
                    key = f"validation={result['validation_accuracy'][-1]:.4f}"
                else:
                    result = measure_scores(context, arm, setting, measurements)
                    key = ', '.join(f'{score:.4f}' for score in result['scores'])
            except Exception:
                traceback.print_exc()
                publish(failed=[*progress['failed'], name])
                print(f'FAILED {name}', flush=True)
                continue
            exp013.write_json(path, {**result, 'action': arm['action'] or 'unchanged'})
            publish(done=progress['done'] + 1)
            print(f'DONE {name}: {key}', flush=True)
    except BaseException:
        publish(status='stopped')
        raise
    publish(status='failed' if progress['failed'] else 'complete', current=None)
    print('COMPLETE' if not progress['failed'] else 'FINISHED WITH FAILURES', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--real-epochs', type=int, default=REAL_EPOCHS)
    parser.add_argument('--measurements', type=int, default=MEASUREMENTS)
    args = parser.parse_args()
    run(real_epochs=args.real_epochs, measurements=args.measurements)


if __name__ == '__main__':
    main()
