import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    'exp015_decision_replay', ROOT / 'experiments/queued/train_cifar100_exp015_decision_replay.py')
exp015 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp015)


def row(action, score, chosen=False, finalist=False):
    return {'action': action, 'score': score, 'visits': 4, 'paramCount': 100, 'chosen': chosen,
            'finalistScores': [score, score] if finalist else []}


SEARCH = {'candidates': [
    row("( Add Seq Conv Layer Action: ['conv1', 'linear2'] )", .30),
    row("( Widen Conv Action: ['conv1', 64, 5] )", .36),
    row("( Add Res Conv Layer Action: ['conv1', 'block_conv'] )", .37, chosen=True, finalist=True),
    row("( Widen Conv Action: ['block_conv', 128, 7] )", .35),
    row("Residual Block Action: ['duplicate', 'relu', 'add']", .34),
    row("( Add Seq Conv Layer Action: ['conv1', 'block_conv'] )", .38, finalist=True),
    row("Residual Block Action: ['remove', 'relu', 'add']", .39),
]}
# Real accuracy per arm in the fake run: the same order as the fake scores, not as the recorded search.
QUALITY = {'control': 0, 'candidate_02': 1, 'candidate_03': 5, 'candidate_05': 2, 'candidate_01': 4,
           'candidate_04': 3}


def test_arms_are_the_control_the_choice_version_1s_widening_finalists_widenings_and_the_duplicate():
    arms = exp015.select_arms(SEARCH)
    assert [arm['arm'] for arm in arms] == list(QUALITY)
    assert arms[0]['action'] is None
    assert arms[1]['chosen'] and arms[1]['search_rank'] == 3 and arms[1]['finalist_scores'] == [.37, .37]
    assert arms[2]['finalist_scores'] is None


def test_every_arm_is_scored_in_every_setting_before_real_training_starts():
    units = exp015.planned_units(exp015.select_arms(SEARCH))
    assert [kind for kind, _, _ in units] == ['scoring'] * (6 * len(exp015.SCORING_SETTINGS)) + ['real'] * 6
    assert [arm['arm'] for kind, _, arm in units if kind == 'real'] == list(QUALITY)


@pytest.fixture
def fake_run(monkeypatch, tmp_path):
    """The real unit loop with training and scoring replaced; ``stop_at`` interrupts before that unit."""
    state = {'stop_at': None, 'fail': None, 'ran': []}

    def before(name):
        if state['stop_at'] == len(state['ran']):
            raise KeyboardInterrupt
        state['ran'].append(name)
        if state['fail'] == name:
            raise RuntimeError('out of memory')

    def measure(context, arm, setting, measurements):
        before(f"{setting}/{arm['arm']}")
        return {'arm': arm['arm'], 'scores': [QUALITY[arm['arm']] / 10] * measurements, 'parameter_count': 7,
                'seconds': 1.0}

    def train(context, arm, epochs):
        before(f"real/{arm['arm']}")
        history = [QUALITY[arm['arm']] / 10 + epoch / 1000 for epoch in range(epochs)]
        return {'arm': arm['arm'], 'parameter_count': 7, 'training_accuracy': history,
                'validation_accuracy': history, 'seconds': 2.0}

    monkeypatch.setattr(exp015, 'recorded_searches', lambda: [None] * exp015.GENERATION + [SEARCH])
    monkeypatch.setattr(exp015, 'source_fingerprint', lambda: 'digest')
    monkeypatch.setattr(exp015, 'write_source_snapshot', lambda target: None)
    monkeypatch.setattr(exp015, 'prepare', lambda target, searches: {'prepared': True})
    monkeypatch.setattr(exp015, 'measure_scores', measure)
    monkeypatch.setattr(exp015, 'train_for_real', train)
    state['target'] = tmp_path / f'gen_{exp015.GENERATION}'
    state['run'] = lambda: exp015.run(tmp_path, real_epochs=40, measurements=2)
    state['read'] = lambda name: json.loads((state['target'] / name).read_text(encoding='utf-8'))
    return state


def test_a_stopped_run_has_already_published_its_finished_units_and_continues(fake_run):
    fake_run['stop_at'] = 26  # all 24 scoring units and 2 real trainings
    with pytest.raises(KeyboardInterrupt):
        fake_run['run']()
    progress, summary = fake_run['read']('progress.json'), fake_run['read']('summary.json')
    assert (progress['status'], progress['done'], progress['total']) == ('stopped', 26, 30)
    assert (summary['status'], summary['done']) == ('stopped', 26)
    by_arm = {arm['arm']: arm for arm in summary['arms']}
    assert by_arm['candidate_02']['real_validation_final'] == pytest.approx(.139)
    assert by_arm['candidate_02']['real_validation_after_generation'] == pytest.approx(.129)
    assert by_arm['candidate_03']['real_validation_final'] is None
    assert by_arm['candidate_03']['scoring']['epochs_30']['mean'] == pytest.approx(.5)
    assert summary['rank_correlation_with_real']['epochs_10']['final'] == {'value': None, 'arms': 1}

    fake_run['stop_at'] = None
    fake_run['run']()
    assert len(fake_run['ran']) == 30  # nothing was repeated
    summary = fake_run['read']('summary.json')
    assert (summary['status'], summary['done'], summary['total']) == ('complete', 30, 30)
    agreement = summary['rank_correlation_with_real']
    assert agreement['epochs_10']['final'] == {'value': pytest.approx(1.0), 'arms': 5}
    assert agreement['recorded_search']['after_generation']['arms'] == 5
    assert agreement['recorded_search']['final']['value'] < 1


def test_a_failed_unit_does_not_stop_the_others(fake_run):
    fake_run['fail'] = 'real/candidate_03'
    fake_run['run']()
    progress = fake_run['read']('progress.json')
    assert (progress['status'], progress['done'], progress['failed']) == ('failed', 29, ['real/candidate_03'])
    assert not (fake_run['target'] / 'real/candidate_03.json').exists()
    assert (fake_run['target'] / 'real/candidate_04.json').exists()


def test_changed_settings_need_a_new_output_folder(fake_run):
    fake_run['run']()
    with pytest.raises(ValueError):
        exp015.run(fake_run['target'].parent, real_epochs=41, measurements=2)
