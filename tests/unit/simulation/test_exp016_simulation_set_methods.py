import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    'exp016_simulation_set_methods', ROOT / 'experiments/queued/train_cifar100_exp016_simulation_set_methods.py')
exp016 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp016)


def finished(folder, test, parameters=1000):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'run.json').write_text(json.dumps({'final_test_accuracy': test, 'final_validation_accuracy': test,
                                                 'simulation_train_size_actual': 4500}), encoding='utf-8')
    (folder / 'board/metrics').mkdir(parents=True)
    (folder / 'board/metrics/training.json').write_text(json.dumps({'epochs': [{'paramCount': parameters}]}),
                                                        encoding='utf-8')


def test_only_the_simulation_set_differs_from_the_experiment_014_run():
    reference = exp016.exp014.spec('cifar100', 'mc2')
    for method in exp016.METHODS:
        values = exp016.spec(method)
        assert values['simulation_set'] == method and method in exp016.exp013.GRID_SIMULATION_SETS
        assert values['folder'] == f'{method}/cifar100'
        same = ('generations', 'epochs', 'scoring_epochs', 'overrides', 'search_budget', 'starter_name')
        assert {key: values[key] for key in same} == {key: reference[key] for key in same}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    state = {'ran': [], 'fail': None, 'stop': None, 'reference': tmp_path / 'exp014'}
    finished(state['reference'] / 'cifar100/seed_1', .479, 116224)

    def growth(output, seeds, spec):
        if state['stop'] == spec['simulation_set']:
            raise KeyboardInterrupt
        state['ran'].append(spec['simulation_set'])
        if state['fail'] == spec['simulation_set']:
            raise RuntimeError('out of memory')
        finished(output / spec['folder'] / f'seed_{seeds[0]}', {'moderate': .52, 'el2n': .45}[spec['simulation_set']])

    monkeypatch.setattr(exp016.exp013, 'run_full_growth', growth)
    monkeypatch.setattr(exp016, 'REFERENCE', state['reference'])
    monkeypatch.setattr(exp016, 'same_source_as_reference', lambda: True)
    state['output'] = tmp_path / 'exp016'
    state['read'] = lambda name: json.loads((state['output'] / name).read_text(encoding='utf-8'))
    return state


def test_moderate_runs_first_and_the_summary_compares_with_the_ccs_run(fake):
    exp016.run(output=fake['output'])
    assert fake['ran'] == ['moderate', 'el2n']
    summary = fake['read']('summary.json')
    assert (summary['status'], summary['done'], summary['total']) == ('complete', 2, 2)
    rows = {row['method']: row for row in summary['methods']}
    assert rows['ccs']['final_parameters'] == 116224 and rows['ccs']['test_minus_ccs_pp'] == 0
    assert rows['moderate']['test_minus_ccs_pp'] == pytest.approx(4.1)
    assert rows['el2n']['test_minus_ccs_pp'] == pytest.approx(-2.9)


def test_a_stopped_run_has_already_published_the_finished_method(fake):
    fake['stop'] = 'el2n'
    with pytest.raises(KeyboardInterrupt):
        exp016.run(output=fake['output'])
    summary = fake['read']('summary.json')
    assert (summary['status'], summary['done']) == ('stopped', 1)
    rows = {row['method']: row for row in summary['methods']}
    assert rows['moderate']['final_test_accuracy'] == .52 and rows['el2n'].get('final_test_accuracy') is None


def test_a_failed_training_does_not_stop_the_other(fake):
    fake['fail'] = 'moderate'
    progress = exp016.run(output=fake['output'])
    assert fake['ran'] == ['moderate', 'el2n']
    assert progress['status'] == 'failed' and progress['failed'] == ['moderate/cifar100/seed_1']
    assert progress['finished'] == ['el2n/cifar100/seed_1']
