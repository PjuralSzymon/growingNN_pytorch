import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    'exp016_v2_seeds', ROOT / 'experiments/queued/train_cifar100_exp016_v2_seeds.py')
v2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v2)


def finished(folder, test, parameters=1000):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'run.json').write_text(json.dumps({'final_test_accuracy': test}), encoding='utf-8')
    (folder / 'board/metrics').mkdir(parents=True)
    (folder / 'board/metrics/training.json').write_text(json.dumps({'epochs': [{'paramCount': parameters}]}),
                                                        encoding='utf-8')


def test_ccs_and_moderate_keep_the_experiment_014_setup():
    reference = v2.exp014.spec('cifar100', 'mc2')
    same = ('generations', 'epochs', 'scoring_epochs', 'overrides', 'search_budget', 'starter_name')
    for method in v2.METHODS:
        values = v2.spec(method)
        assert values['simulation_set'] == method and values['folder'] == f'{method}/cifar100'
        assert {key: values[key] for key in same} == {key: reference[key] for key in same}
    assert v2.units((2, 3), ('moderate', 'ccs')) == [(2, 'moderate'), (2, 'ccs'), (3, 'moderate'), (3, 'ccs')]


@pytest.fixture
def fake(monkeypatch, tmp_path):
    state = {'ran': [], 'fail': None, 'output': tmp_path / 'v2'}
    seed_1 = {'ccs': tmp_path / 'ccs1', 'moderate': tmp_path / 'mod1', 'el2n': tmp_path / 'el2n1'}
    for method, test in (('ccs', .48), ('moderate', .61), ('el2n', .51)):
        finished(seed_1[method], test)
    tests = {(2, 'moderate'): .58, (2, 'ccs'): .50, (3, 'moderate'): .60, (3, 'ccs'): .49}

    def growth(output, seeds, spec):
        key = (seeds[0], spec['simulation_set'])
        state['ran'].append(key)
        if state['fail'] == key:
            raise RuntimeError('out of memory')
        finished(output / spec['folder'] / f'seed_{seeds[0]}', tests[key])

    monkeypatch.setattr(v2.exp013, 'run_full_growth', growth)
    monkeypatch.setattr(v2, 'seed_1_folders', lambda: seed_1)
    monkeypatch.setattr(v2.v1, 'same_source_as_reference', lambda: True)
    state['read'] = lambda: json.loads((state['output'] / 'summary.json').read_text(encoding='utf-8'))
    return state


def test_the_summary_pools_seed_1_into_means_and_same_seed_differences(fake):
    v2.run(output=fake['output'])
    assert fake['ran'] == [(2, 'moderate'), (2, 'ccs'), (3, 'moderate'), (3, 'ccs')]
    summary = fake['read']()
    assert (summary['status'], summary['done'], summary['total']) == ('complete', 4, 4)
    means = {row['method']: row for row in summary['means']}
    assert means['moderate']['seeds'] == [1, 2, 3] and means['moderate']['mean_test_pct'] == pytest.approx(59.67)
    assert means['ccs']['mean_test_pct'] == pytest.approx(49.0)
    assert means['moderate']['mean_test_minus_ccs_same_seed_pp'] == pytest.approx((13 + 8 + 11) / 3, abs=.01)
    assert means['el2n']['seeds'] == [1] and means['el2n']['std_test_pct'] is None


def test_a_rerun_skips_finished_trainings_and_a_failure_does_not_stop_the_rest(fake):
    fake['fail'] = (2, 'ccs')
    progress = v2.run(output=fake['output'])
    assert progress['status'] == 'failed' and progress['failed'] == ['ccs/cifar100/seed_2']
    assert len(progress['finished']) == 3
    fake['fail'], fake['ran'] = None, []
    progress = v2.run(output=fake['output'])
    assert fake['ran'] == [(2, 'ccs')] and progress['status'] == 'complete' and len(progress['skipped']) == 3
    assert fake['read']()['runs'][-3]['test_minus_ccs_same_seed_pp'] == pytest.approx(0)
