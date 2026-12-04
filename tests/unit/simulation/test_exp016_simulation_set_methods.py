import json

import pytest

from experiments import train_cifar100_exp016_simulation_set_methods as exp016


def finished(folder, test, parameters=1000):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'run.json').write_text(json.dumps({'final_test_accuracy': test}), encoding='utf-8')
    (folder / 'board/metrics').mkdir(parents=True)
    (folder / 'board/metrics/training.json').write_text(json.dumps({'epochs': [{'paramCount': parameters}]}),
                                                        encoding='utf-8')


def test_only_the_simulation_set_differs_from_the_experiment_014_run():
    reference = exp016.exp014.spec('cifar100', 'mc2')
    same = ('generations', 'epochs', 'scoring_epochs', 'overrides', 'search_budget', 'starter_name')
    for method in exp016.METHODS:
        values = exp016.spec(method)
        assert values['simulation_set'] == method and method in exp016.exp013.GRID_SIMULATION_SETS
        assert values['folder'] == f'{method}/cifar100'
        assert {key: values[key] for key in same} == {key: reference[key] for key in same}
    assert exp016.units((1, 2), ('moderate', 'ccs')) == [(1, 'moderate'), (1, 'ccs'), (2, 'moderate'), (2, 'ccs')]


@pytest.fixture
def fake(monkeypatch, tmp_path):
    state = {'ran': [], 'fail': None, 'output': tmp_path / 'exp016'}
    monkeypatch.setattr(exp016, 'REFERENCE', tmp_path / 'exp014')
    finished(tmp_path / 'exp014/cifar100/seed_1', .48)
    tests = {(1, 'moderate'): .61, (1, 'el2n'): .51, (2, 'moderate'): .58, (2, 'ccs'): .50, (2, 'el2n'): .45}

    def growth(output, seeds, spec):
        key = (seeds[0], spec['simulation_set'])
        state['ran'].append(key)
        if state['fail'] == key:
            raise RuntimeError('out of memory')
        finished(output / spec['folder'] / f'seed_{seeds[0]}', tests[key])

    monkeypatch.setattr(exp016.exp013, 'run_full_growth', growth)
    monkeypatch.setattr(exp016, 'same_source_as_reference', lambda: True)
    state['read'] = lambda: json.loads((state['output'] / 'summary.json').read_text(encoding='utf-8'))
    return state


def test_ccs_seed_1_is_read_and_the_summary_gives_means_and_same_seed_differences(fake):
    exp016.run(seeds=(1, 2), output=fake['output'])
    assert fake['ran'] == [(1, 'moderate'), (1, 'el2n'), (2, 'moderate'), (2, 'ccs'), (2, 'el2n')]
    summary = fake['read']()
    assert (summary['status'], summary['done'], summary['total']) == ('complete', 6, 6)
    means = {row['method']: row for row in summary['means']}
    assert means['moderate']['mean_test_pct'] == pytest.approx(59.5)
    assert means['ccs']['mean_test_pct'] == pytest.approx(49.0)
    assert means['moderate']['mean_test_minus_ccs_same_seed_pp'] == pytest.approx(10.5)


def test_a_rerun_skips_finished_trainings_and_a_failure_does_not_stop_the_rest(fake):
    fake['fail'] = (2, 'ccs')
    progress = exp016.run(seeds=(1, 2), output=fake['output'])
    assert progress['status'] == 'failed' and progress['failed'] == ['ccs/cifar100/seed_2']
    fake['fail'], fake['ran'] = None, []
    progress = exp016.run(seeds=(1, 2), output=fake['output'])
    assert fake['ran'] == [(2, 'ccs')] and progress['status'] == 'complete' and len(progress['skipped']) == 5
