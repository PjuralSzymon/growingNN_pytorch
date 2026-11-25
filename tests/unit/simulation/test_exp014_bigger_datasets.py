import json
from types import SimpleNamespace

import pytest
import torch

from growingnn.core.config import RunningConfig
from growingnn.core.traced_model import TracedModel
from experiments import train_cifar10_exp014_bigger_datasets as exp014


@pytest.mark.parametrize('dataset, size, classes', [('cifar10', 32, 10), ('cifar100', 32, 100), ('tiny_imagenet', 64, 200)])
def test_starter_outputs_one_score_per_class(dataset, size, classes):
    starter = exp014.spec(dataset)['starter']()
    assert starter(torch.zeros(2, 3, size, size)).shape == (2, classes)


def test_tiny_imagenet_starter_halves_the_feature_maps():
    starter = exp014.spec('tiny_imagenet')['starter']()
    assert starter.conv1(torch.zeros(1, 3, 64, 64)).shape[-1] == 32


@pytest.mark.parametrize('dataset', ['cifar10', 'cifar100', 'tiny_imagenet'])
def test_run_uses_the_dataset_and_its_settings(dataset, tmp_path, monkeypatch):
    calls, loaded = [], []
    base = exp014.exp013
    monkeypatch.setattr(base, 'source_fingerprint', lambda: 'test-fingerprint')
    monkeypatch.setattr(base, 'write_source_snapshot', lambda path, digest: None)
    monkeypatch.setattr(base, 'get_datasets', lambda name: loaded.append(name) or SimpleNamespace(name=name))
    monkeypatch.setattr(base.exp010, 'run_candidate', lambda *args, **kwargs: calls.append((args, kwargs)))

    base.run_full_growth(tmp_path, [1], spec=exp014.spec(dataset))

    values = exp014.DATASETS[dataset]
    assert loaded == [dataset]
    (args, kwargs), = calls
    assert args[0:2] == (dataset, 1)
    assert args[4]['simulation_set_percent'] == values['simulation_percent']
    assert kwargs['generations'] == values['generations']
    assert kwargs['scoring_epochs'] == values['scoring_epochs']
    manifest = json.loads((tmp_path / 'mc2' / dataset / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['dataset'] == dataset
    assert manifest['epochs_per_generation'] == values['epochs']
    assert manifest['simulation_set'] == values['simulation_set']


def test_tiny_imagenet_starts_with_32_channels():
    assert exp014.spec('tiny_imagenet')['starter']().conv1.out_channels == 32


def test_every_dataset_trains_300_epochs():
    assert {values['generations'] * values['epochs'] for values in exp014.DATASETS.values()} == {300}


def test_random_arm_grows_without_a_search_from_the_same_starter():
    values = exp014.spec('cifar100', 'random')
    assert isinstance(values['search'].search, exp014.exp013.RandomGrowth)
    assert values['search'].search.search_hours is None
    assert values['starter_name'] == exp014.spec('cifar100')['starter_name']

    traced = TracedModel.create(values['starter'](), (1, 3, 32, 32))
    action, _, _ = values['search'].get_action(traced, RunningConfig(generations=1, epochs=1))
    assert action is not None


def test_growth_stops_after_the_planned_searches():
    calls = []
    inner = SimpleNamespace(get_action=lambda traced, config: calls.append(1) or ('action', 1, 1))
    search = exp014.LimitedSearches(inner, searches=2)
    assert [search.get_action(None, None)[0] for _ in range(4)] == ['action', 'action', None, None]
    assert len(calls) == 2


def test_every_run_gets_its_own_search_count():
    assert exp014.spec('cifar10')['search'] is not exp014.spec('cifar10')['search']


def test_default_run_trains_seed_1_first_and_the_seed_2_controls_last(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr('sys.argv', ['exp014'])
    monkeypatch.setattr(exp014.run, '__defaults__', (tmp_path, exp014.START_HOURS))
    monkeypatch.setattr(exp014.exp013, 'run_full_growth',
                        lambda output, seeds, spec: ran.append((spec['folder'], *seeds)))
    exp014.main()
    datasets = ('cifar10', 'cifar100', 'tiny_imagenet')
    assert ran == ([(f'{arm}/{d}', 1) for d in datasets for arm in ('mc2', 'random')]
                   + [(f'{arm}/{d}', 2) for arm in ('mc2', 'random') for d in datasets])
    progress = json.loads((tmp_path / 'progress.json').read_text(encoding='utf-8'))
    assert (progress['status'], progress['done'], progress['total']) == ('complete', 12, 12)


def test_a_failed_training_does_not_stop_the_others(monkeypatch, tmp_path):
    def fail_on_cifar10(output, seeds, spec):
        if spec['dataset'] == 'cifar10':
            raise RuntimeError('out of memory')

    monkeypatch.setattr(exp014.exp013, 'run_full_growth', fail_on_cifar10)
    exp014.run(['cifar10', 'cifar100'], ['mc2'], [1], tmp_path)
    progress = json.loads((tmp_path / 'progress.json').read_text(encoding='utf-8'))
    assert progress['status'] == 'failed'
    assert progress['failed'] == ['mc2/cifar10/seed_1'] and progress['finished'] == ['mc2/cifar100/seed_1']


def test_interrupting_the_run_stops_it(monkeypatch, tmp_path):
    def interrupt(output, seeds, spec):
        raise KeyboardInterrupt

    monkeypatch.setattr(exp014.exp013, 'run_full_growth', interrupt)
    with pytest.raises(KeyboardInterrupt):
        exp014.run(['cifar10'], ['mc2'], [1], tmp_path)
    assert json.loads((tmp_path / 'progress.json').read_text(encoding='utf-8'))['status'] == 'stopped'


def test_no_training_starts_after_the_time_limit(monkeypatch, tmp_path):
    ran = []
    monkeypatch.setattr(exp014.exp013, 'run_full_growth', lambda *args, **kwargs: ran.append(1))
    exp014.run(['cifar10'], ['mc2'], [1], tmp_path, start_hours=-1)
    progress = json.loads((tmp_path / 'progress.json').read_text(encoding='utf-8'))
    assert not ran and progress['skipped'] == ['mc2/cifar10/seed_1'] and progress['status'] == 'partial'


def test_only_unfinished_folders_are_set_aside(tmp_path):
    finished, unfinished = tmp_path / 'seed_1', tmp_path / 'seed_2'
    for folder in (finished, unfinished):
        folder.mkdir()
    (finished / 'run.json').write_text('{}', encoding='utf-8')
    for folder in (finished, unfinished, tmp_path / 'seed_3'):
        exp014.set_aside_unfinished(folder)
    assert finished.exists() and not unfinished.exists()
    assert len(list(tmp_path.glob('seed_2_interrupted_*'))) == 1
