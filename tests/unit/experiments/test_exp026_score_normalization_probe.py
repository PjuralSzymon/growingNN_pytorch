"""Experiment 026 grows every dataset with five scorings of the Boltzmann search and publishes every run as it
finishes."""

import json

import pytest

import experiments.exp026_score_normalization_probe as experiment


def test_the_reference_scores_by_the_datasets_own_part_and_the_others_by_the_log_accuracy_difference():
    for dataset, own_part in (("cifar10", "accuracy"), ("tinystories", "loss"), ("strawberry", "loss")):
        reference = experiment.score_of(experiment.Job(dataset, experiment.REFERENCE, 1))
        assert getattr(reference, own_part) == 1.0 and reference.accuracy_difference_log == 0.0
        assert reference.parameters == 0.0
        for name, scoring in experiment.SCORINGS.items():
            if not scoring.log_difference:
                continue
            score = experiment.score_of(experiment.Job(dataset, name, 1))
            assert (score.accuracy, score.loss, score.accuracy_difference_log) == (0.0, 0.0, 1.0)
            assert score.parameters == scoring.parameters


def test_the_weights_of_the_parameters_lie_between_0_and_the_quarter_that_stopped_growth_on_cifar10():
    weights = sorted(scoring.parameters for scoring in experiment.SCORINGS.values() if scoring.log_difference)
    assert weights == [0.0, 0.05, 0.1, 0.15]


def test_tinystories_limits_the_measurements_of_a_search_and_scores_after_two_epochs():
    search = experiment.search_of(experiment.Job("tinystories", experiment.REFERENCE, 1),
                                  experiment.DATASETS["tinystories"].training)
    assert search.max_rollouts == 400 and search.scoring_epochs == (2, 2)


def test_the_images_and_the_series_keep_the_defaults_of_the_search():
    import growingnn as gnn
    default = gnn.BoltzmannSearch()
    for dataset in ("cifar10", "ecg5000"):
        search = experiment.search_of(experiment.Job(dataset, experiment.REFERENCE, 1),
                                      experiment.DATASETS[dataset].training)
        assert (search.max_rollouts, search.scoring_epochs) == (default.max_rollouts, default.scoring_epochs)


def test_a_quick_check_trains_three_generations_of_one_epoch_with_tiny_searches():
    quick = experiment.quick_check_training(experiment.DATASETS["cifar10"].training)
    assert (quick.generations, quick.epochs, quick.boltzmann_measurements, quick.scoring_epochs) == (3, 1, 24, (1, 1))


def _parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def test_the_image_start_networks_are_those_of_the_regression():
    assert _parameter_count(experiment.ImageStarter(10)) == 904
    assert _parameter_count(experiment.ImageStarter(100)) == 1624


def test_jobs_come_seed_by_seed_with_every_scoring_of_a_dataset_together():
    jobs = experiment.planned_jobs(["cifar10"], list(experiment.SCORINGS), [1, 2])
    assert [job.seed for job in jobs] == [1] * 5 + [2] * 5
    assert [job.scoring for job in jobs[:5]] == list(experiment.SCORINGS)


def _run(dataset, scoring, seed, measure, parameters):
    return {"dataset": dataset, "scoring": scoring, "seed": seed, "measure_of_the_last_epochs": measure,
            "parameters": parameters}


def _write_runs(output, runs):
    for run in runs:
        folder = experiment.Job(run["dataset"], run["scoring"], run["seed"]).folder(output)
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")


def test_the_summary_judges_a_scoring_by_the_rule_of_the_docstring(tmp_path):
    log = experiment.LOG_DIFFERENCE_WITHOUT_PARAMETERS
    _write_runs(tmp_path, [
        _run("cifar10", experiment.REFERENCE, 1, 0.70, 200_000), _run("cifar10", experiment.REFERENCE, 2, 0.72, 250_000),
        _run("cifar10", experiment.REFERENCE, 3, 0.71, 220_000),
        _run("cifar10", log, 1, 0.80, 90_000), _run("cifar10", log, 2, 0.81, 80_000), _run("cifar10", log, 3, 0.82, 95_000),
    ])

    against_reference = experiment.summary(tmp_path)["by_dataset"]["cifar10"][log]["compared_with"][experiment.REFERENCE]

    assert against_reference["measure"] == "gains"
    assert against_reference["smaller_with_every_seed"]
    assert against_reference["better_on_average"] == pytest.approx(0.10)


def test_a_lower_loss_counts_as_better_on_tinystories(tmp_path):
    log = experiment.LOG_DIFFERENCE_WITHOUT_PARAMETERS
    _write_runs(tmp_path, [_run("tinystories", experiment.REFERENCE, seed, 3.0 + seed / 100, 70_000) for seed in (1, 2)]
                + [_run("tinystories", log, seed, 2.5 + seed / 100, 80_000) for seed in (1, 2)])

    result = experiment.summary(tmp_path)["by_dataset"]["tinystories"][log]["compared_with"][experiment.REFERENCE]

    assert result["better_on_average"] == pytest.approx(0.5)
    assert not result["smaller_with_every_seed"]


def _fail_if_trained(*arguments):
    pytest.fail("a finished run was trained again")


def test_a_finished_run_is_not_trained_again(tmp_path, monkeypatch):
    job = experiment.Job("cifar10", experiment.REFERENCE, 1)
    _write_runs(tmp_path, [_run("cifar10", experiment.REFERENCE, 1, 0.7, 1000)])
    monkeypatch.setattr(experiment, "train", _fail_if_trained)

    experiment.run_jobs([job], tmp_path, quick_check=False)
