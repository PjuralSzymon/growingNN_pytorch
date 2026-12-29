"""Experiment 027 grows three datasets with seven scores, five weights of the size and two temperatures, and
publishes every run as it finishes. Nothing is trained here."""

import json

import pytest

import growingnn as gnn
import experiments.exp027_scores_size_weights_temperatures as experiment


def _all_jobs():
    return experiment.planned_jobs(list(experiment.DATASETS), list(experiment.SCORES), list(experiment.SIZE_WEIGHTS),
                                   None, list(experiment.SEEDS))


def test_the_experiment_has_630_runs_and_every_one_is_a_different_setting():
    jobs = _all_jobs()

    assert len(jobs) == 7 * 5 * 3 * 2 * 3 == 630
    assert len(set(jobs)) == 630
    assert len({job.folder(experiment.OUTPUT) for job in jobs}) == 630


def test_every_score_gives_one_part_the_weight_1_and_the_other_learning_parts_0():
    for score_name in experiment.SCORES:
        score = experiment.score_of(experiment.Job("cifar10", score_name, 0.01, 0.0025, 1))

        weights = {part: getattr(score, part) for part in experiment.SCORES}
        assert weights == {part: 1.0 if part == score_name else 0.0 for part in experiment.SCORES}
        assert score.parameters == 0.01


def test_the_seven_scores_are_parts_the_library_has():
    for score_name in experiment.SCORES:
        assert score_name in gnn.Score.__dataclass_fields__
    assert len(experiment.SCORES) == 7 and experiment.SCORES[0] == "accuracy"


def test_the_weights_of_the_size_are_the_reference_0_and_four_below_the_tenth_that_stopped_growth():
    assert experiment.SIZE_WEIGHTS == (0.0, 0.005, 0.01, 0.02, 0.05)


def test_the_datasets_are_the_two_cifars_and_tinystories():
    assert list(experiment.DATASETS) == ["cifar10", "cifar100", "tinystories"]


def test_every_dataset_runs_with_the_temperature_of_the_earlier_experiments_and_one_other():
    default = gnn.BoltzmannSearch().temperature
    assert default == 0.0025
    for name, dataset in experiment.DATASETS.items():
        assert dataset.temperatures[0] == default, name
        assert dataset.temperatures[1] != default, name
    assert experiment.DATASETS["tinystories"].temperatures == (0.0025, 0.0005)
    assert all(experiment.DATASETS[name].temperatures == (0.0025, 0.005) for name in ("cifar10", "cifar100"))


def test_the_weight_of_the_prescore_follows_the_temperature_so_only_the_temperature_changes():
    default = gnn.BoltzmannSearch()
    for dataset in experiment.DATASETS.values():
        for temperature in dataset.temperatures:
            search = experiment.search_of(experiment.Job("cifar10", "accuracy", 0.0, temperature, 1), dataset.training)
            assert search.temperature == temperature
            assert search.prescore_weight / temperature == pytest.approx(default.prescore_weight / default.temperature)
    at_the_default = experiment.search_of(experiment.Job("cifar10", "accuracy", 0.0, default.temperature, 1),
                                          experiment.DATASETS["cifar10"].training)
    assert at_the_default.prescore_weight == default.prescore_weight


def test_the_images_keep_the_defaults_of_the_search_and_tinystories_limits_it_as_before():
    default = gnn.BoltzmannSearch()
    for name in ("cifar10", "cifar100"):
        search = experiment.search_of(experiment.Job(name, "accuracy", 0.0, 0.0025, 1), experiment.DATASETS[name].training)
        assert (search.max_rollouts, search.scoring_epochs) == (default.max_rollouts, default.scoring_epochs)
    tinystories = experiment.search_of(experiment.Job("tinystories", "loss", 0.0, 0.0025, 1),
                                       experiment.DATASETS["tinystories"].training)
    assert (tinystories.max_rollouts, tinystories.scoring_epochs) == (400, (2, 2))


def test_every_dataset_grows_for_15_generations():
    assert all(dataset.training.generations == 15 for dataset in experiment.DATASETS.values())


def _parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters())


def test_tinystories_starts_from_the_one_token_network_of_experiment_020_the_smallest_of_its_starts():
    starts = experiment.exp026.exp020.STARTS
    sizes = {name: _parameter_count(start.build()) for name, start in starts.items()}

    assert experiment.TINYSTORIES_START == "one_token_width4"
    assert sizes[experiment.TINYSTORIES_START] == 8196 == min(sizes.values())


class _TrainingThatRemembersItsStart:
    """Stands in for the TinyStories training of Experiment 026 and keeps the start network it was asked for."""

    def __init__(self) -> None:
        self.start = None

    def __call__(self, job, search, training, board, quick_check, start):
        self.start = start
        return {}


def test_the_tinystories_training_is_that_of_experiment_026_from_the_one_token_start(monkeypatch):
    training = _TrainingThatRemembersItsStart()
    monkeypatch.setattr(experiment.exp026, "train_tinystories", training)

    experiment.DATASETS["tinystories"].train(experiment.Job("tinystories", "loss", 0.0, 0.0025, 1), None, None, None, False)

    assert training.start == "one_token_width4"


def test_experiment_026_keeps_its_own_start_networks():
    assert experiment.exp026.TINYSTORIES_START == "convolution_width4"
    assert _parameter_count(experiment.exp026.ImageStarter(10)) == 904


def test_jobs_come_seed_by_seed_so_that_every_finished_seed_is_a_whole_grid():
    jobs = _all_jobs()

    assert [job.seed for job in jobs] == [1] * 210 + [2] * 210 + [3] * 210
    first_setting, second_setting = jobs[0], jobs[1]
    assert (first_setting.dataset, first_setting.score, first_setting.size_weight) == \
        (second_setting.dataset, second_setting.score, second_setting.size_weight)
    assert (first_setting.temperature, second_setting.temperature) == experiment.DATASETS[first_setting.dataset].temperatures


def test_the_temperatures_of_a_command_keep_only_those_runs():
    jobs = experiment.planned_jobs(["cifar10", "tinystories"], ["accuracy"], [0.0], [0.0025], [1])

    assert [(job.dataset, job.temperature) for job in jobs] == [("cifar10", 0.0025), ("tinystories", 0.0025)]


def test_every_job_command_trains_exactly_one_run():
    commands = experiment.job_commands()

    assert len(commands) == 630
    assert commands[0].startswith("python -u -m experiments.exp027_scores_size_weights_temperatures --datasets cifar10 "
                                  "--scores accuracy --size-weights 0 --temperatures 0.0025 --seeds 1")


def test_a_quick_check_trains_one_run_of_every_score_on_every_dataset_with_a_weight_of_the_size():
    jobs = experiment.quick_check_jobs(list(experiment.DATASETS), list(experiment.SCORES),
                                       list(experiment.SIZE_WEIGHTS), None)

    assert len(jobs) == 3 * 7
    assert {(job.dataset, job.score) for job in jobs} == {(dataset, score) for dataset in experiment.DATASETS
                                                          for score in experiment.SCORES}
    assert all(job.size_weight > 0 and job.seed == 1 for job in jobs)


def _run(dataset, score, size_weight, temperature, seed, measure, parameters):
    return {"dataset": dataset, "score": score, "size_weight": size_weight, "temperature": temperature, "seed": seed,
            "measure_of_the_last_epochs": measure, "parameters": parameters}


def _write_runs(output, runs):
    for run in runs:
        job = experiment.Job(run["dataset"], run["score"], run["size_weight"], run["temperature"], run["seed"])
        folder = job.folder(output)
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps(run), encoding="utf-8")


def _setting(summary, dataset, score, size_weight, temperature):
    return next(setting for setting in summary["settings"]
                if (setting["dataset"], setting["score"], setting["size_weight"], setting["temperature"])
                == (dataset, score, size_weight, temperature))


def test_the_summary_compares_a_weight_of_the_size_with_the_weight_0_of_the_same_score_and_temperature(tmp_path):
    _write_runs(tmp_path, [_run("cifar10", "accuracy", 0.0, 0.0025, seed, 0.80 + seed / 100, 200_000) for seed in (1, 2, 3)]
                + [_run("cifar10", "accuracy", 0.01, 0.0025, seed, 0.70 + seed / 100, 20_000) for seed in (1, 2, 3)])

    summary = experiment.summary(tmp_path)

    with_weight = _setting(summary, "cifar10", "accuracy", 0.01, 0.0025)["against_no_size_weight"]
    assert with_weight["smaller_with_every_seed"]
    assert with_weight["better_on_average"] == pytest.approx(-0.10)
    assert with_weight["measure"] == "costs"
    assert _setting(summary, "cifar10", "accuracy", 0.0, 0.0025)["against_no_size_weight"] is None


def test_the_summary_compares_a_score_with_the_accuracy_and_a_temperature_with_the_default_one(tmp_path):
    _write_runs(tmp_path, [
        _run("cifar10", "accuracy", 0.01, 0.0025, 1, 0.70, 30_000), _run("cifar10", "accuracy", 0.01, 0.0025, 2, 0.72, 40_000),
        _run("cifar10", "loss_gain_log", 0.01, 0.0025, 1, 0.75, 20_000), _run("cifar10", "loss_gain_log", 0.01, 0.0025, 2, 0.77, 25_000),
        _run("cifar10", "loss_gain_log", 0.01, 0.005, 1, 0.76, 50_000), _run("cifar10", "loss_gain_log", 0.01, 0.005, 2, 0.78, 60_000),
    ])

    summary = experiment.summary(tmp_path)

    at_the_default = _setting(summary, "cifar10", "loss_gain_log", 0.01, 0.0025)
    assert at_the_default["against_accuracy"]["better_on_average"] == pytest.approx(0.05)
    assert at_the_default["against_accuracy"]["smaller_with_every_seed"]
    assert at_the_default["against_default_temperature"] is None
    at_the_other = _setting(summary, "cifar10", "loss_gain_log", 0.01, 0.005)
    assert at_the_other["against_default_temperature"]["better_on_average"] == pytest.approx(0.01)
    assert not at_the_other["against_default_temperature"]["smaller_with_every_seed"]
    assert at_the_other["against_accuracy"] is None  # the accuracy has no finished run at 0.005 yet


def test_a_lower_loss_counts_as_better_on_tinystories(tmp_path):
    _write_runs(tmp_path, [_run("tinystories", "loss", 0.0, 0.0025, seed, 3.0, 70_000) for seed in (1, 2)]
                + [_run("tinystories", "loss", 0.0, 0.0005, seed, 2.5, 80_000) for seed in (1, 2)])

    lower_temperature = _setting(experiment.summary(tmp_path), "tinystories", "loss", 0.0, 0.0005)

    assert lower_temperature["against_default_temperature"]["better_on_average"] == pytest.approx(0.5)


def test_the_summary_of_a_running_experiment_already_holds_the_finished_runs(tmp_path):
    _write_runs(tmp_path, [_run("cifar100", "accuracy", 0.0, 0.0025, 1, 0.47, 5_000),
                           _run("cifar100", "accuracy_log", 0.0, 0.0025, 1, 0.46, 4_000)])

    summary = experiment.summary(tmp_path)

    assert (summary["status"], summary["done"], summary["total"]) == ("running", 2, 630)
    assert len(summary["runs"]) == 2 and len(summary["settings"]) == 2
    assert _setting(summary, "cifar100", "accuracy_log", 0.0, 0.0025)["against_accuracy"]["seeds"] == [1]


def test_the_runs_of_a_quick_check_are_not_counted_as_runs_of_the_experiment(tmp_path):
    _write_runs(tmp_path / "quick_check", [_run("cifar100", "accuracy", 0.05, 0.0025, 1, 0.5, 800)])

    assert experiment.summary(tmp_path)["done"] == 0


def _fail_if_trained(*arguments):
    pytest.fail("a finished run was trained again")


def test_a_finished_run_is_not_trained_again(tmp_path, monkeypatch):
    _write_runs(tmp_path, [_run("cifar10", "accuracy", 0.0, 0.0025, 1, 0.7, 1000)])
    monkeypatch.setattr(experiment, "train", _fail_if_trained)

    experiment.run_jobs([experiment.Job("cifar10", "accuracy", 0.0, 0.0025, 1)], tmp_path, quick_check=False)


def _result_without_training(job, folder, training, quick_check):
    return {**_run(job.dataset, job.score, job.size_weight, job.temperature, job.seed, 0.6, 2_000),
            "judged_by": "val_acc", "seconds": 1}


def _no_code_version():
    return "not read in this test"


def test_every_finished_run_is_published_at_once_and_the_summary_can_be_built_while_others_still_run(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "train", _result_without_training)
    monkeypatch.setattr(experiment.exp026, "code_version", _no_code_version)
    jobs = [experiment.Job("cifar100", "accuracy", 0.0, 0.0025, 1), experiment.Job("cifar100", "accuracy", 0.0, 0.005, 1)]

    experiment.run_jobs(jobs[:1], tmp_path, quick_check=False)

    progress = json.loads((jobs[0].folder(tmp_path) / "progress.json").read_text(encoding="utf-8"))
    assert progress["status"] == "finished" and progress["run"] == jobs[0].name
    assert (jobs[0].folder(tmp_path) / "run.json").exists()
    after_the_first = experiment.summary(tmp_path)
    assert (after_the_first["status"], after_the_first["done"]) == ("running", 1)

    experiment.run_jobs(jobs, tmp_path, quick_check=False)

    assert experiment.summary(tmp_path)["done"] == 2


def test_jobs_write_only_into_the_folders_of_their_own_runs_so_parallel_jobs_share_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment, "train", _result_without_training)
    monkeypatch.setattr(experiment.exp026, "code_version", _no_code_version)
    job = experiment.Job("cifar100", "accuracy", 0.0, 0.0025, 1)

    experiment.run_jobs([job], tmp_path, quick_check=False)

    written = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert written and all(job.folder(tmp_path) in path.parents for path in written)
    assert not list(tmp_path.rglob("*.tmp"))


class _ProcessNumber:
    """Stands in for os.getpid: the number of a process."""

    def __init__(self, number: int) -> None:
        self.number = number

    def __call__(self) -> int:
        return self.number


def test_two_processes_that_write_the_same_file_use_different_temporary_files(tmp_path, monkeypatch):
    names = []
    for number in (101, 202):
        monkeypatch.setattr(experiment.exp026.os, "getpid", _ProcessNumber(number))
        names.append(experiment.exp026.temporary_file_of_this_process(tmp_path / "summary.json").name)

    assert names == ["summary.json.101.tmp", "summary.json.202.tmp"]


def test_write_json_leaves_the_data_and_no_temporary_file(tmp_path):
    experiment.exp026.write_json(tmp_path / "progress.json", {"status": "running"})

    assert json.loads((tmp_path / "progress.json").read_text(encoding="utf-8")) == {"status": "running"}
    assert [path.name for path in tmp_path.iterdir()] == ["progress.json"]


def test_the_first_generation_check_says_how_far_the_start_network_gets_and_whether_its_curve_is_flat():
    history = {"train_acc": [0.20, 0.30, 0.40, 0.41, 0.42, 0.43, 0.44, 0.45], "val_acc": [0.44], "val_loss": [1.5],
               "param_count": [904] * 8}

    check = experiment.first_generation_check(history, "cifar10", epochs=8)

    assert check["training_accuracy_at_the_end"] == 0.45
    assert check["points_added_by_the_last_epochs"] == pytest.approx(5.0)  # from the third epoch to the eighth
    assert (check["parameters"], check["last_epochs"]) == (904, 5)
