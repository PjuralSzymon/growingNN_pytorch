"""Experiment 044 grows three start networks with the search, without and with the attention step
and the feed-forward step, and publishes every run as it finishes."""

import json
import sys

import pytest
import torch

import experiments.exp044_tinystories_attention_and_feed_forward_actions as experiment
import growingnn as gnn

TINY = experiment.Settings(generations=3, generation_epochs=1, epoch_windows=32, search_seconds=1.0,
                           simulation_set_windows=16)
OLD, NEW = experiment.OLD_ACTIONS, experiment.NEW_ACTIONS


def _save_fake_tokens(folder, stories=200, story_length=60):
    folder.mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(0)
    for name in experiment.SPLITS:
        stream = torch.randint(0, experiment.VOCABULARY_SIZE, (stories * story_length,), generator=generator)
        torch.save({"stream": stream.to(torch.int16), "story_starts": torch.arange(stories) * story_length},
                   folder / f"{name}_tokens.pt")


def _with_tiny_training(monkeypatch, tmp_path):
    _save_fake_tokens(tmp_path / "data")
    monkeypatch.setattr(experiment, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(experiment, "BATCH_SIZE", 16)
    monkeypatch.setattr(experiment, "FULL_LENGTH", TINY)


def _result(start, actions, seed, loss, new_actions_chosen=0):
    return {"name": f"{start}_{actions}_seed{seed}", "start": start, "actions": actions, "seed": seed,
            "final_validation_loss": loss, "final_test_loss": loss, "parameters": 1000,
            "new_actions_chosen": new_actions_chosen}


def _by_name(results):
    return {result["name"]: result for result in results}


def _candidate_kinds(start, actions):
    captured = gnn.capture_model(experiment.STARTS[start].build(), (1, experiment.SEQUENCE_LENGTH), torch.long)
    return {type(action).__name__ for action in gnn.list_candidate_actions(captured, experiment.ACTIONS[actions])}


def test_the_three_starts_go_from_a_network_that_reads_one_token_to_a_medium_one():
    sizes = {name: experiment.parameter_count(start.build()) for name, start in experiment.STARTS.items()}

    assert sizes == {"one_token_width4": 8_196, "convolution_width4": 8_328, "convolution_width32": 72_896}


@pytest.mark.parametrize("start", list(experiment.STARTS))
def test_the_two_kinds_of_runs_differ_only_in_the_new_actions(start):
    old, new = _candidate_kinds(start, OLD), _candidate_kinds(start, NEW)

    assert not old & set(experiment.NEW_ACTION_KINDS)
    assert new - old == set(experiment.NEW_ACTION_KINDS)
    assert old <= new


@pytest.mark.parametrize("start, old, new", [
    ("one_token_width4", 1, 3), ("convolution_width4", 86, 92), ("convolution_width32", 93, 99)])
def test_the_search_starts_with_the_numbers_of_candidates_the_docstring_gives(start, old, new):
    counts = [experiment.candidate_count(experiment.STARTS[start], experiment.ACTIONS[kind]) for kind in (OLD, NEW)]

    assert counts == [old, new]


def test_every_start_runs_without_and_with_the_new_actions_on_three_seeds():
    runs = experiment.planned_runs(list(experiment.STARTS), list(experiment.ACTIONS), list(experiment.SEEDS))

    assert len(runs) == 18
    assert [run.name for run in runs[:6]] == [
        "one_token_width4_old_actions_seed1", "one_token_width4_new_actions_seed1",
        "convolution_width4_old_actions_seed1", "convolution_width4_new_actions_seed1",
        "convolution_width32_old_actions_seed1", "convolution_width32_new_actions_seed1"]


@pytest.mark.parametrize("losses, reference, is_better", [
    ((2.80, 2.85, 2.80), (2.90, 2.90, 2.90), True),  # lower with every seed, by 0.083 on average
    ((2.80, 2.91, 2.80), (2.90, 2.90, 2.90), False),  # higher with one seed
    ((2.89, 2.89, 2.89), (2.90, 2.90, 2.90), False),  # lower, but by less than 0.02
    ((2.80, 2.80), (2.90, 2.90, 2.90), None),  # one seed is still missing
    ((2.80, 2.85, 2.80), (2.90, 2.90), None),  # the reference of one seed is still missing
])
def test_new_actions_help_only_when_lower_with_every_seed_and_by_enough(losses, reference, is_better):
    runs = [_result("convolution_width4", NEW, seed, loss) for seed, loss in enumerate(losses, start=1)]
    reference_runs = [_result("convolution_width4", OLD, seed, loss) for seed, loss in enumerate(reference, start=1)]

    compared = experiment.compared_with_the_reference(runs, reference_runs, experiment.SEEDS)

    assert compared["is_better"] is is_better


def test_each_start_is_compared_with_its_own_runs_without_the_new_actions():
    results = [_result("convolution_width4", OLD, seed, 3.30) for seed in (1, 2, 3)]
    results += [_result("convolution_width4", NEW, seed, loss, chosen)
                for seed, loss, chosen in ((1, 3.10, 2), (2, 3.20, 0), (3, 3.25, 1))]
    results += [_result("one_token_width4", OLD, 1, 3.50), _result("one_token_width4", NEW, 1, 3.51, 1)]

    comparison = experiment.comparison_by_start(_by_name(results))

    assert list(comparison) == ["one_token_width4", "convolution_width4"]
    with_new = comparison["convolution_width4"][NEW]
    assert with_new["is_better"] is True
    assert with_new["mean_validation_loss_minus_reference"] == pytest.approx(-0.1167, abs=1e-4)
    assert with_new["new_actions_chosen_by_seed"] == {1: 2, 2: 0, 3: 1}
    assert comparison["convolution_width4"][OLD]["is_better"] is None  # the reference is compared with nothing
    assert comparison["convolution_width4"][OLD]["mean_final_validation_loss"] == pytest.approx(3.30)
    assert comparison["one_token_width4"][NEW]["is_better"] is None  # two seeds are missing
    assert comparison["one_token_width4"][NEW]["validation_loss_minus_reference_by_seed"] == {1: pytest.approx(0.01)}


@pytest.mark.parametrize("losses_with_new_actions, verdict", [
    ({"one_token_width4": 3.0, "convolution_width4": 3.0, "convolution_width32": 3.0}, True),
    ({"one_token_width4": 3.0, "convolution_width4": 3.4, "convolution_width32": 3.0}, False),
    ({"one_token_width4": 3.0, "convolution_width4": 3.0}, None),  # one start has not run yet
    ({"one_token_width4": 3.4}, False),  # one start that did not help settles it
])
def test_the_new_actions_must_help_from_every_start(losses_with_new_actions, verdict):
    results = [_result(start, kind, seed, 3.30 if kind == OLD else loss)
               for start, loss in losses_with_new_actions.items() for kind in (OLD, NEW) for seed in experiment.SEEDS]

    comparison = experiment.comparison_by_start(_by_name(results))

    assert experiment.new_actions_help_from_every_start(comparison) is verdict


def test_generation_rows_hold_the_network_at_the_end_of_each_generation():
    history = {"generation": [0, 1], "lr": [0.01, 0.009, 0.005, 0.001], "param_count": [10, 10, 30, 30],
               "val_loss": [4.0, 3.5, 3.2, 3.0], "test_loss": [3.6, 3.1],
               "action_generation": [0], "action_name": ["AddResAttentionLayer"], "action_from": ["add_3"],
               "action_to": ["res_attention_0"]}

    rows = experiment.generation_rows(history, generation_epochs=2)

    assert rows == [
        {"generation": 0, "epochs": 2, "learning_rate": 0.009, "parameters": 10, "validation_loss": 3.5,
         "test_loss": 3.6, "action": "AddResAttentionLayer add_3 -> res_attention_0"},
        {"generation": 1, "epochs": 4, "learning_rate": 0.001, "parameters": 30, "validation_loss": 3.0,
         "test_loss": 3.1, "action": None}]
    assert [experiment.is_new_action(row["action"]) for row in rows] == [True, False]


@pytest.mark.parametrize("start", ["one_token_width4", "convolution_width4"])
def test_a_tiny_job_lets_the_search_choose_and_counts_the_new_actions(monkeypatch, tmp_path, start):
    _with_tiny_training(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["exp044", "--starts", start, "--actions", NEW, "--seeds", "1",
                                      "--job", "first", "--output", str(tmp_path / "out")])

    experiment.main()

    name = f"{start}_new_actions_seed1"
    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    run = summary["runs"][name]
    history = json.loads((tmp_path / "out" / "first" / name / "history.json").read_text(encoding="utf-8"))
    actions = [row["action"] for row in run["generations"]]
    assert (summary["status"], summary["done"], summary["total"]) == ("complete", 1, 1)
    assert summary["jobs"]["first"]["status"] == "complete"
    assert run["starting_parameters"] == experiment.parameter_count(experiment.STARTS[start].build())
    assert len(actions) == TINY.generations and actions[-1] is None  # no search after the last generation
    assert all(action is not None for action in actions[:-1])
    assert run["new_actions_chosen"] == sum(experiment.is_new_action(action) for action in actions)
    assert summary["starts"][start][NEW]["new_actions_chosen_by_seed"] == {"1": run["new_actions_chosen"]}
    assert summary["starts"][start][NEW]["is_better"] is None  # no run without the new actions yet
    assert summary["new_actions_help_from_every_start"] is None
    assert len(history["validation_loss"]) == len(history["parameters"]) == TINY.generations
    assert (tmp_path / "out" / "first" / "code_version.json").is_file()


def test_the_quick_check_writes_into_its_own_folder(monkeypatch, tmp_path):
    _with_tiny_training(monkeypatch, tmp_path)
    monkeypatch.setattr(experiment, "QUICK_CHECK", TINY)
    monkeypatch.setattr(sys, "argv", ["exp044", "--starts", "convolution_width4", "--actions", OLD, "--seeds", "1",
                                      "--quick-check", "--output", str(tmp_path / "out")])

    experiment.main()

    assert (tmp_path / "out" / "quick_check" / "all" / "convolution_width4_old_actions_seed1" / "run.json").is_file()
    assert not (tmp_path / "out" / "summary.json").exists()


class _FakeTraining:
    """Stands in for the training of a run: returns a result at once, and on the run named
    *look_at* first reads what the job has published so far."""

    def __init__(self, output, look_at=None, fail_on=None):
        self.output, self.look_at, self.fail_on = output, look_at, fail_on
        self.trained, self.seen = [], None

    def train(self, run, tokens, folder, settings):
        if run.name == self.look_at:
            self.seen = (json.loads((self.output / "summary.json").read_text(encoding="utf-8")),
                         json.loads((self.output / "first" / "progress.json").read_text(encoding="utf-8")))
        if run.name == self.fail_on:
            raise RuntimeError("stopped")
        self.trained.append(run.name)
        return {"generations": [], "parameters": 1000, "final_validation_loss": 3.0 - 0.1 * len(self.trained),
                "final_test_loss": 3.0, "new_actions_chosen": 0}


def _job(monkeypatch, tmp_path, name, starts, training):
    monkeypatch.setattr(experiment, "train_growing_run", training.train)
    monkeypatch.setattr(experiment, "tinystories_tokens", dict)
    return experiment.Job(tmp_path / "out", name, experiment.planned_runs(starts, [OLD, NEW], [1]), TINY)


def test_a_running_job_already_shows_its_finished_runs(monkeypatch, tmp_path):
    training = _FakeTraining(tmp_path / "out", look_at="convolution_width4_new_actions_seed1")
    job = _job(monkeypatch, tmp_path, "first", ["convolution_width4"], training)

    job.run()

    summary, progress = training.seen
    assert (progress["status"], progress["done"], progress["total"]) == ("running", 1, 2)
    assert progress["running"] == "convolution_width4_new_actions_seed1"
    assert (summary["status"], summary["done"], summary["total"]) == ("running", 1, 2)
    assert list(summary["runs"]) == ["convolution_width4_old_actions_seed1"]
    assert summary["starts"]["convolution_width4"][OLD]["seeds"] == [1]


def test_a_second_job_adds_its_runs_to_the_same_summary_and_a_restart_trains_nothing_twice(monkeypatch, tmp_path):
    first = _FakeTraining(tmp_path / "out")
    job = _job(monkeypatch, tmp_path, "first", ["one_token_width4"], first)
    job.run()
    job.publish("complete")
    second = _FakeTraining(tmp_path / "out", fail_on="convolution_width4_new_actions_seed1")
    job = _job(monkeypatch, tmp_path, "second", ["convolution_width4"], second)
    with pytest.raises(RuntimeError):
        job.run()
    job.publish("failed")
    restarted = _FakeTraining(tmp_path / "out")
    job = _job(monkeypatch, tmp_path, "second", ["convolution_width4"], restarted)
    job.run()
    job.publish("complete")

    summary = json.loads((tmp_path / "out" / "summary.json").read_text(encoding="utf-8"))
    assert second.trained == ["convolution_width4_old_actions_seed1"]
    assert restarted.trained == ["convolution_width4_new_actions_seed1"]
    assert (summary["status"], summary["done"], summary["total"]) == ("complete", 4, 4)
    assert sorted(summary["jobs"]) == ["first", "second"]
