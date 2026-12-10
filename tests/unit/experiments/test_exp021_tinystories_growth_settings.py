"""Experiment 021 chooses its settings stage by stage by rules fixed before the run, never limits
the network's size, keeps to its time budget, and publishes its results while it runs."""

import json
from types import SimpleNamespace

import pytest

import experiments.exp021_tinystories_growth_settings as experiment
import growingnn as gnn

HOUR = 3600


class _FakeTraining:
    """Stands in for ``train_run``: every run takes *hours* and ends as *outcome* says."""

    def __init__(self, monkeypatch, outcome, hours=1.0):
        self.outcome, self.hours, self.now, self.trained = outcome, hours, 1_800_000_000.0, []
        monkeypatch.setattr(experiment, "train_run", self.train_run)
        monkeypatch.setattr(experiment, "time", SimpleNamespace(time=lambda: self.now))

    def train_run(self, setting, folder):
        self.trained.append(setting)
        self.now += self.hours * HOUR
        validation_loss, parameters = self.outcome(setting)
        return {"name": setting.name, "setting": experiment.asdict(setting), "parameters": parameters,
                "within_parameter_goal": parameters <= experiment.PARAMETER_GOAL, "context_tokens": 3,
                "final_validation_loss": validation_loss, "final_test_loss": validation_loss,
                "final_test_loss_per_paper_token": validation_loss * experiment.TOKENS_PER_PAPER_TOKEN}


def _outcome(setting):
    """AdamW at 0.003 trains best, attention helps, a constant learning rate does not, and a higher
    parameter weight gives a smaller and slightly worse network."""
    loss = 2.5
    loss -= 0.3 if (setting.optimizer, setting.learning_rate) == ("adamw", 0.003) else 0.0
    loss -= 0.2 if "attention" in setting.network else 0.0
    loss -= 0.05 if "positions" in setting.network else 0.0
    loss += 0.1 if setting.schedule == "constant_then_cosine" else 0.0
    loss += {0.0: 0.0, 0.1: 0.01, 0.5: 0.2}[setting.parameters_weight]
    loss -= 0.1 if setting.epochs == experiment.FINAL_EPOCHS else 0.0
    parameters = {0.0: 600_000, 0.1: 350_000, 0.5: 90_000}[setting.parameters_weight]
    return loss + 0.001 * setting.seed, parameters if setting.grows else 378_816


def _run(tmp_path, seeds=(1, 2)):
    current = experiment.Experiment(tmp_path)
    experiment.run_stages(current, list(seeds))
    current.publish("complete")
    return current, json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))


def test_each_stage_passes_its_winner_on_and_the_final_runs_two_seeds(monkeypatch, tmp_path):
    training = _FakeTraining(monkeypatch, _outcome)

    _, summary = _run(tmp_path)

    final = [experiment.Setting(**summary["runs"][name]["setting"]) for name in summary["stages"]["6 final"]["runs"]]
    assert [setting.seed for setting in final] == [1, 2]
    assert {(setting.network, setting.optimizer, setting.learning_rate, setting.schedule,
             setting.parameters_weight, setting.epochs) for setting in final} == {
        ("width4_attention_positions", "adamw", 0.003, "cosine", 0.1, experiment.FINAL_EPOCHS)}
    assert (summary["status"], summary["done"], summary["total"]) == ("complete", 17, 17)
    assert len(training.trained) == 17  # the winner of one stage is never trained again in the next
    assert summary["final_within_parameter_goal"] is True
    assert summary["mean_final_test_loss"] == pytest.approx(1.8615)


def test_no_run_is_limited_to_the_parameter_goal_and_a_missed_goal_is_reported(monkeypatch, tmp_path):
    def always_too_large(setting):
        loss, _ = _outcome(setting)
        return loss, {0.0: 900_000, 0.1: 700_000, 0.5: 650_000}[setting.parameters_weight]

    _FakeTraining(monkeypatch, always_too_large)

    _, summary = _run(tmp_path)

    final = [summary["runs"][name] for name in summary["stages"]["6 final"]["runs"]]
    assert {run["setting"]["parameters_weight"] for run in final} == {0.5}  # the smallest network
    assert "size goal is missed" in summary["stages"]["5 parameter weight in the search score"]["decision"]
    assert summary["final_within_parameter_goal"] is False
    assert "over the goal" in summary["stages"]["6 final"]["decision"]


def test_stage_5_gives_way_to_the_final_when_time_is_short(monkeypatch, tmp_path):
    _FakeTraining(monkeypatch, _outcome, hours=7.0)  # stages 1 to 4 take 91 hours
    monkeypatch.setattr(experiment, "BUDGET_HOURS", 120)  # 29 left: a stage 5 run and the final need 32.7

    _, summary = _run(tmp_path)

    assert len(summary["stages"]["5 parameter weight in the search score"]["skipped"]) == 2
    final = [summary["runs"][name]["setting"] for name in summary["stages"]["6 final"]["runs"]]
    assert {(setting["parameters_weight"], setting["epochs"]) for setting in final} == {(0.0, experiment.FINAL_EPOCHS)}
    assert (summary["done"], summary["total"]) == (15, 15)


def test_the_final_falls_back_to_the_growth_run_that_exists_when_time_is_out(monkeypatch, tmp_path):
    training = _FakeTraining(monkeypatch, _outcome, hours=7.0)
    monkeypatch.setattr(experiment, "BUDGET_HOURS", 100)  # 9 hours left after stage 4

    _, summary = _run(tmp_path)

    final = [summary["runs"][name]["setting"] for name in summary["stages"]["6 final"]["runs"]]
    assert [(setting["epochs"], setting["seed"]) for setting in final] == [(experiment.GROWTH_EPOCHS, 1),
                                                                         (experiment.GROWTH_EPOCHS, 2)]
    assert [setting.seed for setting in training.trained].count(2) == 1  # seed 1 was a stage 3 run
    assert (summary["done"], summary["total"]) == (14, 14)


def test_the_attention_start_is_skipped_when_attention_gained_too_little(monkeypatch, tmp_path):
    def attention_gains_little(setting):
        loss, parameters = _outcome(setting)
        return loss + (0.24 if "attention" in setting.network else 0.0), parameters

    training = _FakeTraining(monkeypatch, attention_gains_little)

    _, summary = _run(tmp_path)

    assert [skipped["run"] for skipped in summary["stages"]["3 starting network"]["skipped"]] == [
        "width4_attention_positions_adamw_lr0.003_300ep_cosine_weight0_seed1"]
    assert not any("attention" in setting.network and setting.grows for setting in training.trained)
    assert summary["stages"]["3 starting network"]["decision"] == "start from width4"


def test_a_restarted_experiment_reuses_finished_runs_and_shows_progress_while_running(monkeypatch, tmp_path):
    first = _FakeTraining(monkeypatch, _outcome)
    seen = []

    def stop_in_stage_3(setting, folder):
        if setting.grows:
            seen.append(json.loads((tmp_path / "progress.json").read_text(encoding="utf-8")))
            raise KeyboardInterrupt
        return first.train_run(setting, folder)

    monkeypatch.setattr(experiment, "train_run", stop_in_stage_3)
    with pytest.raises(KeyboardInterrupt):
        _run(tmp_path)
    assert (seen[0]["status"], seen[0]["done"], seen[0]["total"]) == ("running", 9, 17)
    assert seen[0]["running"] == "width4_adamw_lr0.003_300ep_cosine_weight0_seed1"

    second = _FakeTraining(monkeypatch, _outcome)
    _, summary = _run(tmp_path)

    assert len(second.trained) == 8 and all(setting.grows for setting in second.trained)
    assert (summary["done"], summary["total"]) == (17, 17)


def test_a_diverged_run_never_wins():
    runs = [{"final_validation_loss": float("nan")}, {"final_validation_loss": 2.4}]

    assert experiment.lowest_validation_loss(runs) is runs[1]
    assert not experiment.clearly_better(runs[0], runs[1])


def test_a_new_value_must_be_clearly_better_to_replace_the_plain_one():
    plain = {"final_validation_loss": 2.00}

    assert experiment.clearly_better({"final_validation_loss": 1.97}, plain)
    assert not experiment.clearly_better({"final_validation_loss": 1.99}, plain)


def test_stage_5_takes_the_smallest_network_near_the_best_within_the_goal():
    def run(loss, parameters):
        return {"final_validation_loss": loss, "parameters": parameters,
                "within_parameter_goal": parameters <= experiment.PARAMETER_GOAL}

    large, near, small = run(1.80, 620_000), run(1.90, 300_000), run(1.915, 200_000)

    assert experiment.smallest_network_near_the_best([large, near, small, run(2.3, 90_000)]) is small
    assert experiment.smallest_network_near_the_best([large, run(1.85, 700_000)]) is large


def test_the_trainings_of_a_run_follow_its_schedule():
    recipe = experiment.Setting("width4", "sgd", 0.3, 300)
    end = 0.3 / experiment.LEARNING_RATE_FALL
    cosine = gnn.Cosine(start=0.3, end=end)

    assert experiment.replace(recipe, grows=False, epochs=30).trainings() == [(1, 30, cosine)]
    assert recipe.trainings() == [(30, 10, gnn.Cosine(start=0.3, end=end, epochs=300))]
    assert experiment.replace(recipe, schedule="constant_then_cosine").trainings() == [(24, 10, 0.3), (1, 60, cosine)]
    assert experiment.replace(recipe, stops_after=100).trainings() == [
        (10, 10, gnn.Cosine(start=0.3, end=end, epochs=300))]
    assert sum(generations * epochs for generations, epochs, _ in
               experiment.replace(recipe, epochs=550, schedule="constant_then_cosine").trainings()) == 550


def test_generation_rows_hold_the_network_at_the_end_of_each_generation():
    history = {"generation": [0, 1], "param_count": [10, 10, 14, 14], "val_loss": [3.0, 2.9, 2.8, 2.7],
               "test_loss": [2.95, 2.75], "action_generation": [0], "action_name": ["AddNeurons"],
               "action_from": ["fc1"], "action_to": ["1.5"]}

    assert experiment.generation_rows(history, epochs=2, epochs_before=20) == [
        {"epochs": 22, "parameters": 10, "validation_loss": 2.9, "test_loss": 2.95, "action": "AddNeurons fc1 -> 1.5"},
        {"epochs": 24, "parameters": 14, "validation_loss": 2.7, "test_loss": 2.75, "action": None}]


def test_the_starting_networks_have_the_planned_sizes_and_contexts():
    def size_and_context(network):
        model = experiment.GrowableLFM(**experiment.NETWORKS[network])
        return sum(p.numel() for p in model.parameters()), experiment.context_tokens(model, network)

    assert size_and_context("width4") == (8_328, 3)
    assert size_and_context("width4_attention") == (8_396, 256)
    assert size_and_context("width8") == (16_880, 3)
    assert size_and_context("six_blocks_kernel3") == (378_816, 13)
    assert size_and_context("six_blocks_kernel7") == (380_352, 37)
