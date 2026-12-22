"""Experiment 036: the data and the network of the part add_neurons, what is saved of a run, and the comparisons."""

import json
import sys

import pytest
import torch
from torch.utils.data import DataLoader, Subset

import growingnn as gnn
from experiments import train_cifar10_exp036_add_neurons_regression as experiment


# ---------------------------------------------------------------- data and network

def test_a_batch_is_read_at_once_and_keeps_every_image_with_its_label():
    labels = torch.arange(20) % 10
    images = labels.float().view(-1, 1, 1, 1).expand(-1, 3, 32, 32)
    loader = DataLoader(Subset(experiment.ImagesOnTheDevice(images, labels), range(3, 15)), batch_size=8, shuffle=True)

    batches = list(loader)

    assert [len(wanted) for _, wanted in batches] == [8, 4]
    assert all(torch.equal(pictures[:, 0, 0, 0].long(), wanted) for pictures, wanted in batches)


def test_every_augmented_image_is_a_shifted_and_sometimes_flipped_part_of_the_image():
    torch.manual_seed(0)
    columns = torch.arange(1, 33).float().expand(1, 1, 32, 32)  # every column has its own number

    augmented = experiment.random_crop_and_flip(columns.repeat(64, 3, 1, 1))

    assert augmented.shape == (64, 3, 32, 32)
    steps = augmented[:, 0, 16, 12:20].diff(dim=1)  # in the middle no padding is left
    assert set(steps.unique().tolist()) == {-1.0, 1.0}
    assert (steps == steps[:, :1]).all()


def names_of_the_offered_actions(model: torch.nn.Module) -> set[str]:
    captured = gnn.capture_model(model, (1, 3, 32, 32))
    return {type(action).__name__ for action in gnn.list_candidate_actions(captured, gnn.Actions(shrink=False, dropout=False))}


def test_the_search_is_offered_add_neurons_only_in_the_part_add_neurons():
    assert "AddNeurons" in names_of_the_offered_actions(experiment.NetworkWithDenseLayers())
    assert "AddNeurons" not in names_of_the_offered_actions(experiment.regression.ResidualStarter())


# ---------------------------------------------------------------- what is saved of a run

def test_an_action_gets_the_accuracy_and_size_after_the_generation_that_trained_the_grown_network():
    history = {"val_acc": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], "param_count": [10, 10, 20, 20, 30, 30],  # 3 generations of 2 epochs
               "action_generation": [0, 1], "action_name": ["AddNeurons", "WidenConv"], "action_from": ["dense1", "conv1"], "action_to": ["2.0", "channels"],
               "action_val_acc_before": [0.2, 0.4], "action_val_acc_after": [0.19, 0.4]}

    first, second = experiment.actions_and_what_followed(history, epochs=2)

    assert first == {"generation": 0, "name": "AddNeurons", "from": "dense1", "to": "2.0", "validation_accuracy_before": 0.2,
                     "validation_accuracy_right_after": 0.19, "validation_accuracy_after_training": 0.4, "parameters_after": 20}
    assert (second["validation_accuracy_after_training"], second["parameters_after"]) == (0.6, 30)


def test_the_measurements_of_all_searches_are_added_up(tmp_path):
    for generation, visits in enumerate(([1, 2], [3])):
        experiment.regression.write_json(tmp_path / f"simulations/simulation_gen_{generation}.json", {"candidates": [{"visits": count} for count in visits]})

    assert experiment.measurements_of_the_searches(tmp_path) == 6


# ---------------------------------------------------------------- comparisons

@pytest.mark.parametrize("now, verdict", [
    ([0.70, 0.72, 0.71], "better"), ([0.50, 0.52, 0.51], "worse"), ([0.70, 0.50, 0.62], "no clear difference"), ([0.61, 0.615, 0.65], "no clear difference"), ([0.70], None)])
def test_the_verdict_needs_a_difference_of_more_than_two_standard_errors(now, verdict):
    assert experiment.compared(dict(enumerate(now, 1)), {1: 0.60, 2: 0.61, 3: 0.62})["verdict"] == verdict


def test_the_earlier_runs_give_the_same_answer_as_their_report():
    earlier = experiment.EARLIER_ADD_NEURONS_RUNS
    found = experiment.compared(earlier["20 December"], earlier["before AddNeurons made copies"])

    assert found["mean"] == pytest.approx(0.052, abs=0.001)
    assert found["verdict"] == "better"


def finished_regression(accuracy: float) -> dict:
    return {"seed": 1, "mean_validation_accuracy_of_last_epochs": accuracy, "final_test_accuracy": 0.8, "parameters": 1000, "measurements": 700, "seconds": 60}


@pytest.mark.parametrize("accuracy, good", [(0.80, True), (0.778, True), (0.77, False)])
def test_the_regression_is_good_until_two_points_below_the_lowest_earlier_run(tmp_path, accuracy, good):
    experiment.regression.write_json(tmp_path / "regression/seed_1/run.json", finished_regression(accuracy))

    assert experiment.results_so_far(tmp_path)["regression"]["runs"][0]["good"] is good


# ---------------------------------------------------------------- the whole script

def finished_add_neurons(seed: int, folder) -> dict:
    return {"seed": seed, "final_test_accuracy": 0.80 + seed / 1000, "parameters": 1000, "actions": []}


def regression_that_fails(seed: int, folder) -> dict:
    raise RuntimeError("the computer went to sleep")


def regression_with_a_low_accuracy(seed: int, folder) -> dict:
    return finished_regression(0.75)


def test_a_stopped_experiment_keeps_its_finished_runs_and_goes_on_from_there(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(experiment, "train_add_neurons", finished_add_neurons)
    monkeypatch.setattr(experiment, "train_regression", regression_that_fails)
    monkeypatch.setattr(sys, "argv", ["exp036", "--output", str(tmp_path)])
    with pytest.raises(RuntimeError, match="sleep"):
        experiment.main()
    stopped = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert (stopped["status"], stopped["done"], stopped["total"]) == ("failed", 5, 6)
    assert stopped["add_neurons"]["compared_with"]["before AddNeurons made copies"]["verdict"] == "better"

    monkeypatch.setattr(experiment, "train_regression", regression_with_a_low_accuracy)
    experiment.main()

    log = capsys.readouterr().out
    assert log.count("SKIP add_neurons") == 5
    assert "RESULT add_neurons, now against 20 December: +3.7" in log
    assert "RESULT regression, seed 1: validation 75.0%" in log and "NOT GOOD (good from 77.7%)" in log
    assert json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))["status"] == "complete"
