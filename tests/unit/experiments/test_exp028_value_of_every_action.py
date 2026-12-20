"""Experiment 028 measures every action of a network as the library trains and scores it, and goes on after a stop."""

import copy
import json

import pytest
import torch
from torch import nn

import experiments.exp028_value_of_every_action as experiment
import growingnn as gnn
from growingnn.training.gradient_descent import gradient_descent

SIZES = experiment.Sizes(generations=(0, 1), epochs=1, actions=2, values_measured_twice=1, scoring_seeds=2,
                         scoring_epochs=2, children=1, child_scoring_epochs=2)
WIDENING = ["(WidenConvAction:['block_conv','channels',16])"]


@pytest.fixture
def data():
    torch.manual_seed(0)
    images, labels = torch.randn(24, 3, 32, 32), torch.arange(24) % 10
    batches = experiment.ShuffledBatches(images, labels, 8)
    return experiment.Data(batches, batches, experiment.ValidationImages(images, labels, torch.arange(24) % 3))


def _measured_lines(folder):
    return [json.loads(line) for line in (folder / "measurements.jsonl").read_text(encoding="utf-8").splitlines()]


def test_the_training_is_the_one_of_the_library(data):
    model = experiment.regression.ResidualStarter()
    same_model = copy.deepcopy(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(same_model.parameters(), lr=0.1, momentum=0.9, weight_decay=0.0001)

    torch.manual_seed(3)
    curve = experiment.train(model, data.training, range(2), data.validation, average_weights=True)
    torch.manual_seed(3)
    _, history = gradient_descent(same_model, 2, data.training, [(data.validation.images, data.validation.labels)],
                                  criterion, gnn.Cosine(0.1, 0.001, 450).scheduler(300), optimizer=optimizer,
                                  max_grad_norm=1.0, quiet=True)

    for weights, expected in zip(model.state_dict().values(), same_model.state_dict().values()):
        torch.testing.assert_close(weights, expected)
    assert [epoch["train_loss"] for epoch in curve] == pytest.approx(history["train_loss"], abs=1e-4)
    assert [sum(epoch["accuracy"]) / 3 for epoch in curve] == pytest.approx(history["val_acc"], abs=1e-4)
    assert [sum(epoch["loss"]) / 3 for epoch in curve] == pytest.approx(history["val_loss"], abs=1e-4)


def test_the_learning_rate_is_the_one_of_the_regression():
    schedule = gnn.Cosine(start=0.1, end=0.001, epochs=450).scheduler(300)

    expected = [schedule.alpha_scheduler(epoch % 30, 30) for epoch in range(300)]
    assert [experiment.learning_rate(epoch) for epoch in range(300)] == pytest.approx(expected)


def test_the_validation_images_outside_the_simulation_set_are_split_into_halves():
    parts = experiment.parts_of_validation_images(11, [2, 5, 7])

    assert (parts == 0).nonzero().flatten().tolist() == [2, 5, 7]
    assert torch.bincount(parts).tolist() == [3, 4, 4]


def test_a_network_is_measured_completely_and_a_rerun_measures_only_what_is_missing(data, tmp_path):
    experiment.NetworkMeasurements(experiment.GrownNetwork(1, WIDENING, "cpu"), data, SIZES, tmp_path).run()

    folder = tmp_path / "network_1/generation_1"
    lines = _measured_lines(folder)
    assert sorted((line["kind"], line["action"], line["seed"]) for line in lines) == sorted([
        ("child", 0, 0), ("child", 1, 0),
        ("score", 0, 0), ("score", 0, 1), ("score", 1, 0), ("score", 1, 1),
        ("value", -1, 0), ("value", -1, 1), ("value", 0, 0), ("value", 0, 1), ("value", 1, 0)])
    assert {line["kind"]: len(line["curve"]) for line in lines} == {"score": 2, "value": 1, "child": 2}
    assert json.loads((tmp_path / "network_1/progress.json").read_text())["status"] == "complete"

    (folder / "measurements.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines[:5]))
    experiment.NetworkMeasurements(experiment.GrownNetwork(1, WIDENING, "cpu"), data, SIZES, tmp_path).run()

    again = _measured_lines(folder)
    assert len(again) == len(lines)
    for line, expected in zip(again, lines):
        assert line["curve"][-1]["loss"] == pytest.approx(expected["curve"][-1]["loss"], abs=1e-3), line["kind"]


def test_an_action_gets_the_same_new_weights_in_every_copy_with_the_same_seed():
    network = experiment.GrownNetwork(2, WIDENING, "cpu")
    action = network.allowed_actions()[0]

    first, second = (network.copy_with([action], seed=7).gm.state_dict() for _ in range(2))

    assert all(torch.equal(first[name], second[name]) for name in first)
    assert len(network.captured.gm.state_dict()) <= len(first)


def test_a_network_grows_by_the_recorded_actions_of_a_run(tmp_path):
    chosen = [{"chosen_action": " ( Widen Conv Action: ['block_conv', 'channels', 16, 2142276459] ) "},
              {"chosen_action": "Residual Block Action: ['duplicate', 'relu', 'add']"}]
    (tmp_path / "run.json").write_text(json.dumps({"searches": chosen}))
    network = experiment.GrownNetwork(1, experiment.recorded_actions(tmp_path), "cpu")
    parameters = [network.captured.param_count()]

    for _ in chosen:
        network.grow_by_the_next_recorded_action()
        parameters.append(network.captured.param_count())

    assert parameters[0] == 904 and parameters[0] < parameters[1] < parameters[2]
    assert "'block_conv', 'channels', 16" in network.history[0]["action"]


def test_an_action_the_network_does_not_allow_is_an_error():
    with pytest.raises(ValueError, match="does not allow"):
        experiment.GrownNetwork(1, ["(SomethingElse:[])"], "cpu").grow_by_the_next_recorded_action()


def test_the_averaged_weights_are_measured_and_the_network_trains_on_with_its_own(data, monkeypatch):
    monkeypatch.setattr(experiment, "EPOCHS_WITH_AVERAGED_WEIGHTS", (1, 2))
    monkeypatch.setattr(experiment, "AVERAGE_DECAYS", (0.0, 0.99))
    torch.manual_seed(5)

    curve = experiment.train(experiment.regression.ResidualStarter(), data.training, range(2), data.validation, True)

    for epoch in curve:  # an average that reaches back 0 steps is the network itself
        assert epoch["averaged_0.0"] == {"accuracy": epoch["accuracy"], "loss": epoch["loss"]}
        assert epoch["averaged_0.99"]["loss"] != epoch["loss"]


def test_the_average_is_the_exponential_one():
    model = nn.Linear(1, 1, bias=False)
    nn.init.constant_(model.weight, 1.0)
    average = experiment.AveragedWeights(model, 0.75)

    for weight in (2.0, 3.0):
        nn.init.constant_(model.weight, weight)
        average.add_the_current_weights()
    average.exchange_with_the_network()

    assert model.weight.item() == pytest.approx(0.75 * (0.75 * 1 + 0.25 * 2) + 0.25 * 3)
    average.exchange_with_the_network()
    assert model.weight.item() == 3.0
