"""Experiment 024.2 doubles layers of deeper and different networks with a chosen difference between the
two copies of every neuron, and checks the formulas of Experiment 024.1 there."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

import experiments.exp024_2_neuron_difference_deep as experiment
from experiments.exp024_1_neuron_difference import Data

# one case of every kind of network and of every place that can be doubled
KINDS = ("depth_4_synthetic", "depth_1_text", "activation_relu_synthetic", "only_first_text", "only_middle_synthetic",
         "only_last_synthetic", "residual_inside", "residual_stream", "convolution", "transformer_token_vector",
         "transformer_attention", "transformer_feed_forward")
EXAMPLES = 12


@pytest.fixture(autouse=True)
def on_the_cpu(monkeypatch):
    monkeypatch.setattr(experiment, "DEVICE", "cpu")


def small_random_data(case):
    """Random data of the shape the task has, so that no test reads a data set."""
    torch.manual_seed(0)
    task = experiment.TASKS[case.task]
    if case.task == "synthetic":
        inputs, targets = torch.randn(EXAMPLES, task.inputs), torch.randn(EXAMPLES, task.outputs)
        return Data(inputs.double(), targets.double(), inputs.double(), targets.double())
    if case.task == "images":
        inputs, targets = torch.randn(EXAMPLES, task.inputs).double(), torch.randint(10, (EXAMPLES,))
    elif case.task == "text":
        first, second = torch.randint(experiment.VOCABULARY, (2, EXAMPLES))
        inputs, targets = torch.stack((first, second + experiment.VOCABULARY), 1), first
    else:
        tokens = torch.randint(experiment.VOCABULARY, (EXAMPLES, experiment.WINDOW + 1))
        inputs, targets = tokens[:, :-1], tokens[:, 1:]
    return Data(inputs, targets, inputs, targets)


def new_network(case):
    network = experiment.NETWORKS[case.network](case)
    generator = torch.Generator().manual_seed(0)
    weights = network.new_weights(generator)
    return network, weights, experiment.random_directions(weights, [width.makers for width in network.widths()], generator)


@pytest.mark.parametrize("name", KINDS)
def test_exact_copies_keep_the_answers_and_different_copies_have_the_chosen_distance(name):
    case = experiment.CASES[name]
    data = small_random_data(case)
    network, weights, directions = new_network(case)
    differences = [0.0, 0.01, 0.1]
    doubled = experiment.doubled(weights, network.widths(), directions, differences, "opposite")

    forgetting = experiment.validate(network, doubled, data, weights)

    assert forgetting[0] == pytest.approx(0, abs=1e-15)
    assert forgetting[2] > forgetting[1] > 0
    distance = experiment.distance_between_copies(doubled, network.widths())
    assert distance.tolist() == pytest.approx(differences, abs=1e-9)


@pytest.mark.parametrize("name", KINDS)
def test_changed_outgoing_weights_forget_nothing_and_the_copies_still_become_different(name):
    case = experiment.CASES[name]
    data = small_random_data(case)
    network, weights, _ = new_network(case)
    widths = network.widths()
    directions = experiment.random_directions(weights, [width.readers for width in widths], torch.Generator().manual_seed(1))
    doubled = experiment.doubled(weights, widths, directions, [0.0, 0.1, 1.0], "outgoing")

    assert experiment.validate(network, doubled, data, weights).abs().max() < 1e-14  # rounding only
    assert experiment.distance_between_copies(doubled, widths).tolist() == [0, 0, 0]
    _, history = experiment.train(network, doubled, data, case, batch_seed=0, steps=4, evaluations=1, widths=widths)
    exact, small, large = history["distance"][-1]
    assert exact < 1e-12 and small > 1e-9 and large > 1e-9


def test_changed_outgoing_weights_cannot_separate_the_queries_and_keys_of_attention():
    case = experiment.CASES["transformer_attention"]
    data = small_random_data(case)
    network, weights, _ = new_network(case)
    widths = network.widths()
    directions = experiment.random_directions(weights, [width.readers for width in widths], torch.Generator().manual_seed(1))
    trained, _ = experiment.train(network, experiment.doubled(weights, widths, directions, [0.1], "outgoing"), data, case,
                                  batch_seed=0, steps=4)
    apart = {name: (trained[f"{name}0"][0, :case.width] - trained[f"{name}0"][0, case.width:]).norm().item()
             for name in ("query", "key", "value")}
    assert apart["query"] < 1e-12 and apart["key"] < 1e-12 and apart["value"] > 1e-3


@pytest.mark.parametrize("name", KINDS)
def test_opposite_changes_have_the_same_effect_with_the_sign_turned_around(name):
    case = experiment.CASES[name]
    data = small_random_data(case)
    network, weights, directions = new_network(case)
    doubled = experiment.doubled(weights, network.widths(), directions, [0.2, -0.2], "opposite")
    outputs = torch.func.vmap(network.forward, (0, None))(doubled, data.inputs)
    torch.testing.assert_close(outputs[0], outputs[1])


@pytest.mark.parametrize("name", KINDS)
def test_exact_copies_stay_exact_in_training_and_networks_do_not_affect_each_other(name):
    case = experiment.CASES[name]
    data = small_random_data(case)
    network, weights, directions = new_network(case)
    widths = network.widths()
    both, history = experiment.train(network, experiment.doubled(weights, widths, directions, [0.0, 0.1], "opposite"), data,
                                     case, batch_seed=0, steps=4, evaluations=2, widths=widths)
    alone, _ = experiment.train(network, experiment.doubled(weights, widths, directions, [0.1], "opposite"), data,
                                case, batch_seed=0, steps=4)
    assert history["steps"] == [0, 2, 4]
    assert history["distance"][-1][0] < 1e-12  # rounding only
    for weight in both:
        torch.testing.assert_close(both[weight][1:], alone[weight])


def test_the_expected_power_is_the_one_a_network_with_a_smooth_activation_has():
    case = experiment.CASES["depth_4_synthetic"]
    network, weights, directions = new_network(case)
    for way in experiment.WAYS_THAT_FORGET:
        doubled = experiment.doubled(weights, network.widths(), directions, experiment.DIFFERENCES, way)
        forgetting = experiment.validate(network, doubled, small_random_data(case), weights)
        power = experiment.measured_power(forgetting.numpy(), 1e-3, 1e-2)
        assert power == pytest.approx(experiment.expected_power(case, way), abs=0.05)


def test_the_formulas_are_found_in_a_run_that_follows_them():
    case = experiment.CASES["depth_4_synthetic"]
    differences, steps = np.array(experiment.DIFFERENCES), np.arange(0, 1001, 10)
    with np.errstate(divide="ignore"):
        start = 100 - 20 * np.log(differences)
    run = {"steps": steps.tolist(), "loss_before": 1.0,
           "distance": np.minimum(differences * np.exp(steps[:, None] / 20), 1).tolist(),
           "forgetting": {"opposite": [(3 * differences**4).tolist()], "one_sided": [(5 * differences**2).tolist()],
                          "outgoing": [(0 * differences).tolist()]},
           "loss_rise": {way: [differences.tolist()] for way in experiment.WAYS}}
    runs = []
    for size in (0.50, 0.51):
        loss = 1 - size * np.clip((steps[:, None] - start) / 100, 0, 1)
        runs.append(run | {"loss": loss.tolist(), "outgoing_loss": loss[:, [3, 5, 7]].tolist()})

    summary = experiment.analyse_case(case, runs)

    assert summary["doubling_helps"]
    assert summary["waiting_law"]["slope"] == pytest.approx(-20, rel=0.01)
    assert summary["rate_from_distance"] == pytest.approx([0.05, 0.05], rel=0.01)
    assert summary["holds"] == {"forgetting": True, "copies": True, "waiting": True, "relation": True, "outgoing": True}
    assert summary["outgoing_waiting"] == [summary["waiting"][column] for column in (3, 5, 7)]


def test_a_case_in_which_doubling_brings_nothing_is_not_judged_by_its_waiting_time():
    case = experiment.CASES["depth_4_synthetic"]
    differences = np.array(experiment.DIFFERENCES)
    run = {"steps": [0, 10], "loss_before": 1.0, "distance": [differences.tolist()] * 2,
           "forgetting": {"opposite": [(differences**4).tolist()], "one_sided": [(differences**2).tolist()],
                          "outgoing": [(0 * differences).tolist()]}, "outgoing_loss": [[1.0] * 3] * 2,
           "loss_rise": {way: [differences.tolist()] for way in experiment.WAYS}}
    runs = [run | {"loss": [[1.0] * len(differences), [1.0] + [1.0 + sign * 0.1] * (len(differences) - 1)]} for sign in (1, -1)]
    summary = experiment.analyse_case(case, runs)
    assert not summary["doubling_helps"]
    assert set(summary["holds"]) == {"forgetting", "copies"}


def test_a_run_publishes_every_seed_and_does_not_repeat_a_finished_one(tmp_path, monkeypatch, capsys):
    case = replace(experiment.CASES["noisy_0.01_synthetic"], depth=1)
    monkeypatch.setattr(experiment, "CASES", {"small": case})
    monkeypatch.setattr("sys.argv", ["experiment", "--output", str(tmp_path), "--seeds", "1", "--steps", "20", "--cases", "small"])
    experiment.main()
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "complete" and summary["cases"]["small"]["seeds"] == 1
    assert json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))["done"] == 1
    capsys.readouterr()
    experiment.main()
    assert "SKIP small seed 0" in capsys.readouterr().out
