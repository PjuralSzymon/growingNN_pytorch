"""Experiment 024.3: the calculated forgetting against the measured one on random networks, and how a run is saved."""

import json
import math
from dataclasses import replace

import pytest
import torch

import experiments.exp024_3_forgetting_from_weights as experiment

RUN_UNIT = experiment.run_unit


def random_network(neurons, inputs, outputs, seed):
    generator = torch.Generator().manual_seed(seed)
    layer = torch.randn(1, neurons, inputs, generator=generator, dtype=torch.float64) / math.sqrt(inputs)
    next_layer = torch.randn(1, outputs, neurons, generator=generator, dtype=torch.float64)
    return [layer, torch.zeros_like(layer[:, :, :1]), next_layer, torch.zeros_like(next_layer[:, :, :1])]


def measured_by_calculated(activation, copies, inputs_of_a_neuron, monkeypatch, gap=0.01, examples=4_000):
    """The measured forgetting at a small copy gap divided by the calculated one, for a random network."""
    monkeypatch.setattr(experiment, "GAPS", [gap])
    monkeypatch.setattr(experiment, "RANDOM_CHANGES", 100)
    network = random_network(len(copies), inputs_of_a_neuron, 3, seed=0)
    inputs = torch.randn(examples, inputs_of_a_neuron, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    calculated = experiment.calculated_forgetting(network, inputs, activation, copies)
    measured = experiment.measured_forgetting(network, inputs, activation, copies, torch.Generator().manual_seed(2))
    return measured[0] / (calculated["constant"] * gap ** experiment.POWERS[activation])


@pytest.mark.parametrize("activation", ["tanh", "gelu"])
@pytest.mark.parametrize("copies", [[2, 2, 2, 2], [3, 3, 3, 3], [2, 2, 1, 1], [4, 3, 2, 1]])
def test_a_smooth_activation_forgets_what_the_calculation_says(activation, copies, monkeypatch):
    assert measured_by_calculated(activation, copies, 8, monkeypatch) == pytest.approx(1, abs=0.05)


@pytest.mark.parametrize("copies", [[2, 2, 2, 2], [3, 3, 3, 3], [2, 2, 1, 1]])
def test_relu_forgets_what_the_calculation_says(copies, monkeypatch):
    """With ReLU only the examples close to the corner count, so it needs more examples and a bigger copy gap."""
    assert measured_by_calculated("relu", copies, 200, monkeypatch, gap=0.03, examples=50_000) == pytest.approx(1, abs=0.1)


def test_the_corner_number_of_two_copies_is_known_and_more_copies_give_less():
    assert experiment.corner_number(2) == pytest.approx(math.sqrt(2 / math.pi) / 3, rel=0.01)
    assert experiment.corner_number(2) > experiment.corner_number(3) > experiment.corner_number(4)


def test_a_neuron_that_is_not_copied_adds_no_forgetting():
    network = random_network(4, 8, 3, seed=0)
    inputs = torch.randn(500, 8, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    assert experiment.calculated_forgetting(network, inputs, "tanh", [1, 1, 1, 1])["constant"] == 0
    half, all_of_them = (experiment.calculated_forgetting(network, inputs, "tanh", copies)["of_single_neurons"]
                         for copies in ([2, 2, 1, 1], [2, 2, 2, 2]))
    assert 0 < half < all_of_them


def test_tokens_have_the_input_sums_of_their_one_hot_rows():
    network = random_network(3, 10, 2, seed=0)
    tokens = torch.tensor([[0, 7], [4, 9]])
    one_hot = torch.zeros(2, 10, dtype=torch.float64).scatter_(1, tokens, 1.0)
    sums, squared_lengths = experiment.input_sums(network, tokens)
    sums_of_rows, squared_lengths_of_rows = experiment.input_sums(network, one_hot)
    assert torch.allclose(sums, sums_of_rows) and torch.equal(squared_lengths, squared_lengths_of_rows)


@pytest.fixture
def small_run(tmp_path, monkeypatch):
    """A run with tiny settings: 2 networks of 2 sizes on made-up data."""
    monkeypatch.setattr(experiment, "TASKS", {"synthetic": replace(experiment.TASKS["synthetic"], steps=30)})
    monkeypatch.setattr(experiment, "SIZES", (4, 8))
    monkeypatch.setattr(experiment, "RANDOM_CHANGES", 2)
    monkeypatch.setattr("experiments.exp024_2_layer_size_and_growth.TASKS", experiment.TASKS)
    monkeypatch.setattr("sys.argv", ["experiment", "--output", str(tmp_path), "--networks", "2", "--workers", "1"])
    experiment.trained_small_network.cache_clear()
    yield tmp_path
    experiment.trained_small_network.cache_clear()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_run_saves_every_network_and_does_not_repeat_it(small_run, capsys):
    experiment.main()
    summary, progress = read(small_run / "summary.json"), read(small_run / "progress.json")
    assert summary["status"] == progress["status"] == "complete"
    assert progress["done"] == progress["total"] == 4
    assert summary["corner_numbers"]["2"] == pytest.approx(math.sqrt(2 / math.pi) / 3, rel=0.01)
    assert set(summary["corner_numbers"]) == {"2", "3", "4", "5", "6"}
    layers = summary["tasks"]["synthetic"]["layers"]
    assert set(layers) == {"4x1.5", "4x2", "4x3", "8x1.5", "8x2", "8x3"}
    assert all(layer["networks"] == 2 and len(layer["measured"]) == len(experiment.GAPS) for layer in layers.values())
    assert all(ratio == pytest.approx(1, abs=0.2) for layer in layers.values() for ratio in layer["measured_by_calculated"])
    assert capsys.readouterr().out.count("DONE") == 4

    experiment.main()
    assert "DONE" not in capsys.readouterr().out


def stop_at_the_second_network_of_a_size(output, task, neurons, seed):
    if seed == 1:
        raise KeyboardInterrupt
    return RUN_UNIT(output, task, neurons, seed)


def test_a_stopped_run_already_shows_its_finished_networks(small_run, monkeypatch):
    monkeypatch.setattr(experiment, "run_unit", stop_at_the_second_network_of_a_size)
    with pytest.raises(KeyboardInterrupt):
        experiment.main()
    summary, progress = read(small_run / "summary.json"), read(small_run / "progress.json")
    assert summary["status"] == progress["status"] == "running" and progress["done"] == 2
    assert all(layer["networks"] == 1 for layer in summary["tasks"]["synthetic"]["layers"].values())
