"""Experiment 024.1 doubles the neurons of small networks with a chosen difference between the two copies,
and measures learning, forgetting and how the two are related."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

pytest.importorskip("scipy")  # the experiment fits its formulas with scipy, which only experiments need

import experiments.exp024_1_neuron_difference as experiment

DIFFERENCES = [0.0, 1e-3, 1e-2, 1e-1, 1.0]


@pytest.fixture(autouse=True)
def on_the_cpu(monkeypatch):
    monkeypatch.setattr(experiment, "DEVICE", "cpu")


@pytest.fixture
def case():
    return replace(experiment.CASES["synthetic"], steps=40, seeds=1)


@pytest.fixture
def network(case):
    return experiment.new_network(case, seed=0)


@pytest.fixture
def direction(network):
    return experiment.random_direction(network[0], torch.Generator().manual_seed(1))


@pytest.mark.parametrize("way", experiment.WAYS)
def test_doubling_gives_the_chosen_difference_and_keeps_the_function_when_it_is_zero(case, network, direction, way):
    inputs = torch.randn(50, case.input_size, dtype=torch.float64)
    doubled = experiment.doubled(network, direction, DIFFERENCES, way)

    old = experiment.network_outputs(network, inputs, case.activation)
    new = experiment.network_outputs(doubled, inputs, case.activation)

    assert doubled[0].shape == (len(DIFFERENCES), 2 * experiment.NEURONS, case.input_size)
    torch.testing.assert_close(new[:1], old)
    first, second = doubled[0].chunk(2, dim=1)
    size = network[0].norm(dim=2)
    torch.testing.assert_close((first - second).norm(dim=2) / 2 / size,
                               torch.tensor(DIFFERENCES, dtype=torch.float64).view(-1, 1).expand(-1, experiment.NEURONS))


def test_opposite_changes_have_the_same_effect_with_the_sign_turned_around(case, network, direction):
    inputs = torch.randn(50, case.input_size, dtype=torch.float64)
    outputs = experiment.network_outputs(
        experiment.doubled(network, direction, [0.3, -0.3], "opposite"), inputs, case.activation)
    torch.testing.assert_close(outputs[0], outputs[1])


def test_forgetting_starts_with_the_fourth_power_for_opposite_changes_and_the_square_for_one(case, network, direction):
    data = case.data(0)
    for way, growth in (("opposite", 10**4), ("one_sided", 10**2)):
        measured = experiment.forgetting(
            network, experiment.doubled(network, direction, [0.0, 1e-3, 1e-2], way), data, case.activation)
        nothing, small, ten_times_larger = measured["answer_distance"]
        assert nothing == pytest.approx(0, abs=1e-25)
        assert ten_times_larger / small == pytest.approx(growth, rel=0.1)


def test_equal_copies_stay_equal_in_training_and_different_copies_do_not(case, network, direction):
    trained, history = experiment.train(
        experiment.doubled(network, direction, [0.0, 1e-2], "opposite"), case.data(0), case, batch_seed=0, evaluations=4)
    equal, different = experiment.distance_between_copies(trained[0]).tolist()
    assert equal < 1e-12  # rounding only
    assert different > 1e-3
    assert history["steps"] == [0, 10, 20, 30, 40]


def test_networks_trained_together_do_not_affect_each_other(case, network, direction):
    data = case.data(0)
    together, _ = experiment.train(experiment.doubled(network, direction, [0.1, 1.0], "opposite"), data, case, batch_seed=0)
    alone, _ = experiment.train(experiment.doubled(network, direction, [0.1], "opposite"), data, case, batch_seed=0)
    torch.testing.assert_close(together[0][:1], alone[0])


def test_classes_are_compared_by_cross_entropy_and_tokens_are_read_as_one_hot():
    torch.manual_seed(0)
    weights = [torch.randn(2, 3, 10, dtype=torch.float64), torch.zeros(2, 3, 1, dtype=torch.float64),
               torch.randn(2, 5, 3, dtype=torch.float64), torch.zeros(2, 5, 1, dtype=torch.float64)]
    tokens, targets = torch.tensor([[1, 7], [4, 9]]), torch.tensor([0, 3])
    one_hot = torch.zeros(2, 10, dtype=torch.float64).scatter_(1, tokens, 1.0)

    outputs = experiment.network_outputs(weights, tokens, "gelu")

    torch.testing.assert_close(outputs, experiment.network_outputs(weights, one_hot, "gelu"))
    expected = torch.stack([torch.nn.functional.cross_entropy(output, targets) for output in outputs])
    torch.testing.assert_close(experiment.losses(outputs, targets), expected)
    distance = experiment.distances_from_old_answers(outputs, outputs[:1], targets)
    assert distance[0] == pytest.approx(0, abs=1e-12) and distance[1] > 0


@pytest.mark.parametrize("formulas, true_formula, parameters, relative", [
    (experiment.FORGETTING_FORMULAS, "power", (0.5, 3.0), True),
    (experiment.FORGETTING_FORMULAS, "exponential", (0.01, 0.2), True),
    (experiment.LEARNING_FORMULAS, "logarithm", (0.3, 1e-3), False),
    (experiment.LEARNING_FORMULAS, "s_curve", (2.0, 1e-4, 0.5), False),
])
def test_the_formula_that_made_the_points_is_found_again(formulas, true_formula, parameters, relative):
    x = np.geomspace(1e-6, 1, 13) if not relative else np.geomspace(1e-3, 1, 10)
    compared = experiment.compare_formulas(formulas, x, formulas[true_formula].function(x, *parameters), relative)
    errors = {name: result["error_on_left_out_points"] for name, result in compared.items()}
    assert min(errors, key=errors.get) == true_formula
    assert compared[true_formula]["parameters"] == pytest.approx(parameters, rel=1e-2)


def test_the_waiting_time_is_read_between_two_evaluations():
    steps, values = np.array([0.0, 10.0, 20.0]), np.array([0.0, 1.0, 3.0])
    assert experiment.first_step_above(steps, values, 2.0) == 15
    assert np.isnan(experiment.first_step_above(steps, values, 4.0))


def test_a_learning_curve_that_only_starts_later_has_no_error_when_shifted():
    steps, differences = np.arange(0.0, 1000.0, 10.0), np.array([0.0, 1e-4, 1e-3, 1e-2])
    waiting = np.array([np.inf, 400.0, 300.0, 200.0])
    gain = np.clip((steps[:, None] - waiting) / 100, 0, 1)
    result = experiment.errors_of_shifted_learning_curve(steps, gain, differences, slope=-100 / np.log(10))
    assert result["typical_error_as_share_of_full_gain"] == pytest.approx(0, abs=1e-9)


def test_a_run_publishes_every_seed_and_the_charts_and_does_not_repeat_a_finished_seed(tmp_path, monkeypatch, case, capsys):
    monkeypatch.setattr(experiment, "CASES", {"synthetic": case})
    monkeypatch.setattr("sys.argv", ["experiment", "--output", str(tmp_path), "--seeds", "1", "--cases", "synthetic"])
    experiment.main()

    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "complete"
    assert summary["cases"]["synthetic"]["opposite"]["seeds"] == 1
    assert json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))["done"] == 1
    assert {path.name for path in tmp_path.glob("*.png")} == {"forgetting.png", "learning.png", "relation.png"}

    capsys.readouterr()
    experiment.main()
    assert "SKIP synthetic seed 0" in capsys.readouterr().out
