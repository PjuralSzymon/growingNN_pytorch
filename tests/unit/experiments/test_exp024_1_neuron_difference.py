"""Experiment 024.1 doubles the neurons of small networks with a chosen difference between the two copies,
and measures learning, forgetting and how the two are related."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

import experiments.exp024_1_neuron_difference as experiment

DIFFERENCES = [0.0, 1e-3, 1e-2, 1e-1, 1.0]


@pytest.fixture
def case():
    return replace(experiment.CASES["synthetic"], steps=40, seeds=1)


@pytest.fixture
def small_experiment(tmp_path, monkeypatch, case):
    """Only the synthetic case, one seed of it in each stage, and a short training."""
    long, fixed = experiment.STAGES["long"], experiment.STAGES["fixed"]
    monkeypatch.setattr(experiment, "CASES", {"synthetic": case})
    monkeypatch.setattr(experiment, "STAGES", {
        "long": replace(long, steps={"synthetic": case.steps}, seeds={"synthetic": range(1)}),
        "fixed": replace(fixed, steps={"synthetic": 20}, seeds={"synthetic": range(100, 101)})})
    monkeypatch.setattr("sys.argv", ["experiment", "--output", str(tmp_path), "--cases", "synthetic", "--workers", "1"])
    return tmp_path


@pytest.fixture
def network(case):
    return experiment.new_network(case, seed=0)


@pytest.fixture
def direction(network):
    return experiment.random_direction(network[0], torch.Generator().manual_seed(1))


@pytest.mark.parametrize("way", experiment.WAYS_THAT_FORGET)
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


def test_changed_outgoing_weights_make_the_copies_learn_differently_and_forget_nothing(case, network):
    data = case.data(0)
    direction = experiment.random_direction(network[2], torch.Generator().manual_seed(1), dimension=1)
    doubled = experiment.doubled(network, direction, DIFFERENCES, "outgoing")

    first, second = doubled[2].chunk(2, dim=2)
    difference = (first - second).norm(dim=1) / network[2].norm(dim=1)
    torch.testing.assert_close(difference, torch.tensor(DIFFERENCES, dtype=torch.float64).view(-1, 1).expand_as(difference))
    assert max(experiment.forgetting(network, doubled, data, case.activation)["answer_distance"]) < 1e-25
    trained, _ = experiment.train(doubled, data, case, batch_seed=0)
    distance = experiment.distance_between_copies(trained[0])
    assert distance[0] < 1e-12 and distance[3] > 1e-3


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


def test_learning_is_the_improvement_since_the_doubling_and_waiting_ends_at_half_of_the_best():
    differences = experiment.DIFFERENCES
    steps = [0, 100, 200]
    loss = [[2.0] * len(differences), [2.0] + [1.5] * (len(differences) - 1), [1.9] + [1.0] * (len(differences) - 1)]
    way = {"steps": steps, "loss": loss, "distance": [[0.0] * len(differences)] * 3,
           "answer_distance": [[0.0] * len(differences)], "loss_rise": [[0.0] * len(differences)]}
    runs = [{"differences": differences, "loss_before": 2.0, "ways": {"outgoing": way}}] * 2

    result = experiment.analyse_way(runs, "outgoing")

    assert result["loss_before"] == 2.0
    assert result["improvement"][-1] == pytest.approx([0.1] + [1.0] * (len(differences) - 1))
    assert result["waiting"] == [None] + [100.0] * (len(differences) - 1)


def test_a_learning_curve_that_only_starts_later_has_no_error_when_shifted():
    steps, differences = np.arange(0.0, 1000.0, 10.0), np.array([0.0, 1e-4, 1e-3, 1e-2])
    waiting = np.array([np.inf, 400.0, 300.0, 200.0])
    gain = np.clip((steps[:, None] - waiting) / 100, 0, 1)
    result = experiment.errors_of_shifted_learning_curve(steps, gain, differences, slope=-100 / np.log(10))
    assert result["typical_error_as_share_of_full_improvement"] == pytest.approx(0, abs=1e-9)


def test_both_stages_publish_every_seed_and_the_charts_and_do_not_repeat_a_finished_seed(small_experiment, capsys):
    experiment.main()

    long = json.loads((small_experiment / "summary.json").read_text(encoding="utf-8"))
    fixed = json.loads((small_experiment / "summary_fixed_steps.json").read_text(encoding="utf-8"))
    assert long["status"] == fixed["status"] == "complete"
    assert long["cases"]["synthetic"]["opposite"]["steps"][-1] == 40
    assert fixed["cases"]["synthetic"]["opposite"]["steps"][-1] == 20
    assert fixed["cases"]["synthetic"]["opposite"]["seeds"] == 1
    assert json.loads((small_experiment / "progress.json").read_text(encoding="utf-8"))["done"] == 2
    assert {path.name for path in small_experiment.glob("*.png")} == {
        "forgetting.png", "learning.png", "relation.png", "fixed_steps.png"}

    capsys.readouterr()
    experiment.main()
    printed = capsys.readouterr().out
    assert "SKIP runs synthetic seed 0" in printed and "SKIP runs_fixed_steps synthetic seed 100" in printed


def test_a_finished_seed_that_lacks_a_way_gets_only_that_way(small_experiment):
    experiment.main()
    path = small_experiment / "runs" / "synthetic-seed00.json"
    complete = json.loads(path.read_text(encoding="utf-8"))
    without_outgoing = {way: complete["ways"][way] | {"mark": "earlier"} for way in experiment.WAYS_THAT_FORGET}
    path.write_text(json.dumps(complete | {"ways": without_outgoing}), encoding="utf-8")

    experiment.main()

    ways = json.loads(path.read_text(encoding="utf-8"))["ways"]
    assert all(ways[way]["mark"] == "earlier" for way in experiment.WAYS_THAT_FORGET)
    assert ways["outgoing"] == complete["ways"]["outgoing"]


def test_the_fixed_stage_ends_every_training_with_an_evaluation_and_uses_new_small_networks():
    fixed, long = experiment.STAGES["fixed"], experiment.STAGES["long"]
    assert all(steps % fixed.evaluations == 0 for steps in fixed.steps.values())
    assert all(not set(fixed.seeds[name]) & set(long.seeds[name]) for name in experiment.CASES)
    assert fixed.differences == sorted(set(fixed.differences))


def test_the_formulas_of_learning_and_forgetting_are_found_and_joined_after_fixed_steps():
    differences = np.array(experiment.STAGES["fixed"].differences)
    extra = np.where(differences <= 0.5, experiment.s_curve(np.maximum(differences, 1e-30), 0.2, 0.05, 1.5), 0.1)
    way = {"steps": [0, 10], "loss": [[2.0] * len(differences), (1.9 - extra).tolist()],
           "answer_distance": [(3.0 * differences**4).tolist()]}
    runs = [{"differences": differences.tolist(), "loss_before": 2.0, "ways": {"opposite": way}}] * 2

    result = experiment.analyse_way_after_fixed_steps(runs, "opposite")

    assert result["improvement"][0] == pytest.approx(0.1)  # of the equal copies
    assert result["extra_improvement"] == pytest.approx(extra.tolist())
    assert result["best_difference"] == 0.5
    assert result["difference_for_a_share_of_the_best"]["0.5"] == pytest.approx(0.048, abs=0.002)
    assert result["best_learning_formula"] == "s_curve"
    assert result["learning_formulas"]["s_curve"]["parameters"] == pytest.approx([0.2, 0.05, 1.5], rel=0.01)
    assert (result["relation"]["C"], result["relation"]["p"]) == pytest.approx((3.0, 4.0), rel=0.01)
    assert result["relation"]["typical_error_as_share_of_the_best"] < 0.01
