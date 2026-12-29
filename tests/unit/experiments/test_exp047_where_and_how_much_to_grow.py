"""Experiment 047: the signals of a layer, the grades of the signals, and a tiny run."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments import exp024_1_difference_of_copied_neurons as report_022
from experiments import exp041_formula_sets_for_new_neurons as exp041
from experiments import exp046_fair_comparison_of_the_ways as comparison
from experiments import exp047_grades_of_the_signals as grades
from experiments import exp047_where_and_how_much_to_grow as where

SMALL_TASK = replace(exp041.TASKS["made_up"], steps=60)


def small_network_with_its_data() -> tuple[list, report_022.Task, report_022.Data]:
    task = replace(exp041.TASKS["mnist"], inputs=12, outputs=5)
    generator = torch.Generator().manual_seed(0)
    inputs, targets = torch.randn(700, 12, generator=generator), torch.randint(5, (700,), generator=generator)
    return comparison.network_with_widths(task, [8, 4], 1), task, report_022.Data(inputs, targets, inputs[:100], targets[:100])


def test_every_hidden_layer_gets_its_signals():
    network, task, data = small_network_with_its_data()
    signals = where.signals_of_every_layer(network, task, data, 3, (2, 8))
    assert [one["neurons"] for one in signals] == [8, 4] and [one["inputs"] for one in signals] == [12, 8] and [one["readers"] for one in signals] == [4, 5]
    for one in signals:
        assert one["narrow"] == 1 / one["neurons"] and 0 < one["rank_used"] <= 1 and 0 <= one["similar_neurons"] <= 1
        best = one["wanted_by_the_best"]
        assert 0 < best["2"] <= best["8"] <= one["wanted"] * (1 + 1e-9)  # more new neurons can pick up more, never more than everything
        assert 0 <= one["wanted_in_new_directions"] <= one["wanted"] * (1 + 1e-9)
    assert signals[0]["wanted_in_new_directions"] > 0  # 8 neurons that read 12 inputs leave directions that no neuron uses


def test_the_wanted_signal_is_the_gradient_that_a_new_neuron_gets():
    # a new neuron with outgoing weights of 0: the gradient of its outgoing weights is (gradient at the next sums)^T (what the neuron gives)
    network, task, data = small_network_with_its_data()
    reads, at_the_sums, _ = where.answers_with_their_gradients(network, task, data.inputs[:64], data.targets[:64])
    wanted = at_the_sums[1].T @ reads[0]
    assert wanted.shape == (4, 12) and reads[0].shape == (64, 12) and at_the_sums[1].shape == (64, 4)
    signals = where.signals_of_a_layer(network, 0, reads, at_the_sums, [network[0][0], network[2][0], network[4][0]], (2,))
    assert signals["wanted"] == pytest.approx(float(wanted.square().sum()))


def test_the_formula_prefers_narrow_layers_and_the_first_layer():
    assert where.gain_by_the_formula(4, 8, False) > where.gain_by_the_formula(16, 8, False) > where.gain_by_the_formula(64, 8, False)
    assert where.gain_by_the_formula(16, 8, True) == pytest.approx(2.7 * where.gain_by_the_formula(16, 8, False))
    assert where.gain_by_the_formula(4, 12, False) == pytest.approx(0.25)  # 1 / sqrt(4) - 1 / sqrt(16)
    assert where.gain_by_the_formula(4, 32, False) > where.gain_by_the_formula(4, 8, False)  # more new neurons gain more


def test_ranks_and_the_area_under_the_curve():
    assert grades.ranks(np.array([3.0, 1.0, 3.0, 2.0])).tolist() == [3.5, 1.0, 3.5, 2.0]
    assert grades.rank_correlation(np.array([1.0, 2.0, 3.0, 4.0]), np.array([10.0, 20.0, 15.0, 40.0])) == pytest.approx(0.8)
    assert grades.area_under_the_curve(np.array([0.9, 0.8, 0.1, 0.2]), np.array([True, True, False, False])) == 1.0
    assert grades.area_under_the_curve(np.array([0.1, 0.9, 0.5, 0.5]), np.array([True, False, True, False])) == pytest.approx(0.125)  # only the tie counts, as a half


def case(layer: int, neurons: int, gain: float, new: int = 8, network: str = "4x16") -> dict:
    return {"dataset": "made_up", "structure": network, "seed": 1, "layer": layer, "layers": 2, "new": new, "loss_before": 1.0, "neurons": neurons, "inputs": 8, "readers": 4,
            "narrow": 1 / neurons, "inputs_for_a_neuron": 8 / neurons, "rank_used": 0.5, "similar_neurons": 0.5, "outgoing_length": 1.0, "gradient_at_the_readers": 1.0,
            "gradient_at_the_layer": 1.0, "gradient_of_the_weights": 1.0, "wanted": 1.0 / neurons, "wanted_by_the_best": 1.0, "wanted_in_new_directions": 0.0,
            "directions_wanted": 1.0, "gain": gain, "gain_of_a_short_trial": gain / 2, "new_weights": new * 13}


def test_a_signal_is_graded_by_the_gain_of_the_layer_it_names():
    # one network: the narrow first layer gains 20, the wide second layer 2; "narrow" names the first layer, "last_layer" the second
    cases = [grades.with_more_signals(one) for one in (case(1, 4, 20.0), case(2, 16, 2.0))]
    found = grades.where(cases, 8, "gain")
    assert found["narrow"]["gain_of_the_chosen_layer"] == 20.0 and found["narrow"]["regret"] == 0.0 and found["narrow"]["hit"] == 1.0
    assert found["last_layer"]["gain_of_the_chosen_layer"] == 2.0 and found["last_layer"]["regret"] == 18.0 and found["last_layer"]["hit"] == 0.0
    assert found["random_layer"]["gain_of_the_chosen_layer"] == 11.0 and found["best_layer"]["gain_of_the_chosen_layer"] == 20.0


def test_the_check_compares_the_formula_with_the_measured_gain():
    formula = {"P": {"first_layer": 2.7, "later_layers": 1.0}, "G": {"made_up": 100.0}}
    first, later = case(1, 4, 60.0, new=12), case(2, 16, 5.0, new=48)
    assert grades.gain_by_the_formula(first, formula) == pytest.approx(100 * 2.7 * 0.25) and grades.gain_by_the_formula(later, formula) == pytest.approx(100 * 0.125)
    found = grades.grades_of_the_check([first, later], formula)
    assert found["networks"] == 1 and found["names_the_best"] == 1.0 and found["share_of_the_best_gain"] == 1.0
    assert found["explained_by_dataset"]["made_up"] == pytest.approx(1 - ((60 - 67.5) ** 2 + (5 - 12.5) ** 2) / (2 * 27.5**2))


def test_a_tiny_run_saves_the_signals_and_the_gain_of_every_layer(tmp_path, monkeypatch):
    monkeypatch.setitem(comparison.TASKS, "made_up", SMALL_TASK)
    monkeypatch.setattr(report_022, "wait_for_free_memory", lambda: None)
    assert where.run_network(tmp_path, "made_up", (4, 8), 3, (2, 4)).startswith("DONE")
    saved = json.loads(where.network_file(tmp_path, "made_up", (4, 8), 3).read_text(encoding="utf-8"))
    assert [layer["layer"] for layer in saved["layers"]] == [1, 2] and list(saved["layers"][0]["after"]) == ["2", "4"]
    rows = where.cases_of([saved])
    assert len(rows) == 4 and {row["new"] for row in rows} == {2, 4} and all(np.isfinite(row["gain"]) for row in rows)
    assert where.run_network(tmp_path, "made_up", (4, 8), 3, (2, 4)).startswith("SKIP")  # a finished network is not trained again


def test_a_policy_grows_the_layer_it_names(tmp_path, monkeypatch):
    monkeypatch.setitem(comparison.TASKS, "made_up", SMALL_TASK)
    monkeypatch.setattr(report_022, "wait_for_free_memory", lambda: None)
    assert where.run_policy(tmp_path, "made_up", (4, 4), 3, "last_layer").startswith("DONE")
    saved = json.loads(where.policy_file(tmp_path, "made_up", (4, 4), 3, "last_layer").read_text(encoding="utf-8"))
    assert saved["chosen_layers"] == [2] * where.GROWTHS and saved["neurons_at_the_end"] == [4, 4 + where.GROWTHS * where.NEURONS_OF_A_GROWTH]
    assert len(saved["generations"]) == where.GROWTHS + 1
    network, task, data = small_network_with_its_data()
    assert where.layer_of_the_policy("narrowest_layer", network, task, data, 1.0, 1, 10) == 1  # the layer of 4 neurons, not the one of 8
    assert where.layer_of_the_policy("first_layer", network, task, data, 1.0, 1, 10) == 0
    assert where.layer_of_the_policy("formula", network, task, data, 1.0, 1, 10) == 0  # 2.7 (1/sqrt(8) - 1/sqrt(16)) = 0.28 is more than 1/sqrt(4) - 1/sqrt(12) = 0.21


@pytest.mark.parametrize("sizes", [[784, 4, 4, 10], [784, 8, 8, 8, 8, 10], [8, 4, 4, 4, 4], [784, 16, 64, 10]])
def test_every_plan_stays_within_its_budget_of_weights(sizes):
    budget = 0.5 * where.weights_of(sizes)
    for policy in where.PLANS_WITH_A_BUDGET:
        plan = where.plan_with_a_budget(policy, sizes, budget)
        assert len(plan) == len(sizes) - 2 and sum(plan) >= 1 and all(new >= 0 for new in plan)
        assert where.weights_of_a_plan(sizes, plan) <= budget
    formula = where.plan_with_a_budget(where.FORMULA_WITH_BUDGET, sizes, budget)
    assert all(where.weights_of_a_plan(sizes, where.one_more(formula, place)) > budget for place in range(len(formula)))  # no layer can pay for one more neuron


def test_the_weights_of_a_plan_count_the_weights_between_two_layers_that_both_grow():
    assert where.weights_of([3, 2, 1]) == (3 + 1) * 2 + (2 + 1) * 1
    assert where.with_new_neurons([8, 4, 4, 2], [1, 3]) == [8, 5, 7, 2]
    # one new neuron in each of two layers of 4: 9 incoming, 1 bias... and the weight between the two new neurons
    assert where.weights_of_a_plan([8, 4, 4, 2], [1, 1]) == (9 * 5 + 6 * 5 + 6 * 2) - (9 * 4 + 5 * 4 + 5 * 2)
    assert where.plan_with_a_budget(where.FIRST_LAYER_WITH_BUDGET, [8, 4, 4, 2], 30) == [2, 0]  # a neuron of the first layer costs 14 weights
    assert where.plan_with_a_budget(where.NARROWEST_WITH_BUDGET, [8, 16, 4, 2], 60) == [0, 3]  # the layer of 4 neurons; a neuron costs 17 + 2
