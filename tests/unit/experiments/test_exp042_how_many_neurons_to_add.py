"""Experiment 042: the 50 methods, the letters of a layer, the difference from the weights, how networks of several widths train together, and the grades."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

import experiments.exp024_1_difference_of_copied_neurons as report_022
import experiments.exp041_formula_sets_for_new_neurons as exp041
import experiments.exp041_formulas_from_the_weights as formulas
import experiments.exp042_grades_of_the_methods as grades
import experiments.exp042_how_many_neurons_to_add as experiment
import experiments.exp042_methods_for_the_number_of_neurons as methods

X = np.array([1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0, 4.0, 8.0])
NO_LETTERS = {"q_r": 0.0, "q_kappa": 0.0, "C": 0.0, "d_r": 0.0}


def dense_network(sizes: list[int], seed: int = 1, scale: float = 1.5) -> formulas.Layers:
    generator = torch.Generator().manual_seed(seed)
    return [(scale * torch.randn(neurons, comes_in, generator=generator, dtype=torch.float64) / math.sqrt(comes_in),
             0.3 * torch.randn(neurons, generator=generator, dtype=torch.float64)) for comes_in, neurons in zip(sizes, sizes[1:])]


def numbers_for_all_models(learning: dict | None = None, forgetting: dict | None = None) -> dict:
    """Every learning model with a small straight rise and every forgetting model as in report 025, unless given."""
    found = {"learning": {name: {"a": 0.0, "b": 0.0, "k": 1.0, "p": 1.0, "x0": 1.0} for name in methods.LEARNING_MODELS},
             "forgetting": {name: dict.fromkeys(model.numbers, 0.0) for name, model in methods.FORGETTING_MODELS.items()}}
    for name in ("F3", "F5", "F6", "F7", "F10"):
        found["forgetting"][name]["a"] = 1 / methods.FORGETTING_OF_REPORT_025
    found["learning"].update(learning or {})
    found["forgetting"].update(forgetting or {})
    return found


# ---------------------------------------------------------------- the methods

def test_there_are_the_50_methods_of_the_list():
    numbers = [method.number for method in methods.METHODS]
    assert len(numbers) == len(set(numbers)) == 50
    assert {1, 11, 20, 45, 65, 83, 100} <= set(numbers) and not {2, 14, 42, 82, 93} & set(numbers)
    by_number = {method.number: method for method in methods.METHODS}
    assert (by_number[45].learning, by_number[45].forgetting) == ("L5", "F5")
    assert (by_number[100].learning, by_number[100].forgetting) == ("L10", "F10")


def test_every_learning_model_is_zero_without_new_neurons():
    numbers = {"a": 0.3, "b": 0.01, "k": 2.0, "p": 0.7, "x0": 0.5}
    for model in methods.LEARNING_MODELS.values():
        assert model.value(np.array([0.0]), numbers)[0] == pytest.approx(0, abs=1e-12), model.name


@pytest.mark.parametrize("name, numbers", [("L1", {"a": 0.2}), ("L2", {"a": 0.3, "k": 1.0}), ("L5", {"a": 0.1, "p": 0.5}),
                                           ("L8", {"a": 0.2, "b": 0.02}), ("L10", {"a": 0.4, "x0": methods.STARTS[10], "p": 1.0})])
def test_a_fit_finds_the_numbers_of_a_learning_curve(name, numbers):
    model = methods.LEARNING_MODELS[name]
    found = model.fitted(X, model.value(X, numbers))
    assert model.value(X, found) == pytest.approx(model.value(X, numbers), abs=1e-9)
    assert found["a"] == pytest.approx(numbers["a"])


def test_the_first_forgetting_model_is_the_one_of_report_025():
    assert methods.FORGETTING_MODELS["F1"].value(X, NO_LETTERS, {}) == pytest.approx(X / 600)
    assert methods.FORGETTING_MODELS["F1"].fitted(X, X / 300, NO_LETTERS) == {}


def test_a_fit_finds_the_numbers_of_a_forgetting_curve():
    letters = {"q_r": np.linspace(0.1, 0.8, len(X)), "q_kappa": np.cos(np.arange(len(X))) ** 2, "C": np.linspace(0, 0.5, len(X)) ** 2, "d_r": X / (1 + X)}
    for name, numbers in (("F2", {"alpha": -0.4}), ("F5", {"a": 0.002, "c": 0.01}), ("F10", {"a": 0.001, "b": 0.002, "c": -0.0005, "d": 0.003, "e": 0.004})):
        model = methods.FORGETTING_MODELS[name]
        assert model.fitted(X, model.value(X, letters, numbers), letters) == pytest.approx(numbers), name


# ---------------------------------------------------------------- the letters and the difference

def test_the_letters_of_a_layer_go_from_0_to_1():
    same_for_all, only_one = torch.ones(3, 5, dtype=torch.float64), torch.zeros(3, 5, dtype=torch.float64)
    only_one[:, 2] = 1.0
    assert methods.concentration_of_the_readers(same_for_all) == pytest.approx(0)
    assert methods.concentration_of_the_readers(only_one) == pytest.approx(1)
    assert methods.lost_direction(torch.eye(4, 6, dtype=torch.float64)) == pytest.approx(0)
    assert methods.lost_direction(torch.ones(4, 6, dtype=torch.float64)) == pytest.approx(1)
    assert methods.rank_deficit(torch.eye(4, 6, dtype=torch.float64)) == pytest.approx(0)


@pytest.mark.parametrize("sizes, place", [([6, 8, 5], 0), ([6, 8, 8, 8, 5], 1), ([6, 8, 8, 5], 1)])
def test_the_change_of_the_outputs_is_the_one_of_experiment_041_for_every_number_of_new_neurons(sizes, place):
    layers = dense_network(sizes)
    layer = methods.layer_before_growth(layers, place, "tanh", tokens=False)
    for new in (1, 3, 4, 8, 20):
        assert layer.changes_of_the_outputs(np.array([new]))[0] == pytest.approx(formulas.letters_of_a_layer(layers, place, "tanh", new, False)["D_all"], rel=1e-6)


def test_the_difference_is_the_one_of_the_first_formula_set_of_experiment_041():
    layers = dense_network([6, 8, 8, 5])
    layer = methods.layer_before_growth(layers, 0, "gelu", tokens=False)
    for new in (2, 8, 16):
        values = {"n": new, "N": 8, "K": 5, "loss": 0.7, "eps": formulas.SMALL_NUMBER} | formulas.letters_of_a_layer(layers, 0, "gelu", new, False)
        first = formulas.differences_of_the_formula_sets(formulas.formula_sets()[:1], values)[0]
        assert layer.differences(np.array([new]))[0] == pytest.approx(first["d_used"])
    assert layer.differences(np.array([0]))[0] == 0


def test_the_copies_change_as_much_of_the_weights_as_report_022_adds():
    layers = dense_network([6, 8, 5])
    layer, weight = methods.layer_before_growth(layers, 0, "tanh", tokens=False), layers[0][0]
    for new in (3, 8, 12):
        copies = report_022.copies_of_every_neuron(report_022.Growth(8, (8 + new) / 8))
        changes = report_022.changes_that_cancel_out(weight, copies, torch.Generator().manual_seed(0))
        difference = layer.differences(np.array([new]))[0]
        expected = float((difference * changes).square().sum() / weight.square().sum())
        assert layer.perturbations(np.array([new]))[0] == pytest.approx(expected)


# ---------------------------------------------------------------- the number of new neurons of a method

def test_a_method_adds_the_number_with_the_highest_learning_minus_forgetting():
    layer = methods.layer_before_growth(dense_network([6, 16, 5]), 0, "tanh", tokens=False)
    counts = {row["method"]: row for row in methods.counts_of_the_methods(numbers_for_all_models({"L2": {"a": 0.05, "k": 1.0}}), layer)}
    best_share = math.log(600 * 0.05 * 1.0) / 1.0  # where a k e^(-k x) = 1 / 600
    assert abs(counts[11]["n"] - best_share * 16) <= 1 and not counts[11]["at_the_limit"]


def test_a_straight_line_for_both_gives_nothing_or_as_many_as_allowed():
    layer = methods.layer_before_growth(dense_network([6, 16, 5]), 0, "tanh", tokens=False)
    more = {row["method"]: row for row in methods.counts_of_the_methods(numbers_for_all_models({"L1": {"a": 0.01}}), layer)}
    less = {row["method"]: row for row in methods.counts_of_the_methods(numbers_for_all_models({"L1": {"a": 0.001}}), layer)}
    assert more[1]["n"] == methods.MOST_NEW_NEURONS * 16 and more[1]["at_the_limit"]
    assert less[1]["n"] == 0 and not less[1]["at_the_limit"]


# ---------------------------------------------------------------- networks of several widths at once

def test_the_grid_goes_from_one_new_neuron_to_eight_times_the_layer():
    assert experiment.grid_counts(4) == [1, 2, 4, 8, 16, 32]
    assert experiment.grid_counts(32) == [1, 2, 4, 8, 16, 32, 64, 128, 256]


def test_networks_that_train_together_differ_less_than_two_times_in_width():
    groups = experiment.groups_of_similar_width([1, 2, 4, 8, 16, 32, 5, 12], 4)
    assert sorted(sum(groups, [])) == [1, 2, 4, 5, 8, 12, 16, 32]
    for group in groups:
        assert 4 + group[-1] < 2 * (4 + group[0])


@pytest.mark.parametrize("activation, optimizer", [("tanh", "adam"), ("relu", "adam"), ("gelu", "adam"), ("relu", "sgd")])
def test_neurons_that_do_nothing_do_not_change_the_training(activation, optimizer):
    task = replace(exp041.TASKS["made_up"], activation=activation, optimizer=optimizer)
    data, network = report_022.data_from_a_random_network(0), exp041.new_network(task, 2, 6, seed=1)
    wider = experiment.with_neurons_that_do_nothing(network, 0, 11)
    history, kept = exp041.train(network, data, task, 20, 5, 2, (20,))
    history_of_wider, kept_of_wider = exp041.train(wider, data, task, 20, 5, 2, (20,))
    assert np.array(history_of_wider["loss"]) == pytest.approx(np.array(history["loss"]), rel=1e-5)
    assert torch.allclose(kept_of_wider[20][0][:, :6], kept[20][0], rtol=0, atol=1e-5)  # the same but for the rounding of the last digits
    assert torch.allclose(kept_of_wider[20][2][:, :, :6], kept[20][2], rtol=0, atol=1e-5)
    assert kept_of_wider[20][0][:, 6:].abs().max() == 0 and kept_of_wider[20][1][:, 6:].abs().max() == 0 and kept_of_wider[20][2][:, :, 6:].abs().max() == 0


def test_the_changes_of_many_copies_cancel_out_and_are_as_long_as_the_weights():
    layer = torch.randn(3, 4, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    changes = experiment.changes_of_the_copies(layer, [9, 9, 2], torch.Generator().manual_seed(1))
    assert changes.shape == (20, 4)
    for neuron, of_neuron in enumerate(changes.split([9, 9, 2])):
        assert of_neuron.sum(0).abs().max() < 1e-12
        assert of_neuron.norm(dim=1) == pytest.approx(np.full(len(of_neuron), float(layer[neuron].norm())))
    few = experiment.changes_of_the_copies(layer, [3, 2, 1], torch.Generator().manual_seed(1))
    assert torch.equal(few, report_022.changes_that_cancel_out(layer, [3, 2, 1], torch.Generator().manual_seed(1)))


def test_the_number_of_weights_counts_what_a_new_neuron_brings():
    network = exp041.new_network(exp041.TASKS["made_up"], 2, 6, seed=1)  # 8 inputs, 6, 6, 4 outputs
    before = 8 * 6 + 6 + 6 * 6 + 6 + 6 * 4 + 4
    assert experiment.number_of_weights(network, 1, 0) == before
    assert experiment.number_of_weights(network, 1, 3) == before + 3 * (6 + 1 + 4)


def test_a_model_without_forgetting_is_counted_apart_from_how_far_it_is():
    calculated, measured = np.array([0.002, -0.001, 0.004, 0.0]), np.array([0.001, 0.001, 0.002, 0.001])
    assert grades.times_away(calculated, measured) == pytest.approx(2)
    assert grades.part_without_forgetting(calculated) == 0.5


# ---------------------------------------------------------------- one case and its grades

SMALL_TASK = replace(exp041.TASKS["made_up"], steps=40)


def small_case(seed: int = 0, dataset: str = "made_up") -> dict:
    """One layer of a small network, measured as in the experiment."""
    data = report_022.data_from_a_random_network(seed)
    network = exp041.new_network(SMALL_TASK, 2, 4, seed)
    unchanged, _ = exp041.train(network, data, SMALL_TASK, 40, 2_000 + seed, experiment.MOMENTS)
    numbers = numbers_for_all_models({"L2": {"a": 0.05, "k": 1.0}})
    return {"dataset": dataset, "depth": 2, "width": 4, "seed": seed, **experiment.measure_layer(SMALL_TASK, data, network, unchanged, 1, seed, numbers)}


def test_a_case_holds_every_number_of_the_grid_twice_and_the_number_of_every_method():
    case = small_case()
    with_difference = {row["n"]: row for row in case["counts"] if not row["exact_copies"]}
    exact = {row["n"]: row for row in case["counts"] if row["exact_copies"]}
    assert sorted(exact) == case["grid"] == [1, 2, 4, 8, 16, 32]
    assert set(case["grid"]) <= set(with_difference) and {method["n"] for method in case["methods"]} - {0} <= set(with_difference)
    assert len(case["methods"]) == 50
    for row in case["counts"]:
        assert len(row["loss"]) == experiment.MOMENTS + 1 and row["accuracy"] is None
        assert (row["change"] < 1e-9) == row["exact_copies"]  # exact copies forget nothing
        assert (row["d"] == 0) == row["exact_copies"]
    assert with_difference[8]["weights"] == case["weights_before"] + 8 * (4 + 1 + 4)
    assert exact[4]["loss"][0] == pytest.approx(case["unchanged"]["loss"][0], rel=1e-5)


def test_the_grades_have_a_row_for_every_method_and_model():
    cases = [small_case(0), small_case(1), small_case(0, "other"), small_case(1, "other")]
    numbers = numbers_for_all_models({"L2": {"a": 0.05, "k": 1.0}})
    found = grades.grades_of(cases, numbers, moment=-1)
    assert len(found["methods"]) == 50 and len(found["layers"]) == 2 and found["layers"][0]["networks"] == 2
    assert set(found["learning_models"]) == {"without_a_model", *methods.LEARNING_MODELS} and set(found["forgetting_models"]) == set(methods.FORGETTING_MODELS)
    by_number = {row["method"]: row for row in found["methods"]}
    assert by_number[11]["distance_of_the_number"] >= 0 and "loss_above_the_lowest_with_numbers_of_the_other_datasets" in by_number[11]
    assert found["learning_models"]["L8"]["distance_when_fitted_to_the_layer"] >= 0
    assert found["forgetting_models"]["F1"]["times_away"] >= 1 and found["forgetting_models"]["F1"]["part_without_forgetting"] == 0
    json.dumps(found)


def test_a_run_saves_every_layer_and_the_summary_holds_the_cases_so_far(tmp_path, monkeypatch):
    if not methods.NUMBERS_FILE.is_file():
        pytest.skip("the numbers of the models are not fixed yet")
    monkeypatch.setitem(experiment.PARTS, "small", experiment.Part({"made_up": SMALL_TASK}, (2,), (4,), 1))
    monkeypatch.setattr(experiment.report_022, "wait_for_free_memory", bool)
    assert experiment.run_network(tmp_path, "small", "made_up", 2, 4, 0).startswith("DONE")
    assert [path.name for path in sorted((tmp_path / "runs/made_up/2x4/seed0").glob("layer*.json"))] == ["layer1.json", "layer2.json"]
    assert experiment.run_network(tmp_path, "small", "made_up", 2, 4, 0).startswith("SKIP")
    grades.write_summary(tmp_path, "running", 1, 3)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert (summary["status"], summary["done"], summary["total"], summary["cases"]) == ("running", 1, 3, 2)
    assert len(summary["at_the_end"]["methods"]) == len(summary["after_a_tenth"]["methods"]) == 50
    grades.write_tables(tmp_path)
    assert len((tmp_path / "all_methods.csv").read_text(encoding="utf-8").splitlines()) == 1 + 2 * 50
    assert (tmp_path / "all_counts.csv").read_text(encoding="utf-8").startswith("dataset,depth,width,seed,layer,N,K,n,exact_copies")
