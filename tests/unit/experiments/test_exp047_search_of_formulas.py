"""Experiment 047, rounds 7 to 9: the features of a layer, and the search through formulas."""

import numpy as np
import torch

import experiments.exp047_search_of_formulas as search
import experiments.exp047_where_and_how_much_to_grow as experiment


def case(network: int, layer: int, new: int, gain: float, **more) -> dict:
    """One choice with every quantity of the search set to 1, apart from those given."""
    values = {key: 1.0 for key, _, _, _ in search.QUANTITIES.values()}
    return values | {"dataset": "made_up", "structure": "4x4", "seed": network, "layer": layer, "new": new, "neurons": 4, "neurons_after": 4 + new, "gain": gain} | more


def test_relative_change_and_stable_rank():
    before = torch.tensor([[3.0, 4.0]])
    assert experiment.relative_change(2 * before, before) == 1.0
    assert abs(experiment.stable_rank(torch.eye(3, dtype=torch.double)) - 3.0) < 1e-12
    assert abs(experiment.stable_rank(torch.ones(3, 3, dtype=torch.double)) - 1.0) < 1e-12


def test_the_bottleneck_is_what_the_outputs_of_the_layer_cannot_give():
    outputs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], dtype=torch.double)
    reachable = outputs @ torch.tensor([[2.0], [-1.0]], dtype=torch.double) + 0.5
    left, part = experiment.part_that_the_layer_cannot_give(outputs, reachable)
    assert left < 1e-20 and part < 1e-20
    unreachable = torch.tensor([[1.0], [-1.0], [1.0], [-1.0]], dtype=torch.double)  # at right angles to both outputs and to the constant
    left, part = experiment.part_that_the_layer_cannot_give(outputs, unreachable)
    assert abs(left - 4.0) < 1e-12 and abs(part - 1.0) < 1e-12


def test_a_formula_that_follows_the_gain_gets_the_best_grades():
    cases = [case(network, layer, new, gain=network + 10.0 * (layer == 1) + new, reach=network + 10.0 * (layer == 1) + new)
             for network in (1, 2, 3) for layer in (1, 2) for new in (2, 8)]
    sizes, quantities = search.logarithms_of_the_sizes(cases), search.logarithms_of_the_quantities(cases)
    follows, against = ("none", [("reach D", 1.0)]), ("none", [("reach D", -1.0)])
    grades = search.Grader(cases).grades(np.array([search.scores_of(follows, sizes, quantities), search.scores_of(against, sizes, quantities)]))
    best_layer = np.mean([case["gain"] for case in cases if case["layer"] == 1])
    assert abs(grades[0, 0] - best_layer) < 1e-12 and grades[0, 0] > grades[1, 0]
    assert abs(grades[0, 1] - 1.0) < 1e-9 and abs(grades[1, 1] + 1.0) < 1e-9
    assert abs(grades[0, 2] - 1.0) < 1e-9 and abs(grades[1, 2] + 1.0) < 1e-9


def test_a_difference_is_learning_minus_weighted_forgetting():
    cases = [case(1, 1, 2, gain=1.0, reach=8.0, loss_before=3.0), case(1, 2, 2, gain=0.0, reach=2.0, loss_before=3.0)]
    sizes, quantities = search.logarithms_of_the_sizes(cases), search.logarithms_of_the_quantities(cases)
    difference = {"learning": ("none", [("reach D", 1.0)]), "forgetting": ("none", [("loss", 1.0)]), "weight": 1.0}
    assert np.allclose(search.values_of(difference, sizes, quantities), [5.0, -1.0])
    assert search.quantities_of(difference) == ["reach D", "loss"]
    assert search.needs_of(difference) == "weights"


def test_formulas_are_written_for_the_report():
    assert search.written(("none", [("N", -1.0)])) == "N^{-1}"
    assert search.written(("ln", [("first layer", 1.0)])) == "\\ln\\left(1 + \\tfrac{n}{N}\\right) \\cdot P"
    written = search.written({"learning": ("none", [("N", -1.0)]), "forgetting": ("none", [("n", 0.5)]), "weight": 0.012})
    assert written == "N^{-1} \\; - \\; 1.2 \\cdot 10^{-2} \\cdot n^{0.5}"


def test_the_search_finds_the_quantity_that_decides_the_gain():
    random = np.random.default_rng(0)
    cases = []
    for network in range(12):
        for layer in (1, 2, 3):
            moved = float(random.uniform(0.5, 2.0))
            cases += [case(network, layer, new, gain=moved * (4 ** -0.5 - (4 + new) ** -0.5), moved_since_start_in=moved) for new in (2, 8)]
    sizes, quantities = search.logarithms_of_the_sizes(cases), search.logarithms_of_the_quantities(cases)
    formulas, grades = search.search(sizes, quantities, search.Grader(cases), ("structure", "history"))
    best = formulas[int(np.argmax(grades[:, 1]))]
    assert abs(grades[:, 1].max() - 1.0) < 1e-9
    assert ("moved since start, in", 1.0) in best[1] or any(name == "moved since start, in" and exponent > 0 for name, exponent in best[1])
