import numpy as np

from experiments.exp024_4_formula_settings import (
    START_GRID,
    TOP_GRID,
    best_settings,
    calculated_layer,
    crossing_gap,
    fitted_learning,
    logarithm_basis,
    weights_for,
)


def test_fitted_learning_recovers_a_logarithm():
    gaps = np.concatenate([[0.0], np.logspace(-3, np.log10(2.0), 41)])
    learning = 0.3 * np.log10(1 + gaps / 0.05)
    usable = gaps >= 0.001
    start, scale = fitted_learning(gaps[usable], learning[usable], logarithm_basis, START_GRID,
                                   weights_for(gaps[usable], "every_gap"))
    assert abs(start - 0.05) / 0.05 < 0.05
    assert abs(scale - 0.3) / 0.3 < 0.01


def test_crossing_is_the_first_fall_below_zero():
    difference = np.array([0.5, 0.2, -0.1, 0.4, -0.2])
    grid = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert crossing_gap(difference, grid) == 3.0


def test_crossing_is_none_when_the_first_line_stays_above():
    assert crossing_gap(np.ones(5), TOP_GRID[:5]) is None


def test_weights_for_decades_sum_to_the_number_of_decades():
    gaps = np.array([0.001, 0.002, 0.005, 0.01, 0.1, 1.0])
    weights = weights_for(gaps, "every_decade")
    assert np.isclose(weights.sum(), 4.0)  # decades 1e-3, 1e-2, 1e-1, 1e0


def test_best_settings_never_ranks_a_baseline():
    settings = {
        "learning": {"a|to_top|every_gap": {"median": 0.1, "per_task": {"synthetic": 0.1}}},
        "forgetting": {
            "calculated_fixed_power": {"median": 0.3, "per_task": {"synthetic": 0.3}},
            "measured_fitted_power": {"median": 0.0, "per_task": {"synthetic": 0.0}},
        },
        "top": {
            "measured|none|measured_jump_crossing": {"median": 0.0, "per_task": {"synthetic": 0.0}},
            "a|to_top|every_gap|calculated_fixed_power|mixed_top": {"median": 0.2, "per_task": {"synthetic": 0.2}},
        },
    }
    best = best_settings(settings)
    assert best["forgetting"]["best"] == "calculated_fixed_power"
    assert best["top"]["best"] == "a|to_top|every_gap|calculated_fixed_power|mixed_top"


def layer_that_follows_the_rule(loss_before: float, added: int) -> dict:
    """a, s, C and k are all constant x loss_before^power x added^power."""
    gaps = np.concatenate([[0.0], np.logspace(-3, 0, 61)])
    a, s, C, k = 0.05 * loss_before * added, 0.02 * loss_before, 0.3 * added, 0.5 * loss_before
    top = TOP_GRID[np.argmax(a * np.log10(1 + (TOP_GRID / s) ** 2) - k * C * TOP_GRID**4)]
    learning = a * np.log10(1 + (gaps / s) ** 2)
    return {"loss_before": loss_before, "added": added, "power": 4, "C": C, "top_gap": top, "gaps": gaps,
            "learning": learning, "top_learning": learning.max()}


def test_a_layer_is_calculated_without_its_own_measurements():
    others = [layer_that_follows_the_rule(loss, added) for loss, added in ((1, 2), (2, 4), (3, 8), (1.5, 16), (2.5, 2), (1.2, 8))]
    layer = layer_that_follows_the_rule(1.8, 6)
    calculated = calculated_layer(layer, others, None)
    assert np.isclose(calculated["a"], 0.05 * 1.8 * 6, rtol=0.05)
    assert np.isclose(calculated["s"], 0.02 * 1.8, rtol=0.05)
    assert np.isclose(calculated["C"], 0.3 * 6, rtol=0.05)
    assert np.isclose(calculated["top"], layer["top_gap"], rtol=0.05)

    only_known_before = {name: layer[name] for name in ("loss_before", "added", "power")}
    assert calculated_layer(only_known_before, others, None) == calculated
