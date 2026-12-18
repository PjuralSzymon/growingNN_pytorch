import numpy as np
import pytest

from experiments import exp024_2_layer_size_and_growth as layer_experiment
from experiments.exp024_5_formula_on_new_layers import (
    GAPS, GROWTHS, LENGTHS, SHARES, STEPS_AFTER, TASKS, Growth, difference_from_the_formula, judged, layer_means, scores_at_lengths,
)

NEURONS, START, FORGETTING, LOSS = 10, 0.01, 2.0, 3.0  # N, d0, F and the loss before the growth of a made-up layer that is doubled


def made_up_layer(power: int = 4, kind: str = "numbers") -> dict:
    """It learns L ln(d / d0) and forgets F d^p, the same at every length of the training."""
    loss, learning = LOSS, SHARES[kind] * LOSS
    learned = [learning * max(0.0, np.log(gap / START)) if gap else 0.0 for gap in GAPS]
    run = {"loss_before": loss, "answers": [FORGETTING * gap**power for gap in GAPS],
           "loss": [(loss - np.array(learned)).tolist()] * (len(LENGTHS) + 1)}
    return layer_means([run, run], Growth(NEURONS, 2.0))


def test_no_layer_was_used_to_find_the_formula():
    assert not {str(growth) for growth in GROWTHS} & {str(growth) for growth in layer_experiment.AXES + layer_experiment.PAIRS}


def test_every_activation_is_seen_with_more_than_one_kind_of_data():
    seen = {(case.activation, case.data) for case in TASKS.values()}
    for activation in ("tanh", "gelu", "relu"):
        assert len([data for name, data in seen if name == activation]) >= 2


def test_a_new_activation_changes_nothing_else():
    assert TASKS["images_tanh"].steps == TASKS["images"].steps and STEPS_AFTER["images_gelu"] == STEPS_AFTER["images"]
    assert STEPS_AFTER["synthetic_relu"] == STEPS_AFTER["synthetic"] and STEPS_AFTER["images_sgd"] == 400


def test_every_length_is_measured_at_a_whole_number_of_steps():
    for steps in STEPS_AFTER.values():
        assert steps * LENGTHS[-1] % len(LENGTHS) == 0


@pytest.mark.parametrize("kind", SHARES)
@pytest.mark.parametrize("activation, power", [("tanh", 4), ("relu", 3)])
def test_the_formula_gives_the_difference_where_learning_and_forgetting_are_equally_steep(activation, power, kind):
    learning = SHARES[kind] * LOSS
    best = difference_from_the_formula(made_up_layer(power, kind), activation, kind)
    assert learning / best == pytest.approx(power * FORGETTING * best ** (power - 1))
    tried = np.linspace(START, 1, 10_000)
    assert tried[(learning * np.log(tried / START) - FORGETTING * tried**power).argmax()] == pytest.approx(best, abs=2e-4)


def test_the_score_is_full_at_the_best_measured_difference_and_never_below_zero():
    layer = made_up_layer()
    net_gain = np.array(layer["loss_at_lengths"][0])[0] - layer["loss_at_lengths"][0] - np.array(layer["forgetting"])
    assert scores_at_lengths(layer, GAPS[net_gain.argmax()]) == pytest.approx([100] * len(LENGTHS))
    assert scores_at_lengths(layer, 2.0) == [0] * len(LENGTHS)


def test_every_rule_of_a_layer_is_judged_at_every_length():
    scores = judged(made_up_layer(), "tanh", "numbers")["scores"]
    assert list(scores) == ["formula", "always 0.1", "always 0.2"] and {len(values) for values in scores.values()} == {len(LENGTHS)}
