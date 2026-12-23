import json

import experiments.exp040_learning_and_forgetting_by_number_of_neurons as exp040


def test_numbers_of_new_neurons_go_from_one_to_four_times_the_layer():
    assert exp040.numbers_of_new_neurons(4) == [1, 2, 3, 4, 6, 8, 12, 16]
    assert max(exp040.numbers_of_new_neurons(64)) == 256


def test_difference_of_the_formula_is_at_most_the_largest_and_largest_without_change():
    assert exp040.difference_of_the_formula(4, 4, 1.0, 0.0) == exp040.LARGEST_DIFFERENCE
    assert exp040.difference_of_the_formula(4, 4, 1.0, 1e-9) == exp040.LARGEST_DIFFERENCE
    assert 0 < exp040.difference_of_the_formula(4, 4, 0.2, 0.01) < exp040.LARGEST_DIFFERENCE


def test_one_small_network_is_measured_and_saved(tmp_path):
    assert exp040.measure("synthetic", 4, 0, tmp_path).startswith("DONE")
    saved = json.loads((tmp_path / "synthetic_4_0.json").read_text())
    assert [row["n"] for row in saved["rows"]] == exp040.numbers_of_new_neurons(4)
    assert len(saved["unchanged"]) == exp040.MOMENTS + 1 and all(len(row["loss"]) == exp040.MOMENTS + 1 for row in saved["rows"])
    assert exp040.measure("synthetic", 4, 0, tmp_path).startswith("SKIP")
