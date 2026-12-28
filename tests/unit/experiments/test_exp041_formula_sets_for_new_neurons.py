"""Experiment 041: the formulas of the file, the letters calculated from the weights, how a deeper network grows, and the summary."""

import json
import math
from dataclasses import replace

import pytest
import torch

import experiments.exp041_formula_sets_for_new_neurons as experiment
import experiments.exp041_formulas_from_the_weights as formulas
import experiments.exp041_grades_of_the_formula_sets as grades

LETTERS = {"n": 8, "N": 16, "K": 10, "loss": 0.7, "eps": formulas.SMALL_NUMBER, "r_in": 0.6, "r_out": 0.5, "v_row": 0.9, "a_f": 0.4,
           "D_all": 3.0, "D_next": 2.0, "D_post": 1.0, "D_corr": 4.0, "D_spec": 50.0, "D_norm": 0.2}


def dense_network(sizes: list[int], seed: int = 1, scale: float = 1.5) -> formulas.Layers:
    generator = torch.Generator().manual_seed(seed)
    return [(scale * torch.randn(neurons, comes_in, generator=generator, dtype=torch.float64) / math.sqrt(comes_in),
             0.3 * torch.randn(neurons, generator=generator, dtype=torch.float64)) for comes_in, neurons in zip(sizes, sizes[1:])]


# ---------------------------------------------------------------- the formula sets of the file

def test_the_file_has_every_pair_of_a_learning_and_a_forgetting_formula_once():
    sets = formulas.formula_sets()
    assert len(sets) == 100
    assert len({(one.learning, one.forgetting) for one in sets}) == 100
    assert len({one.learning for one in sets}) == len({one.forgetting for one in sets}) == 10


def test_every_formula_of_the_file_can_be_calculated_from_the_letters():
    for row in formulas.differences_of_the_formula_sets(formulas.formula_sets(), LETTERS):
        assert row["L"] > 0 and row["F"] > 0 and row["d_raw"] > 0


def test_the_first_set_is_the_formula_of_report_026():
    first = formulas.differences_of_the_formula_sets(formulas.formula_sets(), LETTERS)[0]
    assert first["set"] == "C001"
    assert first["d_raw"] == pytest.approx((LETTERS["n"] * math.log(LETTERS["K"]) / (150 * LETTERS["N"] * LETTERS["D_all"])) ** 0.25)


def test_a_formula_reads_powers_logarithms_and_roots():
    assert formulas.value_of(formulas.parsed_formula("x = (a * 2)^(1/2) + ln(b) - sqrt(a)"), {"a": 8, "b": math.e}) == pytest.approx(4 + 1 - math.sqrt(8))


def test_a_formula_must_not_hold_anything_else():
    with pytest.raises(ValueError):
        formulas.value_of(formulas.parsed_formula("x = open(a)"), {"a": 1})


def test_a_difference_above_the_largest_one_is_cut_and_both_are_kept():
    row = formulas.differences_of_the_formula_sets(formulas.formula_sets()[:1], LETTERS | {"D_all": 1e-6})[0]
    assert row["d_raw"] > 1 and row["d_used"] == formulas.LARGEST_DIFFERENCE and row["was_clipped"]


def test_with_one_output_the_formula_that_divides_by_ln_K_has_no_value():
    rows = formulas.differences_of_the_formula_sets(formulas.formula_sets()[:2], LETTERS | {"K": 1})
    assert rows[0]["forgetting"] == "F01" and rows[0]["d_used"] is None and rows[0]["was_clipped"] is None
    assert rows[1]["forgetting"] == "F02" and rows[1]["d_used"] > 0


# ---------------------------------------------------------------- the letters

def test_the_effective_rank_goes_from_0_to_1():
    one_direction = torch.outer(torch.arange(1.0, 5.0, dtype=torch.float64), torch.arange(1.0, 7.0, dtype=torch.float64))
    assert formulas.effective_rank(one_direction) == pytest.approx(0, abs=1e-9)
    assert formulas.effective_rank(torch.eye(4, 6, dtype=torch.float64)) == pytest.approx(1)
    assert formulas.effective_rank(torch.ones(1, 6, dtype=torch.float64)) == 1.0


def test_the_difference_of_the_neurons_goes_from_0_to_1():
    same = torch.ones(3, 5, dtype=torch.float64) * torch.tensor([[1.0], [-2.0], [3.0]], dtype=torch.float64)
    assert formulas.difference_of_the_neurons(same) == pytest.approx(0)
    assert formulas.difference_of_the_neurons(torch.eye(3, 5, dtype=torch.float64)) == pytest.approx(1)
    assert formulas.difference_of_the_neurons(torch.ones(1, 5, dtype=torch.float64)) == 1.0


def test_half_of_the_inputs_pass_through_a_relu_neuron_without_bias():
    sums = formulas.Bells(torch.zeros(4, dtype=torch.float64), torch.ones(4, dtype=torch.float64))
    assert formulas.active_part(sums, "relu") == pytest.approx(0.5, abs=0.01)


def test_the_change_of_the_outputs_agrees_with_copies_that_are_really_made():
    """D_all against a simulation: inputs with mean 0 and spread 1, every neuron gets two copies with opposite changes."""
    inputs, neurons, outputs, examples = 64, 12, 5, 40_000
    layers = dense_network([inputs, neurons, outputs])
    (weight, bias), (reader, _) = layers
    generator = torch.Generator().manual_seed(5)
    data = torch.randn(examples, inputs, generator=generator, dtype=torch.float64)
    directions = torch.nn.functional.normalize(torch.randn(neurons, inputs, generator=generator, dtype=torch.float64), dim=1)
    change = formulas.TEST_DIFFERENCE * weight.norm(dim=1, keepdim=True) * directions
    before = torch.tanh(data @ weight.T + bias)
    after = (torch.tanh(data @ (weight + change).T + bias) + torch.tanh(data @ (weight - change).T + bias)) / 2
    moved = (after - before) @ reader.T
    simulated = formulas.PERCENT_SQUARED * (moved - moved.mean(1, keepdim=True)).square().mean()
    calculated = formulas.letters_of_a_layer(layers, 0, "tanh", neurons, tokens=False)["D_all"]
    assert calculated == pytest.approx(float(simulated), rel=0.25)


def test_the_letters_of_a_first_layer_and_of_a_last_hidden_layer():
    layers = dense_network([10, 8, 8, 8, 4])
    first, last = (formulas.letters_of_a_layer(layers, place, "relu", 8, tokens=False) for place in (0, 2))
    assert first["D_corr"] == pytest.approx(first["D_all"])  # no layer before it says which inputs change together
    assert last["D_next"] == pytest.approx(last["D_all"])  # the next layer is the output layer
    assert first["D_next"] != pytest.approx(first["D_all"])
    for letters in (first, last):
        assert letters["D_spec"] >= letters["D_all"] > 0
        assert all(0 <= letters[name] <= 1 for name in ("r_in", "r_out", "v_row", "a_f"))


def test_fewer_new_neurons_change_the_outputs_less():
    layers = dense_network([10, 8, 4])
    half, all_of_them = (formulas.letters_of_a_layer(layers, 0, "tanh", new, tokens=False)["D_all"] for new in (4, 8))
    assert 0 < half < all_of_them


def test_with_one_output_nothing_is_taken_away():
    letters = formulas.letters_of_a_layer(dense_network([10, 8, 8, 1]), 0, "tanh", 8, tokens=False)
    assert letters["D_all"] > 0 and letters["D_spec"] > 0 and letters["r_out"] > 0


# ---------------------------------------------------------------- a deeper network that grows

CLASSES = 3


def made_up_data(seed: int = 0) -> experiment.report_022.Data:
    generator = torch.Generator().manual_seed(2 + seed)
    inputs = torch.randn(600, 6, generator=generator, dtype=torch.float64)
    targets = torch.randint(CLASSES, (600,), generator=generator)
    return experiment.report_022.Data(inputs, targets, inputs, targets)


SMALL_TASK = replace(experiment.TASKS["made_up"], data=made_up_data, inputs=6, outputs=CLASSES, steps=20, steps_after=10)


@pytest.mark.parametrize("place", [0, 1, 2])
def test_exact_copies_in_any_hidden_layer_leave_the_answers_as_they_are(place):
    network, data = experiment.new_network(SMALL_TASK, 3, 4, seed=1), made_up_data()
    copies = experiment.report_022.copies_of_every_neuron(experiment.report_022.Growth(4, 2.5))
    changes = experiment.report_022.changes_that_cancel_out(network[2 * place][0], copies, torch.Generator().manual_seed(3))
    grown = experiment.grown_networks(network, place, changes, [0.0, 0.2], copies)
    assert grown[2 * place].shape == (2, 10, network[2 * place].shape[2]) and grown[2 * place + 2].shape[2] == 10
    exact, different = experiment.changes_of_the_answers(network, grown, data, "tanh")
    assert exact == pytest.approx(0, abs=1e-12) and different > 1e-4


def test_networks_trained_together_do_not_affect_each_other():
    data, two = made_up_data(), experiment.new_network(SMALL_TASK, 2, 4, seed=1)
    two = [torch.cat([weight, 0.5 * weight]) for weight in two]
    together, _ = experiment.train(two, data, SMALL_TASK, 10, batch_seed=4, moments=2)
    alone, _ = experiment.train([weight[1:] for weight in two], data, SMALL_TASK, 10, batch_seed=4, moments=2)
    assert together["loss"][-1][1] == pytest.approx(alone["loss"][-1][0], rel=1e-5)  # the training is in 32 bits
    assert together["accuracy"][-1][1] == alone["accuracy"][-1][0]


def test_the_kept_weights_come_back_in_64_bits_and_the_given_ones_stay_as_they_are():
    network = experiment.new_network(SMALL_TASK, 2, 4, seed=1)
    before = [weight.clone() for weight in network]
    _, kept = experiment.train(network, made_up_data(), SMALL_TASK, 10, batch_seed=4, moments=2, keep_at=(0, 10))
    assert all(weight.dtype == torch.float64 for weight in kept[10]) and not any(weight.requires_grad for weight in network)
    assert all(torch.equal(weight, old) for weight, old in zip(network, before))
    assert all(torch.allclose(weight, old, atol=1e-6) for weight, old in zip(kept[0], before)) and not torch.allclose(kept[10][0], before[0])


@pytest.mark.parametrize("difference, trained", [(1.0, 1.0), (0.99, 1.0), (0.2, 1.03**-54), (0.203, 1.03**-54), (0.21, 1.03**-53), (0.0, 0.0)])
def test_formula_sets_with_close_differences_are_trained_with_the_same_one(difference, trained):
    assert experiment.trained_difference(difference) == pytest.approx(trained, rel=1e-12)
    assert difference == 0 or abs(experiment.trained_difference(difference) / difference - 1) < 0.016


def test_a_run_saves_every_case_and_the_summary_holds_the_cases_so_far(tmp_path, monkeypatch):
    monkeypatch.setitem(experiment.TASKS, "made_up", SMALL_TASK)
    monkeypatch.setattr(experiment.report_022, "wait_for_free_memory", bool)
    assert experiment.run_network(tmp_path, "made_up", 2, 4, 0).startswith("DONE")
    files = sorted((tmp_path / "runs/made_up/2x4/seed0").glob("moment*.json"))
    assert len(files) == len(experiment.MOMENTS_OF_ADDING) * 2 * len(experiment.GROWTHS)
    case = json.loads(files[0].read_text(encoding="utf-8"))
    assert case["differences"][:case["fixed"]] == [0.0, *experiment.FIXED_DIFFERENCES]
    assert all(case["differences"][row["copy"]] == row["d_trained"] for row in case["formula_sets"])
    assert len(case["differences"]) < case["fixed"] + 60  # close differences share a copy
    assert len(case["formula_sets"]) == 100 and len(case["loss"]) == experiment.MOMENTS + 1 and len(case["loss"][0]) == len(case["differences"])
    assert case["accuracy"][0][0] == pytest.approx(case["unchanged"]["accuracy"][0][0])  # exact copies answer like the network before
    assert experiment.run_network(tmp_path, "made_up", 2, 4, 0).startswith("SKIP")

    files[-1].unlink()  # a run that has not finished yet
    grades.write_summary(tmp_path, "running", 0, 1)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "running" and summary["cases"] == len(files) - 1
    assert len(summary["formula_sets"]) == 100 and len(summary["learning"]) == len(summary["forgetting"]) == 10
    grades.write_table_of_all_rows(tmp_path)
    lines = (tmp_path / "rows_in_every_case.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0].split(",") == grades.TABLE_COLUMNS and len(lines) == 1 + 100 * (len(files) - 1)


def test_the_workers_start_as_new_pythons_with_their_number_of_threads():
    """Not as copies of this process, which stood still on Linux (Experiments 041 and 042 on Eden)."""
    with experiment.pool_of_workers(1, threads=2) as pool:
        assert pool._mp_context.get_start_method() == "spawn"
        assert pool.submit(torch.get_num_threads).result(timeout=300) == 2
