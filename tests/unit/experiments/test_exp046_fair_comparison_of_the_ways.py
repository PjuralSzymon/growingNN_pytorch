"""The fair comparison of Experiment 046: the growth by any number of neurons, the grades, and a tiny run."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from experiments import exp024_1_difference_of_copied_neurons as report_022
from experiments import exp041_formula_sets_for_new_neurons as exp041
from experiments import exp046_fair_comparison_of_the_ways as comparison
from experiments import exp046_grades_of_the_ways as grades
from experiments import exp046_growing_several_times as growing
from experiments import exp046_ways_to_add_neurons as ways_to_add

NOTHING_CHANGES = ("net2net", "random_without_output", "opposite_pairs", "gradmax", "new_directions", *(f"relative_{d:g}" for d in ways_to_add.DIFFERENCES_OF_RELATIVES),
                   *(name for name in ways_to_add.WAYS_OF_ROUND_3 | ways_to_add.WAYS_OF_ROUND_4 | ways_to_add.WAYS_OF_ROUND_5 if name != "ours"),
                   "gradmax_then_random_without_input", "input_0_where_there_is_room", "both_kinds_where_there_is_room",
                   "input_0_quiet_where_there_is_room", "both_kinds_quiet_where_there_is_room")
ALL_WAYS = {name: way for this_round in comparison.ROUNDS.values() for name, way in this_round.ways.items()}
SMALL_TASK = replace(exp041.TASKS["made_up"], steps=60)


@pytest.fixture(autouse=True)
def relu_as_in_the_experiment(monkeypatch):
    monkeypatch.setitem(report_022.ACTIVATIONS, "relu", ways_to_add.relu_with_slope_one_at_zero)


def growing_layer(new: int, activation: str = "relu") -> ways_to_add.LayerThatGrows:
    task = replace(exp041.TASKS["mnist"], inputs=12, outputs=5, activation=activation)
    generator = torch.Generator().manual_seed(0)
    inputs, targets = torch.randn(700, 12, generator=generator), torch.randint(5, (700,), generator=generator)
    data = report_022.Data(inputs, targets, inputs[:100], targets[:100])
    return ways_to_add.LayerThatGrows(exp041.new_network(task, 2, 8, 1), 0, task, data, 1.5, 0, new)


@pytest.mark.parametrize("new", [2, 8, 32])
@pytest.mark.parametrize("name", ALL_WAYS)
def test_every_way_adds_the_wanted_number_of_neurons(name, new):
    layer = growing_layer(new)
    grown = ALL_WAYS[name](layer)
    assert grown[0].shape[1] == 8 + new and grown[2].shape[2] == 8 + new
    answers = [exp041.outputs_of_networks(weights, layer.data.inputs.double(), "relu") for weights in (grown, layer.network)]
    assert torch.allclose(*answers) == (name in NOTHING_CHANGES)


WAYS_WITH_A_NAME_THAT_CHANGE_NOTHING = ("north_select", "north_weight")


@pytest.mark.parametrize("new", [2, 8, 32])
@pytest.mark.parametrize("name", [name for name in ways_to_add.WAYS_WITH_A_NAME if name != "ours"])
def test_the_ways_with_a_name_add_the_wanted_number_of_neurons(name, new):
    layer = growing_layer(new)
    grown = ways_to_add.WAYS_WITH_A_NAME[name](layer)
    assert grown[0].shape[1] == 8 + new and grown[1].shape[1] == 8 + new and grown[2].shape[2] == 8 + new
    assert all(bool(torch.isfinite(weight).all()) for weight in grown)
    answers = [exp041.outputs_of_networks(weights, layer.data.inputs.double(), "relu") for weights in (grown, layer.network)]
    # growing five times, the quasi-identity keeps every old neuron whole and gives the other new neurons weights of 0
    keeps_the_old_neurons_whole = name.startswith("quasi_identity") and new == 32
    assert torch.allclose(*answers) == (name in WAYS_WITH_A_NAME_THAT_CHANGE_NOTHING or keeps_the_old_neurons_whole)


def test_the_quasi_identity_of_main_turns_every_neuron_into_two_halves():
    layer = growing_layer(8)
    grown = ways_to_add.quasi_identity_of_main(layer)
    assert torch.allclose(grown[0][0, 0::2], layer.weight / 2) and torch.allclose(grown[0][0, 1::2], layer.weight / 2)
    assert torch.allclose(grown[1][0, 0::2], layer.bias / 2) and torch.allclose(grown[2][0, :, 1::2], layer.reader / 2)
    # with ReLU the two halves give half of what the old neuron gave, so the next layer hears half of the layer
    inputs = layer.data.inputs.double()
    heard = [weights[2][0] @ torch.relu(inputs @ weights[0][0].T + weights[1][0, :, 0]).T for weights in (grown, layer.network)]
    assert torch.allclose(heard[0], heard[1] / 2)


def test_the_old_way_tells_the_two_halves_apart_by_a_part_of_the_next_neuron():
    layer = growing_layer(8)
    grown = ways_to_add.quasi_identity_with_a_difference(layer)
    first, second = grown[0][0, 0::2], grown[0][0, 1::2]
    assert torch.allclose((first + second) / 2, layer.weight / 2)  # together they are still the two halves
    assert torch.allclose(first - second, 2 * ways_to_add.DIFFERENCE_OF_DOUBLED_NEURONS * (layer.weight / 2).roll(-1, 0))
    assert torch.allclose(grown[2][0], ways_to_add.quasi_identity_of_main(growing_layer(8))[2][0])  # the reader is not told apart
    # a layer that does not double is only rescaled
    assert all(torch.equal(*pair) for pair in zip(ways_to_add.quasi_identity_with_a_difference(growing_layer(2)), ways_to_add.quasi_identity_of_main(growing_layer(2))))


def test_north_weight_looks_where_no_old_neuron_looks():
    layer = growing_layer(4)  # 12 inputs and a bias for 8 neurons: 5 directions that no old neuron uses
    grown = ways_to_add.north_weight(layer)
    new = torch.cat([grown[0][0, 8:], grown[1][0, 8:]], 1)
    assert (new @ layer.old_neurons_with_bias().T).abs().max() < 1e-9
    assert torch.allclose(new.norm(dim=1), layer.old_neurons_with_bias().norm(dim=1).mean().expand(4))
    assert not grown[2][0, :, 8:].any() and torch.equal(grown[0][0, :8], layer.weight)


def test_north_weight_keeps_random_weights_where_the_old_neurons_use_every_direction():
    task = replace(exp041.TASKS["mnist"], inputs=5, outputs=3)
    inputs, targets = torch.randn(50, 5), torch.randint(3, (50,))
    network = exp041.new_network(task, 2, 8, 1)
    network[1] = torch.randn_like(network[1])  # 5 inputs and a bias for 8 neurons: the old neurons use all 6 directions
    layer = ways_to_add.LayerThatGrows(network, 0, task, report_022.Data(inputs, targets, inputs, targets), 1.5, 0, 4)
    grown = ways_to_add.north_weight(layer)
    new = torch.cat([grown[0][0, 8:], grown[1][0, 8:]], 1)
    assert torch.allclose(new.norm(dim=1), layer.old_neurons_with_bias().norm(dim=1).mean().expand(4)) and (grown[0][0, 8:].norm(dim=1) > 0).all()


def test_north_select_keeps_the_candidates_with_the_highest_orthogonality():
    # what the neurons of a layer give: two equal columns count as one dimension, two columns at right angles as two
    same, apart = torch.tensor([[1.0, 1.0], [2.0, 2.0], [0.0, 0.0]]), torch.tensor([[1.0, 0.0], [0.0, 2.0], [0.0, 0.0]])
    assert ways_to_add.orthogonality_of(same)[0] == 1 and ways_to_add.orthogonality_of(apart)[0] == 2
    assert ways_to_add.orthogonality_of(apart) > ways_to_add.orthogonality_of(same)
    grown = ways_to_add.north_select(growing_layer(4))
    assert not grown[2][0, :, 8:].any() and grown[0].shape[1] == 12


def test_firefly_gives_the_same_neurons_for_the_same_seed_and_moves_the_network_only_a_little():
    layer = growing_layer(8)
    first, second = ways_to_add.firefly(layer), ways_to_add.firefly(growing_layer(8))
    assert all(torch.equal(*pair) for pair in zip(first, second))
    answers = [exp041.outputs_of_networks(weights, layer.data.inputs.double(), "relu") for weights in (first, layer.network)]
    assert (answers[0] - answers[1]).abs().max() < 0.05 * answers[1].abs().max()
    candidates = ways_to_add.FireflyCandidates(growing_layer(8))
    assert torch.allclose(exp041.outputs_of_networks(candidates.network_with_all(torch.zeros(16, dtype=torch.float64)), layer.data.inputs.double(), "relu"), answers[1])


def test_a_relative_is_as_long_as_its_parent_and_turned_away_by_its_difference():
    layer = growing_layer(8)
    parents = layer.weight
    for difference, cosine in ((0.0, 1.0), (1.0, 2**-0.5), (math.inf, 0.0)):
        relatives = ways_to_add.relative(growing_layer(8), difference)[0][0, 8:]
        if difference != 1.0:  # in between, the random direction is not exactly at a right angle to the parent
            assert torch.allclose(relatives.norm(dim=1), parents.norm(dim=1))
        found = torch.nn.functional.cosine_similarity(relatives, parents).mean()
        assert found == pytest.approx(cosine, abs=0.2)


def test_relatives_with_output_take_it_from_their_parent():
    layer = growing_layer(32)  # four relatives for every neuron
    grown = ways_to_add.relative(layer, 0.0, share=0.2)
    assert torch.allclose(grown[2][0, :, :8], 0.8 * layer.reader) and torch.allclose(grown[2][0, :, 8:12], 0.05 * layer.reader[:, :1].expand(-1, 4))
    answers = [exp041.outputs_of_networks(weights, layer.data.inputs.double(), "relu") for weights in (grown, layer.network)]
    assert torch.allclose(*answers)  # exact copies of the incoming weights: the parts add up to the old output


def test_new_directions_look_at_nothing_that_an_old_neuron_looks_at():
    layer = growing_layer(4)  # 8 neurons with 12 inputs: 4 directions are free
    new = ways_to_add.new_directions(layer)[0][0, 8:]
    assert (new @ layer.weight.T).abs().max() < 1e-9 and torch.allclose(new.norm(dim=1), layer.weight.norm(dim=1).mean().expand(4))


@pytest.mark.parametrize("activation", ["relu", "tanh"])
def test_what_comes_into_a_layer_is_close_to_what_random_inputs_give(activation):
    task = replace(exp041.TASKS["mnist"], inputs=12, outputs=5, activation=activation)
    layer = ways_to_add.LayerThatGrows(exp041.new_network(task, 3, 16, 1), 2, task, growing_layer(8).data, 1.5, 0)
    inputs = torch.randn(12, 50_000, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    for weight, bias in zip(layer.network[:4:2], layer.network[1:4:2]):
        inputs = report_022.ACTIVATIONS[activation](weight[0] @ inputs + bias[0])
    mean, covariance = layer.what_comes_in()
    assert torch.allclose(mean, inputs.mean(1), atol=0.05)
    assert torch.allclose(covariance.diagonal(), inputs.var(1), rtol=0.3, atol=0.03)  # the sums are not exactly bell curves


def test_a_half_active_neuron_has_its_sum_around_zero_and_spreads_as_the_old_ones():
    task = replace(exp041.TASKS["mnist"], inputs=12, outputs=5)
    layer = ways_to_add.LayerThatGrows(exp041.new_network(task, 3, 16, 1), 2, task, growing_layer(8).data, 1.5, 0, 16)
    grown = ways_to_add.half_active(layer)
    inputs = torch.randn(12, 50_000, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    for weight, bias in zip(layer.network[:4:2], layer.network[1:4:2]):
        inputs = report_022.ACTIVATIONS["relu"](weight[0] @ inputs + bias[0])
    sums = grown[4][0] @ inputs + grown[5][0]
    assert sums[16:].mean(1).abs().max() < 0.1 * sums[16:].std(1).min()
    assert sums[16:].std(1).mean() == pytest.approx(float(sums[:16].std(1).median()), rel=0.15)


def test_new_neurons_listen_most_to_the_inputs_that_the_old_ones_weigh_strongly():
    layer = growing_layer(32)
    layer.weight[:, :6] *= 10
    new = ways_to_add.random_where_the_layer_listens(layer)[0][0, 8:]
    assert new[:, :6].abs().mean() > 5 * new[:, 6:].abs().mean() and torch.allclose(new.norm(dim=1), layer.weight.norm(dim=1).mean().expand(32))


def test_a_mirror_is_active_exactly_where_its_parent_is_not():
    layer = growing_layer(32)  # 8 parents: 8 mirrors, and 24 random neurons
    grown = ways_to_add.mirror(layer)
    assert torch.equal(grown[0][0, 8:16], -layer.weight) and torch.equal(grown[1][0, 8:16], -layer.bias) and (grown[1][0, 16:] == 0).all()
    inputs = layer.data.inputs.double().T
    sums = grown[0][0] @ inputs + grown[1][0]
    assert torch.allclose(sums[8:16], -sums[:8]) and not ((sums[8:16] > 0) & (sums[:8] > 0)).any()
    turned = ways_to_add.mirror(growing_layer(2), 0.3)[0][0, 8:]
    assert torch.nn.functional.cosine_similarity(turned, -layer.weight[:2]).min() > 0.8 and turned.shape[0] == 2


def test_the_sum_of_a_mixed_neuron_is_a_mix_of_the_sums_of_the_old_ones():
    layer = growing_layer(32)
    grown = ways_to_add.mix_of_the_old_ones(layer)
    new_weight, new_bias = grown[0][0, 8:], grown[1][0, 8:]
    mix = torch.linalg.lstsq(layer.weight.T, new_weight.T).solution  # (8 old, 32 new)
    assert torch.allclose(layer.weight.T @ mix, new_weight.T, atol=1e-9) and torch.allclose(layer.bias.T @ mix, new_bias.T, atol=1e-9)
    assert torch.allclose(new_weight.norm(dim=1), layer.weight.norm(dim=1).mean().expand(32)) and (grown[2][0, :, 8:] == 0).all()


def test_a_neuron_without_input_changes_nothing_and_has_outgoing_weights_as_long_as_the_old_ones():
    layer = growing_layer(8)
    grown = ways_to_add.random_without_input(layer)
    assert (grown[0][0, 8:] == 0).all() and (grown[1][0, 8:] == 0).all()
    assert torch.allclose(grown[2][0, :, 8:].norm(dim=0), layer.reader.norm(dim=0).mean().expand(8))
    assert torch.allclose(ways_to_add.random_without_input(growing_layer(8), 0.3)[2][0, :, 8:], 0.3 * grown[2][0, :, 8:])


def test_both_kinds_are_in_one_layer_and_every_new_neuron_has_one_end_at_zero():
    layer = growing_layer(8)
    grown = ways_to_add.both_kinds(layer, outgoing_times=0.3, incoming_times=0.5)
    incoming, outgoing = grown[0][0, 8:], grown[2][0, :, 8:]
    assert (incoming[:4] == 0).all() and (outgoing[:, 4:] == 0).all()
    assert torch.allclose(outgoing[:, :4].norm(dim=0), 0.3 * layer.reader.norm(dim=0).mean().expand(4))
    assert torch.allclose(incoming[4:].norm(dim=1), 0.5 * layer.weight.norm(dim=1).mean().expand(4))


@pytest.mark.parametrize("new, has_room", [(2, True), (3, True), (4, False), (8, False)])  # 12 inputs, 8 neurons
def test_a_layer_gets_neurons_without_input_only_while_it_has_more_inputs_than_neurons(new, has_room):
    with_room = {"input_0_where_there_is_room": ways_to_add.random_without_input, "both_kinds_where_there_is_room": ways_to_add.both_kinds}
    for name, kind in with_room.items():
        grown = ways_to_add.WAYS_OF_ROUND_8[name](growing_layer(new))
        same = (kind if has_room else ways_to_add.random_without_output)(growing_layer(new))
        assert all(torch.equal(one, other) for one, other in zip(grown, same)), name
    quiet = ways_to_add.both_kinds_quiet_where_there_is_room(growing_layer(new))
    same = ways_to_add.both_kinds(growing_layer(new), 0.3, 0.5) if has_room else ways_to_add.random_without_output(growing_layer(new))
    assert all(torch.equal(one, other) for one, other in zip(quiet, same))
    without_input = ways_to_add.input_0_quiet_where_there_is_room(growing_layer(new))
    same = ways_to_add.random_without_input(growing_layer(new), 0.3) if has_room else ways_to_add.random_without_output(growing_layer(new))
    assert all(torch.equal(one, other) for one, other in zip(without_input, same))


def test_outgoing_weights_at_right_angles_while_there_is_room():
    few = ways_to_add.random_without_input_orthogonal(growing_layer(2))[2][0, :, 8:]  # 2 new neurons, 8 readers
    assert torch.allclose(few.T @ few, torch.eye(2, dtype=torch.float64) * few.norm(dim=0)[0] ** 2, atol=1e-9)
    many = ways_to_add.random_without_input_orthogonal(growing_layer(32))[2][0, :, 8:]
    assert many.shape == (8, 32) and torch.allclose(many.norm(dim=0), many.norm(dim=0)[0].expand(32))


def test_gradmax_then_random_leaves_no_new_neuron_without_weights():
    layer = growing_layer(32)
    alone, with_random = ways_to_add.gradmax(layer), ways_to_add.gradmax_then_random(growing_layer(32))
    assert (alone[0][0, 8:].norm(dim=1) == 0).all() and (alone[2][0, :, 8:].norm(dim=0) == 0).sum() > 0
    has_no_weights = (with_random[0][0, 8:].norm(dim=1) == 0) & (with_random[2][0, :, 8:].norm(dim=0) == 0)
    assert not has_no_weights.any() and torch.equal(alone[2], with_random[2])


def test_gradmax_filled_up_with_input_0_keeps_all_incoming_weights_at_zero_and_changes_nothing():
    layer = growing_layer(32)
    alone, filled = ways_to_add.gradmax(layer), ways_to_add.gradmax_then_random_without_input(growing_layer(32))
    found = alone[2][0, :, 8:].norm(dim=0) > 0
    assert 0 < found.sum() < 32 and torch.equal(alone[2][0, :, 8:][:, found], filled[2][0, :, 8:][:, found])  # the directions of GradMax stay
    assert (filled[0][0, 8:] == 0).all() and (filled[2][0, :, 8:].norm(dim=0) > 0).all()
    assert torch.allclose(filled[2][0, :, 8:][:, ~found].norm(dim=0), layer.reader.norm(dim=0).mean().expand(int((~found).sum())))
    answers = exp041.outputs_of_networks(layer.network, layer.data.validation_inputs, layer.task.activation)
    assert torch.allclose(exp041.outputs_of_networks(filled, layer.data.validation_inputs, layer.task.activation), answers)


def test_among_copies_the_first_copy_is_the_old_neuron():
    assert ways_to_add.places_of_the_new_neurons("ours", 4, 2) == [1, 3]
    assert ways_to_add.places_of_the_new_neurons("net2net", 2, 4) == [1, 2, 4, 5]
    assert ways_to_add.places_of_the_new_neurons("gradmax", 4, 2) == [4, 5]


def test_with_the_usual_relu_the_neurons_of_gradmax_never_change(monkeypatch):
    monkeypatch.setitem(report_022.ACTIVATIONS, "relu", torch.relu)
    layer = growing_layer(8)
    grown = ways_to_add.gradmax(layer)
    _, trained = comparison.train_with_records(grown, layer.data, layer.task, 1.0, 20, 0)
    assert torch.equal(trained[0][0, 8:], grown[0][0, 8:]) and torch.allclose(trained[2][0, :, 8:], grown[2][0, :, 8:], atol=1e-6)


def test_a_record_is_kept_at_the_first_steps_and_at_the_end():
    assert comparison.steps_with_a_record(1000)[:4] == [0, 1, 2, 3] and comparison.steps_with_a_record(1000)[-1] == 1000
    assert comparison.steps_with_a_record(20) == [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 20]


def test_what_the_new_neurons_became():
    incoming = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0], [0.0, 0.0]])
    outgoing = torch.tensor([[1.0, 1.0, 0.5, 0.0]])
    found = comparison.what_the_new_neurons_became(incoming, outgoing, [2, 3])
    assert found == {"unused": 0.5, "size": 0.25, "similar": 0.5}


def test_the_part_until_a_way_stays_better():
    steps = np.array([0, 10, 50, 100])
    assert grades.part_until_it_stays_better(np.array([-1.0, -1, -1, -1]), steps) == 0
    assert grades.part_until_it_stays_better(np.array([0.0, 2, -1, -1]), steps) == 0.5
    assert np.isnan(grades.part_until_it_stays_better(np.array([0.0, -1, -1, 1]), steps))


def record(losses: list[list[float]]) -> dict:
    return {"steps": [0, 10, 100], "loss": losses, "accuracy": [None] * 3}


def test_the_grades_of_a_case():
    network = {"unchanged": {"1.0": record([[2.0], [2.0], [1.9]])}}
    case = {"ways": ["ours", "other"], "change": [0.1, 0.0], "seconds": {"ours": 0.5, "other": 0.1},
            "after": {"1.0": record([[2.2, 2.0], [2.1, 1.8], [1.8, 2.0]]) | {"new_neurons": [{"unused": 0.0, "size": 1.0, "similar": 0.9}, {"unused": 0.5, "size": 0.3, "similar": 0.2}]}},
            "big_from_the_start": {"1.0": record([[9.0], [9.0], [1.7]])}}
    found = grades.grades_of_a_case(network, case, grades.Rates(["1.0", "1.0"], "1.0", "1.0"))
    assert found["jump"] == pytest.approx([10, 0]) and found["change"] == pytest.approx([0.5, 0])
    assert found["dip"] == pytest.approx([5, 5]) and found["learning"] == pytest.approx([5, -5]) and found["learning_short"] == pytest.approx([-5, 10])
    assert found["ahead_of_big"] == pytest.approx([-5, -15]) and found["pays"].tolist() == [100, 0] and found["unused"].tolist() == [0, 50]
    assert found["break_even"][0] == 1.0 and np.isnan(found["break_even"][1])


def test_the_verdict_needs_all_datasets_but_one():
    better, worse, unclear = [1.0, 0.5, 1.5], [-1.0, -1.5, -0.5], [0.2, -0.5, 0.9]
    assert grades.verdict_of({"a": better, "b": better, "c": unclear}) == "better than ours"
    assert grades.verdict_of({"a": better, "b": unclear, "c": unclear}) == "no clear difference"
    assert grades.verdict_of({"a": better, "b": better, "c": worse}) == "no clear difference"
    assert grades.verdict_of({"a": worse, "b": worse, "c": unclear}) == "worse than ours"


def test_a_run_that_is_not_finished_already_has_a_summary(tmp_path, monkeypatch):
    monkeypatch.setitem(comparison.TASKS, "made_up", SMALL_TASK)
    monkeypatch.setitem(comparison.PARTS, "tiny", comparison.Part((8,), (0.25, 1.0), 1.0, 0.5))
    monkeypatch.setattr(report_022, "wait_for_free_memory", lambda: None)
    assert comparison.run_network(tmp_path, "1", "tiny", "made_up", 2, 8, 5).startswith("DONE")
    grades.write_summary(tmp_path, "running", 1, 4)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert (summary["status"], summary["done"], summary["total"], summary["networks"], summary["kinds_of_growth"]) == ("running", 1, 4, 1, 4)
    assert "made_up: the tuning seeds" in summary["seeds_of_the_tables"] and set(summary["tuned"]["table"]) == set(comparison.ROUNDS["1"].ways)
    assert summary["tuned"]["table"]["net2net"]["change"]["mean"] == pytest.approx(0, abs=1e-9) and summary["tuned"]["table"]["random"]["change"]["mean"] > 1
    assert comparison.run_network(tmp_path, "1", "tiny", "made_up", 2, 8, 5).startswith("SKIP")
    assert any(line.startswith("ours") for line in grades.lines_of_the_summary(tmp_path))


def test_a_later_round_trains_the_same_networks_again(tmp_path, monkeypatch):
    monkeypatch.setitem(comparison.TASKS, "made_up", SMALL_TASK)
    monkeypatch.setitem(comparison.PARTS, "tiny", comparison.Part((8,), (1.0,), 1.0, 0.5))
    monkeypatch.setattr(report_022, "wait_for_free_memory", lambda: None)
    for round_name in ("1", "2"):
        comparison.run_network(tmp_path / round_name, round_name, "tiny", "made_up", 1, 8, 5)
    first, second = (json.loads((tmp_path / round_name / "runs/made_up/1x8/seed5.json").read_text(encoding="utf-8")) for round_name in ("1", "2"))
    assert first["unchanged"] == second["unchanged"] and "big_from_the_start" not in second["cases"][0]
    ours = [case["after"]["1.0"]["loss"][-1][case["ways"].index("ours")] for case in (first["cases"][0], second["cases"][0])]
    assert ours[0] == pytest.approx(ours[1], rel=1e-5)
    grades.write_summary(tmp_path / "2", "complete", 1, 1)
    assert "relative_0.3" in json.loads((tmp_path / "2" / "summary.json").read_text(encoding="utf-8"))["tuned"]["table"]


def test_a_way_is_compared_with_every_reference_by_the_same_rule():
    kinds = [("a", place) for place in range(6)] + [("b", place) for place in range(6)]
    learning = np.array([[1.0, 3.0, 2.0]] * 12) + np.linspace(0, 0.1, 12)[:, None]
    all_grades = {grade: learning for grade in grades.BETTER_WHEN_HIGHER}
    found = grades.comparison_with(kinds, all_grades, ["ours", "gradmax", "new"], "gradmax")
    assert set(found) == {"ours", "new"}
    assert found["new"]["learning"]["verdict"] == "worse than gradmax" and found["ours"]["learning"]["verdict"] == "worse than gradmax"
    assert found["new"]["dip"]["verdict"] == "better than gradmax"  # a lower dip is the better one
    assert found["new"]["learning"]["lead_by_dataset"]["a"][0] == pytest.approx(-1.0)
    assert set(grades.comparison_with_the_references(kinds, all_grades, ["ours", "gradmax", "new"])) == {"gradmax"}


def growing_network_of_a_round(ways: list[str], losses: list[float], seed: int = 5, optimizer: str = "adam") -> dict:
    """A saved network of the growing experiment with one generation of two records, where every way has its own loss."""
    record = {"steps": [0, 10], "loss": [losses, losses], "accuracy": [None, None]}
    return {"settings": {"optimizer": optimizer}, "dataset": "made_up", "depth": 1, "seed": seed, "ways": ways, "first_generation": record,
            "after": {"1.0": {"ways": [record], "never_grows": [record]}}}


@pytest.mark.parametrize("optimizer, loss", [("adam", 2.0), ("sgd", 3.0), ("plain_sgd", 3.0)])
def test_one_end_at_zero_repeats_the_way_that_fits_the_optimizer(optimizer, loss):
    ways = ["ours", "random_without_output", "random_without_input"]
    grown = grades.growing_with_one_end_at_zero(growing_network_of_a_round(ways, [1.0, 2.0, 3.0], optimizer=optimizer))
    assert grown["ways"] == ways + [grades.ONE_END_AT_ZERO] and grown["after"]["1.0"]["ways"][0]["loss"] == [[1.0, 2.0, 3.0, loss]] * 2
    case = {"layer": 1, "N": 8, "n": 8, "ways": ways, "seconds": dict(zip(ways, (0.1, 0.2, 0.3))), "change": [0.5, 0.0, 0.0],
            "after": {"1.0": {"steps": [0, 10], "loss": [[1.0, 2.0, 3.0]] * 2, "accuracy": [None, None], "new_neurons": [{"unused": 0.0}, {"unused": 0.1}, {"unused": 0.2}]}}}
    one = grades.with_one_end_at_zero({"settings": {"optimizer": optimizer}, "cases": [case]})["cases"][0]
    assert one["ways"][-1] == grades.ONE_END_AT_ZERO and one["after"]["1.0"]["loss"] == [[1.0, 2.0, 3.0, loss]] * 2 and len(one["change"]) == 4
    assert one["seconds"][grades.ONE_END_AT_ZERO] == pytest.approx(loss / 10) and one["after"]["1.0"]["new_neurons"][-1]["unused"] == pytest.approx(loss / 10 - 0.1)
    assert case["ways"] == ways  # the saved network is not changed


def test_a_network_that_ends_with_a_loss_that_is_not_a_number_counts_as_one_that_learned_nothing():
    # the untrained start network has the loss 2.0; "new" ends as not a number, "high" above the untrained network, "ours" at 1.0
    first = {"steps": [0, 10], "loss": [[2.0], [1.5]], "accuracy": [[0.1], [0.4]]}
    record = {"steps": [0, 10], "loss": [[1.5, 1.5, 1.5], [1.0, float("nan"), 7.0]], "accuracy": [[0.4, 0.4, 0.4], [0.6, 0.0, 0.2]]}
    network = {"settings": {"optimizer": "adam"}, "dataset": "made_up", "depth": 1, "seed": 7, "ways": ["ours", "new", "high"], "first_generation": first,
               "after": {"1.0": {"ways": [record], "never_grows": [{"steps": [0, 10], "loss": [[1.5], [1.4]], "accuracy": [[0.4], [0.45]]}]}}}
    capped = grades.growing_capped_at_the_untrained_network(network)
    assert capped["after"]["1.0"]["ways"][0]["loss"] == [[1.5, 1.5, 1.5], [1.0, 2.0, 2.0]]
    assert capped["after"]["1.0"]["ways"][0]["accuracy"] == [[0.4, 0.4, 0.4], [0.6, 0.1, 0.1]]
    assert capped["after"]["1.0"]["never_grows"] == network["after"]["1.0"]["never_grows"]
    assert capped["not_a_number"] == {"1.0": [False, True, False]}  # only the loss that is not a number is counted
    assert grades.ends_that_are_not_a_number([capped, capped], ["ours", "new", "high"], ["1.0"]) == {"new": {"1.0": 2}}
    assert grades.datasets_with_ends_that_are_not_a_number([capped]) == ["made_up"]
    assert network["after"]["1.0"]["ways"][0]["loss"][1][2] == 7.0  # the saved network stays as it is


def test_the_summary_of_growing_keeps_the_loss_as_it_is():
    # two networks of one dataset: "ours" ends at 1.0 and 3.0, "other" at 0.5 and 2.5, the one that never grows at 1.4 and 3.4, the big one at 0.4 and 2.4
    networks = []
    for shift in (0.0, 2.0):
        first = {"steps": [0, 10], "loss": [[4.0 + shift], [2.0 + shift]], "accuracy": [None, None]}
        of_the_ways = {"steps": [0, 10], "loss": [[2.0 + shift, 2.0 + shift], [1.0 + shift, 0.5 + shift]], "accuracy": [None, None]}
        never = {"steps": [0, 10], "loss": [[2.0 + shift], [1.4 + shift]], "accuracy": [None, None]}
        big = {"steps": [0, 10], "loss": [[1.0 + shift], [0.4 + shift]], "accuracy": [None, None]}
        networks.append({"settings": {"optimizer": "adam"}, "dataset": "made_up", "depth": 1, "seed": 7, "ways": ["ours", "other"], "first_generation": first,
                         "first_generation_of_big": first, "after": {"1.0": {"ways": [of_the_ways], "never_grows": [never], "big_from_the_start": [big]}}})
    rates = {"made_up": grades.Rates(["1.0", "1.0"], "1.0", "1.0")}
    ends = grades.loss_itself_at_the_end(networks, rates, ["ours", "other"], ["made_up"])
    assert ends == {"made_up": {"ours": [1.0, 3.0], "other": [0.5, 2.5], "never_grows": [1.4, 3.4], "big_from_the_start": [0.4, 2.4]}}
    history = grades.history_of_growing(networks, rates, ["ours", "other"], grades.unit_of_the_loss_itself)["made_up"]
    assert history["steps"] == [0, 10, 10, 20] and history["ends_of_generations"] == [10, 20]
    assert history["loss"]["other"] == pytest.approx([5.0, 3.0, 3.0, 1.5]) and history["loss"]["never_grows"] == pytest.approx([5.0, 3.0, 3.0, 2.4])
    in_percent = grades.history_of_growing(networks, rates, ["ours", "other"])["made_up"]  # of the loss after the first generation: 2.0 and 4.0
    assert in_percent["loss"]["other"][-1] == pytest.approx(100 * (0.5 / 2.0 + 2.5 / 4.0) / 2)


def test_the_spike_after_a_growth_is_counted_from_the_loss_before_it():
    # the first generation ends at 2.0; "ours" starts the next one at 2.2 and peaks at 3.0; "other" starts at 2.0, peaks at 4.0 after the first steps, and a later 9.0 is no spike
    first = {"steps": [0, 10], "loss": [[4.0], [2.0]], "accuracy": [None, None]}
    of_the_ways = {"steps": [0, 5, 100, 500], "loss": [[2.2, 2.0], [3.0, 4.0], [1.5, 1.0], [1.0, 9.0]], "accuracy": [None] * 4}
    again = {"steps": [0, 5], "loss": [[1.0, 9.0], [0.5, 9.0]], "accuracy": [None] * 2}  # the second growth starts from 1.0 and from 9.0
    never = {"steps": [0, 5], "loss": [[2.0], [2.1]], "accuracy": [None] * 2}
    network = {"settings": {"optimizer": "adam"}, "dataset": "made_up", "depth": 1, "seed": 7, "ways": ["ours", "other"], "first_generation": first,
               "after": {"1.0": {"ways": [of_the_ways, again], "never_grows": [never]}}}
    spikes = grades.spikes_after_a_growth([network], "1.0", ["ours", "other"], ["made_up"])["made_up"]
    assert spikes["ours"]["at_adding"] == pytest.approx((10 + 0) / 2) and spikes["ours"]["highest"] == pytest.approx((50 + 0) / 2)
    assert spikes["other"]["at_adding"] == pytest.approx(0) and spikes["other"]["highest"] == pytest.approx((100 + 0) / 2)
    assert spikes["never_grows"] == {"at_adding": pytest.approx(0), "highest": pytest.approx(5), "highest_of_networks": [pytest.approx(5)]}
    assert spikes["ours"]["highest_of_networks"] == [pytest.approx(25)] and spikes["other"]["highest_of_networks"] == [pytest.approx(50)]  # one network, the mean of its two growths


@pytest.mark.parametrize("optimizer", ["adam", "sgd", "plain_sgd"])
def test_our_adjusted_way_repeats_the_way_that_was_chosen_for_the_optimizer(optimizer):
    chosen = grades.WAY_OF_OUR_ADJUSTED_WAY[optimizer]
    ways = ["ours", grades.OUTPUT_0, grades.INPUT_0_WITH_ROOM, grades.BOTH_KINDS_WITH_ROOM, grades.INPUT_0_QUIET_WITH_ROOM, grades.BOTH_KINDS_QUIET_WITH_ROOM]
    losses = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    grown = grades.growing_with_our_adjusted_way(growing_network_of_a_round(ways, losses, optimizer=optimizer))
    assert grown["ways"] == ways + [grades.OURS_ADJUSTED]
    assert grown["after"]["1.0"]["ways"][0]["loss"][0][-1] == losses[ways.index(chosen)]
    without_the_ways = growing_network_of_a_round(["ours", grades.OUTPUT_0], [1.0, 2.0])
    assert grades.growing_with_our_adjusted_way(without_the_ways) is without_the_ways


def test_our_adjusted_way_takes_a_chosen_way_from_the_round_that_trained_it():
    chosen_with_sgd = grades.WAY_OF_OUR_ADJUSTED_WAY["sgd"]
    with_adam = growing_network_of_a_round(["ours", grades.OUTPUT_0], [1.0, 2.0], seed=7)
    with_sgd = growing_network_of_a_round(["ours", grades.OUTPUT_0], [1.0, 2.0], seed=8, optimizer="sgd")
    without_a_partner = growing_network_of_a_round(["ours", grades.OUTPUT_0], [1.0, 2.0], seed=9, optimizer="sgd")
    other_round = [growing_network_of_a_round(["ours", chosen_with_sgd], [1.0, 5.0], seed=8, optimizer="sgd")]
    found = grades.growing_networks_with_our_adjusted_way([with_adam, with_sgd, without_a_partner], [other_round])
    assert [network["seed"] for network in found] == [7, 8]  # no round trained the chosen way for the third network: it is left out
    assert all(network["ways"] == ["ours", grades.OUTPUT_0, grades.OURS_ADJUSTED] for network in found)
    assert found[0]["after"]["1.0"]["ways"][0]["loss"] == [[1.0, 2.0, 2.0]] * 2  # with Adam: the numbers of its own "Random, output 0"
    assert found[1]["after"]["1.0"]["ways"][0]["loss"] == [[1.0, 2.0, 5.0]] * 2  # with SGD: the numbers of the other round
    assert grades.growing_with_our_adjusted_way(found[1]) is found[1]  # the summary does not add it a second time


@pytest.mark.parametrize("layer, new, with_room", [(1, 2, True), (1, 8, False), (2, 2, False)])  # 12 inputs, 8 neurons in every layer
def test_for_one_growth_the_ways_of_round_8_repeat_the_trained_kind_of_the_layer(layer, new, with_room, monkeypatch):
    ways = ["ours", grades.OUTPUT_0, grades.INPUT_0, grades.BOTH_KINDS]
    case = {"layer": layer, "N": 8, "n": new, "ways": ways, "seconds": dict.fromkeys(ways, 0.1), "change": [0.5, 0.0, 0.0, 0.0],
            "after": {"1.0": {"steps": [0, 10], "loss": [[1.0, 2.0, 3.0, 4.0]] * 2, "accuracy": [None, None], "new_neurons": [{"unused": 0.0}] * 4}}}
    network = {"settings": {"optimizer": "sgd", "inputs": 12}, "width": 8, "cases": [case]}
    assert grades.layer_has_room(network, case) == with_room
    one = grades.with_our_adjusted_way(network)["cases"][0]
    # the way that was chosen for SGD has shorter weights, which the single growth did not train: no OURS_ADJUSTED there
    assert one["ways"] == ways + [grades.INPUT_0_WITH_ROOM, grades.BOTH_KINDS_WITH_ROOM]
    assert one["after"]["1.0"]["loss"][0][4:6] == ([3.0, 4.0] if with_room else [2.0, 2.0])
    monkeypatch.setattr(grades, "WAY_OF_OUR_ADJUSTED_WAY", {"adam": grades.OUTPUT_0, "sgd": grades.INPUT_0_WITH_ROOM, "plain_sgd": grades.INPUT_0_WITH_ROOM})
    one = grades.with_our_adjusted_way(network)["cases"][0]  # with ways that the single growth has: OURS_ADJUSTED repeats the chosen one
    assert one["ways"] == ways + [grades.INPUT_0_WITH_ROOM, grades.BOTH_KINDS_WITH_ROOM, grades.OURS_ADJUSTED]
    assert one["after"]["1.0"]["loss"][0][6] == one["after"]["1.0"]["loss"][0][4]
    assert case["ways"] == ways and grades.with_our_adjusted_way({"settings": network["settings"], "width": 8, "cases": [case | {"ways": ways[:2]}]})["cases"][0]["ways"] == ways[:2]


def test_a_round_without_both_ways_of_the_rule_has_no_one_end_at_zero():
    network = growing_network_of_a_round(["ours", "random_without_output"], [1.0, 2.0])
    assert grades.growing_with_one_end_at_zero(network) is network


def test_the_ways_of_all_rounds_stand_side_by_side_for_the_networks_that_all_rounds_have():
    first = [growing_network_of_a_round(["ours", "gradmax"], [1.0, 2.0]), growing_network_of_a_round(["ours", "gradmax"], [1.0, 2.0], seed=6)]
    second = [growing_network_of_a_round(["ours", "new"], [1.5, 3.0])]
    found = grades.growing_networks_of_all_rounds([first, second])
    assert [network["seed"] for network in found] == [5]  # the second round has no seed 6
    assert found[0]["ways"] == ["ours", "gradmax", "new"]
    assert found[0]["after"]["1.0"]["ways"][0]["loss"] == [[1.0, 2.0, 3.0]] * 2  # ours is taken from the first round
    assert found[0]["after"]["1.0"]["never_grows"] is first[0]["after"]["1.0"]["never_grows"]
    assert first[0]["ways"] == ["ours", "gradmax"]  # the saved networks are not changed


def test_the_other_dataset_with_sgd_is_mnist():
    with_sgd, with_adam = comparison.TASKS["mnist_sgd"], comparison.TASKS["mnist"]
    assert (with_sgd.optimizer, with_sgd.learning_rate, with_sgd.steps, with_sgd.data) == ("sgd", 0.01, comparison.TASKS["fashion_mnist_sgd"].steps, with_adam.data)


@pytest.mark.parametrize("dataset, optimizer, momentum", [("mnist", "Adam", None), ("mnist_sgd", "SGD", 0.9), ("mnist_plain_sgd", "SGD", 0.0)])
def test_every_task_trains_with_its_own_optimizer(dataset, optimizer, momentum):
    task = comparison.TASKS[dataset]
    made = comparison.new_optimizer([torch.zeros(2, 2, requires_grad=True)], task, 0.3)
    assert type(made).__name__ == optimizer and made.defaults["lr"] == pytest.approx(0.3 * task.learning_rate) and made.defaults.get("momentum") == momentum


def test_plain_sgd_has_the_same_images_and_ten_times_the_rate_of_sgd_with_momentum():
    plain, with_momentum = comparison.TASKS["fashion_mnist_plain_sgd"], comparison.TASKS["fashion_mnist_sgd"]
    assert (plain.data, plain.steps, plain.learning_rate) == (with_momentum.data, with_momentum.steps, 10 * with_momentum.learning_rate)
    assert comparison.ROUNDS["7"].ways == growing.ROUNDS["3"] == comparison.ROUNDS["6"].ways | {"gradmax_then_random_without_input": ways_to_add.gradmax_then_random_without_input}
    assert growing.ROUNDS_TOGETHER == {"all": (("1", "2"), "all_rounds", ()), "1+4": (("1", "4"), "rounds_1_and_4", ("6",)), "4+6": (("4",), "rounds_4_and_6", ("6",))}  # round 3 has its own datasets


def test_growing_several_times_doubles_every_layer_and_has_a_summary(tmp_path, monkeypatch):
    monkeypatch.setitem(comparison.TASKS, "made_up", SMALL_TASK)
    monkeypatch.setattr(report_022, "wait_for_free_memory", lambda: None)
    assert growing.run_network(tmp_path, "1", "made_up", 2, 5).startswith("DONE")
    saved = json.loads(growing.network_file(tmp_path, "made_up", 2, 5).read_text(encoding="utf-8"))
    assert len(saved["after"]["1.0"]["ways"]) == growing.GROWTHS and len(saved["after"]["1.0"]["ways"][0]["loss"][0]) == len(growing.ROUNDS["1"])
    grades.write_summary_of_growing(tmp_path, "running", 1, 3)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["status"] == "running" and set(summary["table"]) == set(growing.ROUNDS["1"])
    history = summary["history"]["made_up"]
    assert len(history["steps"]) == len(history["loss"]["ours"]) == len(history["loss"]["never_grows"]) and len(history["ends_of_generations"]) == growing.GROWTHS + 1
    assert summary["table"]["net2net_with_noise"]["jump"]["mean"] == pytest.approx(0, abs=0.05)
    # the only network has a tuning seed: what the tuning seeds say is the table of the same rate, and the chosen way is written down
    assert summary["on_the_tuning_seeds"]["1.0"]["ours"]["learning"] == summary["by_rate"]["1.0"]["table"]["ours"]["learning"]
    assert summary["our_adjusted_way"] == grades.WAY_OF_OUR_ADJUSTED_WAY
    # the only network has 2 hidden layers: the table of that depth is the whole table
    assert list(summary["by_rate"]["1.0"]["by_depth"]) == ["2"]
    assert summary["by_rate"]["1.0"]["by_depth"]["2"]["ours"]["learning"] == summary["by_rate"]["1.0"]["table"]["ours"]["learning"]


@pytest.mark.parametrize("times", ways_to_add.LITTLE_OUTPUTS)
def test_a_little_output_is_the_random_neuron_with_shorter_outgoing_weights(times):
    silent = ways_to_add.random_without_output(growing_layer(8))
    little = ways_to_add.WAYS_OF_ROUND_10[f"random_with_output_x{times:g}"](growing_layer(8))
    loud = ways_to_add.random_neurons(growing_layer(8))
    assert torch.equal(little[0], silent[0]) and torch.equal(little[0], loud[0])  # the same incoming weights in all three
    assert torch.allclose(little[2][0, :, 8:], times * loud[2][0, :, 8:]) and torch.equal(silent[2][0, :, 8:], torch.zeros_like(silent[2][0, :, 8:]))
    assert torch.equal(little[2][0, :, :8], silent[2][0, :, :8])  # the old neurons stay as they are
    assert list(comparison.ROUNDS["10"].ways) == ["ours", "random_without_output", "random_with_output_x0.03", "random_with_output_x0.1", "random_with_output_x0.3", "random",
                                                  "random_without_input"]


def test_every_way_can_grow_a_network_that_it_has_grown_before():
    layer = growing_layer(8)
    for name, way in growing.ROUNDS["1"].items():
        twice = growing.grown_in_every_layer(growing.grown_in_every_layer(layer.network, way, layer.task, layer.data, 1.5, 1), way, layer.task, layer.data, 1.5, 2)
        assert [weight.shape[1] for weight in twice[::2]] == [32, 32, 5], name


@pytest.mark.parametrize("name", ["ours", "gradmax", "gradmax_then_random", "gradmax_then_random_without_input", "random_without_output"])
def test_a_network_that_left_the_range_of_the_numbers_only_gets_the_new_size(name):
    layer = growing_layer(8)
    broken = [weight * float("nan") for weight in layer.network]
    grown = growing.grown_in_every_layer(broken, growing.ROUNDS["4"][name], layer.task, layer.data, float("nan"), 1)
    assert [weight.shape[1] for weight in grown[::2]] == [16, 16, 5]
    assert all(bool(torch.isnan(weight).any()) for weight in grown)


def test_a_loss_that_is_not_a_number_counts_as_left_the_range_of_the_numbers():
    network = growing_layer(8).network
    assert growing.left_the_range_of_the_numbers(network, float("nan")) and growing.left_the_range_of_the_numbers(network, float("inf"))
    assert not growing.left_the_range_of_the_numbers(network, 1.5)


def test_the_dataset_with_sgd_is_fashion_mnist_with_another_optimizer():
    with_sgd, with_adam = comparison.TASKS["fashion_mnist_sgd"], comparison.TASKS["fashion_mnist"]
    assert (with_sgd.optimizer, with_sgd.learning_rate, with_sgd.data) == ("sgd", 0.01, with_adam.data) and with_adam.optimizer == "adam"


def test_round_5_of_growing_doubles_every_layer_five_times(tmp_path, monkeypatch):
    monkeypatch.setitem(comparison.TASKS, "made_up", SMALL_TASK)
    monkeypatch.setattr(report_022, "wait_for_free_memory", lambda: None)
    assert growing.GROWTHS_OF_THE_ROUND == dict.fromkeys("123467", growing.GROWTHS) | {"5": growing.MORE_GROWTHS} and growing.MORE_GROWTHS == 5
    assert growing.ROUNDS["4"] == ways_to_add.WAYS_OF_ROUND_8 and growing.ROUNDS["5"] == ways_to_add.WAYS_OF_ROUND_8 | ways_to_add.WAYS_OF_ROUND_9
    assert list(growing.ROUNDS["5"])[:len(ways_to_add.WAYS_OF_ROUND_8)] == list(ways_to_add.WAYS_OF_ROUND_8)  # the ways of round 4 first, in their order
    assert growing.run_network(tmp_path, "5", "made_up", 1, 5).startswith("DONE")
    saved = json.loads(growing.network_file(tmp_path, "made_up", 1, 5).read_text(encoding="utf-8"))
    assert saved["settings"]["growths"] == 5 and len(saved["after"]["1.0"]["ways"]) == len(saved["after"]["1.0"]["never_grows"]) == 5
    grades.write_summary_of_growing(tmp_path, "running", 1, 3)
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["history"]["made_up"]["ends_of_generations"]) == 6 and set(summary["table"]) == set(growing.ROUNDS["5"]) | {grades.ONE_END_AT_ZERO, grades.OURS_ADJUSTED}


def test_round_7_of_growing_trains_the_ways_with_a_name_with_the_same_rate_only(tmp_path, monkeypatch):
    monkeypatch.setitem(comparison.TASKS, "made_up", SMALL_TASK)
    monkeypatch.setattr(report_022, "wait_for_free_memory", lambda: None)
    assert growing.ROUNDS["7"] == ways_to_add.WAYS_WITH_A_NAME and growing.RATES_OF_THE_ROUND == {"7": (1.0,)}
    assert growing.run_network(tmp_path, "7", "made_up", 2, 7).startswith("DONE")
    saved = json.loads(growing.network_file(tmp_path, "made_up", 2, 7).read_text(encoding="utf-8"))
    assert list(saved["after"]) == ["1.0"] and saved["settings"]["rates"] == [1.0] and saved["ways"] == list(ways_to_add.WAYS_WITH_A_NAME)
    assert len(saved["after"]["1.0"]["ways"]) == 3 and len(saved["after"]["1.0"]["ways"][-1]["loss"][-1]) == len(ways_to_add.WAYS_WITH_A_NAME)
    assert growing.run_network(tmp_path, "7", "made_up", 2, 7).startswith("SKIP")  # a finished network is not trained again


def test_the_summary_says_how_far_the_loss_rises_without_new_neurons():
    calm = {"depth": 1, "unchanged": {"1.0": {"loss": [[2.0], [1.9], [1.8]]}, "0.3": {"loss": [[2.0], [2.0], [1.9]]}}}
    wild = {"depth": 4, "unchanged": {"1.0": {"loss": [[2.0], [3.0], [1.0]]}, "0.3": {"loss": [[2.0], [2.2], [1.9]]}}}
    found = grades.highest_loss_without_new_neurons([calm, wild, wild], ["1.0", "0.3"])
    assert found == {"1": {"1.0": pytest.approx(0), "0.3": pytest.approx(0)}, "4": {"1.0": pytest.approx(50), "0.3": pytest.approx(10)}}


def test_the_networks_are_also_grouped_by_their_hidden_layers():
    assert grades.GROUPS["hidden layers of the network"](("mnist", 4, 8, 0, 8)) == "4"


def test_the_rate_of_plain_sgd_is_the_one_with_the_lowest_loss_at_the_end():
    from experiments import exp046_learning_rate_for_plain_sgd as rate_of_plain_sgd

    broken = float("inf")
    losses = {"shallow": {"3.0": broken, "1.0": 3.0, "0.3": 1.2, "0.1": 1.0, "0.03": 1.1, "0.01": 2.0},
              "deep": {"3.0": broken, "1.0": broken, "0.3": 4.0, "0.1": 2.2, "0.03": 1.9, "0.01": 2.4}}
    rate, means = rate_of_plain_sgd.rate_of(losses)
    assert rate == 0.03 and means["0.03"] == pytest.approx(105) and means["0.1"] == pytest.approx((100 + 100 * 2.2 / 1.9) / 2)
    assert means["1.0"] == broken  # a training that broke in one network rules the rate out


def test_made_up_numbers_and_text_train_with_plain_sgd_at_the_rates_the_trial_chose():
    assert comparison.RATES_OF_PLAIN_SGD == {"made_up": 0.03, "text": 1.0}
    for name, rate in comparison.RATES_OF_PLAIN_SGD.items():
        plain, with_adam = comparison.TASKS[f"{name}_plain_sgd"], comparison.TASKS[name]
        assert (plain.optimizer, plain.learning_rate) == (comparison.PLAIN_SGD, rate)
        assert (plain.steps, plain.data, plain.activation, plain.inputs, plain.outputs) == (with_adam.steps, with_adam.data, with_adam.activation, with_adam.inputs, with_adam.outputs)
    assert "made_up_plain_sgd" in comparison.OTHER_DATA_FOR_EVERY_SEED and "text_plain_sgd" not in comparison.OTHER_DATA_FOR_EVERY_SEED
