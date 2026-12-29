"""Experiment 048: candidates from growingnn's width actions, what the scores read, and the summaries."""

import json

import torch

import experiments.exp048_which_layer_and_how_many as experiment
import growingnn as gnn


def captured_start_network():
    gnn.seed_all(0)
    return gnn.capture_model(experiment.StartNetwork(1, 10, (4, 8, 4), (8, 16)), (1, 1, 28, 28))


def examples(count: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return torch.randn(count, 1, 28, 28, generator=generator), torch.randint(10, (count,), generator=generator)


def layer(place: int, neurons: int, layers: int = 3, **more) -> dict:
    return {"place": place, "neurons": neurons, "layers": layers, "first_layer": 2.7 if place == 1 else 1.0, "inputs": 9} | more


def test_a_layer_always_gets_at_least_one_neuron():
    assert experiment.size_after(8, 1.5) == 12
    assert experiment.size_after(2, 1.25) == 3


def test_every_hidden_layer_can_be_widened_to_any_size_and_the_network_keeps_its_outputs():
    captured = captured_start_network()
    templates = experiment.templates_of(captured)
    assert sorted(templates) == ["conv1", "conv2", "conv3", "dense1", "dense2"]
    assert experiment.sizes_of(captured.gm) == {"conv1": 4, "conv2": 8, "conv3": 4, "dense1": 8, "dense2": 16}
    inputs, _ = examples(4)
    before = captured.gm(inputs)
    for name, new_size in (("conv2", 11), ("dense1", 13), ("dense1", 9), ("dense2", 17), ("dense2", 23)):  # also one neuron more, and sizes that a ratio rounds badly
        grown = experiment.grown_copy(captured, templates[name], experiment.sizes_of(captured.gm)[name], new_size, seed=1)
        assert experiment.sizes_of(grown.gm)[name] == new_size
        assert experiment.sizes_of(captured.gm)[name] != new_size  # the captured network itself is not changed
        assert experiment.parameters_of(grown.gm) > experiment.parameters_of(captured.gm)
        assert float((grown.gm(inputs) - before).abs().max()) < 0.05


def test_the_quantities_of_the_layers_come_without_changing_the_network():
    captured = captured_start_network()
    inputs, targets = examples()
    start = experiment.weights_at_the_start(captured.gm)
    with torch.no_grad():
        dict(captured.gm.named_modules())["conv2"].weight.mul_(2)  # the layer moved as far as it was long
    weights = [parameter.detach().clone() for parameter in captured.gm.parameters()]
    found = experiment.quantities_of_the_layers(captured.gm, start, inputs, targets, loss=2.0)
    assert list(found) == ["conv1", "conv2", "conv3", "dense1", "dense2"]
    assert found["conv1"]["first_layer"] == experiment.FIRST_LAYER_IN_THE_FORMULA and found["conv2"]["first_layer"] == 1.0
    assert found["conv2"]["neurons"] == 8 and found["conv2"]["inputs"] == 4 * 9 and found["conv2"]["readers"] == 4
    assert abs(found["conv2"]["moved_since_start_in"] - 1.0) < 1e-6 and found["conv1"]["moved_since_start_in"] == 0.0
    assert 0 < found["dense1"]["rank_used"] <= 1.0 + 1e-9 and 0 < found["conv3"]["rank_of_the_outputs"] <= 1.0 + 1e-9
    assert all(torch.equal(before, after) for before, after in zip(weights, captured.gm.parameters()))


def test_a_candidate_says_what_it_adds():
    captured = captured_start_network()
    inputs, targets = examples()
    unchanged = experiment.unchanged_of(captured.gm, inputs, targets, experiment.TINY)
    grown = experiment.grown_copy(captured, experiment.templates_of(captured)["dense1"], 8, 12, seed=1)
    found = experiment.quantities_of_a_candidate(grown.gm, unchanged, inputs, targets, experiment.TINY, ("gradient_gain", "fall_after_steps"))
    assert found["added_parameters"] == experiment.parameters_of(grown.gm) - experiment.parameters_of(captured.gm) > 0
    assert set(found) == {"added_parameters", "gradient_gain", "fall_after_steps"}


def test_a_candidate_counts_its_new_neurons_from_the_network_as_it_is_now():
    captured = captured_start_network()
    inputs, targets = examples()
    layers = experiment.quantities_of_the_layers(captured.gm, experiment.weights_at_the_start(captured.gm), inputs, targets, loss=2.0)
    grown = experiment.grown_copy(captured, experiment.templates_of(captured)["dense1"], 8, 12, seed=1)  # one step of a growth with a budget
    moment = experiment.Moment(grown, layers, experiment.templates_of(grown), experiment.unchanged_of(grown.gm, inputs, targets, experiment.TINY), inputs, targets)
    candidate, wider = experiment.candidate_of(moment, "dense1", 15, (), None, experiment.TINY, seed=2, turn=0)
    assert layers["dense1"]["neurons"] == 8  # what the trained network had
    assert candidate["new"] == 3 and experiment.sizes_of(wider.gm)["dense1"] == 15


def test_the_size_formulas_prefer_the_narrow_and_the_first_layer():
    candidate = {"new": 4}
    assert experiment.size_and_place(layer(2, 4), candidate) > experiment.size_and_place(layer(2, 16), candidate)
    assert experiment.size_and_place(layer(1, 8), candidate) > experiment.size_and_place(layer(2, 8), candidate)
    assert abs(experiment.size_and_place(layer(2, 4), {"new": 12}) - 0.25) < 1e-12
    assert experiment.narrowest(layer(1, 8), candidate) > experiment.narrowest(layer(2, 8), candidate) > experiment.narrowest(layer(3, 9), candidate)


def test_round_robin_passes_the_turn_on():
    scores = {turn: [experiment.round_robin(layer(place, 8), {"turn": turn}) for place in (1, 2, 3)] for turn in range(4)}
    assert [max(range(3), key=scores[turn].__getitem__) for turn in range(4)] == [0, 1, 2, 0]
    assert scores[1] == [-2.0, 0.0, -1.0]  # after the second layer comes the third, then the first


def test_the_summary_of_growing_compares_with_the_network_that_never_grows(tmp_path):
    losses = {("mnist", "no_growth"): 1.0, ("mnist", "narrowest"): 0.5, ("cifar10", "no_growth"): 2.0, ("cifar10", "narrowest"): 1.5}
    for (dataset, approach), loss in losses.items():
        experiment.write_json(experiment.file_of_a_run(tmp_path, "layers", dataset, 1, approach), {
            "settings": {}, "dataset": dataset, "seed": 1, "approach": approach, "generations": [{"validation_loss": [3.0, loss, loss, loss], "validation_accuracy": [0.1, 0.5, 0.5, 0.5]}],
            "growths": [] if approach == "no_growth" else [[{"layer": "conv1"}]], "parameters_at_the_end": 100, "test_accuracy": 0.5})
    summary = experiment.summary_of_growing(tmp_path, "layers")
    assert summary["by_dataset"]["mnist"]["narrowest"]["in_percent_of_never_growing"] == 50.0
    assert summary["mean_of_the_datasets_in_percent_of_never_growing"] == {"narrowest": 62.5, "no_growth": 100.0}
    assert summary["mean_of_the_datasets_error_in_percent_of_never_growing"] == {"narrowest": 100.0, "no_growth": 100.0}
    json.dumps(summary)


def test_rank_correlation():
    assert abs(experiment.rank_correlation([1.0, 2.0, 3.0], [10.0, 20.0, 30.0]) - 1.0) < 1e-12
    assert abs(experiment.rank_correlation([1.0, 2.0, 3.0], [3.0, 2.0, 1.0]) + 1.0) < 1e-12


def test_the_search_finds_the_quantity_that_decides_the_gain():
    import numpy as np

    import experiments.exp048_search_of_formulas as search

    random, moments = np.random.default_rng(0), []
    for number in range(8):
        cases = []
        for layer_place in (1, 2, 3):
            moved = float(random.uniform(0.5, 2.0))
            for new in (2, 4, 8):
                case = {name: 1.0 for name in search.QUANTITIES} | {"neurons": 8, "new": new, "neurons_after": 8 + new, "place": layer_place, "moved_since_start_in": moved}
                cases.append(case | {"gain": moved * (8 ** -0.5 - (8 + new) ** -0.5), "scores": {"by_chance": float(random.random()), "follows": moved * new}})
        moments.append({"dataset": "made_up", "seed": number, "cases": cases})
    gains, quantities, sizes = search.tables_of(moments)
    formulas, grades = search.search(gains, quantities, sizes, ("structure", "history"))
    best = formulas[int(np.argmax(grades[:, 0]))]
    assert abs(grades[:, 0].max() - 1.0) < 1e-9
    assert any(name == "moved_since_start_in" and exponent > 0 for name, exponent in best[1])
    assert search.written(("S", [("moved_since_start_in", 1.0), ("inputs_for_a_neuron", 0.5)])).endswith("m_{\\text{in}} \\cdot (I / N)^{0.5}")
    approaches = search.grades_of_the_approaches(moments)
    assert approaches["follows"]["order"] > 0.9 > approaches["by_chance"]["order"]
