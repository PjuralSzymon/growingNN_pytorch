"""Experiment 024.2: growing one layer by any factor, its letters, the predictions for pairs, and how a run is saved."""

import json
import math
import threading
from dataclasses import replace

import numpy as np
import pytest
import torch

import experiments.exp024_1_neuron_difference as first_experiment
import experiments.exp024_2_layer_size_and_growth as experiment
from experiments.exp024_2_layer_size_and_growth import Growth

GAPS = np.array(experiment.GAPS)
LETTERS = {"E": -0.01, "G": 0.12, "s": 0.02, "C": 0.5, "p": 3.5, "best_gap": 0.3}


@pytest.fixture
def case():
    return experiment.TASKS["synthetic"]


@pytest.fixture
def network(case):
    return experiment.new_network(case, neurons=8, seed=0, device="cpu")


def grow(network, growth, gaps):
    copies = experiment.copies_of_every_neuron(growth)
    changes = experiment.changes_that_cancel_out(network[0][0], copies, torch.Generator().manual_seed(1))
    return experiment.grown_networks(network, changes, gaps, copies), changes


def curves_of(letters):
    """Learning and forgetting that follow the formulas up to the best copy gap, and learn less above it."""
    best = letters["best_gap"]
    learning = experiment.learning_formula(letters, np.minimum(GAPS, best)) - np.maximum(GAPS - best, 0)
    return learning, experiment.forgetting_formula(letters, GAPS)


@pytest.mark.parametrize("growth, copies", [
    (Growth(4, 2.0), [2, 2, 2, 2]), (Growth(4, 1.5), [2, 2, 1, 1]), (Growth(8, 1.25), [2, 2, 1, 1, 1, 1, 1, 1]),
    (Growth(4, 2.5), [3, 3, 2, 2]), (Growth(2, 5.0), [5, 5])])
def test_a_layer_grows_to_the_right_number_of_neurons(growth, copies):
    assert experiment.copies_of_every_neuron(growth) == copies


def test_every_planned_layer_grows_to_a_whole_number_of_neurons_and_no_pair_is_in_the_first_two_steps():
    for growth in experiment.AXES + experiment.PAIRS:
        assert sum(experiment.copies_of_every_neuron(growth)) == growth.neurons * growth.factor
    assert not set(experiment.PAIRS) & set(experiment.AXES)
    assert all(experiment.CENTER in experiment.GROWTHS_OF_A_STEP[step] for step in ("size", "factor"))


def test_changes_are_as_long_as_the_neuron_equally_far_from_each_other_and_cancel_out(network):
    layer = network[0][0]
    changes = experiment.changes_that_cancel_out(layer[:3], [4, 2, 1], torch.Generator().manual_seed(0))
    of_first, of_second, of_third = changes[:4], changes[4:6], changes[6:]

    for neuron, of_neuron in ((layer[0], of_first), (layer[1], of_second)):
        torch.testing.assert_close(of_neuron.norm(dim=1), neuron.norm().expand(len(of_neuron)))
        torch.testing.assert_close(of_neuron.sum(0), torch.zeros_like(neuron), atol=1e-12, rtol=0)
    distances = torch.pdist(of_first)
    torch.testing.assert_close(distances, distances[0].expand_as(distances))
    assert torch.equal(of_third, torch.zeros_like(of_third))


@pytest.mark.parametrize("factor", [1.5, 2.0, 3.0, 5.0])
def test_without_a_copy_gap_the_grown_network_computes_the_same_and_with_one_it_does_not(case, network, factor):
    data = experiment.data_of("synthetic", 0, "cpu")
    grown, _ = grow(network, Growth(8, factor), [0.0, 0.1, 0.5])
    inputs = data.validation_inputs[:50]
    outputs, old = (experiment.network_outputs(weights, inputs, case.activation) for weights in (grown, network))
    torch.testing.assert_close(outputs[:1], old)

    forgotten = experiment.forgetting(network, grown, data, case.activation)
    for measure in ("layer", "answers"):
        assert forgotten[measure][0] < 1e-25 < forgotten[measure][1] < forgotten[measure][2]


def test_doubling_is_the_opposite_change_of_the_first_experiment(network):
    grown, changes = grow(network, experiment.CENTER, [0.1])
    old = first_experiment.doubled(network, changes[::2], [0.1], "opposite")
    inputs = torch.randn(20, 8, dtype=torch.float64)
    torch.testing.assert_close(experiment.network_outputs(grown, inputs, "tanh"),
                               first_experiment.network_outputs(old, inputs, "tanh"))


def test_tokens_give_the_same_outputs_as_in_the_first_experiment():
    weights = experiment.new_network(experiment.TASKS["language"], neurons=3, seed=0, device="cpu")
    tokens = torch.tensor([[5, 1024], [1023, 2047], [0, 1500]])
    torch.testing.assert_close(experiment.network_outputs(weights, tokens, "gelu"),
                               first_experiment.network_outputs(weights, tokens, "gelu"))


def test_forgetting_of_the_layer_does_not_depend_on_how_large_its_signal_is(case, network):
    data = experiment.data_of("synthetic", 0, "cpu")
    larger = [network[0], network[1], 10 * network[2], network[3]]
    results = [experiment.forgetting(weights, grow(weights, experiment.CENTER, [0.1, 0.3])[0], data, case.activation)
               for weights in (network, larger)]
    assert results[0]["layer"] == pytest.approx(results[1]["layer"])
    assert results[0]["answers"] != pytest.approx(results[1]["answers"])


def test_exact_copies_stay_exact_copies(case, network):
    copies = experiment.copies_of_every_neuron(Growth(8, 3.0))
    trained, history = experiment.train(grow(network, Growth(8, 3.0), [0.0, 0.1])[0], experiment.data_of("synthetic", 0, "cpu"),
                                        case, steps=20, batch_seed=0, evaluations=5)
    assert history["steps"] == [0, 4, 8, 12, 16, 20]
    assert experiment.largest_distance_between_copies(trained[0][0], copies) < 1e-13
    assert experiment.largest_distance_between_copies(trained[0][1], copies) > 1e-3


def test_the_letters_that_made_the_curves_are_found_again():
    found = experiment.fitted_letters(GAPS, *curves_of(LETTERS))
    assert found == pytest.approx(LETTERS, rel=0.01)
    assert experiment.fitted_letters(GAPS, *curves_of(LETTERS), start=found) == pytest.approx(LETTERS, rel=0.01)
    assert experiment.fitted_letters(GAPS, -GAPS, GAPS**4) is None  # learning that never rises


def test_a_layer_gets_letters_only_when_its_learning_rises_clearly():
    learning, noise = curves_of(LETTERS)[0], np.random.default_rng(0).normal(size=(10, len(GAPS)))
    assert experiment.rises_clearly(learning + 0.001 * noise)
    assert not experiment.rises_clearly(0 * learning + noise)


def test_the_letters_of_a_pair_come_from_its_size_and_its_factor():
    of_size = LETTERS | {"E": -0.05, "G": 0.24, "s": 0.06, "C": 1.0, "p": 3.6, "best_gap": 0.6}
    of_factor = LETTERS | {"E": -0.02, "G": 0.06, "s": 0.04, "C": 0.25, "p": 3.4, "best_gap": 0.45}
    letters_of = {"8x2": LETTERS, "16x2": of_size, "8x3": of_factor}
    predicted = experiment.predicted_letters(letters_of, Growth(16, 3.0))
    assert predicted == pytest.approx({"E": -0.06, "G": 0.12, "s": 0.12, "C": 0.5, "p": 3.5, "best_gap": 0.9})
    assert experiment.predicted_letters(letters_of | {"8x3": None}, Growth(16, 3.0)) is None
    assert experiment.predicted_letters({"8x2": LETTERS}, Growth(16, 3.0)) is None


def test_errors_of_letters_are_zero_for_the_true_letters_and_grow_with_wrong_ones():
    learning, forgotten = curves_of(LETTERS)
    layer = {"gaps": GAPS.tolist(), "learning": learning.tolist(), "forgetting": forgotten.tolist(), "letters": LETTERS}
    assert experiment.errors_of_letters(layer, LETTERS) == pytest.approx({"learning": 0, "forgetting": 0}, abs=1e-9)
    wrong = experiment.errors_of_letters(layer, LETTERS | {"C": 1.0, "G": 0.2})
    assert wrong["forgetting"] == pytest.approx(1.0) and wrong["learning"] > 0.1


# ---------------------------------------------------------------- a small run

@pytest.fixture
def small_run(tmp_path, monkeypatch, case):
    """Two networks of four layers of the made-up task, with five copy gaps and a short training."""
    monkeypatch.setattr(experiment, "TASKS", {"synthetic": replace(case, steps=30)})
    monkeypatch.setattr(experiment, "STEPS_AFTER", {"synthetic": 10})
    monkeypatch.setattr(experiment, "GAPS", [0.0, 0.001, 0.01, 0.1, 0.5, 1.0])
    monkeypatch.setattr(experiment, "NETWORKS", {"synthetic": 2})
    monkeypatch.setattr(experiment, "AXES", [Growth(4, 2.0), Growth(8, 2.0), Growth(8, 1.5)])
    monkeypatch.setattr(experiment, "PAIRS", [Growth(4, 1.5)])
    monkeypatch.setattr("sys.argv", ["experiment", "--output", str(tmp_path), "--tasks", "synthetic", "--workers", "1"])
    experiment.trained_small_network.cache_clear()
    yield tmp_path
    experiment.trained_small_network.cache_clear()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_run_saves_every_network_and_does_not_repeat_it(small_run, capsys):
    experiment.main()
    summary, progress = read(small_run / "summary_synthetic.json"), read(small_run / "progress_cpu.json")
    assert summary["status"] == progress["status"] == "complete"
    assert progress["done"] == progress["total"] == summary["networks"] == summary["networks_planned"] == 8
    assert set(summary["layers"]) == {"4x2", "8x2", "8x1.5", "4x1.5"}
    assert all(layer["networks"] == 2 and len(layer["learning"]) == 6 for layer in summary["layers"].values())
    assert (small_run / "letters_synthetic.png").is_file()
    assert capsys.readouterr().out.count("DONE") == 8

    experiment.main()
    assert "DONE" not in capsys.readouterr().out


def test_predictions_are_written_before_the_first_pair_and_a_stopped_run_shows_what_is_finished(small_run, monkeypatch):
    run_unit = experiment.run_unit

    def stop_at_the_first_pair(output, task, growth, seed):
        if growth in experiment.PAIRS:
            raise KeyboardInterrupt
        return run_unit(output, task, growth, seed)

    monkeypatch.setattr(experiment, "run_unit", stop_at_the_first_pair)
    with pytest.raises(KeyboardInterrupt):
        experiment.main()
    summary, progress = read(small_run / "summary_synthetic.json"), read(small_run / "progress_cpu.json")
    assert summary["status"] == progress["status"] == "running"
    assert (progress["done"], progress["total"]) == (6, 8) and set(summary["layers"]) == {"4x2", "8x2", "8x1.5"}
    predictions = read(small_run / "predictions_synthetic.json")
    assert predictions["networks_used"] == 6 and set(predictions["pairs"]) == {"4x1.5"}

    monkeypatch.setattr(experiment, "run_unit", run_unit)
    experiment.main()
    assert read(small_run / "predictions_synthetic.json") == predictions  # not written again when the run goes on
    assert read(small_run / "summary_synthetic.json")["status"] == "complete"


def test_no_network_starts_after_the_time_limit(small_run, monkeypatch):
    monkeypatch.setattr("sys.argv", ["experiment", "--output", str(small_run), "--tasks", "synthetic", "--workers", "1",
                                     "--hours", "0"])
    experiment.main()
    assert read(small_run / "progress_cpu.json")["status"] == "stopped at the time limit"
    assert not list(small_run.glob("runs/**/*.json"))


def test_saving_waits_for_a_program_that_reads_the_old_file(tmp_path):
    path = tmp_path / "summary.json"
    experiment.write_json(path, {"networks": 1})
    reader = path.open(encoding="utf-8")
    closing = threading.Timer(0.5, reader.close)
    closing.start()
    experiment.write_json(path, {"networks": 2})
    closing.join()
    assert read(path) == {"networks": 2}


def test_networks_come_in_rounds_over_all_layers():
    units = experiment.in_rounds(["images", "images_sgd"], experiment.AXES[:2], networks=2)
    assert [(task, str(growth), seed) for task, growth, seed in units[:5]] == [
        ("images", "2x2", 0), ("images_sgd", "2x2", 0), ("images", "3x2", 0), ("images_sgd", "3x2", 0), ("images", "2x2", 1)]
    assert len(units) == 8 and math.isclose(experiment.GAPS[0], 0)
