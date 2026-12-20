"""Experiment 029 reads the measurements of Experiment 028 and replays searches on them."""

import json

import numpy as np
import pytest

import experiments.exp029_searches_on_measured_actions as experiment

ACTIONS = 6


def _epoch(accuracy):
    part = {"accuracy": [accuracy] * 3, "loss": [2 - accuracy] * 3}
    return {"train_loss": 1.0, **part, "averaged_0.97": part, "averaged_0.99": part}


def _measure(folder, luck):
    """Action 5 is the best, action 0 the worst; a score is the value plus luck that depends on the training seed."""
    folder.mkdir(parents=True)
    rng = np.random.default_rng(0)
    lines = []
    for action in range(-1, ACTIONS):
        value = 0.5 + 0.02 * action
        for repeat in (0, 1) if action < 2 else (0,):
            lines.append({"kind": "value", "action": action, "seed": repeat, "child": None, "curve": [_epoch(value)] * 30})
        for seed in range(4) if action >= 0 else ():
            lines.append({"kind": "score", "action": action, "seed": seed, "child": None,
                          "curve": [_epoch(value + rng.normal(0, luck))] * 30})
        for child in range(3) if action >= 0 else ():
            lines.append({"kind": "child", "action": action, "seed": 0, "child": child, "curve": [_epoch(value - 0.01)] * 10})
    (folder / "measurements.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    actions = [{"type": "Widen", "action": str(action), "parameters": 100 * action} for action in range(ACTIONS)]
    (folder / "network.json").write_text(json.dumps({"parameters": 900, "allowed_actions": 9, "actions": actions}))


@pytest.fixture
def exact(tmp_path):
    _measure(tmp_path / "exact/network_1/generation_1", luck=0.0)
    return experiment.measured_networks(tmp_path / "exact")


@pytest.fixture
def lucky(tmp_path):
    _measure(tmp_path / "lucky/network_1/generation_1", luck=0.05)
    return experiment.measured_networks(tmp_path / "lucky")


def test_only_completely_measured_networks_are_read(tmp_path):
    folder = tmp_path / "network_1/generation_1"
    _measure(folder, luck=0.0)
    assert len(experiment.measured_networks(tmp_path)) == 1

    lines = (folder / "measurements.jsonl").read_text().splitlines()
    (folder / "measurements.jsonl").write_text("\n".join(lines[:-3]) + "\n")  # the children of the last action
    assert experiment.measured_networks(tmp_path) == []


def test_the_numbers_of_a_network(exact):
    [network] = exact

    assert network.values == pytest.approx(0.5 + 0.02 * np.arange(ACTIONS))
    assert network.value_without_an_action == pytest.approx(0.48)
    assert network.values_measured_twice.shape == (2, 2)
    assert network.scores(experiment.AS_IN_THE_LIBRARY).shape == (ACTIONS, 4)
    assert np.concatenate(network.children_minus_parent(experiment.AS_IN_THE_LIBRARY)) == pytest.approx([-0.01] * 18)


def test_a_scoring_reads_the_wanted_epochs_parts_and_weights():
    curve = [{"accuracy": [epoch / 10, 0.9, 0.0], "loss": [1.0, 3.0, 0.0],
              "averaged_0.97": {"accuracy": [0.33, 0.0, 0.0], "loss": [0.7, 0.0, 0.0]}} for epoch in range(1, 11)]

    assert experiment.Scoring().score(curve) == pytest.approx(0.95)
    assert experiment.Scoring(epochs=5, mean_of_last=1).score(curve) == pytest.approx(0.5)
    assert experiment.Scoring(use_loss=True).score(curve) == pytest.approx(-1.0)
    assert experiment.Scoring(use_loss=True, more_images=True).score(curve) == pytest.approx(
        -(1120 * 1.0 + 1940 * 3.0) / 3060)
    assert experiment.Scoring(averaged=0.97).score(curve) == pytest.approx(0.33)


def test_with_exact_scores_every_search_without_children_finds_a_very_good_action(exact):
    searches = [search for search in experiment.SEARCHES if not search.name.startswith("Tree search")]
    assert len(searches) > 20
    for search in searches:
        assert experiment.mean_gains((exact[0], search, 5))[-1] >= 0.03, search.name  # 0.05 is the best action's, 0.03 the second best


def test_with_lucky_scores_measuring_again_chooses_better(lucky):
    children_ignored, *_, = [search for search in experiment.SEARCHES if "children ignored" in search.name]
    again = next(search for search in experiment.SEARCHES if search.name == "Boltzmann search")

    once = experiment.mean_gains((lucky[0], children_ignored, 200))[-1]

    assert experiment.mean_gains((lucky[0], again, 200))[-1] > once


def test_all_results_are_numbers(lucky):
    results = experiment.all_results(lucky, replays=3, processes=1)

    assert len(results["scorings"]) == len(experiment.SCORINGS)
    assert len(results["searches"]) == len(experiment.SEARCHES) * len(experiment.TRAININGS_PER_ACTION)
    assert all(np.isfinite(row["gain"]["mean"]) for row in results["searches"])
    experiment.print_results(results)


def test_a_replayed_search_reads_the_recorded_measurements_one_after_another(lucky):
    tree = experiment.MeasuredTree(lucky[0], experiment.AS_IN_THE_LIBRARY, 0)
    search = experiment.ReplayedBoltzmannSearch(tree, (5, 12, 100), **experiment.DEFAULTS)
    search.run(0)

    assert search.trainings == 100
    for candidate in search.measured:  # after the 4 recorded scores they come again
        assert candidate.scores == pytest.approx(np.resize(tree.measurements[candidate.action], len(candidate.scores)))
    assert set(search.chosen_after) == {5, 12, 100}
    assert search.chosen_after[100] == tree.measurements.mean(axis=1).argmax()


def test_what_children_add_is_measured_after_the_own_score_is_taken_out():
    known = np.array([0.0, 1.0, 2.0, 3.0])
    extra = np.array([1.0, -1.0, -1.0, 1.0])

    assert experiment.correlation_left_after(known + extra, 5 * known - extra, known) == pytest.approx(-1.0)
