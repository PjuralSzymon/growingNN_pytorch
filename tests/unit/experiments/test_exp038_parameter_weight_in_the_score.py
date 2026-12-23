"""Experiment 038 trains the same growth with eleven scorings and compares each with the ones it is judged by."""

from collections import Counter

import pytest

import experiments.exp038_parameter_weight_in_the_score as experiment
import growingnn as gnn

# The table of the docstring: scoring -> (weight of the dataset's part, accuracy_difference, accuracy_difference_log,
# parameters, compared with)
TABLE_OF_THE_DOCSTRING = {
    "parameters_0": (1.0, 0.0, 0.0, 0.0, ()),
    "parameters_0.1": (1.0, 0.0, 0.0, 0.1, ("parameters_0",)),
    "parameters_0.25": (1.0, 0.0, 0.0, 0.25, ("parameters_0",)),
    "parameters_0.5": (1.0, 0.0, 0.0, 0.5, ("parameters_0",)),
    "parameters_1": (1.0, 0.0, 0.0, 1.0, ("parameters_0",)),
    "accuracy_difference_log_parameters_0": (0.0, 0.0, 1.0, 0.0, ("parameters_0", "accuracy_difference_parameters_0")),
    "accuracy_difference_log_parameters_0.25": (0.0, 0.0, 1.0, 0.25, ("accuracy_difference_log_parameters_0",
                                                                      "accuracy_difference_parameters_0.25")),
    "accuracy_difference_log_parameters_1": (0.0, 0.0, 1.0, 1.0, ("accuracy_difference_log_parameters_0",
                                                                  "accuracy_difference_parameters_1")),
    "accuracy_difference_parameters_0": (0.0, 1.0, 0.0, 0.0, ("parameters_0",)),
    "accuracy_difference_parameters_0.25": (0.0, 1.0, 0.0, 0.25, ("accuracy_difference_parameters_0",)),
    "accuracy_difference_parameters_1": (0.0, 1.0, 0.0, 1.0, ("accuracy_difference_parameters_0",)),
}


@pytest.mark.parametrize("scoring", list(TABLE_OF_THE_DOCSTRING))
def test_every_scoring_sets_the_weights_of_the_table_on_images_and_on_text(scoring):
    dataset_part, accuracy_difference, accuracy_difference_log, parameters, compared_with = (
        TABLE_OF_THE_DOCSTRING[scoring])

    images = experiment.score_of(experiment.Job("cifar10", "boltzmann", scoring, 1))
    text = experiment.score_of(experiment.Job("tinystories", "boltzmann", scoring, 1))

    learning_parts = (accuracy_difference, accuracy_difference_log, parameters)
    assert (images.accuracy, images.loss) == (dataset_part, 0.0)
    assert (text.accuracy, text.loss) == (0.0, dataset_part)
    for score in (images, text):
        assert (score.accuracy_difference, score.accuracy_difference_log, score.parameters) == learning_parts
    assert (images.average_last_epochs, text.average_last_epochs) == (2, 1)
    assert experiment.SCORINGS[scoring].compared_with == compared_with


def test_the_scorings_are_the_rows_of_the_docstring_table_in_its_order():
    assert list(experiment.SCORINGS) == list(TABLE_OF_THE_DOCSTRING)
    for number, scoring in enumerate(TABLE_OF_THE_DOCSTRING, start=1):
        assert f"| {number:<2} | {scoring} " in experiment.__doc__


def test_the_searches_get_the_score_of_their_job():
    job = experiment.Job("cifar100", "monte_carlo_2", "accuracy_difference_log_parameters_0.25", 2)

    monte_carlo = experiment.search_of(job)
    boltzmann = experiment.search_of(experiment.Job("cifar100", "boltzmann", job.scoring, 2))

    assert isinstance(monte_carlo, gnn.MonteCarlo) and isinstance(boltzmann, gnn.BoltzmannSearch)
    assert monte_carlo.score == boltzmann.score == experiment.score_of(job)
    weights = boltzmann.score.simulation_score().weights
    assert (weights["weight_acc"], weights["weight_acc_difference"], weights["weight_acc_difference_log"],
            weights["weight_countW"]) == (0.0, 0.0, 1.0, 0.25)


def test_the_queues_hold_every_job_of_the_experiment_once():
    jobs = experiment.jobs_of_a_queue("core") + experiment.jobs_of_a_queue("second")
    combinations = Counter((job.dataset, job.search, job.scoring) for job in jobs)

    assert len(jobs) == 11 * 4 * 2 * 3 == 264
    assert set(combinations) == {(dataset, search, scoring) for dataset in experiment.DATASETS
                                 for search in experiment.SEARCHES for scoring in experiment.SCORINGS}
    assert set(combinations.values()) == {len(experiment.SEEDS)}


def _saved_search():
    chosen = {"action": "widen", "chosen": True, "visits": 3, "score": 0.61, "paramCount": 3_000,
              "scoreBreakdown": {"terms": {"accuracyDifference": {"raw": 0.62}, "paramCount": {"raw": 0.39}}}}
    largest = {"action": "add", "chosen": False, "visits": 1, "score": 0.2, "paramCount": 4_000}
    return {"generation": 0, "actionChosen": "widen", "durationSec": 12.5, "rollouts": 4,
            "paramCountBefore": 1_000, "candidates": [chosen, largest]}


def test_a_search_is_summarized_by_how_much_larger_its_actions_make_the_network():
    summary = experiment.summary_of_a_search(_saved_search())

    assert summary["size_ratio_of_the_chosen_action"] == 3.0
    assert summary["size_ratio_of_the_largest_action"] == 4.0
    assert summary["chosen"] == {"parameters": 3_000, "measurements": 3, "score": 0.61,
                                 "score_parts": {"accuracyDifference": 0.62, "paramCount": 0.39}}


def _run(scoring, seed, accuracy, parameters):
    return {"dataset": "cifar10", "search": "boltzmann", "scoring": scoring, "seed": seed,
            "validation_accuracy_of_the_last_epochs": accuracy, "final_test_accuracy": accuracy,
            "parameters": parameters, "search_seconds": 3600, "seconds": 7200}


def test_a_scoring_gains_or_costs_accuracy_only_by_more_than_twice_the_standard_error():
    reference = [_run("parameters_0", seed, 0.80, 10_000) for seed in (1, 2, 3)]
    better = [_run("accuracy_difference_log_parameters_0", seed, 0.82 + seed / 1000, 12_000) for seed in (1, 2, 3)]
    worse = [_run("parameters_1", seed, 0.75 + seed / 1000, 5_000) for seed in (1, 2, 3)]
    unclear = [_run("parameters_0.1", seed, 0.80 + (-0.01, 0.0, 0.01)[seed - 1], 9_000) for seed in (1, 2, 3)]

    gains = experiment.compared_with_its_reference(better, reference)
    costs = experiment.compared_with_its_reference(worse, reference)
    neither = experiment.compared_with_its_reference(unclear, reference)

    assert (gains["gains_accuracy"], gains["costs_accuracy"], gains["smaller_in_every_seed"]) == (True, False, False)
    assert (costs["gains_accuracy"], costs["costs_accuracy"], costs["smaller_in_every_seed"]) == (False, True, True)
    assert (neither["gains_accuracy"], neither["costs_accuracy"]) == (False, False)


def test_the_results_table_compares_every_scoring_with_the_scoring_of_its_row():
    runs = [_run(scoring, seed, 0.8, 10_000) for scoring in ("parameters_0", "parameters_1",
                                                             "accuracy_difference_log_parameters_0",
                                                             "accuracy_difference_parameters_0",
                                                             "accuracy_difference_parameters_1")
            for seed in (1, 2)]

    table = experiment.results_table(runs)

    assert "boltzmann, parameters_1 against parameters_0:" in table
    assert "boltzmann, accuracy_difference_log_parameters_0 against parameters_0:" in table
    assert "boltzmann, accuracy_difference_log_parameters_0 against accuracy_difference_parameters_0:" in table
    assert "boltzmann, accuracy_difference_parameters_0 against parameters_0:" in table
    assert "boltzmann, accuracy_difference_parameters_1 against accuracy_difference_parameters_0:" in table
    assert "boltzmann, parameters_0 against" not in table  # the reference is compared with nothing
