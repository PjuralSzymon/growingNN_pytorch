"""Experiment 047, round 8: networks that grow by the formulas that the search found, and by scores in the style of three papers.

The same networks, seeds and trainings as the growing networks of the rounds 2 and 4 (three small starts, three datasets, three
seeds, four growths of eight neurons), so the losses can be compared with them. Only the rule that names the layer is new:

    found_which_layer, found_layer_and_number, found_worth_it
        the best formula of the search for each of its three questions, in the family without gradients. They were written to
        search/formulas_that_grow.json before any network grew by them.
    style_of_gradmax, style_of_north, style_of_tiny
        the scores in the style of the three papers (see exp047_search_of_formulas.REFERENCES)

In a network that has grown, "moved since the start" is counted from the start of the last generation, right after the growth.

Usage:
    python experiments/exp047_growing_by_the_found_formulas.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import experiments.exp024_1_difference_of_copied_neurons as report_022  # noqa: E402
import experiments.exp041_formula_sets_for_new_neurons as exp041  # noqa: E402
import experiments.exp046_fair_comparison_of_the_ways as comparison  # noqa: E402
import experiments.exp047_search_of_formulas as search  # noqa: E402
import experiments.exp047_where_and_how_much_to_grow as experiment  # noqa: E402

DRAW_ARCHITECTURE_PDFS = False  # this script does not train with growingnn
STYLES_OF_THE_PAPERS = {"style_of_gradmax": "GradMax", "style_of_north": "NORTH", "style_of_tiny": "TINY"}
FOUND = {"found_which_layer": "which_layer", "found_layer_and_number": "layer_and_number", "found_worth_it": "worth_it"}
MORE_SEEDS = (33, 34, 35)  # round 10: new networks for the found formulas and the simple rules they are compared with
SIMPLE_RULES = (experiment.NO_GROWTH, experiment.FORMULA, "narrowest_layer", experiment.SHORT_TRIAL_OF_EVERY_LAYER)
NOT_KNOWN_WHILE_GROWING = ("moved in last half, in", "moved in last half, out")  # would need the network at the half of the generation


def formula_of(policy: str, output: Path) -> tuple:
    if policy in STYLES_OF_THE_PAPERS:
        return search.REFERENCES[STYLES_OF_THE_PAPERS[policy]]
    fixed = json.loads((output.parent / "search/formulas_that_grow.json").read_text(encoding="utf-8"))["formulas"][FOUND[policy]]
    formula = (fixed["size"], [(name, exponent) for name, exponent in fixed["factors"]])
    assert not any(name in NOT_KNOWN_WHILE_GROWING for name, _ in formula[1]), f"{policy} needs a quantity that is not calculated while growing"
    return formula


def cases_of_the_layers(network: experiment.Weights, at_the_start: experiment.Weights, record: dict, task: report_022.Task, data: report_022.Data, seed: int, new: int) -> list[dict]:
    """Everything that the formulas may use, for every hidden layer of the network as it is: one case for every layer."""
    loss = record["loss"][-1][0]
    chosen = torch.randint(len(data.inputs), (experiment.EXAMPLES_OF_THE_GRADIENT,), generator=torch.Generator().manual_seed(seed))
    reads, at_the_sums, of_the_weights = experiment.answers_with_their_gradients(network, task, data.inputs[chosen], data.targets[chosen])
    of_the_network, cases = experiment.features_of_the_network(network, record, at_the_sums), []
    for place in range(len(network) // 2 - 1):
        signals = experiment.signals_of_a_layer(network, place, reads, at_the_sums, of_the_weights, (new,))
        letters = experiment.letters_of_a_layer(network, place, task, loss, (new,))
        case = signals | letters | letters["by_number"][str(new)] | of_the_network | experiment.features_of_a_layer(network, at_the_start, at_the_start, place, reads, at_the_sums, of_the_weights)
        cases.append(case | {"layer": place + 1, "new": new, "loss_before": loss, "wanted_by_the_best": signals["wanted_by_the_best"][str(new)],
                             "neurons_after": case["neurons"] + new, "wanted_for_a_neuron": case["wanted"] / case["neurons"],
                             "part_wanted_in_new_directions": case["wanted_in_new_directions"] / max(case["wanted"], search.SMALLEST),
                             "first_layer": experiment.FIRST_LAYER_IN_THE_FORMULA if place == 0 else 1.0})
    return cases


def run_found_policy(output: Path, dataset: str, structure: tuple[int, ...], seed: int, policy: str) -> str:
    """One network that grows GROWTHS times, every time in the layer with the highest score of the formula of the policy."""
    task, name = comparison.TASKS[dataset], f"{dataset} {experiment.name_of(structure)} seed {seed} {policy}"
    path, settings = experiment.policy_file(output, dataset, structure, seed, policy), experiment.settings_of_the_policies(comparison.TASKS[dataset])
    if report_022.is_finished(path, settings):
        return f"SKIP {name}"
    report_022.wait_for_free_memory()
    formula = formula_of(policy, output)
    started, data = time.time(), comparison.data_of(dataset, seed if dataset in comparison.OTHER_DATA_FOR_EVERY_SEED else 0)
    steps = round(experiment.GENERATION * task.steps)
    at_the_start = comparison.network_with_widths(task, list(structure), seed)
    record, network = comparison.train_with_records(at_the_start, data, task, 1.0, steps, seed)
    never_grown = json.loads(experiment.policy_file(output, dataset, structure, seed, experiment.NO_GROWTH).read_text(encoding="utf-8"))["generations"][0]["loss"][-1][0]
    assert abs(record["loss"][-1][0] - never_grown) <= 1e-6 * abs(never_grown), f"{name}: the first generation trained to another loss than in the rounds before"
    generations, chosen, scores = [record], [], []
    for growth in range(1, experiment.GROWTHS + 1):
        cases = cases_of_the_layers(network, at_the_start, record, task, data, 10 * seed + growth, experiment.NEURONS_OF_A_GROWTH)
        of_the_layers = search.scores_of(formula, search.logarithms_of_the_sizes(cases), search.logarithms_of_the_quantities(cases))
        place = int(np.argmax(of_the_layers))
        network = experiment.grown(network, place, experiment.NEURONS_OF_A_GROWTH, task, data, record["loss"][-1][0], 10 * seed + growth)
        at_the_start = network
        chosen.append(place + 1)
        scores.append([float(score) for score in of_the_layers])
        record, network = comparison.train_with_records(network, data, task, 1.0, steps, exp041.SEED_OF_THE_TRAINING_AFTER * growth + seed)
        generations.append(record)
    report_022.write_json(path, {"settings": settings, "dataset": dataset, "structure": list(structure), "seed": seed, "policy": policy, "chosen_layers": chosen,
                                 "logarithms_of_the_scores": scores, "neurons_at_the_end": [len(network[2 * place][0]) for place in range(len(structure))],
                                 "weights_at_the_end": int(sum(weight.numel() for weight in network)), "generations": generations})
    return f"DONE {name} after {time.time() - started:.0f}s: loss at the end {record['loss'][-1][0]:.4f}, layers {chosen}"


def run_any_policy(output: Path, dataset: str, structure: tuple[int, ...], seed: int, policy: str) -> str:
    if policy in FOUND or policy in STYLES_OF_THE_PAPERS:
        return run_found_policy(output, dataset, structure, seed, policy)
    return experiment.run_policy(output, dataset, structure, seed, policy)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=experiment.WORKERS)
    parser.add_argument("--more-seeds", action="store_true", help="round 10: the found formulas and the simple rules on the seeds of MORE_SEEDS, in their own folder")
    arguments = parser.parse_args()
    if arguments.more_seeds:  # the networks that never grow come first: a found formula checks its first generation against them
        output, seeds, policies = experiment.OUTPUT / "policies_more_seeds", MORE_SEEDS, (*SIMPLE_RULES, *FOUND)
    else:
        output, seeds, policies = experiment.OUTPUT / "policies", experiment.SEEDS, (*FOUND, *STYLES_OF_THE_PAPERS)
    units = [(dataset, structure, seed, policy) for policy in policies for seed in seeds for dataset in experiment.DATASETS for structure in experiment.STARTS_OF_THE_POLICIES]
    experiment.run_all(output, units, arguments.workers, run_any_policy, experiment.write_summary_of_the_policies)


if __name__ == "__main__":
    main()
