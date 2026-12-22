"""Experiment 029: which way of searching chooses the best actions of real networks?

Experiment 028 measured the actions of real networks twice over: how good each one really is (its ``value``: the
validation accuracy after training a full generation with it), and what a search sees of it (short, noisy scores with
several training seeds, and the scores of its children). Here searches are replayed on these numbers. A replayed
search draws its scores from the recorded ones, so one network gives many different searches, and no network is
trained: it runs on the processor in minutes.

1. ``scorings``: how well does one measurement predict the value? Compared are more scoring epochs, the mean of more
   last epochs, accuracy or loss, more validation images, and the running average of the weights.
2. ``children``: do the scores of an action's children say something about its value that its own score does not?
3. ``searches``: the library's Boltzmann tree search, which measures an action once and then tries its children, and
   its Boltzmann search, which measures good actions again and has no children, with the same number of trainings.

How good a search is: the value of the action it chooses minus the mean value of all actions of that network. It is
what the search wins over choosing at random, in accuracy. Values are read on validation images that no score has
used (the second half of those outside the simulation set), so a score cannot win by knowing the images. All
comparisons are made network by network, and the interval in the results is over the networks.

Results: <output>/results.json. Run from the repository root, at any time while Experiment 028 is running or after it:

    python experiments/exp029_searches_on_measured_actions.py
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn.core.config as growingnn_config  # noqa: E402
from experiments import exp026_tree_search_on_generated_trees as exp026  # noqa: E402
from growingnn.simulation.simulation_algorithms.boltzmann_search_alg import (  # noqa: E402
    BoltzmannSearchAlgorithm,
    Candidate,
)

growingnn_config.DRAW_ARCHITECTURE_PDFS = False  # no architecture PDFs: they take time and need Graphviz's `dot`

MEASUREMENTS = ROOT / "experiments/output/train_cifar10/runs/exp028_value_of_every_action"
OUTPUT = ROOT / "experiments/output/train_cifar10/runs/exp029_searches_on_measured_actions"
LAST_EPOCHS_OF_VALUE = 10
IMAGES_OF_PART = np.array([1120, 1940, 1940])  # only how much each part counts in a mean; see VALIDATION_PARTS there
SEEN_BY_SCORES, SEEN_BY_NO_SCORE = 0, 2  # parts of the validation images


# --- what was measured ---------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Scoring:
    """How a candidate's training is turned into one number; higher is better."""

    epochs: int = 10
    mean_of_last: int = 2
    use_loss: bool = False
    more_images: bool = False  # also the first half of the validation images outside the simulation set
    averaged: float | None = None  # the decay of the running average of the weights; None: the weights themselves

    @property
    def name(self) -> str:
        words = [f"{self.epochs} epochs"]
        words.append(f"weights averaged ({self.averaged})" if self.averaged else f"mean of last {self.mean_of_last}")
        words.append("loss" if self.use_loss else "accuracy")
        if self.more_images:
            words.append("more images")
        return ", ".join(words)

    def score(self, curve: list[dict]) -> float:
        if self.averaged:
            return self._of_epoch(curve[self.epochs - 1][f"averaged_{self.averaged}"])
        return statistics.fmean(self._of_epoch(epoch) for epoch in curve[self.epochs - self.mean_of_last:self.epochs])

    def _of_epoch(self, measured: dict) -> float:
        parts = measured["loss" if self.use_loss else "accuracy"][:2 if self.more_images else 1]
        mean = float(np.average(parts, weights=IMAGES_OF_PART[:len(parts)]))
        return -mean if self.use_loss else mean


AS_IN_THE_LIBRARY = Scoring()


class MeasuredNetwork:
    """All measurements of one network at one moment of its growth."""

    def __init__(self, folder: Path) -> None:
        self.name = f"{folder.parent.name}, {folder.name}".replace("_", " ")
        self.description = json.loads((folder / "network.json").read_text(encoding="utf-8"))
        lines = (folder / "measurements.jsonl").read_text(encoding="utf-8").splitlines()
        self.measurements = [json.loads(line) for line in lines]
        self.number_of_actions = len(self.description["actions"])

    def _curves(self, kind: str) -> dict[tuple, list[dict]]:
        return {(line["action"], line["seed"], line["child"]): line["curve"]
                for line in self.measurements if line["kind"] == kind}

    def is_complete(self) -> bool:
        """Every action has its value, its scores and its children (they are measured last)."""
        children = {action for action, _seed, _child in self._curves("child")}
        return children == set(range(self.number_of_actions))

    def value_of(self, action: int, repeat: int, part: int = SEEN_BY_NO_SCORE) -> float:
        curve = self._value_curves[(action, repeat, None)]
        return statistics.fmean(epoch["accuracy"][part] for epoch in curve[-LAST_EPOCHS_OF_VALUE:])

    @cached_property
    def _value_curves(self) -> dict[tuple, list[dict]]:
        return self._curves("value")

    @cached_property
    def values(self) -> np.ndarray:
        return np.array([self.value_of(action, 0) for action in range(self.number_of_actions)])

    @cached_property
    def value_without_an_action(self) -> float:
        return self.value_of(-1, 0)

    @cached_property
    def values_measured_twice(self) -> np.ndarray:
        """[action, repeat] of the actions that have a second value."""
        twice = sorted(action for action, repeat, _ in self._value_curves if repeat == 1 and action >= 0)
        return np.array([[self.value_of(action, repeat) for repeat in (0, 1)] for action in twice])

    @cached_property
    def parameters(self) -> np.ndarray:
        return np.array([action["parameters"] for action in self.description["actions"]])

    def scores(self, scoring: Scoring) -> np.ndarray:
        """[action, training seed]"""
        curves = self._curves("score")
        seeds = sorted({seed for _action, seed, _child in curves})
        return np.array([[scoring.score(curves[(action, seed, None)]) for seed in seeds]
                         for action in range(self.number_of_actions)])

    def children_minus_parent(self, scoring: Scoring) -> list[np.ndarray]:
        """For each action: the scores of its children minus its own score with the same training seed."""
        own = self._curves("score")
        children: list[list[float]] = [[] for _ in range(self.number_of_actions)]
        for (action, seed, _child), curve in self._curves("child").items():
            children[action].append(scoring.score(curve) - scoring.score(own[(action, seed, None)]))
        return [np.array(differences) for differences in children]


def measured_networks(folder: Path) -> list[MeasuredNetwork]:
    networks = [MeasuredNetwork(path.parent) for path in sorted(folder.glob("network_*/generation_*/measurements.jsonl"))]
    return [network for network in networks if network.is_complete()]


# --- one measurement ----------------------------------------------------------------------------------------


SCORINGS = (
    AS_IN_THE_LIBRARY,
    Scoring(mean_of_last=5),
    Scoring(epochs=20),
    Scoring(epochs=30),
    Scoring(epochs=30, mean_of_last=10),
    Scoring(use_loss=True),
    Scoring(more_images=True),
    Scoring(averaged=0.97),
    Scoring(averaged=0.99),
    Scoring(averaged=0.97, more_images=True),
    Scoring(averaged=0.97, use_loss=True),
    Scoring(averaged=0.97, use_loss=True, more_images=True),
    Scoring(epochs=5, averaged=0.97),
    Scoring(epochs=20, averaged=0.97),
    Scoring(epochs=30, averaged=0.97),
    Scoring(epochs=30, averaged=0.99),
)


def correlation_left_after(first: np.ndarray, second: np.ndarray, known: np.ndarray) -> float:
    """The correlation of *first* and *second* after the part that *known* explains is taken out of both."""
    basis = np.column_stack((np.ones(len(known)), known))
    left = [values - basis @ np.linalg.lstsq(basis, values, rcond=None)[0] for values in (first, second)]
    return float(np.corrcoef(*left)[0, 1])


def facts_of_children(network: MeasuredNetwork, scoring: Scoring) -> dict:
    """The children were scored with the first training seed, so the own score known here is the one with that seed, or
    the mean over all seeds."""
    scores, values = network.scores(scoring), network.values
    children_minus_parent = network.children_minus_parent(scoring)
    scores_of_children = [scores[action, 0] + differences for action, differences in enumerate(children_minus_parent)]
    facts = {}
    for name, number in (("mean", np.mean), ("best", np.max)):
        children = np.array([number(of_action) for of_action in scores_of_children])
        facts[f"{name}_child_and_value"] = rank_correlation(children, values)
        facts[f"{name}_child_and_value_when_one_own_score_is_known"] = correlation_left_after(children, values, scores[:, 0])
        facts[f"{name}_child_and_value_when_the_mean_own_score_is_known"] = correlation_left_after(
            children, values, scores.mean(axis=1))
    return facts


def rank_correlation(first: np.ndarray, second: np.ndarray) -> float:
    ranks = [np.argsort(np.argsort(values)) for values in (first, second)]
    return float(np.corrcoef(*ranks)[0, 1])


def facts_of_scoring(network: MeasuredNetwork, scoring: Scoring) -> dict:
    """What one measurement with *scoring* is worth on one network."""
    scores, values = network.scores(scoring), network.values
    seeds = range(scores.shape[1])
    gains = [values[scores[:, seed].argmax()] - values.mean() for seed in seeds]
    return {
        "correlation_with_value": statistics.fmean(rank_correlation(scores[:, seed], values) for seed in seeds),
        "correlation_between_seeds": statistics.fmean(
            rank_correlation(scores[:, first], scores[:, second]) for first in seeds for second in seeds if first < second),
        "gain_of_the_best_score": float(statistics.fmean(gains)),
        "correlation_of_the_mean_over_seeds": rank_correlation(scores.mean(axis=1), values),
        "gain_of_the_best_mean_over_seeds": float(values[scores.mean(axis=1).argmax()] - values.mean()),
        "spread_between_actions": float(scores.mean(axis=1).std(ddof=1)),
        "spread_between_seeds": float(np.sqrt(scores.var(axis=1, ddof=1).mean())),
    }


# --- whole searches -----------------------------------------------------------------------------------------


class MeasuredTree:
    """One search tree drawn from the measurements of a network: each root action gets its recorded scores, with the
    training seeds in a random order that is the same for all actions, as the library uses the seeds.

    It has what the replayed tree searches of Experiment 026 read from a tree. The children of an action are its
    recorded ones and, after them, children with differences drawn from all recorded children of the network; so are
    the levels below, which were not measured.
    """

    number_of_children = 35

    def __init__(self, network: MeasuredNetwork, scoring: Scoring, seed: int) -> None:
        self.rng = np.random.default_rng([seed, 29])
        all_scores = network.scores(scoring)
        self.measurements = all_scores[:, self.rng.permutation(all_scores.shape[1])]
        self.value = network.values
        self.children_minus_parent = network.children_minus_parent(scoring)
        self.all_differences = np.concatenate(self.children_minus_parent)
        self._levels = {(): (self.value, self.measurements[:, 0])}

    def qualities_and_scores_below(self, path: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        """(not known below the root actions, the scores)"""
        if path not in self._levels:
            score_of_parent = self.qualities_and_scores_below(path[:-1])[1][path[-1]]
            recorded = self.children_minus_parent[path[0]] if len(path) == 1 else np.array([])
            drawn = self.rng.choice(self.all_differences, self.number_of_children - len(recorded))
            scores = score_of_parent + np.concatenate((self.rng.permutation(recorded), drawn))
            self._levels[path] = (np.full(len(scores), np.nan), scores)
        return self._levels[path]


class ReplayedBoltzmannSearch(BoltzmannSearchAlgorithm):
    """The library's Boltzmann search. It reads every measurement from a `MeasuredTree`, and notes which action it would
    choose after each number of trainings in *budgets*. An action that is measured more often than it was recorded gets
    its recorded scores again."""

    def __init__(self, tree: MeasuredTree, budgets: tuple[int, ...], **settings) -> None:
        super().__init__(max_rollouts=max(budgets), rollouts_per_action=1e9, prescore_weight=0.0, **settings)
        self.tree = tree
        self.budgets = budgets
        self.measured: list[Candidate] = []
        self.trainings = 0
        self.chosen_after: dict[int, int] = {}

    def run(self, seed: int) -> None:
        random.seed(seed)
        self.get_action(SimpleNamespace(layers=tuple), SimpleNamespace(experiment_board=None))
        for budget in self.budgets:  # a search that has measured everything ends with its last choice
            self.chosen_after.setdefault(budget, self._best_candidate(self.measured).action)

    def _list_candidates(self, traced, running_config) -> list[Candidate]:
        return [Candidate(action, 0.0) for action in range(len(self.tree.measurements))]

    def _measure(self, candidate: Candidate, traced, running_config, seed: int) -> None:
        if not candidate.scores:
            self.measured.append(candidate)
        recorded = self.tree.measurements[candidate.action]
        candidate.scores.append(float(recorded[len(candidate.scores) % len(recorded)]))
        self.trainings += 1
        if self.trainings in self.budgets:
            self.chosen_after[self.trainings] = self._best_candidate(self.measured).action


@dataclass(frozen=True)
class MeasureTheBestAgain:
    """For comparison: every root action once, as far as the trainings reach, and what is left evenly
    for the *finalists* best ones, each time with a new training seed. The highest mean wins."""

    name: str
    finalists: int

    def choices(self, tree: MeasuredTree, trainings: tuple[int, ...], seed: int) -> list[int]:
        order = np.random.default_rng([seed, 31]).permutation(len(tree.measurements))
        return [self._choice(tree.measurements, order[:number], number) for number in trainings]

    def _choice(self, measurements: np.ndarray, scored: np.ndarray, trainings: int) -> int:
        again = min((trainings - len(scored)) // self.finalists, measurements.shape[1] - 1)
        if again < 1:
            return int(scored[measurements[scored, 0].argmax()])
        best = scored[np.argsort(-measurements[scored, 0])[:self.finalists]]
        return int(best[measurements[best, :1 + again].mean(axis=1).argmax()])


@dataclass(frozen=True)
class LibrarySearch:
    """A search of the library with the given settings; *replay* is the class that runs it on a `MeasuredTree`."""

    name: str
    settings: dict
    replay: type = ReplayedBoltzmannSearch

    def choices(self, tree: MeasuredTree, trainings: tuple[int, ...], seed: int) -> list[int]:
        search = self.replay(tree, trainings, **self.settings)
        search.run(seed)
        return [search.chosen_after[number] for number in trainings]


DEFAULTS = {"visit_patience": growingnn_config.BS_VISIT_PATIENCE, "visit_decay": growingnn_config.BS_VISIT_DECAY,
            "temperature": growingnn_config.BS_TEMPERATURE, "explore_weight": growingnn_config.BS_EXPLORE_WEIGHT}


def boltzmann_search_with(**changes) -> LibrarySearch:
    named = ", ".join(f"{name.replace('_', ' ')} {value:g}" for name, value in changes.items())
    return LibrarySearch(f"Boltzmann search: {named}", {**DEFAULTS, **changes})


SEARCHES = (
    *(LibrarySearch(f"Tree search: {setup.name}", setup.settings, setup.rule) for setup in exp026.STEPS),
    LibrarySearch("Boltzmann search", DEFAULTS),
    *(boltzmann_search_with(temperature=temperature, explore_weight=explore_weight)
      for temperature in (0.0025, 0.005, 0.01, 0.02) for explore_weight in (10.0, 30.0, 100.0, 300.0)),
    *(boltzmann_search_with(visit_decay=decay) for decay in (0.25, 0.75, 1.0)),
    *(MeasureTheBestAgain(f"Every action once, then the best {finalists} again", finalists) for finalists in (4, 8)),
)
TRAININGS_PER_ACTION = (0.75, 1.0, 1.5, 2.0, 3.0)


def mean_gains(job: tuple) -> list[float]:
    """What *search* wins over a random action on one network, after each number of trainings: means of many replays."""
    network, search, replays = job
    trainings = tuple(round(per_action * network.number_of_actions) for per_action in TRAININGS_PER_ACTION)
    gains = np.zeros((replays, len(trainings)))
    for seed in range(replays):
        random.seed(seed)
        tree = MeasuredTree(network, AS_IN_THE_LIBRARY, seed)
        gains[seed] = tree.value[search.choices(tree, trainings, seed)] - tree.value.mean()
    return gains.mean(axis=0).tolist()


def mean_and_interval_over_networks(values: list[float], draws: int = 10_000) -> dict:
    """The mean over the networks, and the 95% interval it has when the networks are drawn again at random."""
    drawn = np.random.default_rng(0).choice(values, (draws, len(values))).mean(axis=1)
    return {"of_network": [float(value) for value in values], "mean": statistics.fmean(values),
            "interval_95": [float(end) for end in np.quantile(drawn, (0.025, 0.975))]}


def facts_of_network(network: MeasuredNetwork) -> dict:
    twice = network.values_measured_twice
    return {
        "name": network.name,
        "parameters": network.description["parameters"],
        "allowed_actions": network.description["allowed_actions"],
        "value_without_an_action": network.value_without_an_action,
        "mean_value": float(network.values.mean()),
        "best_value": float(network.values.max()),
        "spread_of_values": float(network.values.std(ddof=1)),
        "difference_of_two_values_of_one_action": float(np.abs(twice[:, 0] - twice[:, 1]).mean()),
        "correlation_of_value_and_parameters": rank_correlation(network.parameters, network.values),
        "actions": [{**action, "value": float(value)}
                    for action, value in zip(network.description["actions"], network.values)],
    }


def all_results(networks: list[MeasuredNetwork], replays: int, processes: int) -> dict:
    scorings = []
    for scoring in SCORINGS:
        facts = [facts_of_scoring(network, scoring) for network in networks]
        scorings.append({"scoring": scoring.name, **{name: mean_and_interval_over_networks([fact[name] for fact in facts])
                                                     for name in facts[0]}})
    children = [facts_of_children(network, AS_IN_THE_LIBRARY) for network in networks]
    jobs = [(network, search, replays) for search in SEARCHES for network in networks]
    with ProcessPoolExecutor(processes) as pool:
        gains = np.array(list(pool.map(mean_gains, jobs, chunksize=1))).reshape(len(SEARCHES), len(networks), -1)
    searches = [{"search": search.name, "trainings_per_action": per_action,
                 "gain": mean_and_interval_over_networks(gains[number, :, budget].tolist())}
                for number, search in enumerate(SEARCHES) for budget, per_action in enumerate(TRAININGS_PER_ACTION)]
    return {"networks": [facts_of_network(network) for network in networks], "scorings": scorings,
            "children": {name: mean_and_interval_over_networks([fact[name] for fact in children]) for name in children[0]},
            "searches": searches}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--measurements", type=Path, default=MEASUREMENTS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--replays", type=int, default=500)
    parser.add_argument("--processes", type=int, default=8)
    arguments = parser.parse_args()
    networks = measured_networks(arguments.measurements)
    if not networks:
        raise SystemExit(f"No completely measured network in {arguments.measurements} yet.")
    results = all_results(networks, arguments.replays, arguments.processes)
    exp026.write_json(arguments.output / "results.json", results)
    print_results(results)


def print_results(results: dict) -> None:
    for network in results["networks"]:
        print(f"{network['name']}: {network['parameters']} parameters, value {network['mean_value']:.4f} on average, "
              f"best {network['best_value']:.4f}, without an action {network['value_without_an_action']:.4f}, "
              f"spread {network['spread_of_values']:.4f}, two values of one action differ by "
              f"{network['difference_of_two_values_of_one_action']:.4f}, correlation with the parameters "
              f"{network['correlation_of_value_and_parameters']:.2f}")
    print("\nOne measurement                                      corr. value  corr. seeds  gain    gain of mean over seeds")
    for row in results["scorings"]:
        print(f"{row['scoring']:<52} {row['correlation_with_value']['mean']:>8.2f} "
              f"{row['correlation_between_seeds']['mean']:>12.2f} {row['gain_of_the_best_score']['mean']:>10.4f} "
              f"{row['gain_of_the_best_mean_over_seeds']['mean']:>10.4f}")
    print("\nCorrelation with the value")
    for name, correlation in results["children"].items():
        print(f"{name.replace('_', ' '):<82} {correlation['mean']:>6.2f}  {np.round(correlation['of_network'], 2).tolist()}")
    print(f"\n{'Trainings per action (gain over a random action)':<82}"
          + "".join(f"{per_action:>9g}" for per_action in TRAININGS_PER_ACTION))
    for search in SEARCHES:
        rows = [row for row in results["searches"] if row["search"] == search.name]
        print(f"{search.name:<82}" + "".join(f"{row['gain']['mean']:>9.4f}" for row in rows))


if __name__ == "__main__":
    main()
