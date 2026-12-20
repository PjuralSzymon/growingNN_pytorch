"""Experiment 026: does the Boltzmann tree search choose better actions when it gets more rollouts?

Experiment 024 (report 022) found that runs got worse with more rollouts. Here the real search runs on
generated trees, where the true quality of every action is known. So one search takes milliseconds instead of
minutes, and it is known whether the search chose a good action. No network is trained.

The search is the one of the library, with the child rule that came out of this experiment. "Today" in the names
below is the search before it: the final settings of report 022 and the rule in ``NewestChildPulls``, which the
library no longer has. Only two steps are replaced: listing the actions of a candidate and training it. A candidate's measured score is its true quality plus luck. ``LikeCifar`` is made to look like the
18 searches recorded in Experiment 025 (spread of the scores, gaps between the best ones, how much lower a child
scores than its parent); the other trees are test cases with a clear right answer.

`tuning` and `finalists` use trees of their own, so the other parts test the proposed settings on new trees.
Parts, each written to its own files as soon as it is finished:

- ``steps``: today's settings and the proposed ones, one change after another, with 16 to 400 rollouts;
- ``explore``: the explore weight alone;
- ``child_rules``: ways to use the scores below an action;
- ``tuning``: 150 random settings, to see which ones matter;
- ``finalists``: 16 combinations of the settings that matter, the proposed one among them;
- ``other_trees``: today's and the proposed search on ten kinds of trees;
- ``two_runs``: how often two runs look worse with more rollouts by chance;
- ``one_unusual_child``: what a single terrible or excellent child does to the score of its parent;
- ``recorded``: checks on the searches recorded in Experiment 025 (skipped when they are not on this machine).

It imports the search class and not only ``import growingnn as gnn``: the public API has no way to run a search
without a network, and no user needs one.

Run from the repository root (processor only, about 15 minutes; it does not use the GPU):

    python experiments/exp026_tree_search_on_generated_trees.py

A rerun skips the finished parts; ``--quick-check`` runs everything on a few trees into its own folder.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import growingnn as gnn  # noqa: E402
import growingnn.core.config as growingnn_config  # noqa: E402
from growingnn.simulation.simulation_algorithms.boltzmann_tree_search_alg import (  # noqa: E402
    BoltzmannTreeSearchAlgorithm,
    Candidate,
)

DRAW_ARCHITECTURE_PDFS = False
growingnn_config.DRAW_ARCHITECTURE_PDFS = DRAW_ARCHITECTURE_PDFS

OUTPUT = ROOT / "experiments/output/generated_trees/exp026_tree_search_on_generated_trees"
RECORDED_RUNS = ROOT / "experiments/output/train_cifar10/runs/exp025_best_child_score"
RECORDED_SEEDS = (10, 20)
RECORDED_SEARCHES_PER_RUN = 9
REGRESSION = ROOT / "tests/regression/training/cifar10_growth_regression.py"

ROLLOUTS = (16, 30, 50, 70, 105, 200, 400)
TUNING_ROLLOUTS = (35, 70, 105, 200)
FIRST_FINALIST_SEED = 1_000_000  # the trees of `tuning` start at 0
FIRST_FRESH_SEED = 5_000_000  # the trees of all other parts start here, so nothing was tuned on them


# --- generated trees ---------------------------------------------------------------------------------------


class GeneratedTree:
    """A search tree whose true qualities are known. The same seed always gives the same tree, whatever the
    search looks at and in which order.

    A child is worth its parent's quality plus what the further action adds. The measured score of every
    candidate is its quality plus luck. The right root action is the one with the highest `value`: its own
    quality plus how much better than usual its children are.
    """

    title = ""
    number_of_root_actions = 35
    number_of_children = 35
    luck = 0.0176
    usual_difference_of_a_child = -0.0122
    spread_of_children = 0.0227

    def __init__(self, seed: int) -> None:
        self.seed = seed
        rng = np.random.default_rng([seed, 999])
        self.how_much_better_the_children_are = np.zeros(self.number_of_root_actions)
        quality = self.qualities_of_root_actions(rng)
        self.value = quality + self.how_much_better_the_children_are
        self.right_root_action = int(np.argmax(self.value))
        self._levels = {(): (quality, quality + self.luck_of(rng, len(quality)))}

    def qualities_of_root_actions(self, rng) -> np.ndarray:
        raise NotImplementedError

    def luck_of(self, rng, count: int) -> np.ndarray:
        """Luck up and down, 0 on average."""
        return rng.normal(0.0, self.luck, count)

    def differences_of_children(self, rng, path: tuple[int, ...]) -> np.ndarray:
        """Quality of the children of *path* minus the quality of *path*: mostly a little lower, sometimes much."""
        best_possible = self.usual_difference_of_a_child + self.spread_of_children
        differences = best_possible - rng.exponential(self.spread_of_children, self.number_of_children)
        if len(path) == 1:
            differences += self.how_much_better_the_children_are[path[0]]
        return differences

    def qualities_and_scores_below(self, path: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
        if path not in self._levels:
            quality_of_parent = self.qualities_and_scores_below(path[:-1])[0][path[-1]]
            rng = np.random.default_rng([self.seed, *path])
            quality = quality_of_parent + self.differences_of_children(rng, path)
            self._levels[path] = (quality, quality + self.luck_of(rng, len(quality)))
        return self._levels[path]


class LuckUpAndDown(GeneratedTree):
    title = "Like CIFAR-10, luck up and down"

    def qualities_of_root_actions(self, rng) -> np.ndarray:
        best_possible = rng.uniform(0.44, 0.78)  # the range of the recorded searches, first to last generation
        return best_possible - rng.exponential(0.0205, self.number_of_root_actions)


class LikeCifar(LuckUpAndDown):
    """Luck mostly pulls a score down (a training that goes wrong). It fits the recorded searches best: their two
    highest scores are only 0.006 apart."""

    title = "Like CIFAR-10"

    def luck_of(self, rng, count: int) -> np.ndarray:
        scale = self.luck / 2**0.5
        return 2 * scale - rng.gamma(2.0, scale, count)


class ThreeCloseActions(GeneratedTree):
    """Three actions at 0.59, 0.60 and 0.61, all others between 0 and 0.3. One of the three, drawn at random, has
    children that are 0.03 better than usual; those of the other two are 0.03 worse. Only the children tell them
    apart."""

    title = "Three close actions"

    def qualities_of_root_actions(self, rng) -> np.ndarray:
        quality = rng.uniform(0.0, 0.3, self.number_of_root_actions)
        close = rng.choice(self.number_of_root_actions, 3, replace=False)
        quality[close] = (0.59, 0.60, 0.61)
        self.how_much_better_the_children_are[close] = -0.03
        self.how_much_better_the_children_are[rng.choice(close)] = 0.03
        return quality


class GoodActionWithTerribleChildren(GeneratedTree):
    """One action is 0.03 better than the next ones, but every fifth of its children is terrible (0.3 lower)."""

    title = "Good action, some terrible children"

    def qualities_of_root_actions(self, rng) -> np.ndarray:
        quality = rng.uniform(0.40, 0.55, self.number_of_root_actions)
        best = rng.choice(self.number_of_root_actions, 5, replace=False)
        quality[best] = (0.61, 0.58, 0.57, 0.57, 0.56)
        self._good_action = int(best[0])
        return quality

    def differences_of_children(self, rng, path: tuple[int, ...]) -> np.ndarray:
        differences = super().differences_of_children(rng, path)
        if path == (self._good_action,):
            differences -= 0.3 * (rng.random(self.number_of_children) < 0.2)
        return differences


class ActionWithExcellentChildren(LuckUpAndDown):
    """An ordinary root action, not among the three best by itself. Every fifth of its children is 0.10 better, and
    the simulation should find this action: the next simulation can take such a child."""

    title = "Ordinary action, some excellent children"

    def qualities_of_root_actions(self, rng) -> np.ndarray:
        quality = super().qualities_of_root_actions(rng)
        best_first = np.argsort(quality)[::-1]
        self._promising_action = int(best_first[rng.integers(3, 15)])
        self.how_much_better_the_children_are[self._promising_action] = 0.10
        return quality

    def differences_of_children(self, rng, path: tuple[int, ...]) -> np.ndarray:
        differences = super().differences_of_children(rng, path)
        if path == (self._promising_action,):
            differences -= 0.10 * (rng.random(self.number_of_children) >= 0.2)  # four of five are ordinary
        return differences


class FewRootActions(LuckUpAndDown):
    title = "Only 15 root actions"
    number_of_root_actions = 15


class ManyRootActions(LuckUpAndDown):
    title = "300 root actions"
    number_of_root_actions = 300


class MuchWorseChildren(LuckUpAndDown):
    title = "Children much worse (-0.05)"
    usual_difference_of_a_child = -0.05


class EquallyGoodChildren(LuckUpAndDown):
    title = "Children as good as the parent"
    usual_difference_of_a_child = 0.0


class TwiceTheLuck(LuckUpAndDown):
    title = "Twice the luck"
    luck = 0.0352


class HalfTheLuck(LuckUpAndDown):
    title = "Half the luck"
    luck = 0.0088


MAIN_TREES = (LikeCifar, LuckUpAndDown, ThreeCloseActions, GoodActionWithTerribleChildren)
TREES_OF_CHILD_RULES = (*MAIN_TREES, ActionWithExcellentChildren)
ALL_TREES = (*TREES_OF_CHILD_RULES, FewRootActions, ManyRootActions, MuchWorseChildren, EquallyGoodChildren,
             TwiceTheLuck, HalfTheLuck)


# --- the search, and other ways to use the scores below an action ---------------------------------------------


class SearchOnGeneratedTree(BoltzmannTreeSearchAlgorithm):
    """The library's search with the library's child rule. It reads the actions and the measured scores from a
    generated tree, and it notes which root action it would choose after every number of rollouts in *budgets*."""

    def __init__(self, tree: GeneratedTree | None = None, budgets: tuple[int, ...] = (30,), **settings) -> None:
        super().__init__(max_rollouts=max(budgets), rollouts_per_root_action=1e9, **settings)
        self.tree = tree
        self.budgets = budgets
        self.root = Candidate(None, None)
        self.rollouts_done = 0
        self.chosen_after: dict[int, int] = {}
        self.root_actions_scored_after: dict[int, int] = {}

    def run(self, seed: int) -> None:
        random.seed(seed)
        no_network = SimpleNamespace(layers=tuple)
        self.get_action(no_network, SimpleNamespace(experiment_board=None, simulation_action_filter=None))

    def _open(self, node: Candidate) -> None:
        if node.parent is None:
            self.root = node
        _quality, scores = self.tree.qualities_and_scores_below(tuple(node.actions_from_root()))
        node.actions_not_scored = list(range(len(scores)))
        node.prescores_not_scored = np.zeros(len(scores))  # as in the first search of a run: nothing is remembered

    def _score_candidate(self, candidate: Candidate) -> None:
        *path_of_parent, action = candidate.actions_from_root()
        _quality, scores = self.tree.qualities_and_scores_below(tuple(path_of_parent))
        self.add_scored_candidate(candidate, float(scores[action]))

    def add_scored_candidate(self, candidate: Candidate, score: float) -> None:
        candidate.score = candidate.own_score = score
        candidate.visits = 1
        candidate.parent.scored_candidates.append(candidate)

    def _run_one_rollout(self, root: Candidate) -> Candidate | None:
        newly_scored = super()._run_one_rollout(root)
        self.rollouts_done += 1
        if self.rollouts_done in self.budgets:
            chosen = max(root.scored_candidates, key=lambda candidate: candidate.score)
            self.chosen_after[self.rollouts_done] = chosen.action
            self.root_actions_scored_after[self.rollouts_done] = len(root.scored_candidates)
        return newly_scored


class NewestChildPulls(SearchOnGeneratedTree):
    """The rule the library had before: every new score pulls all candidates above it towards itself, one level
    above with `child_score_weight`, two levels above with its square, and so on."""

    def _update_scores_above(self, candidates_above: list[Candidate]) -> None:
        if not candidates_above:
            return
        newly_scored = candidates_above[-1].scored_candidates[-1]
        for candidate in candidates_above:
            weight = self.child_score_weight ** (newly_scored.depth - candidate.depth)
            candidate.score += weight * (newly_scored.score - candidate.score)
            candidate.visits += 1


class ParentByParent(SearchOnGeneratedTree):
    """As `NewestChildPulls`, but a new score changes its parent, the changed parent changes its own parent, and
    so on up to the root action."""

    def _update_scores_above(self, candidates_above: list[Candidate]) -> None:
        if not candidates_above:
            return
        child = candidates_above[-1].scored_candidates[-1]
        for candidate in reversed(candidates_above):
            candidate.score += self.child_score_weight * (child.score - candidate.score)
            candidate.visits += 1
            child = candidate


class GoodChildrenLimitedToo(SearchOnGeneratedTree):
    """The library's rule, but a good child is limited as much as a bad one."""

    def _calculate_score_from_children(self, candidate: Candidate, normal_difference: float,
                                       largest_surprise: float) -> None:
        summed_surprise = 0.0
        for child in candidate.scored_candidates:
            self._calculate_score_from_children(child, normal_difference, largest_surprise)
            surprise = child.score - candidate.own_score - normal_difference
            summed_surprise += max(-largest_surprise, min(largest_surprise, surprise))
        weight = self.child_score_weight
        candidate.score = candidate.own_score + (
            weight * summed_surprise / (1.0 + weight * len(candidate.scored_candidates)))


# --- what is compared -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchSetup:
    """One way to search: the class that uses the child scores, and its settings."""

    name: str
    rule: type[SearchOnGeneratedTree] = SearchOnGeneratedTree
    settings: dict = field(default_factory=dict)

    def search(self, tree: GeneratedTree | None, budgets: tuple[int, ...]) -> SearchOnGeneratedTree:
        return self.rule(tree, budgets, **self.settings)


# The final settings of report 022.
TODAY = {"temperature": 0.2, "child_score_weight": 0.5, "explore_weight": 3.0, "level_influence": 2.0,
         "visit_patience": 3, "visit_decay": 0.5}
MORE_ROOT_ACTIONS = {**TODAY, "explore_weight": 300.0, "level_influence": 0.0}
LIGHTER_CHILDREN = {**MORE_ROOT_ACTIONS, "child_score_weight": 0.25, "bad_child_limit": 3.0, "temperature": 0.12}
PROPOSED = {**LIGHTER_CHILDREN, "visit_patience": 8, "visit_decay": 0.8}
NO_LIMIT = 1e9

STEPS = (
    SearchSetup("Today", NewestChildPulls, TODAY),
    SearchSetup("Explore weight 300, level influence 0", NewestChildPulls, MORE_ROOT_ACTIONS),
    SearchSetup("and the new child rule, weight 0.25, limit 3, temperature 0.12", settings=LIGHTER_CHILDREN),
    SearchSetup("and patience 8, decay 0.8 (proposed)", settings=PROPOSED),
    SearchSetup("Proposed, but children ignored", settings={**PROPOSED, "child_score_weight": 0.0}),
)
EXPLORE_WEIGHTS = tuple(
    SearchSetup(f"{weight:g}", NewestChildPulls, {**TODAY, "level_influence": 0.0, "explore_weight": weight})
    for weight in (1.0, 3.0, 10.0, 30.0, 100.0, 300.0))
CHILD_RULES = (
    SearchSetup("Children ignored", settings={**PROPOSED, "child_score_weight": 0.0}),
    *(SearchSetup(f"{name}, weight {weight:g}", rule, {**PROPOSED, "child_score_weight": weight, **extra})
      for name, rule, extra in (
          ("Old rule", NewestChildPulls, {}),
          ("Old rule, parent by parent", ParentByParent, {}),
          ("New rule without a limit", SearchOnGeneratedTree, {"bad_child_limit": NO_LIMIT}),
          ("New rule, good children limited too", GoodChildrenLimitedToo, {}),
          ("New rule", SearchOnGeneratedTree, {}))
      for weight in (0.25, 0.5)),
)
TODAY_AND_PROPOSED = (STEPS[0], STEPS[3])
FINALISTS = (STEPS[0], *(
    SearchSetup(f"temperature {temperature:g}, weight {weight:g}, patience {patience}, decay {decay:g}, limit {limit:g}",
                settings={**PROPOSED, "temperature": temperature, "child_score_weight": weight,
                          "visit_patience": patience, "visit_decay": decay, "bad_child_limit": limit})
    for temperature in (0.06, 0.12) for weight in (0.25, 0.5) for patience, decay in ((3, 0.5), (8, 0.8))
    for limit in (2.0, 3.0)))


def randomly_drawn_setups(count: int) -> tuple[SearchSetup, ...]:
    """Today's and the proposed settings, then *count* random ones; always the same."""
    draw = random.Random(26)
    setups = list(TODAY_AND_PROPOSED)
    for number in range(count):
        rule = draw.choice((NewestChildPulls, SearchOnGeneratedTree))
        setups.append(SearchSetup(f"random {number}", rule, {
            "temperature": draw.choice((0.03, 0.06, 0.12, 0.2)),
            "child_score_weight": draw.choice((0.0, 0.1, 0.25, 0.5)),
            "explore_weight": draw.choice((1.0, 3.0, 10.0, 30.0, 100.0, 300.0)),
            "level_influence": draw.choice((0.0, 2.0)),
            "visit_patience": draw.choice((1, 3, 8)),
            "visit_decay": draw.choice((0.5, 0.8, 1.0)),
        }))
    return tuple(setups)


# --- running the comparisons --------------------------------------------------------------------------------


def results_on_one_tree(job: tuple) -> np.ndarray:
    """[setup, budget, (chose the right action, value given up, root actions scored)] on one tree."""
    tree_class, seed, setups, budgets = job
    tree = tree_class(seed)
    results = np.zeros((len(setups), len(budgets), 3))
    for setup_number, setup in enumerate(setups):
        search = setup.search(tree, budgets)
        search.run(seed)
        for budget_number, budget in enumerate(budgets):
            chosen = search.chosen_after[budget]
            results[setup_number, budget_number] = (
                chosen == tree.right_root_action,
                tree.value[tree.right_root_action] - tree.value[chosen],
                search.root_actions_scored_after[budget],
            )
    return results


def compare_on_trees(pool, tree_class, setups: tuple[SearchSetup, ...], budgets: tuple[int, ...], trees: int,
                     first_seed: int) -> dict:
    jobs = [(tree_class, first_seed + number, setups, budgets) for number in range(trees)]
    results = np.array(pool.map(results_on_one_tree, jobs, chunksize=4))
    mean = results.mean(axis=0)
    standard_error = results.std(axis=0) / trees**0.5
    rows = []
    for number, setup in enumerate(setups):
        rows.append({
            "name": setup.name, "rule": setup.rule.__name__, "settings": setup.settings,
            "share_right": mean[number, :, 0].round(4).tolist(),
            "share_right_error": standard_error[number, :, 0].round(4).tolist(),
            "points_lost": (100 * mean[number, :, 1]).round(4).tolist(),
            "points_lost_error": (100 * standard_error[number, :, 1]).round(4).tolist(),
            "root_actions_scored": mean[number, :, 2].round(1).tolist(),
        })
    return {"tree": tree_class.__name__, "title": tree_class.title, "trees": trees, "rollouts": list(budgets),
            "setups": rows}


def values_chosen_today(job: tuple) -> list[float]:
    tree_class, seed, budgets = job
    tree = tree_class(seed)
    search = STEPS[0].search(tree, budgets)
    search.run(seed)
    return [float(tree.value[search.chosen_after[budget]]) for budget in budgets]


def chance_that_more_rollouts_look_worse(pool, trees: int) -> dict:
    """Today's search with the first three budgets of report 022: one, 1.5 and 2 times the 16 root actions of the
    first search, at most 30. Two runs are two trees, as the two seeds of the report."""
    budgets = (16, 24, 30)
    jobs = [(LikeCifar, FIRST_FRESH_SEED + number, budgets) for number in range(trees)]
    values = np.array(pool.map(values_chosen_today, jobs, chunksize=50))
    gained = values - values[:, :1]
    gained_by_two_runs = (gained[::2] + gained[1::2]) / 2
    return {"trees": trees, "rollouts": list(budgets), "mean_points_gained": (100 * gained.mean(axis=0)).round(4).tolist(),
            "one_run_is_worse": (gained < 0).mean(axis=0).round(4).tolist(),
            "two_runs_are_worse": (gained_by_two_runs < 0).mean(axis=0).round(4).tolist()}


def score_after_every_child(setup: SearchSetup, own_score: float, scores_of_children: tuple[float, ...]) -> list[float]:
    """The score of one action after each of its children was scored, one after another."""
    search = setup.search(None, (1,))
    action = Candidate(search.root, "action")
    search.add_scored_candidate(action, own_score)
    scores = [own_score]
    for number, score in enumerate(scores_of_children):
        child = Candidate(action, f"child {number}")
        search.add_scored_candidate(child, score)
        search._update_scores_above([action])
        scores.append(round(action.score, 4))
    return scores


def one_unusual_child() -> dict:
    """What one terrible and what one excellent child do to the score of an action."""
    own_score = 0.60
    setups = (SearchSetup("Old rule", NewestChildPulls, TODAY), SearchSetup("New rule", settings=PROPOSED))
    examples = {}
    for name, unusual_score in (("terrible", 0.30), ("excellent", 0.90)):
        children = (0.59, 0.60, 0.58, unusual_score, 0.59, 0.60)
        examples[name] = {"children": list(children), "score_after_each_child": {
            setup.name: score_after_every_child(setup, own_score, children) for setup in setups}}
    return {"own_score": own_score, "examples": examples}


# --- checks on the recorded searches of Experiment 025 ---------------------------------------------------------


def recorded_search(seed: int, generation: int) -> dict:
    path = RECORDED_RUNS / f"seed_{seed}/board/simulations/simulation_gen_{generation}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def recorded_searches() -> list[dict]:
    return [recorded_search(seed, generation) for seed in RECORDED_SEEDS
            for generation in range(RECORDED_SEARCHES_PER_RUN)]


def as_recorded_tree(candidate: Candidate) -> dict:
    """A finished search on a generated tree in the form of the recorded ones."""
    return {"ownScore": candidate.own_score,
            "children": [as_recorded_tree(child) for child in candidate.scored_candidates]}


def add_recorded_children(search: SearchOnGeneratedTree, parent: Candidate, recorded_parent: dict, left_out: dict | None,
                          candidates_above: list[Candidate]) -> None:
    for recorded_child in recorded_parent["children"]:
        if recorded_child is left_out:
            continue
        child = Candidate(parent, "recorded")
        search.add_scored_candidate(child, recorded_child["ownScore"])
        search._update_scores_above(candidates_above)
        add_recorded_children(search, child, recorded_child, left_out, [*candidates_above, child])


def scores_without_one_child(setup: SearchSetup, recorded_root: dict, left_out: dict | None) -> list[float]:
    """The final score of every root action when *left_out* had not been scored. The records do not say in which
    order the levels were scored; here the candidates below a child come right after it."""
    search = setup.search(None, (1,))
    add_recorded_children(search, search.root, recorded_root, left_out, [])
    return [candidate.score for candidate in search.root.scored_candidates]


PREDICTORS = (
    SearchSetup("Own score only", settings={**PROPOSED, "child_score_weight": 0.0}),
    SearchSetup("Old rule, weight 0.5", NewestChildPulls, TODAY),
    SearchSetup("Old rule, weight 0.25", NewestChildPulls, {**TODAY, "child_score_weight": 0.25}),
    SearchSetup("New rule, weight 0.25", settings=PROPOSED),
)
ONLY_OTHER_CHILDREN = "Only its other children"


def how_well_an_unseen_child_is_predicted(recorded_roots: list[dict], draws: int, seed: int) -> list[float]:
    """For every root action with two or more children, hide one child and score the action without it. Returns,
    for each way to score it, the correlation with the hidden child's score, inside a search, mean of the draws."""
    rng = np.random.default_rng(seed)
    correlations = []
    for _ in range(draws):
        rows = []
        for recorded_root in recorded_roots:
            rows_of_search = []
            for position, action in enumerate(recorded_root["children"]):
                if len(action["children"]) < 2:
                    continue
                hidden = action["children"][rng.integers(len(action["children"]))]
                others = [child["ownScore"] for child in action["children"] if child is not hidden]
                scores = [scores_without_one_child(setup, recorded_root, hidden)[position] for setup in PREDICTORS]
                rows_of_search.append([*scores, float(np.mean(others)), hidden["ownScore"]])
            if len(rows_of_search) > 1:
                rows_of_search = np.array(rows_of_search)
                rows.append(rows_of_search - rows_of_search.mean(axis=0))
        table = np.concatenate(rows)
        correlations.append([np.corrcoef(table[:, column], table[:, -1])[0, 1] for column in range(table.shape[1] - 1)])
    return np.mean(correlations, axis=0).tolist()


def prediction_on_generated_searches(job: tuple) -> list[float]:
    """The same check on as many generated searches as were recorded, where the children do tell something."""
    batch, searches, draws = job
    recorded_roots = []
    for number in range(searches):
        seed = 2 * FIRST_FRESH_SEED + batch * searches + number
        search = STEPS[0].search(LikeCifar(seed), (28,))
        search.run(seed)
        recorded_roots.append(as_recorded_tree(search.root))
    return how_well_an_unseen_child_is_predicted(recorded_roots, draws, batch)


def text_without_spaces_and_seeds(action: object) -> str:
    return re.sub(r"\s+", "", re.sub(r", \d{7,}", "", str(action)))


def root_actions_of_recorded_run(seed: int) -> list[dict]:
    """Apply the recorded actions to the starting network again and count the actions each network allowed."""
    spec = importlib.util.spec_from_file_location("cifar10_growth_regression", REGRESSION)
    regression = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(regression)
    model = gnn.capture_model(regression.ResidualStarter(), (1, 3, 32, 32))
    counts = []
    for generation in range(RECORDED_SEARCHES_PER_RUN):
        record = recorded_search(seed, generation)
        possible = gnn.list_candidate_actions(model, gnn.Actions(shrink=False, dropout=False))
        counts.append({"generation": generation, "root_actions": len(possible), "rollouts": record["rollouts"],
                       "root_actions_scored": len(record["searchTree"]["children"])})
        chosen = text_without_spaces_and_seeds(record["actionChosen"])
        same = [action for action in possible if text_without_spaces_and_seeds(action) == chosen]
        if not same:
            raise ValueError(f"The action of seed {seed}, generation {generation} is not possible on the rebuilt network.")
        same[0].execute(model)
    return counts


def facts_of_searches(recorded_roots: list[dict]) -> dict:
    """The numbers the generated trees have to match, as means over the searches."""
    facts = []
    for root in recorded_roots:
        own_scores = np.sort([action["ownScore"] for action in root["children"]])[::-1]
        differences = []
        waiting = list(root["children"])
        while waiting:
            candidate = waiting.pop()
            differences += [child["ownScore"] - candidate["ownScore"] for child in candidate["children"]]
            waiting += candidate["children"]
        facts.append((len(own_scores), own_scores.std(ddof=1), own_scores[0] - own_scores[1],
                      own_scores[0] - np.median(own_scores), np.mean(differences), np.std(differences),
                      np.mean(np.array(differences) < 0)))
    names = ("root_actions_scored", "spread_of_root_scores", "best_minus_second", "best_minus_middle",
             "child_minus_parent", "spread_of_child_minus_parent", "share_of_children_below_parent")
    return dict(zip(names, np.mean(facts, axis=0).round(4).tolist()))


def facts_of_one_generated_search(seed: int) -> dict:
    search = STEPS[0].search(LikeCifar(seed), (28,))
    search.run(seed)
    return as_recorded_tree(search.root)


def checks_on_recorded_searches(pool, batches: int, draws: int) -> dict:
    roots = [record["searchTree"] for record in recorded_searches()]
    jobs = [(batch, len(roots), max(2, draws // 10)) for batch in range(batches)]
    generated = np.array(pool.map(prediction_on_generated_searches, jobs))
    names = [*(setup.name for setup in PREDICTORS), ONLY_OTHER_CHILDREN]
    generated_roots = pool.map(facts_of_one_generated_search, range(FIRST_FRESH_SEED, FIRST_FRESH_SEED + 10 * batches))
    return {
        "searches": len(roots),
        "facts_recorded": facts_of_searches(roots),
        "facts_generated": facts_of_searches(generated_roots),
        "prediction_recorded": dict(zip(names, np.round(how_well_an_unseen_child_is_predicted(roots, draws, 0), 3).tolist())),
        "prediction_generated": dict(zip(names, generated.mean(axis=0).round(3).tolist())),
        "prediction_generated_spread": dict(zip(names, generated.std(axis=0).round(3).tolist())),
        "root_actions": {str(seed): root_actions_of_recorded_run(seed) for seed in RECORDED_SEEDS},
    }


# --- writing the results ------------------------------------------------------------------------------------


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
    os.replace(temporary, path)


@dataclass(frozen=True)
class Sizes:
    """How many trees each part uses."""

    trees: int = 2000
    trees_of_other_kinds: int = 1000
    tuning_trees: int = 250
    tuning_setups: int = 150
    finalist_trees: int = 800
    trees_of_two_runs: int = 20_000
    batches_of_generated_searches: int = 200
    draws_of_hidden_children: int = 200


QUICK_SIZES = Sizes(4, 4, 4, 3, 4, 40, 2, 20)


class ExperimentFolder:
    """Writes every finished part at once, skips the parts that are there, and keeps progress.json current."""

    def __init__(self, output: Path, number_of_parts: int) -> None:
        self.output = output
        self.number_of_parts = number_of_parts
        self.done = 0
        self.started = time.time()
        self.started_at = datetime.now().isoformat(timespec="seconds")

    def run(self, part: str, function, *arguments) -> None:
        path = self.output / f"{part}.json"
        if not path.is_file():
            self._write_progress("running", part)
            started = time.time()
            write_json(path, function(*arguments))
            print(f"DONE {part}: {time.time() - started:.0f} s", flush=True)
        self.done += 1
        self._write_progress("complete" if self.done == self.number_of_parts else "running", None)

    def _write_progress(self, status: str, running: str | None) -> None:
        write_json(self.output / "progress.json", {
            "status": status, "done": self.done, "total": self.number_of_parts, "running": running,
            "started_at": self.started_at, "updated_at": datetime.now().isoformat(timespec="seconds"),
            "elapsed_seconds": round(time.time() - self.started)})


def run_all_parts(output: Path, sizes: Sizes, processes: int) -> None:
    with_records = RECORDED_RUNS.is_dir()
    if not with_records:
        print(f"SKIP recorded: {RECORDED_RUNS} is not on this machine", flush=True)
    folder = ExperimentFolder(output, 4 * len(MAIN_TREES) + len(TREES_OF_CHILD_RULES) + len(ALL_TREES) + 2 + with_records)
    write_json(output / "sizes.json", asdict(sizes))
    with Pool(processes) as pool:
        folder.run("one_unusual_child", one_unusual_child)
        if with_records:
            folder.run("recorded", checks_on_recorded_searches, pool, sizes.batches_of_generated_searches,
                       sizes.draws_of_hidden_children)
        for part, setups, tree_classes in (("steps", STEPS, MAIN_TREES), ("explore", EXPLORE_WEIGHTS, MAIN_TREES),
                                           ("child_rules", CHILD_RULES, TREES_OF_CHILD_RULES)):
            for tree_class in tree_classes:
                folder.run(f"{part}_{tree_class.__name__}", compare_on_trees, pool, tree_class, setups, ROLLOUTS,
                           sizes.trees, FIRST_FRESH_SEED)
        for tree_class in ALL_TREES:
            folder.run(f"other_trees_{tree_class.__name__}", compare_on_trees, pool, tree_class, TODAY_AND_PROPOSED,
                       ROLLOUTS, sizes.trees_of_other_kinds, 3 * FIRST_FRESH_SEED)
        folder.run("two_runs", chance_that_more_rollouts_look_worse, pool, sizes.trees_of_two_runs)
        for tree_class in MAIN_TREES:
            folder.run(f"tuning_{tree_class.__name__}", compare_on_trees, pool, tree_class,
                       randomly_drawn_setups(sizes.tuning_setups), TUNING_ROLLOUTS, sizes.tuning_trees, 0)
            folder.run(f"finalists_{tree_class.__name__}", compare_on_trees, pool, tree_class, FINALISTS, ROLLOUTS,
                       sizes.finalist_trees, FIRST_FINALIST_SEED)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 6))
    parser.add_argument("--quick-check", action="store_true", help="a few trees, into its own folder")
    arguments = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the worker processes must not take memory of the GPU
    os.environ["OMP_NUM_THREADS"] = "1"
    output = arguments.output
    if arguments.quick_check:
        output = output.with_name(output.name + "_quick_check")
    run_all_parts(output, QUICK_SIZES if arguments.quick_check else Sizes(), arguments.processes)


if __name__ == "__main__":
    main()
