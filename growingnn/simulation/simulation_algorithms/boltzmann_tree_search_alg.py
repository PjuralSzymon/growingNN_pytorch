"""Boltzmann tree search (BTS): trains a small part of the possible actions and returns the best.

Design: documentation/notes/Designs/BTS (BTS_Analysis.md and BTS_Detailed_Design.md).

Words used in this module:

- candidate: one action applied below its parent (a root action, or an action after other actions);
- scored: the candidate was trained and measured; this happens once per candidate;
- visits: 1 when a candidate is scored, plus 1 for every later rollout that goes through it;
- closed: nothing below the candidate can be scored any more;
- opened: the candidate's own possible actions are listed and have their prescores;
- prescore: what the previous search says about an action that is not scored yet;
- child: a scored candidate one level below another one; its score changes the score of its parent.

The other searches of this folder are modules with a ``get_action`` function. This one has to
remember the previous search, so it is a class: ``RunningConfig.simulation_alg`` holds one object of
it for the whole run, and its ``get_action`` has the same arguments and result as theirs.
"""

from __future__ import annotations

import copy
import math
import random
import statistics
import time
from itertools import takewhile
from typing import Any

import numpy as np
import torch

from growingnn.actions.registry import generate_all_actions
import growingnn.core.config as project_config
from growingnn.core.config import RunningConfig
from growingnn.core.logger import logger
from growingnn.core.traced_model import TracedModel
from growingnn.simulation.simulation_action_filters.base import action_type, mean_score_of_each_group
from growingnn.utils.quaziIdentity import clear_reshepers_cache


# The middle of the ranks: what an action type or a layer gets when the previous search did not measure it.
RANK_WITHOUT_HISTORY = 0.5


def weight_of_new_candidates(mean_score: float, explore_weight: float, level_influence: float) -> float:
    """How much all candidates that are not scored count together, when a scored candidate with the
    mean score counts 1.

    It is `explore_weight` at a mean score of 0.5, more when the scores are lower and less when they
    are higher, as strongly as `level_influence` says (0: always `explore_weight`).
    """
    return explore_weight * (2.0 * max(0.0, 1.0 - mean_score)) ** level_influence


def log_strength_of_scored_candidate(score: float, mean_score: float, visits: int, temperature: float,
                                     visit_patience: int, visit_decay: float) -> float:
    """Logarithm of what a scored candidate counts in the choice: its score above the mean score,
    lowered by its visits.

    The candidate counts fully while it has `visit_patience` visits or fewer; every further visit
    multiplies what it counts by `visit_decay`. The logarithm is used so that many visits or a very
    small temperature cannot overflow or round to zero.
    """
    visits_past_the_patience = max(0, visits - visit_patience)
    return (score - mean_score) / temperature + visits_past_the_patience * math.log(visit_decay)


def probability_of_a_new_candidate(log_strengths_of_scored: list[float], weight_of_new: float) -> float:
    """The chance that a rollout tries a candidate that is not scored yet:
    `weight_of_new / (weight_of_new + sum of the strengths of the scored candidates)`."""
    if not log_strengths_of_scored:
        return 1.0
    if weight_of_new <= 0.0:
        return 0.0
    largest = max(log_strengths_of_scored)
    summed_strengths_below_largest = sum(math.exp(value - largest) for value in log_strengths_of_scored)
    log_of_strengths_over_new = largest + math.log(summed_strengths_below_largest) - math.log(weight_of_new)
    if log_of_strengths_over_new > 700.0:  # exp would overflow: the scored candidates outweigh the new ones
        return 0.0
    return 1.0 / (1.0 + math.exp(log_of_strengths_over_new))


def index_drawn_by_log_weights(log_weights) -> int:
    """Draw one position; position i has the probability exp(log_weights[i]) / sum of exp(log_weights)."""
    values = np.asarray(log_weights, dtype=np.float64)
    cumulative_weights = np.cumsum(np.exp(values - values.max()))
    drawn = random.random() * cumulative_weights[-1]
    return min(int(np.searchsorted(cumulative_weights, drawn, side="right")), len(values) - 1)


def index_drawn_by_softmax(values, temperature: float) -> int:
    """Draw one position with the probability softmax(values / temperature)."""
    return index_drawn_by_log_weights(np.asarray(values, dtype=np.float64) / temperature)


def layers_named_by_action(action: object, layer_names) -> list[str]:
    """The layers an action works on: its leading text parameters that are layers of the model.

    Some actions also carry a word for the kind of change they make there; it is not a layer and is
    left out.
    """
    leading_text_parameters = takewhile(lambda parameter: isinstance(parameter, str), getattr(action, "params", ()))
    return [parameter for parameter in leading_text_parameters if parameter in layer_names]


def ranks_of_groups(mean_score_of_group: dict[str, float]) -> dict[str, float]:
    """Rank every group by its mean score: the worst is near 0, the best near 1, a single group gets 0.5.

    The same formula as `ActionBudgetFilter.observe`. Ranks are used because raw scores of two groups
    lie very close together, and one failed action must not squeeze the others together.
    """
    worst_first = sorted(mean_score_of_group, key=lambda group: (mean_score_of_group[group], group))
    return {group: (position + 0.5) / len(worst_first) for position, group in enumerate(worst_first)}


class PreviousSearchScores:
    """How the action types and the layers ranked in the previous search; only that one search is kept.

    If this search proves itself, the better home for this class is next to the action filters
    (`growingnn/simulation/simulation_action_filters`), held by `RunningConfig` like
    `simulation_action_filter`, so other searches and the board can read it.
    """

    def __init__(self) -> None:
        self.rank_of_action_type: dict[str, float] = {}
        self.rank_of_layer: dict[str, float] = {}

    def remember(self, scored_root_actions: list[tuple[object, float]], layer_names) -> None:
        """Replace the ranks with those of the search that just ended: (root action, its final score)."""
        self.rank_of_action_type = ranks_of_groups(mean_score_of_each_group(scored_root_actions, action_type))
        scores_of_layer: dict[str, list[float]] = {}
        for action, score in scored_root_actions:
            if score is None or not math.isfinite(score):
                continue
            for layer in layers_named_by_action(action, layer_names):
                scores_of_layer.setdefault(layer, []).append(float(score))
        self.rank_of_layer = ranks_of_groups(
            {layer: statistics.fmean(scores) for layer, scores in scores_of_layer.items()})

    def rank_for_action_type(self, action: object) -> float:
        return self.rank_of_action_type.get(action_type(action), RANK_WITHOUT_HISTORY)

    def rank_for_layers(self, action: object, layer_names) -> float:
        """The mean rank of the layers the action names that the previous search measured."""
        known_ranks = [self.rank_of_layer[layer] for layer in layers_named_by_action(action, layer_names)
                       if layer in self.rank_of_layer]
        return statistics.fmean(known_ranks) if known_ranks else RANK_WITHOUT_HISTORY


class Candidate:
    """One place in the search tree: the root, or one action applied below its parent.

    It holds no model. The search builds a candidate's model from the root model when it scores or
    opens the candidate, and drops it afterwards. An object is made only for an action that is
    scored; the other actions of a candidate stay plain actions in `actions_not_scored`.
    """

    def __init__(self, parent: Candidate | None, action: object | None, prescore: float | None = None) -> None:
        self.parent = parent
        self.action = action
        self.depth = 0 if parent is None else parent.depth + 1
        self.prescore = prescore
        self.score: float | None = None  # its own score, changed later by its children
        self.own_score: float | None = None  # the measured score, never changed
        self.visits = 0
        self.is_closed = False
        self.scored_candidates: list[Candidate] = []
        self.actions_not_scored: list | None = None  # None until the candidate is opened
        self.prescores_not_scored: np.ndarray | None = None
        self.parameter_count: int | None = None
        self.metrics_for_board: dict[str, Any] | None = None

    def is_opened(self) -> bool:
        return self.actions_not_scored is not None

    def actions_from_root(self) -> list:
        """The actions on the way from the root to this candidate, the first one first."""
        actions = []
        candidate = self
        while candidate.parent is not None:
            actions.append(candidate.action)
            candidate = candidate.parent
        return actions[::-1]

    def scored_candidates_that_are_not_closed(self) -> list[Candidate]:
        return [candidate for candidate in self.scored_candidates if not candidate.is_closed]

    def mean_score_of_scored_candidates(self) -> float:
        return statistics.fmean(candidate.score for candidate in self.scored_candidates)

    def has_nothing_left_to_choose(self) -> bool:
        return not self.actions_not_scored and not self.scored_candidates_that_are_not_closed()


def _setting_or_default(value, default):
    return default if value is None else value


class BoltzmannTreeSearchAlgorithm:
    """The search of one training run. It keeps the scores of the previous search.

    Every setting is a keyword; None takes the value from `growingnn/core/config.py` (`BTS_*`) at the
    moment the object is made.
    """

    def __init__(
        self,
        *,
        max_rollouts: int | None = None,
        rollouts_per_root_action: float | None = None,
        temperature: float | None = None,
        child_score_weight: float | None = None,
        bad_child_limit: float | None = None,
        visit_patience: int | None = None,
        visit_decay: float | None = None,
        explore_weight: float | None = None,
        level_influence: float | None = None,
        prescore_action_type: float | None = None,
        prescore_layer: float | None = None,
        prescore_random: float | None = None,
        prescore_parameters: float | None = None,
    ) -> None:
        defaults = project_config
        self.max_rollouts = int(_setting_or_default(max_rollouts, defaults.BTS_MAX_ROLLOUTS))
        self.rollouts_per_root_action = float(
            _setting_or_default(rollouts_per_root_action, defaults.BTS_ROLLOUTS_PER_ROOT_ACTION))
        self.temperature = float(_setting_or_default(temperature, defaults.BTS_TEMPERATURE))
        self.child_score_weight = float(_setting_or_default(child_score_weight, defaults.BTS_CHILD_SCORE_WEIGHT))
        self.bad_child_limit = float(_setting_or_default(bad_child_limit, defaults.BTS_BAD_CHILD_LIMIT))
        self.visit_patience = int(_setting_or_default(visit_patience, defaults.BTS_VISIT_PATIENCE))
        self.visit_decay = float(_setting_or_default(visit_decay, defaults.BTS_VISIT_DECAY))
        self.explore_weight = float(_setting_or_default(explore_weight, defaults.BTS_EXPLORE_WEIGHT))
        self.level_influence = float(_setting_or_default(level_influence, defaults.BTS_LEVEL_INFLUENCE))
        self.prescore_action_type = float(
            _setting_or_default(prescore_action_type, defaults.BTS_PRESCORE_ACTION_TYPE))
        self.prescore_layer = float(_setting_or_default(prescore_layer, defaults.BTS_PRESCORE_LAYER))
        self.prescore_random = float(_setting_or_default(prescore_random, defaults.BTS_PRESCORE_RANDOM))
        self.prescore_parameters = float(
            _setting_or_default(prescore_parameters, defaults.BTS_PRESCORE_PARAMETERS))
        self._raise_if_a_setting_is_not_allowed()

        self.previous_search_scores = PreviousSearchScores()
        # Set for the time of one search (see get_action).
        self._root_model: TracedModel | None = None
        self._running_config: RunningConfig | None = None
        self._search_seed: int | None = None
        self._warned_that_parameter_part_is_left_out = False

    def _raise_if_a_setting_is_not_allowed(self) -> None:
        if self.max_rollouts < 1:
            raise ValueError("max_rollouts must be at least 1: a search has to score at least one candidate.")
        if self.rollouts_per_root_action <= 0:
            raise ValueError("rollouts_per_root_action must be above 0.")
        if self.temperature <= 0:
            raise ValueError("temperature must be above 0: the score differences are divided by it.")
        if not 0 <= self.child_score_weight <= 1:
            raise ValueError("child_score_weight must be between 0 (the children of an action are ignored) "
                             "and 1 (every child counts as much as the action's own score).")
        if not 0 <= self.bad_child_limit < math.inf:
            raise ValueError("bad_child_limit must be 0 (bad children never lower an action) or a higher number.")
        if self.visit_patience < 0:
            raise ValueError("visit_patience must be 0 or more: it is a number of visits.")
        if not 0 < self.visit_decay <= 1:
            raise ValueError("visit_decay must be above 0 and at most 1: every visit past visit_patience "
                             "multiplies a candidate's chance by it.")
        if self.explore_weight <= 0:
            raise ValueError("explore_weight must be above 0, or the search would never try a second candidate.")
        if self.level_influence < 0:
            raise ValueError("level_influence must be 0 (the score level is ignored) or more.")
        prescore_weights = {
            "prescore_action_type": self.prescore_action_type,
            "prescore_layer": self.prescore_layer,
            "prescore_random": self.prescore_random,
            "prescore_parameters": self.prescore_parameters,
        }
        for name, weight in prescore_weights.items():
            if weight < 0:
                raise ValueError(f"{name} must be 0 (this part is not used) or more.")

    def get_action(self, traced: TracedModel, running_config: RunningConfig) -> tuple[object | None, int, int]:
        """Search from *traced* and return (chosen action, deepest scored candidate, rollouts)."""
        if getattr(running_config, "simulation_action_filter", None) is not None:
            raise ValueError("The Boltzmann tree search cannot use an action filter: it chooses itself which "
                             "actions it scores. Remove the filter, or use the Monte Carlo search with it.")
        self._root_model = traced
        self._running_config = running_config
        self._search_seed = random.randrange(2**32)
        self._warned_that_parameter_part_is_left_out = False
        board = running_config.experiment_board
        parameters_before = traced.param_count() if board is not None else None
        started = time.time()
        try:
            root = Candidate(None, None)
            self._open(root)
            if not root.actions_not_scored:
                logger.warning("No actions generated for model")
                return None, 0, 0

            rollouts_allowed = self._number_of_rollouts(len(root.actions_not_scored))
            rollouts = 0
            max_depth = 0
            while rollouts < rollouts_allowed:
                newly_scored = self._run_one_rollout(root)
                if newly_scored is None:  # the root is closed: nothing is left to score
                    break
                rollouts += 1
                max_depth = max(max_depth, newly_scored.depth)

            best_root_action = max(root.scored_candidates, key=lambda candidate: candidate.score, default=None)
            if best_root_action is None:
                logger.warning("No best action found for the Boltzmann tree search")
            self.previous_search_scores.remember(
                [(candidate.action, candidate.score) for candidate in root.scored_candidates], traced.layers())
            if board is not None:
                root.visits = rollouts  # every rollout went through the root
                self._report_to_board(root, best_root_action, max_depth, rollouts, time.time() - started,
                                      parameters_before)
            return (best_root_action.action if best_root_action is not None else None), max_depth, rollouts
        finally:
            self._root_model = None
            self._running_config = None
            clear_reshepers_cache()

    def _number_of_rollouts(self, number_of_root_actions: int) -> int:
        return max(1, min(self.max_rollouts, math.ceil(self.rollouts_per_root_action * number_of_root_actions)))

    def _run_one_rollout(self, root: Candidate) -> Candidate | None:
        """Go down from the root until a new candidate is scored, and return it; None when the root is closed.

        A rollout that meets a candidate with nothing left to choose closes it and starts again from
        the root, so every rollout that returns a candidate has trained exactly one.
        """
        while not root.is_closed:
            node = root
            candidates_above: list[Candidate] = []
            while True:
                chosen = self._select_candidate(node)
                if chosen is None:
                    self._close(node)
                    break
                if chosen.score is None:
                    self._score_candidate(chosen)
                    self._update_scores_above(candidates_above)
                    return chosen
                candidates_above.append(chosen)
                node = chosen
        return None

    def _select_candidate(self, node: Candidate) -> Candidate | None:
        """Choose one candidate of *node*: a new one by prescore, or a scored one by score and visits.

        Scored candidates compete by `exp((score - mean score) / temperature) * visit_penalty`; all
        candidates that are not scored count together `weight_of_new_candidates`, shared among them
        by the softmax of their prescores. The choice is made in two steps (new or scored, then
        which one), which gives the same probabilities and touches the long list of actions that are
        not scored only when a new candidate is really drawn. None: nothing is left to choose.
        """
        if not node.is_opened():
            self._open(node)
        scored = node.scored_candidates_that_are_not_closed()
        if not scored:
            return self._new_candidate_drawn_by_prescore(node) if node.actions_not_scored else None
        mean_score = node.mean_score_of_scored_candidates()
        log_strengths = [
            log_strength_of_scored_candidate(candidate.score, mean_score, candidate.visits, self.temperature,
                                             self.visit_patience, self.visit_decay)
            for candidate in scored
        ]
        if node.actions_not_scored:
            weight_of_new = weight_of_new_candidates(mean_score, self.explore_weight, self.level_influence)
            if random.random() < probability_of_a_new_candidate(log_strengths, weight_of_new):
                return self._new_candidate_drawn_by_prescore(node)
        return scored[index_drawn_by_log_weights(log_strengths)]

    def _new_candidate_drawn_by_prescore(self, node: Candidate) -> Candidate:
        """Take one action out of the actions of *node* that are not scored, by the softmax of their prescores."""
        position = index_drawn_by_softmax(node.prescores_not_scored, self.temperature)
        candidate = Candidate(node, node.actions_not_scored[position], float(node.prescores_not_scored[position]))
        # Remove the drawn action by moving the last one into its place.
        node.actions_not_scored[position] = node.actions_not_scored[-1]
        node.actions_not_scored.pop()
        node.prescores_not_scored[position] = node.prescores_not_scored[-1]
        node.prescores_not_scored = node.prescores_not_scored[:-1]
        return candidate

    def _open(self, node: Candidate) -> None:
        """List the actions *node* allows and give each its prescore."""
        model = self._root_model if node.parent is None else self._build_model(node)
        actions = list(generate_all_actions(model, self._running_config))
        node.actions_not_scored = actions
        node.prescores_not_scored = self._prescores_of_actions(actions, model)

    def _prescores_of_actions(self, actions: list, model: TracedModel) -> np.ndarray:
        """What the previous search says about each action: a weighted sum of the rank of its type, the
        rank of its layers, a random number, and (subtracted) the share of parameters it adds."""
        previous = self.previous_search_scores
        # Without a remembered search every rank is the middle one, and the list is not walked for it.
        ranks_of_types = np.full(len(actions), RANK_WITHOUT_HISTORY)
        if self.prescore_action_type > 0 and previous.rank_of_action_type:
            ranks_of_types = np.array([previous.rank_for_action_type(action) for action in actions])
        ranks_of_layers = np.full(len(actions), RANK_WITHOUT_HISTORY)
        if self.prescore_layer > 0 and previous.rank_of_layer:
            layer_names = model.layers()
            ranks_of_layers = np.array([previous.rank_for_layers(action, layer_names) for action in actions])
        random_numbers = np.zeros(len(actions))
        if self.prescore_random > 0:
            random_numbers = np.array([random.random() for _ in actions])
        weight_of_parameter_part = self.prescore_parameters * max(0.0, self._weight_of_parameter_count_in_score())
        shares_of_added_parameters = np.array(
            self._shares_of_added_parameters(actions, model, weight_of_parameter_part), dtype=np.float64)
        return (self.prescore_action_type * ranks_of_types
                + self.prescore_layer * ranks_of_layers
                + self.prescore_random * random_numbers
                - weight_of_parameter_part * shares_of_added_parameters)

    def _weight_of_parameter_count_in_score(self) -> float:
        weights = getattr(self._running_config.simulation_score, "weights", None) or {}
        return float(weights.get("weight_countW", 0.0))

    def _shares_of_added_parameters(self, actions: list, model: TracedModel,
                                    weight_of_parameter_part: float) -> list[float]:
        """For each action, parameters after / parameters before - 1, cut to the range 0 to 1.

        Every action has to be applied to a copy of the model for it. So it is computed only when the
        parameter part counts, and only for a list of at most BTS_PARAMETER_PRESCORE_MAX_CANDIDATES
        actions; otherwise every share is 0.
        """
        if weight_of_parameter_part <= 0.0:
            return [0.0] * len(actions)
        if len(actions) > project_config.BTS_PARAMETER_PRESCORE_MAX_CANDIDATES:
            if not self._warned_that_parameter_part_is_left_out:
                logger.warning(
                    "Boltzmann tree search: the parameter part of the prescore is left out for lists of more "
                    "than %s actions (this one has %s).",
                    project_config.BTS_PARAMETER_PRESCORE_MAX_CANDIDATES, len(actions))
                self._warned_that_parameter_part_is_left_out = True
            return [0.0] * len(actions)
        parameters_before = model.param_count()
        if parameters_before <= 0:
            return [0.0] * len(actions)
        shares = []
        for action in actions:
            changed = copy.deepcopy(model)
            copy.deepcopy(action).execute(changed)  # a copy, so the action keeps its own new layer untouched
            shares.append(min(1.0, max(0.0, changed.param_count() / parameters_before - 1.0)))
        return shares

    def _build_model(self, candidate: Candidate) -> TracedModel:
        """A copy of the root model with the candidate's actions applied.

        The search's seed is set first, so the new weights of an action are the same every time its
        model is built: when the candidate is scored, when it is opened, and in each of its children.

        An action holds the new layer itself and puts that very object into the model. So a copy of
        the action is applied: models built at different times never share a layer, and the action
        stays as it was listed, also the one the search returns.
        """
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            torch.manual_seed(self._search_seed)
            model = copy.deepcopy(self._root_model)
            for action in candidate.actions_from_root():
                copy.deepcopy(action).execute(model)
        return model

    def _score_candidate(self, candidate: Candidate) -> None:
        """Train and score the candidate once, the same way for a root action and for a child: its
        actions on a copy of the root model, then one scoring training. Nothing trained is kept.

        Every scoring of one search sets the same training seed, so score differences come from the
        architectures and not from the random training draw.
        """
        model = self._build_model(candidate)
        running_config = self._running_config
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            torch.manual_seed(self._search_seed)
            score = float(running_config.simulation_score.score(model.gm, running_config))
        if not math.isfinite(score):  # a training that failed is the worst
            score = 0.0
        candidate.score = score
        candidate.own_score = score
        candidate.visits = 1
        candidate.parameter_count = model.param_count()
        board = running_config.experiment_board
        if board is not None:
            candidate.metrics_for_board = dict(board.simulation_metrics)
        candidate.parent.scored_candidates.append(candidate)

    def _update_scores_above(self, candidates_above: list[Candidate]) -> None:
        """Add one visit to every candidate above a new one, and let the new score count.

        The scores of the whole tree are calculated again, because a new child can also change what a
        normal child of this search is.
        """
        if not candidates_above:  # the new candidate is a root action: no score above it can change
            return
        for candidate in candidates_above:
            candidate.visits += 1
        root = candidates_above[0].parent
        normal_difference, largest_bad_surprise = self._normal_difference_and_largest_bad_surprise(root)
        for root_action in root.scored_candidates:
            self._calculate_score_from_children(root_action, normal_difference, largest_bad_surprise)

    def _normal_difference_and_largest_bad_surprise(self, root: Candidate) -> tuple[float, float]:
        """What a child of this search normally scores above its parent (mostly a little below 0), and how
        far under that one child counts at most: `bad_child_limit` times the typical distance from it."""
        differences = []
        candidates_to_visit = list(root.scored_candidates)
        while candidates_to_visit:
            candidate = candidates_to_visit.pop()
            candidates_to_visit.extend(candidate.scored_candidates)
            differences.extend(child.own_score - candidate.own_score for child in candidate.scored_candidates)
        differences = [difference for difference in differences if math.isfinite(difference)]
        normal_difference = statistics.median(differences) if differences else 0.0
        if len(differences) < 3:  # too few children to say what is typical: bad ones do not count yet
            return normal_difference, 0.0
        typical_distance = statistics.median(abs(difference - normal_difference) for difference in differences)
        return normal_difference, self.bad_child_limit * typical_distance

    def _calculate_score_from_children(self, candidate: Candidate, normal_difference: float,
                                       largest_bad_surprise: float) -> None:
        """The candidate's own score, changed by how much better or worse than a normal child its children are.

        The own score counts 1 and every child `child_score_weight`. A good child counts fully, a bad one
        at most `largest_bad_surprise`. The children are calculated first, so a score goes up the tree from
        parent to parent.
        """
        summed_surprise = 0.0
        for child in candidate.scored_candidates:
            self._calculate_score_from_children(child, normal_difference, largest_bad_surprise)
            surprise = child.score - candidate.own_score - normal_difference
            summed_surprise += max(-largest_bad_surprise, surprise)
        weight = self.child_score_weight
        candidate.score = candidate.own_score + (
            weight * summed_surprise / (1.0 + weight * len(candidate.scored_candidates)))

    def _close(self, node: Candidate) -> None:
        """Mark *node* as closed, and every candidate above it that has nothing left to choose either."""
        while node is not None:
            node.is_closed = True
            parent = node.parent
            if parent is None or not parent.has_nothing_left_to_choose():
                return
            node = parent

    def _report_to_board(self, root: Candidate, best_root_action: Candidate | None, max_depth: int,
                         rollouts: int, duration_sec: float, parameters_before: int) -> None:
        running_config = self._running_config
        board = running_config.experiment_board
        board.on_simulation_finished(
            board.current_generation,
            action=best_root_action.action if best_root_action is not None else None,
            max_depth=max_depth,
            rollouts=rollouts,
            duration_sec=duration_sec,
            param_count_before=parameters_before,
            candidates=board.boltzmann_candidates_from_root(root, running_config, chosen=best_root_action),
            search_tree=board.boltzmann_search_tree_from_root(root, chosen=best_root_action, max_depth=max_depth),
        )
