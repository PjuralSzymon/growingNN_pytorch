"""Boltzmann search: measures a part of the possible actions, the good ones several times, and returns the best.

The possible actions are listed once, at the start of a search. Then one rollout after another draws an action at
random and measures it: the action is applied to a copy of the model, which is trained shortly and scored.

- An action that was measured before is drawn more often the better its mean score is. The same action gets another
  score with another training seed, so one high score can be luck, and the mean of several says more.
- After `visit_patience` measurements every further one multiplies the chance of an action by `visit_decay`. So the
  search moves on to other actions, but there is no limit: an action that is good enough is measured again.
- All actions without a measurement count together like `explore_weight` measured actions of average score. Among them,
  those with a higher prescore are drawn more often: the action types and layers that did well in the previous search.

It is the Boltzmann tree search without the tree. That search also tries further actions after an action; on real
networks their scores did not help to choose the next action (Experiment 029).
"""

from __future__ import annotations

import copy
import math
import random
import statistics
import time

import numpy as np
import torch

from growingnn.actions.registry import generate_all_actions
from growingnn.core.config import RunningConfig
from growingnn.core.logger import logger
from growingnn.core.traced_model import TracedModel
from growingnn.simulation.simulation_algorithms.boltzmann_tree_search_alg import (
    PreviousSearchScores,
    index_drawn_by_log_weights,
    log_strength_of_scored_candidate,
)
from growingnn.utils.quaziIdentity import clear_reshepers_cache


class Candidate:
    """One possible action and its measurements."""

    def __init__(self, action: object, prescore: float) -> None:
        self.action = action
        self.prescore = prescore
        self.scores: list[float] = []  # one per measurement
        self.parameter_count: int | None = None
        self.metrics_for_board: dict = {}  # of the last measurement

    @property
    def mean_score(self) -> float:
        return statistics.fmean(self.scores)


class BoltzmannSearchAlgorithm:
    """The search of one training run. It remembers the scores of the previous search."""

    def __init__(self, *, max_rollouts: int, rollouts_per_action: float, visit_patience: int, visit_decay: float,
                 temperature: float, explore_weight: float, prescore_weight: float) -> None:
        if max_rollouts < 1:
            raise ValueError("max_rollouts must be at least 1.")
        if visit_patience < 0:
            raise ValueError("visit_patience must be 0 or more: it is a number of measurements.")
        if not 0 < visit_decay <= 1:
            raise ValueError("visit_decay must be above 0 and at most 1: every measurement past visit_patience "
                             "multiplies an action's chance by it.")
        if min(rollouts_per_action, temperature, explore_weight) <= 0:
            raise ValueError("rollouts_per_action, temperature and explore_weight must be above 0.")
        if prescore_weight < 0:
            raise ValueError("prescore_weight must be 0 (the previous search is ignored) or more.")
        self.max_rollouts = max_rollouts
        self.rollouts_per_action = rollouts_per_action
        self.visit_patience = visit_patience
        self.visit_decay = visit_decay
        self.temperature = temperature
        self.explore_weight = explore_weight
        self.prescore_weight = prescore_weight
        self.previous_search_scores = PreviousSearchScores()

    def get_action(self, traced: TracedModel, running_config: RunningConfig) -> tuple[object | None, int, int]:
        """Search from *traced* and return (chosen action, depth of the search, rollouts)."""
        if getattr(running_config, "simulation_action_filter", None) is not None:
            raise ValueError("The Boltzmann search cannot use an action filter: it chooses itself which actions it "
                             "measures. Remove the filter, or use the Monte Carlo search with it.")
        started = time.time()
        candidates = self._list_candidates(traced, running_config)
        if not candidates:
            logger.warning("No actions generated for model")
            return None, 0, 0

        first_seed = random.randrange(2**32)
        rollouts_allowed = min(self.max_rollouts, math.ceil(self.rollouts_per_action * len(candidates)))
        rollouts = 0
        while rollouts < rollouts_allowed:
            candidate = self._draw_candidate(candidates)
            self._measure(candidate, traced, running_config, seed=first_seed + len(candidate.scores))
            rollouts += 1

        measured = [candidate for candidate in candidates if candidate.scores]
        best = self._best_candidate(measured)
        self.previous_search_scores.remember(
            [(candidate.action, candidate.mean_score) for candidate in measured], traced.layers())
        clear_reshepers_cache()
        if running_config.experiment_board is not None:
            self._report_to_board(measured, best, rollouts, time.time() - started, traced, running_config)
        return best.action, 1, rollouts

    def _list_candidates(self, traced: TracedModel, running_config: RunningConfig) -> list[Candidate]:
        """Every possible action, with a prescore from how its type and its layers ranked in the previous search."""
        layers, previous = traced.layers(), self.previous_search_scores
        candidates = []
        for action in generate_all_actions(traced, running_config):
            ranks = previous.rank_for_action_type(action) + previous.rank_for_layers(action, layers)
            candidates.append(Candidate(action, self.prescore_weight * ranks))
        return candidates

    def _draw_candidate(self, candidates: list[Candidate]) -> Candidate:
        """Draw the candidate to measure next.

        The weights are exp((mean score - average of all mean scores) / temperature) for a measured candidate, times
        `visit_decay` for every measurement past `visit_patience`, and `explore_weight` * softmax(prescore /
        temperature) for a new one. Their logarithms are used, so a small temperature cannot overflow.
        """
        new = [candidate for candidate in candidates if not candidate.scores]
        measured = [candidate for candidate in candidates if candidate.scores]
        log_weights: list[float] = []
        if measured:
            average = statistics.fmean(candidate.mean_score for candidate in measured)
            log_weights += [log_strength_of_scored_candidate(
                candidate.mean_score, average, len(candidate.scores), self.temperature, self.visit_patience,
                self.visit_decay) for candidate in measured]
        if new:
            prescores = np.array([candidate.prescore for candidate in new]) / self.temperature
            log_weights += list(math.log(self.explore_weight) + prescores - np.logaddexp.reduce(prescores))
        return (measured + new)[index_drawn_by_log_weights(log_weights)]

    def _measure(self, candidate: Candidate, traced: TracedModel, running_config: RunningConfig, seed: int) -> None:
        """Apply the action to a copy of the model, train it shortly and add its score. Nothing trained is kept.

        The first measurement of every action has the same seed, the second one the next seed, and so on, so actions
        are compared on the same random draws. An action holds its new layer itself, so a copy of it is applied and
        the one the search returns stays unused.
        """
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            torch.manual_seed(seed)
            model = copy.deepcopy(traced)
            copy.deepcopy(candidate.action).execute(model)
            torch.manual_seed(seed)  # again, because the new weights of some actions use more random numbers
            score = float(running_config.simulation_score.score(model.gm, running_config))
        candidate.scores.append(score if math.isfinite(score) else 0.0)  # a training that failed is the worst
        candidate.parameter_count = model.param_count()
        if running_config.experiment_board is not None:
            candidate.metrics_for_board = dict(running_config.experiment_board.simulation_metrics)

    @staticmethod
    def _best_candidate(measured: list[Candidate]) -> Candidate:
        """The candidate with the highest mean score. One that was measured once may just have been lucky, so it can
        win only when no candidate was measured again."""
        measured_again = [candidate for candidate in measured if len(candidate.scores) > 1]
        return max(measured_again or measured, key=lambda candidate: candidate.mean_score)

    @staticmethod
    def _report_to_board(measured: list[Candidate], best: Candidate, rollouts: int, seconds: float,
                         traced: TracedModel, running_config: RunningConfig) -> None:
        board = running_config.experiment_board
        rows = []
        best_first = sorted(measured, key=lambda candidate: candidate.mean_score, reverse=True)
        for index, candidate in enumerate(best_first):
            row = board.format_candidate_row(
                {"action": str(candidate.action), "score": candidate.mean_score, "visits": len(candidate.scores),
                 "paramCount": candidate.parameter_count, "simulationMetrics": candidate.metrics_for_board},
                running_config, generation=board.current_generation, index=index, chosen=candidate is best)
            rows.append({**row, "compositeScore": candidate.mean_score, "measuredScores": candidate.scores,
                         "prescore": candidate.prescore})
        board.on_simulation_finished(
            board.current_generation, action=best.action, max_depth=1, rollouts=rollouts, duration_sec=seconds,
            param_count_before=traced.param_count(), candidates=rows)
