"""Boltzmann search: measures a part of the possible actions, the good ones several times, and returns the best.

The possible actions are listed once, at the start of a search. Then one rollout after another draws an action at
random and measures it: the action is applied to a copy of the model, which is trained shortly and scored.

- An action that was measured before is drawn more often the better its mean score is. The same action gets another
  score with another training seed, so one high score can be luck, and the mean of several says more.
- After `visit_patience` measurements every further one multiplies the chance of an action by `visit_decay`. So the
  search moves on to other actions, but there is no limit: an action that is good enough is measured again.
- All actions without a measurement count together like `explore_weight` measured actions of average score. Among them,
  those with a higher prescore are drawn more often: the action types and layers that did well in the previous search.
- The trainings can get longer during a search (several `scoring_epochs`): its rollouts are split into equal parts, and
  each part trains longer than the one before. A longer training gives a higher score, so all scores are brought to one
  scale before they are compared (`scores_on_one_scale`).

The other searches of this folder are modules with a ``get_action`` function. This one remembers the previous search,
so it is a class: ``RunningConfig.simulation_alg`` holds one object of it for the whole run, and its ``get_action`` has
the same arguments and result as theirs.

How the search came to be, and how it did on CIFAR-10: report 023 (Boltzmann search).
"""

from __future__ import annotations

import copy
import math
import random
import statistics
import time
from itertools import takewhile

import numpy as np
import torch

from growingnn.actions.registry import generate_all_actions
from growingnn.core.config import RunningConfig
from growingnn.core.logger import logger
from growingnn.core.traced_model import TracedModel
from growingnn.utils.quaziIdentity import clear_reshepers_cache

# The middle of the ranks: what an action type or a layer gets when the previous search did not measure it.
RANK_WITHOUT_HISTORY = 0.5
# How the final choice makes one number of an action's scores.
FINAL_CHOICES = {"mean": statistics.fmean, "maximum": max}


def log_strength_of_measured_action(mean_score: float, mean_of_all_actions: float, measurements: int,
                                    temperature: float, visit_patience: int, visit_decay: float) -> float:
    """Logarithm of what a measured action counts in the draw: its mean score above the mean of all measured actions,
    lowered by its measurements.

    The action counts fully while it has `visit_patience` measurements or fewer; every further one multiplies what it
    counts by `visit_decay`. The logarithm is used so that many measurements or a very small temperature cannot
    overflow or round to zero.
    """
    measurements_past_the_patience = max(0, measurements - visit_patience)
    return (mean_score - mean_of_all_actions) / temperature + measurements_past_the_patience * math.log(visit_decay)


def index_drawn_by_log_weights(log_weights) -> int:
    """Draw one position; position i has the probability exp(log_weights[i]) / sum of exp(log_weights)."""
    values = np.asarray(log_weights, dtype=np.float64)
    cumulative_weights = np.cumsum(np.exp(values - values.max()))
    drawn = random.random() * cumulative_weights[-1]
    return min(int(np.searchsorted(cumulative_weights, drawn, side="right")), len(values) - 1)


def action_type(action: object) -> str:
    """An action's type: its class name, for example 'WidenConv'."""
    return type(action).__name__


def layers_named_by_action(action: object, layer_names) -> list[str]:
    """The layers an action works on: its leading text parameters that are layers of the model.

    Some actions also carry a word for the kind of change they make there; it is not a layer and is left out.
    """
    leading_text_parameters = takewhile(lambda parameter: isinstance(parameter, str), getattr(action, "params", ()))
    return [parameter for parameter in leading_text_parameters if parameter in layer_names]


def ranks_of_groups(mean_score_of_group: dict[str, float]) -> dict[str, float]:
    """Rank every group by its mean score: the worst is near 0, the best near 1, a single group gets 0.5.

    Ranks are used because the raw scores of two groups lie very close together, and one failed action must not
    squeeze the others together.
    """
    worst_first = sorted(mean_score_of_group, key=lambda group: (mean_score_of_group[group], group))
    return {group: (position + 0.5) / len(worst_first) for position, group in enumerate(worst_first)}


class PreviousSearchScores:
    """How the action types and the layers ranked in the previous search; only that one search is kept."""

    def __init__(self) -> None:
        self.rank_of_action_type: dict[str, float] = {}
        self.rank_of_layer: dict[str, float] = {}

    def remember(self, measured_actions: list[tuple[object, float]], layer_names) -> None:
        """Replace the ranks with those of the search that just ended: (action, its mean score)."""
        scores_of_type: dict[str, list[float]] = {}
        scores_of_layer: dict[str, list[float]] = {}
        for action, score in measured_actions:
            if score is None or not math.isfinite(score):
                continue
            scores_of_type.setdefault(action_type(action), []).append(float(score))
            for layer in layers_named_by_action(action, layer_names):
                scores_of_layer.setdefault(layer, []).append(float(score))
        self.rank_of_action_type = ranks_of_groups(
            {group: statistics.fmean(scores) for group, scores in scores_of_type.items()})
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
    """One possible action and its measurements."""

    def __init__(self, action: object, prescore: float) -> None:
        self.action = action
        self.prescore = prescore
        self.scores: list[float] = []  # one per measurement
        self.scoring_epochs: list[int] = []  # how long each of them trained
        self.parameter_count: int | None = None
        self.metrics_for_board: dict = {}  # of the last measurement


def typical_score_by_scoring_epochs(measured: list[Candidate]) -> dict[int, float]:
    """The score of an average action, for every number of scoring epochs that was used so far.

    The plain mean of all scores with that many epochs would not do: the longer trainings come later in a search, when
    mostly good actions are measured. So every score is split into the typical score of its epochs and how much better
    than average its action is, and both are fitted to all scores together (least squares). Every action counts as if
    it had one more measurement, an average one, so that a single lucky score does not move the typical score much.
    """
    epochs_used = sorted({epochs for candidate in measured for epochs in candidate.scoring_epochs})
    measurements = [(number, epochs_used.index(epochs), score) for number, candidate in enumerate(measured)
                    for epochs, score in zip(candidate.scoring_epochs, candidate.scores)]
    equations = np.zeros((len(measurements) + len(measured), len(epochs_used) + len(measured)))
    results = np.zeros(len(equations))
    for row, (number, epochs_column, score) in enumerate(measurements):
        equations[row, epochs_column] = equations[row, len(epochs_used) + number] = 1.0
        results[row] = score
    equations[len(measurements):, len(epochs_used):] = np.eye(len(measured))  # the additional average measurements
    fitted = np.linalg.lstsq(equations, results, rcond=None)[0]
    return dict(zip(epochs_used, fitted.tolist()))


def scores_on_one_scale(measured: list[Candidate]) -> dict[Candidate, list[float]]:
    """Every candidate's scores, as if all measurements had trained for the most epochs used so far."""
    if len({epochs for candidate in measured for epochs in candidate.scoring_epochs}) == 1:
        return {candidate: candidate.scores for candidate in measured}
    typical_score = typical_score_by_scoring_epochs(measured)
    typical_of_the_longest = typical_score[max(typical_score)]
    return {candidate: [score + typical_of_the_longest - typical_score[epochs]
                        for score, epochs in zip(candidate.scores, candidate.scoring_epochs)]
            for candidate in measured}


def mean_scores_on_one_scale(measured: list[Candidate]) -> dict[Candidate, float]:
    return {candidate: statistics.fmean(scores) for candidate, scores in scores_on_one_scale(measured).items()}


def config_with_scoring_epochs(running_config: RunningConfig, epochs: int) -> RunningConfig:
    """The same configuration, but a candidate trains for *epochs* before it is scored."""
    config = copy.copy(running_config)
    config.simulation_scheduler = copy.copy(running_config.simulation_scheduler)
    config.simulation_scheduler.simulation_epochs = epochs
    return config


class BoltzmannSearchAlgorithm:
    """The search of one training run. It remembers the scores of the previous search."""

    def __init__(self, *, max_rollouts: int, rollouts_per_action: float, visit_patience: int, visit_decay: float,
                 temperature: float, explore_weight: float, prescore_weight: float,
                 scoring_epochs: tuple[int, ...], final_choice: str) -> None:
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
        if not scoring_epochs or scoring_epochs[0] < 1 or list(scoring_epochs) != sorted(set(scoring_epochs)):
            raise ValueError("scoring_epochs must be 1 or more; several numbers must rise, for example (5, 10, 20).")
        if final_choice not in FINAL_CHOICES:
            raise ValueError(f"final_choice must be one of {', '.join(FINAL_CHOICES)}, not {final_choice!r}.")
        self.max_rollouts = max_rollouts
        self.rollouts_per_action = rollouts_per_action
        self.visit_patience = visit_patience
        self.visit_decay = visit_decay
        self.temperature = temperature
        self.explore_weight = explore_weight
        self.prescore_weight = prescore_weight
        self.scoring_epochs = scoring_epochs
        self.final_choice = final_choice
        self.previous_search_scores = PreviousSearchScores()

    def get_action(self, traced: TracedModel, running_config: RunningConfig) -> tuple[object | None, int, int]:
        """Search from *traced* and return (chosen action, depth of the search, rollouts)."""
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
            epochs = self.scoring_epochs[rollouts * len(self.scoring_epochs) // rollouts_allowed]
            self._measure(candidate, traced, running_config, first_seed + len(candidate.scores), epochs)
            rollouts += 1

        measured = [candidate for candidate in candidates if candidate.scores]
        final_scores = self._scores_of_the_final_choice(measured)
        best = max(final_scores, key=final_scores.get)
        mean_scores = mean_scores_on_one_scale(measured)
        self.previous_search_scores.remember(
            [(candidate.action, mean_score) for candidate, mean_score in mean_scores.items()], traced.layers())
        clear_reshepers_cache()
        if running_config.experiment_board is not None:
            self._report_to_board(mean_scores, final_scores, best, rollouts, time.time() - started, traced,
                                  running_config)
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
            mean_scores = mean_scores_on_one_scale(measured)
            average = statistics.fmean(mean_scores.values())
            log_weights += [log_strength_of_measured_action(
                mean_scores[candidate], average, len(candidate.scores), self.temperature, self.visit_patience,
                self.visit_decay) for candidate in measured]
        if new:
            prescores = np.array([candidate.prescore for candidate in new]) / self.temperature
            log_weights += list(math.log(self.explore_weight) + prescores - np.logaddexp.reduce(prescores))
        return (measured + new)[index_drawn_by_log_weights(log_weights)]

    def _measure(self, candidate: Candidate, traced: TracedModel, running_config: RunningConfig, seed: int,
                 epochs: int) -> None:
        """Apply the action to a copy of the model, train it for *epochs* and add its score. Nothing trained is kept.

        The first measurement of every action has the same seed, the second one the next seed, and so on, so actions
        are compared on the same random draws. An action holds its new layer itself, so a copy of it is applied and
        the one the search returns stays unused.
        """
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            torch.manual_seed(seed)
            model = copy.deepcopy(traced)
            copy.deepcopy(candidate.action).execute(model)
            torch.manual_seed(seed)  # again, because the new weights of some actions use more random numbers
            score = float(running_config.simulation_score.score(
                model.gm, config_with_scoring_epochs(running_config, epochs)))
        candidate.scores.append(score if math.isfinite(score) else 0.0)  # a training that failed is the worst
        candidate.scoring_epochs.append(epochs)
        candidate.parameter_count = model.param_count()
        if running_config.experiment_board is not None:
            candidate.metrics_for_board = dict(running_config.experiment_board.simulation_metrics)

    def _scores_of_the_final_choice(self, measured: list[Candidate]) -> dict[Candidate, float]:
        """The candidates that can win, with the mean or the maximum of their scores (`final_choice`).

        A candidate that was measured once may just have been lucky, so it can win only when no candidate was measured
        again.
        """
        fewest = 2 if any(len(candidate.scores) > 1 for candidate in measured) else 1
        one_score = FINAL_CHOICES[self.final_choice]
        return {candidate: one_score(scores) for candidate, scores in scores_on_one_scale(measured).items()
                if len(scores) >= fewest}

    @staticmethod
    def _report_to_board(mean_scores: dict[Candidate, float], final_scores: dict[Candidate, float], best: Candidate,
                         rollouts: int, seconds: float, traced: TracedModel, running_config: RunningConfig) -> None:
        board = running_config.experiment_board
        rows = []
        for index, candidate in enumerate(sorted(mean_scores, key=mean_scores.get, reverse=True)):
            mean_score = mean_scores[candidate]
            row = board.format_candidate_row(
                {"action": str(candidate.action), "score": mean_score, "visits": len(candidate.scores),
                 "paramCount": candidate.parameter_count, "simulationMetrics": candidate.metrics_for_board},
                running_config, generation=board.current_generation, index=index, chosen=candidate is best)
            rows.append({**row, "compositeScore": mean_score, "measuredScores": candidate.scores,
                         "scoringEpochs": candidate.scoring_epochs, "finalChoiceScore": final_scores.get(candidate),
                         "prescore": candidate.prescore})
        board.on_simulation_finished(
            board.current_generation, action=best.action, max_depth=1, rollouts=rollouts, duration_sec=seconds,
            param_count_before=traced.param_count(), candidates=rows)
