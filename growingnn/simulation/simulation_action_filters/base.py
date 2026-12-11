"""Base interface for filters that shorten the list of root actions before a simulation search.

Words used in this package:

- action type: the class of an action, for example ``WidenConv``;
- place: where in the network an action works (the layers it names), and for some actions the
  kind of change it makes there;
- group: the actions a filter scores, keeps or leaves out together, for example every action of
  one type, or every action of one type at one place.
"""

from __future__ import annotations

import math
import statistics
from abc import ABC, abstractmethod
from collections.abc import Callable
from itertools import takewhile
from typing import Any


def action_type(action: object) -> str:
    """An action's type: its class name, for example 'WidenConv'."""
    return type(action).__name__


def action_type_and_place(action: object) -> str:
    """An action's type and the place it acts on, for example 'WidenConv conv1 channels'.

    The place is the action's leading text parameters (the layers it works on, and for some actions
    the kind of change). The variants of one change at one place (two widths, with and without batch
    norm) get the same text, so a low score for it means: the network does not need this change here now.
    """
    place = takewhile(lambda parameter: isinstance(parameter, str), getattr(action, "params", ()))
    return " ".join([action_type(action), *place])


def mean_score_of_each_group(root_scores: list[tuple[object, float]],
                             group_by: Callable[[object], str]) -> dict[str, float]:
    """The mean search value of each group's actions; actions without a finite value are left out."""
    scores_of_group: dict[str, list[float]] = {}
    for action, score in root_scores:
        if score is not None and math.isfinite(score):
            scores_of_group.setdefault(group_by(action), []).append(float(score))
    return {group: statistics.fmean(scores) for group, scores in scores_of_group.items()}


class SimulationActionFilter(ABC):
    """Decides which root actions a simulation may search, and learns from each finished search.

    One filter object lives for a whole training run (``RunningConfig.simulation_action_filter``), so
    it can carry what it learned from one simulation to the next. Monte Carlo 2 calls `filter` on the
    root actions before searching and `observe` with the root results when the search ends.
    """

    @abstractmethod
    def filter(self, actions: list, config: Any) -> list:
        """Return the subset of *actions* the next search may use, in their original order."""

    @abstractmethod
    def observe(self, root_scores: list[tuple[object, float]], config: Any) -> None:
        """Record a finished search: (root action, its mean search value) for each measured action."""

    def describe(self) -> dict[str, Any]:
        """JSON-ready state of the filter for the experiment board; override to add details."""
        return {"filter": type(self).__name__}
