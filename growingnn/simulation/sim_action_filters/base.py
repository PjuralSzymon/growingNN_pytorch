"""Base interface for filters that shrink the root action list before a simulation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from itertools import takewhile
from typing import Any


def action_type(action: object) -> str:
    """An action's type: its class name, e.g. 'WidenConv'."""
    return type(action).__name__


def action_group(action: object) -> str:
    """Group key of an action: its type and the place it acts on, e.g. 'WidenConv conv1'.

    The place is the action's leading name parameters (the layers it works on). The variants of one
    change at one place (two widths, with and without batch norm) share a group, so a low group score
    means: the network does not need this change at this place now.
    """
    place = takewhile(lambda p: isinstance(p, str), getattr(action, "params", ()))
    return " ".join([type(action).__name__, *place])


class SimActionFilter(ABC):
    """Decides which root actions a simulation may search, and learns from each finished search.

    One filter object lives for a whole training run (RunningConfig.sim_action_filter), so it can
    carry state from one simulation to the next. The trainer passes it to the search algorithm,
    which calls `filter` on the root actions before searching and `observe` with the root
    results when it ends.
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


class NoActionFilter(SimActionFilter):
    """Keeps every action; behaves as if no filter were set."""

    def filter(self, actions: list, config: Any) -> list:
        return list(actions)

    def observe(self, root_scores: list[tuple[object, float]], config: Any) -> None:
        pass
