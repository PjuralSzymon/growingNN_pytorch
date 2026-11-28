"""Group ban: drop the action groups that scored worst in the previous simulation."""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from typing import Any

from growingnn.simulation.sim_action_filters.base import SimActionFilter, action_group

_AGGREGATES: dict[str, Callable[[list[float]], float]] = {
    "mean": statistics.fmean,
    "max": max,
}


class GroupBanFilter(SimActionFilter):
    """Bans the worst-scoring action groups of the last search from the next search.

    After a search, the root actions are grouped by action type and each group gets one score
    (the mean, or the max, of its actions' search values). The worst floor(ban_fraction * n)
    of the n scored groups are banned for the next search only. Groups without a score in the
    last search (banned then, or not generated) are never banned, so a banned group returns
    one search later and every group keeps getting chances while the strongest stay in.
    """

    def __init__(self, ban_fraction: float = 0.5, aggregate: str = "mean") -> None:
        if not 0.0 <= ban_fraction < 1.0:
            raise ValueError("ban_fraction must be in [0, 1)")
        if aggregate not in _AGGREGATES:
            raise ValueError(f"aggregate must be one of {sorted(_AGGREGATES)}")
        self.ban_fraction = ban_fraction
        self.aggregate = aggregate
        self.banned: set[str] = set()            # applied by the next call to filter
        self.banned_last_search: set[str] = set()  # what the last call to filter applied
        self.group_scores: dict[str, float] = {}
        self.actions_before: int | None = None
        self.actions_after: int | None = None

    def filter(self, actions: list, config: Any) -> list:
        kept = [action for action in actions if action_group(action) not in self.banned]
        if not kept:  # never leave the search with nothing to try
            kept = list(actions)
        self.banned_last_search = set(self.banned)
        self.actions_before, self.actions_after = len(actions), len(kept)
        return kept

    def observe(self, root_scores: list[tuple[object, float]], config: Any) -> None:
        values: dict[str, list[float]] = {}
        for action, score in root_scores:
            if score is not None and math.isfinite(score):
                values.setdefault(action_group(action), []).append(float(score))
        aggregate = _AGGREGATES[self.aggregate]
        self.group_scores = {group: aggregate(scores) for group, scores in values.items()}
        worst_first = sorted(self.group_scores, key=self.group_scores.get)
        self.banned = set(worst_first[: math.floor(self.ban_fraction * len(worst_first))])

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "banFraction": self.ban_fraction,
            "aggregate": self.aggregate,
            "actionsBefore": self.actions_before,
            "actionsAfter": self.actions_after,
            "groupScores": dict(self.group_scores),
            "bannedThisSearch": sorted(self.banned_last_search),
            "bannedForNextSearch": sorted(self.banned),
        }
