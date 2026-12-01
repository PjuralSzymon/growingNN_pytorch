"""Group ban: drop the action groups that scored worst in the previous simulations."""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable
from typing import Any

from growingnn.simulation.sim_action_filters.base import SimActionFilter, action_group, action_type

_AGGREGATES: dict[str, Callable[[list[float]], float]] = {
    "mean": statistics.fmean,
    "max": max,
}


class GroupBanFilter(SimActionFilter):
    """Bans the worst-scoring action groups of a search from the next searches.

    After a search, the root actions are grouped (by default by type and place, see `action_group`)
    and each group gets one score: the mean, or the max, of its actions' search values. The groups
    are ranked inside their family (`rank_within`, by default the action type), and the rule below
    is applied to each family on its own: the worst floor(ban_fraction * n) of its n scored groups
    are banned for the next `ban_searches` searches, but only as many as keep at most
    `max_banned_fraction` of the family's current groups banned at once.

    So the filter bans the worst places of an action type, never the type as a whole: every search
    can try every type of action. A type with one place is never cut (of two places, one can be), and
    the cut grows as the network, and with it the list of places, grows. `rank_within=None` ranks all groups together.

    Groups without a score in the last search (banned then, or new) are never banned by it. So a
    banned group always returns after `ban_searches` searches, a new group is always searched, and
    nothing here is random.
    """

    def __init__(self, ban_fraction: float = 0.5, aggregate: str = "mean", ban_searches: int = 3,
                 max_banned_fraction: float | None = 0.6,
                 group_by: Callable[[object], str] = action_group,
                 rank_within: Callable[[object], str] | None = action_type) -> None:
        if not 0.0 <= ban_fraction < 1.0:
            raise ValueError("ban_fraction must be in [0, 1)")
        if aggregate not in _AGGREGATES:
            raise ValueError(f"aggregate must be one of {sorted(_AGGREGATES)}")
        if ban_searches < 1:
            raise ValueError("ban_searches must be at least 1")
        if max_banned_fraction is not None and not 0.0 < max_banned_fraction <= 1.0:
            raise ValueError("max_banned_fraction must be in (0, 1] or None")
        self.ban_fraction = ban_fraction
        self.aggregate = aggregate
        self.ban_searches = ban_searches
        self.max_banned_fraction = max_banned_fraction
        self.group_by = group_by
        self.rank_within = rank_within
        self.banned: dict[str, int] = {}           # group -> coming searches it stays out of
        self.banned_last_search: set[str] = set()  # groups the last call to filter cut
        self.groups: dict[str, str] = {}           # every group in the last call to filter -> its family
        self.group_scores: dict[str, float] = {}
        self.actions_before: int | None = None
        self.actions_after: int | None = None

    def _family(self, action: object) -> str:
        return self.rank_within(action) if self.rank_within else ""

    def filter(self, actions: list, config: Any) -> list:
        groups = [self.group_by(action) for action in actions]
        families = [self._family(action) for action in actions]
        # A family with nothing left to try comes back whole, so the search never loses a family.
        open_families = {family for family, group in zip(families, groups) if group not in self.banned}
        kept = [action for action, group, family in zip(actions, groups, families)
                if group not in self.banned or family not in open_families]
        self.groups = dict(zip(groups, families))
        self.banned_last_search = {group for group, family in self.groups.items()
                                   if group in self.banned and family in open_families}
        self.actions_before, self.actions_after = len(actions), len(kept)
        return kept

    def observe(self, root_scores: list[tuple[object, float]], config: Any) -> None:
        values: dict[str, list[float]] = {}
        for action, score in root_scores:
            if score is not None and math.isfinite(score):
                group = self.group_by(action)
                values.setdefault(group, []).append(float(score))
                self.groups.setdefault(group, self._family(action))
        aggregate = _AGGREGATES[self.aggregate]
        self.group_scores = {group: aggregate(scores) for group, scores in values.items()}
        worst_first = sorted(self.group_scores, key=self.group_scores.get)
        # The bans this search applied are one search older now; the ones that ran out return.
        self.banned = {group: left - 1 for group, left in self.banned.items() if left > 1}
        for family in sorted(set(self.groups.values())):  # the same rule inside each family
            scored = [group for group in worst_first if self.groups[group] == family]
            count = math.floor(self.ban_fraction * len(scored))
            if self.max_banned_fraction is not None:
                groups = [group for group, its_family in self.groups.items() if its_family == family]
                still_banned = sum(group in self.banned for group in groups)
                count = min(count, math.floor(self.max_banned_fraction * len(groups)) - still_banned)
            for group in scored[:max(count, 0)]:
                self.banned[group] = self.ban_searches

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "banFraction": self.ban_fraction,
            "aggregate": self.aggregate,
            "banSearches": self.ban_searches,
            "maxBannedFraction": self.max_banned_fraction,
            "rankWithin": getattr(self.rank_within, "__name__", None),
            "actionsBefore": self.actions_before,
            "actionsAfter": self.actions_after,
            "groupScores": dict(self.group_scores),
            "bannedThisSearch": sorted(self.banned_last_search),
            "bannedForNextSearch": sorted(self.banned),
        }
