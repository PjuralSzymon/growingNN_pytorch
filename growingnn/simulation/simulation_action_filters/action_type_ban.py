"""Action type ban: leave the worst-scoring action types out of the next search."""

from __future__ import annotations

from .base import action_type
from .group_ban import GroupBanFilter


class ActionTypeBanFilter(GroupBanFilter):
    """Bans whole action types: the worst half of the types of a search sit out the next search.

    A group is every action of one type, wherever it acts. Nothing limits how many types are out
    at once.

    Kept to compare with (Experiment 021, steps 1, 2 and 4), not to use: an action type's score
    says little about the next search, and with whole types out a search can be left with very few
    actions (9 in one CIFAR-10 search).
    """

    def __init__(self, ban_fraction: float = 0.5, ban_searches: int = 1,
                 max_banned_fraction: float | None = None) -> None:
        super().__init__(ban_fraction, ban_searches, max_banned_fraction,
                         group_by=action_type, rank_within=None)
