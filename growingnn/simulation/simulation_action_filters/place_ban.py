"""Place ban: leave the worst-scoring places of the whole action list out of the next searches."""

from __future__ import annotations

from .base import action_type_and_place
from .group_ban import GroupBanFilter


class PlaceBanFilter(GroupBanFilter):
    """Bans the worst places of a search, all places ranked in one list whatever their action type.

    A group is one action type at one place (see `action_type_and_place`). The worst 40% of the
    scored places sit out the next 3 searches, with at most 60% of all places banned at once.

    Kept to compare with (Experiment 021, steps 3 and 4 and the paired check): on CIFAR-10 it
    measured the same as `PlaceBanWithinTypeFilter`, but one ranking often puts every place of one
    action type among the worst, and then that whole type is out of the search.
    """

    def __init__(self, ban_fraction: float = 0.4, ban_searches: int = 3,
                 max_banned_fraction: float | None = 0.6) -> None:
        super().__init__(ban_fraction, ban_searches, max_banned_fraction,
                         group_by=action_type_and_place, rank_within=None)
