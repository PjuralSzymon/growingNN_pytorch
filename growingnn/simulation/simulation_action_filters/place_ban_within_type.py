"""Place ban within type: leave the worst-scoring places of each action type out of the next searches."""

from __future__ import annotations

from .base import action_type, action_type_and_place
from .group_ban import GroupBanFilter


class PlaceBanWithinTypeFilter(GroupBanFilter):
    """Bans the worst places of each action type, never a type as a whole.

    A group is one action type at one place (see `action_type_and_place`). The places of a type are
    ranked only against each other: the worst half of a type's scored places sit out the next 3
    searches, with at most 60% of the type's places banned at once. So every search can try every
    type of action, a type with one place is never cut, and the cut grows as the network, and with
    it the list of places, grows.

    The filter to use of the three ban filters (Experiment 021, steps 5 to 8 and the paired check):
    it searched 37% fewer root actions on CIFAR-10 with no measured loss of accuracy after one
    generation, and it is the only one that never took a whole action type out of a search.
    """

    def __init__(self, ban_fraction: float = 0.5, ban_searches: int = 3,
                 max_banned_fraction: float | None = 0.6) -> None:
        super().__init__(ban_fraction, ban_searches, max_banned_fraction,
                         group_by=action_type_and_place, rank_within=action_type)
