"""Action budget: search at most a fixed number of root actions, however large the network is."""

from __future__ import annotations

import math
from collections import deque
from typing import Any

from .base import SimulationActionFilter, action_type, action_type_and_place, mean_score_of_each_group


def _evenly_spread_ranks(count: int) -> list[int]:
    """For each index of a list of *count* items, its turn in an order whose every beginning is spread
    evenly over the list: the first item, the middle one, the quarters, and so on."""
    bits = max(1, (count - 1).bit_length())
    return [int(format(index, f"0{bits}b")[::-1], 2) for index in range(count)]


class ActionBudgetFilter(SimulationActionFilter):
    """Keeps at most `max_actions` root actions in a search, so its cost stops growing with the network.

    The ban filters leave out a share of the list, so a search of a large network stays long, and the
    first search, which has no scores yet, is not shortened at all. This filter keeps a fixed number.
    A list that fits in the budget is searched whole.

    The budget is shared among the action types in turn, one place at a time (a place is one action
    type at one spot of the network, see `action_type_and_place`; its actions stay together), so every
    type is in every search. Inside a type the places are taken alternately from two lists:

    - the places that waited longest for a search: never searched first, spread evenly over the
      network, then the ones searched longest ago;
    - the places that scored best the last time they were searched.

    `best_scored_share` is the share of a type's places taken from the second list (0 never looks at
    scores: a plain rotation through the places). The first place of a type always comes from the
    first list, so every place is searched again after some time and nothing here is random.

    A score is remembered as the place's rank among the scored places of its type in that search
    (0 worst, 1 best), because raw scores of different searches cannot be compared: the network has
    trained in between.

    New and not yet tried in a real run.
    """

    def __init__(self, max_actions: int = 64, best_scored_share: float = 0.5) -> None:
        if max_actions < 1:
            raise ValueError("max_actions must be at least 1")
        if not 0.0 <= best_scored_share < 1.0:
            raise ValueError("best_scored_share must be in [0, 1)")
        self.max_actions = max_actions
        self.best_scored_share = best_scored_share
        self.searches_observed = 0
        self.search_of_last_score: dict[str, int] = {}  # place -> the search that last measured it
        self.rank_within_type: dict[str, float] = {}  # place -> its rank in that search, 0 worst to 1 best
        self.actions_before: int | None = None
        self.actions_after: int | None = None
        self.places_before: int | None = None
        self.places_after: int | None = None

    def filter(self, actions: list, config: Any) -> list:
        actions_of_place: dict[str, list] = {}
        places_of_type: dict[str, list[str]] = {}
        for action in actions:
            place = action_type_and_place(action)
            if place not in actions_of_place:
                places_of_type.setdefault(action_type(action), []).append(place)
            actions_of_place.setdefault(place, []).append(action)
        if len(actions) <= self.max_actions:
            kept_places = set(actions_of_place)
        else:
            kept_places = self._places_within_budget(places_of_type, actions_of_place)
        kept = [action for action in actions if action_type_and_place(action) in kept_places]
        self.actions_before, self.actions_after = len(actions), len(kept)
        self.places_before, self.places_after = len(actions_of_place), len(kept_places)
        return kept

    def _places_within_budget(self, places_of_type: dict[str, list[str]],
                              actions_of_place: dict[str, list]) -> set[str]:
        """Give every action type its next place in turn until the budget of actions is used up."""
        waiting = {type_name: deque(self._places_in_search_order(places))
                   for type_name, places in places_of_type.items()}
        kept_places: set[str] = set()
        kept_actions = 0
        types_with_a_place: set[str] = set()
        while waiting:
            for type_name in list(waiting):
                place = waiting[type_name][0]
                fits = kept_actions + len(actions_of_place[place]) <= self.max_actions
                if not fits and type_name in types_with_a_place:  # a type always keeps its first place
                    del waiting[type_name]
                    continue
                kept_places.add(waiting[type_name].popleft())
                kept_actions += len(actions_of_place[place])
                types_with_a_place.add(type_name)
                if not waiting[type_name]:
                    del waiting[type_name]
        return kept_places

    def _places_in_search_order(self, places: list[str]) -> list[str]:
        """One action type's places, the ones to search first at the front."""
        spread_rank = dict(zip(places, _evenly_spread_ranks(len(places))))
        longest_waiting = deque(sorted(
            places, key=lambda place: (self.search_of_last_score.get(place, -1), spread_rank[place])))
        best_scored = deque(sorted(
            (place for place in places if place in self.rank_within_type),
            key=lambda place: (-self.rank_within_type[place], place)))
        ordered: list[str] = []
        taken: set[str] = set()
        for turn in range(len(places)):
            best_scored_turn = (math.floor((turn + 1) * self.best_scored_share)
                                > math.floor(turn * self.best_scored_share))
            first, second = (best_scored, longest_waiting) if best_scored_turn else (longest_waiting, best_scored)
            for source in (first, second):
                while source and source[0] in taken:
                    source.popleft()
                if source:
                    ordered.append(source.popleft())
                    taken.add(ordered[-1])
                    break
        return ordered

    def observe(self, root_scores: list[tuple[object, float]], config: Any) -> None:
        place_scores = mean_score_of_each_group(root_scores, action_type_and_place)
        scored_places_of_type: dict[str, set[str]] = {}
        for action, _ in root_scores:
            place = action_type_and_place(action)
            if place in place_scores:
                scored_places_of_type.setdefault(action_type(action), set()).add(place)
        for places in scored_places_of_type.values():
            worst_first = sorted(places, key=lambda place: (place_scores[place], place))
            for position, place in enumerate(worst_first):
                self.rank_within_type[place] = (position + 0.5) / len(worst_first)
                self.search_of_last_score[place] = self.searches_observed
        self.searches_observed += 1

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            "maxActions": self.max_actions,
            "bestScoredShare": self.best_scored_share,
            "actionsBefore": self.actions_before,
            "actionsAfter": self.actions_after,
            "placesBefore": self.places_before,
            "placesAfter": self.places_after,
            "placesWithAScore": len(self.rank_within_type),
        }
