"""Charts for the BTS analysis note (documentation/notes/Analysis/BTS/BTS_Analysis.md).

They show how the choice rule discussed in the note spreads the next rollout over the candidates of
one node. The weight of a candidate, with its value counted in temperatures above a typical candidate:

    not scored:  weight = exp(value)
    scored:      weight = exp(value) * focus / visits

BTS is not implemented yet, so this script holds the rule itself. When the search exists in growingnn,
the simulated charts should use its class instead.

Run all charts:  python documentation/website/scripts/generate_bts_analysis_charts.py
Run one chart:   python documentation/website/scripts/generate_bts_analysis_charts.py pick-chance-by-visits
"""
from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "documentation/notes/Analysis/BTS/charts"

ROOT_ACTIONS = 1000
ROLLOUTS = 100
FOCUS = 500
# The state of the search in the two charts without a simulation: besides the action that is shown,
# this many root actions are already scored, each with a typical score and this many visits.
OTHER_SCORED_ACTIONS = 24
VISITS_OF_OTHER_SCORED_ACTIONS = 3
VISITS_SHOWN = (0, 1, 2, 3, 4, 10)  # 0: the action is not scored yet
# (name, value in temperatures above a typical candidate, colour): one hue from light to dark.
SCORE_LEVELS = (
    ("typical score", 0.0, "#84b9f3"),
    ("good score (1 temperature above typical)", 1.0, "#257de0"),
    ("high score (2 temperatures above typical)", 2.0, "#0f4a96"),
)
FOCUS_VALUES_SIMULATED = ((100, "#84b9f3"), (500, "#257de0"), (2000, "#0f4a96"))
SIMULATED_SEARCHES = 4000
SIMULATION_SEED = 0

TEXT = "#191919"
SECONDARY_TEXT = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b5b5b5"


def weight_of_candidate(value_in_temperatures: float, visits: int, focus: float = FOCUS) -> float:
    """The choice rule of the note; visits 0 means the candidate is not scored yet."""
    weight = math.exp(value_in_temperatures)
    return weight * focus / visits if visits > 0 else weight


def weights_of_the_other_root_actions() -> tuple[float, float]:
    """(all other scored actions together, all other not scored actions together), typical values."""
    other_scored = OTHER_SCORED_ACTIONS * weight_of_candidate(0.0, VISITS_OF_OTHER_SCORED_ACTIONS)
    other_not_scored = (ROOT_ACTIONS - OTHER_SCORED_ACTIONS - 1) * weight_of_candidate(0.0, 0)
    return other_scored, other_not_scored


def style_axes(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", fontsize=13, color=TEXT, pad=26, fontweight="bold")
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=9.5, color=SECONDARY_TEXT, va="bottom")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=SECONDARY_TEXT, labelsize=9.5)
    ax.set_axisbelow(True)


def save(fig, file_name: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / file_name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"written: {path.relative_to(ROOT).as_posix()}\n")


def state_subtitle() -> str:
    return (f"{ROOT_ACTIONS:,} root actions; {OTHER_SCORED_ACTIONS} others already scored (typical score, "
            f"{VISITS_OF_OTHER_SCORED_ACTIONS} visits each); focus {FOCUS}")


def visit_labels() -> list[str]:
    return ["not scored\nyet" if visits == 0 else str(visits) for visits in VISITS_SHOWN]


def draw_pick_chance_by_visits() -> None:
    """Chance that the next rollout picks one action, for three score levels and several visit counts."""
    other_scored, other_not_scored = weights_of_the_other_root_actions()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    bar_width = 0.26
    print("Chance that the next rollout picks the action (%)")
    print("visits            " + "".join(f"{name.split(' (')[0]:>16}" for name, _, _ in SCORE_LEVELS))
    rows = {visits: [] for visits in VISITS_SHOWN}
    for level, (name, value, colour) in enumerate(SCORE_LEVELS):
        chances = []
        for visits in VISITS_SHOWN:
            own = weight_of_candidate(value, visits)
            chances.append(100 * own / (own + other_scored + other_not_scored))
            rows[visits].append(chances[-1])
        positions = [group + (level - 1) * bar_width for group in range(len(VISITS_SHOWN))]
        bars = ax.bar(positions, chances, width=bar_width - 0.03, color=colour, label=name)
        if level == len(SCORE_LEVELS) - 1:  # label only the highest level, the others stay readable from the grid
            for bar, chance in zip(bars, chances):
                ax.text(bar.get_x() + bar.get_width() / 2, chance + 0.8,
                        f"{chance:.1f}%" if chance >= 1 else f"{chance:.2f}%",
                        ha="center", fontsize=8.5, color=TEXT)
    for visits in VISITS_SHOWN:
        print(f"{'not scored yet' if visits == 0 else visits:<18}" + "".join(f"{c:>16.2f}" for c in rows[visits]))
    ax.set_xticks(range(len(VISITS_SHOWN)), visit_labels())
    ax.set_xlabel("Visits of the action", color=SECONDARY_TEXT)
    ax.set_ylabel("Chance of being picked next (%)", color=SECONDARY_TEXT)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=TEXT, loc="upper right")
    style_axes(ax, "Chance that the next rollout picks one action, by its visits", state_subtitle())
    save(fig, "bts-pick-chance-by-visits.png")


def draw_next_rollout_split() -> None:
    """Where the next rollout goes: the high-scored action, the other scored actions, or a new action."""
    name, value, _ = SCORE_LEVELS[-1]
    other_scored, other_not_scored = weights_of_the_other_root_actions()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    print("Where the next rollout goes (%), for one action with a high score")
    print(f"{'visits':<18}{'this action':>14}{'other scored':>14}{'a new action':>14}")
    rows = list(reversed(range(len(VISITS_SHOWN))))
    for row, visits in zip(rows, VISITS_SHOWN):
        own = weight_of_candidate(value, visits)
        not_scored = other_not_scored + (own if visits == 0 else 0.0)
        this_action = 0.0 if visits == 0 else own
        total = this_action + other_scored + not_scored
        shares = [100 * this_action / total, 100 * other_scored / total, 100 * not_scored / total]
        print(f"{'not scored yet' if visits == 0 else visits:<18}" + "".join(f"{share:>14.1f}" for share in shares))
        left = 0.0
        for share, colour in zip(shares, ("#0f4a96", ORANGE, GREY)):
            ax.barh(row, share, left=left, height=0.62, color=colour, edgecolor="white", linewidth=2)
            if share >= 6:
                ax.text(left + share / 2, row, f"{share:.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if colour != GREY else TEXT)
            left += share
    ax.set_yticks(rows, [label.replace("\n", " ") for label in visit_labels()])
    ax.set_ylabel("Visits of the high-scored action", color=SECONDARY_TEXT)
    ax.set_xlabel("Share of the next rollout (%)", color=SECONDARY_TEXT)
    ax.set_xlim(0, 100)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for colour in ("#0f4a96", ORANGE, GREY)]
    ax.legend(handles, ["the high-scored action", f"the {OTHER_SCORED_ACTIONS} other scored actions",
                        "an action that is not scored yet"],
              frameon=False, fontsize=9.5, labelcolor=TEXT, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    style_axes(ax, "Where the next rollout goes, by the visits of one high-scored action", state_subtitle())
    save(fig, "bts-next-rollout-split.png")


def simulate_one_search(focus: float, bonus_falls_with_visits: bool, generator: random.Random
                        ) -> tuple[list[int], list[bool]]:
    """One search over root actions that all have a typical value.

    Returns the visits of every scored root action, and for every rollout whether it scored a new one.
    """
    visits_of_scored: list[int] = []
    rollout_scored_a_new_action: list[bool] = []
    for _ in range(ROLLOUTS):
        weights = [focus / visits if bonus_falls_with_visits else focus for visits in visits_of_scored]
        weight_of_scored = sum(weights)
        drawn = generator.random() * (weight_of_scored + ROOT_ACTIONS - len(visits_of_scored))
        if drawn >= weight_of_scored:
            visits_of_scored.append(1)
            rollout_scored_a_new_action.append(True)
            continue
        rollout_scored_a_new_action.append(False)
        passed = 0.0
        for index, weight in enumerate(weights):
            passed += weight
            if drawn < passed:
                visits_of_scored[index] += 1
                break
    return visits_of_scored, rollout_scored_a_new_action


def draw_new_action_chance() -> None:
    """How the search moves from scoring new actions to visiting scored ones again, for three focus values."""
    generator = random.Random(SIMULATION_SEED)
    fig, ax = plt.subplots(figsize=(10, 5))
    rollouts = list(range(1, ROLLOUTS + 1))
    print("Share of simulated searches in which the rollout scored a new root action (%)")
    print(f"{'focus':<8}" + "".join(f"{'rollout ' + str(r):>13}" for r in (1, 10, 25, 50, 100))
          + f"{'actions scored':>17}")
    end_labels: list[tuple[float, str]] = []
    for focus, colour in FOCUS_VALUES_SIMULATED:
        new_action_count = [0] * ROLLOUTS
        scored_actions = 0
        for _ in range(SIMULATED_SEARCHES):
            visits, scored_new = simulate_one_search(focus, True, generator)
            scored_actions += len(visits)
            for rollout, is_new in enumerate(scored_new):
                new_action_count[rollout] += is_new
        chance = [100 * count / SIMULATED_SEARCHES for count in new_action_count]
        mean_scored = scored_actions / SIMULATED_SEARCHES
        print(f"{focus:<8}" + "".join(f"{chance[r - 1]:>13.1f}" for r in (1, 10, 25, 50, 100)) + f"{mean_scored:>17.1f}")
        ax.plot(rollouts, chance, color=colour, lw=2)
        end_labels.append((chance[-1], f"focus {focus}: {mean_scored:.0f} actions scored"))
    label_height = 0.0
    for line_end, text in sorted(end_labels):  # keep the labels at the line ends apart from each other
        label_height = max(line_end, label_height + 6)
        ax.text(ROLLOUTS + 1.5, label_height, text, color=TEXT, fontsize=9, va="center")
    ax.set_xlim(1, ROLLOUTS)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Rollout of the search", color=SECONDARY_TEXT)
    ax.set_ylabel("Chance that the rollout scores a new root action (%)", color=SECONDARY_TEXT)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    style_axes(ax, "From new actions to scored ones during a search (simulated)",
               f"{ROOT_ACTIONS:,} root actions, {ROLLOUTS} rollouts, all actions with a typical value; "
               f"mean of {SIMULATED_SEARCHES:,} simulated searches")
    save(fig, "bts-new-action-chance.png")


def draw_visits_per_action() -> None:
    """Visits of the scored root actions at the end of a search: a fixed bonus against focus / visits."""
    generator = random.Random(SIMULATION_SEED)
    most_visits_shown = 12  # the last bar holds this many visits and more
    fig, ax = plt.subplots(figsize=(10, 5))
    bar_width = 0.4
    print(f"Root actions with this many visits at the end of a search (mean of {SIMULATED_SEARCHES} searches)")
    settings = (("fixed bonus: focus", False, ORANGE), ("bonus falls with visits: focus / visits", True, BLUE))
    table: list[list[float]] = []
    for position, (name, falls, colour) in enumerate(settings):
        actions_with_visits = [0] * (most_visits_shown + 1)
        scored_actions = 0
        for _ in range(SIMULATED_SEARCHES):
            visits_of_scored, _ = simulate_one_search(FOCUS, falls, generator)
            scored_actions += len(visits_of_scored)
            for visits in visits_of_scored:
                actions_with_visits[min(visits, most_visits_shown)] += 1
        means = [count / SIMULATED_SEARCHES for count in actions_with_visits[1:]]
        table.append(means)
        mean_scored = scored_actions / SIMULATED_SEARCHES
        ax.bar([visits + (position - 0.5) * bar_width for visits in range(1, most_visits_shown + 1)], means,
               width=bar_width - 0.04, color=colour, label=f"{name} ({mean_scored:.0f} actions scored)")
    print(f"{'visits':<8}{'fixed bonus':>14}{'focus / visits':>16}")
    for visits in range(1, most_visits_shown + 1):
        label = f"{visits}+" if visits == most_visits_shown else str(visits)
        print(f"{label:<8}{table[0][visits - 1]:>14.2f}{table[1][visits - 1]:>16.2f}")
    ax.set_xticks(range(1, most_visits_shown + 1),
                  [f"{v}+" if v == most_visits_shown else str(v) for v in range(1, most_visits_shown + 1)])
    ax.set_xlabel("Visits of a root action at the end of the search", color=SECONDARY_TEXT)
    ax.set_ylabel("Root actions", color=SECONDARY_TEXT)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=TEXT, loc="upper right")
    style_axes(ax, "Visits of the scored root actions at the end of a search (simulated)",
               f"{ROOT_ACTIONS:,} root actions, {ROLLOUTS} rollouts, focus {FOCUS}, all actions with a typical "
               f"value; mean of {SIMULATED_SEARCHES:,} simulated searches")
    save(fig, "bts-visits-per-action.png")


CHARTS = {
    "pick-chance-by-visits": draw_pick_chance_by_visits,
    "next-rollout-split": draw_next_rollout_split,
    "new-action-chance": draw_new_action_chance,
    "visits-per-action": draw_visits_per_action,
}


def main(arguments: list[str]) -> None:
    names = arguments or list(CHARTS)
    unknown = [name for name in names if name not in CHARTS]
    if unknown:
        raise SystemExit(f"unknown chart {unknown}; choose from {list(CHARTS)}")
    for name in names:
        CHARTS[name]()


if __name__ == "__main__":
    main(sys.argv[1:])
