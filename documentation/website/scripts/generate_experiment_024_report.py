"""Build the Experiment 024 report: why more rollouts did not help the Boltzmann tree search (generated trees).

Script exp026_tree_search_on_generated_trees ran the library's search on generated trees whose best action is
known. The generator reads the files of that run, writes them together into the data snapshot of the report, and
draws from the snapshot. When the run is not on this machine it draws from the snapshot alone.

    python documentation/website/scripts/generate_experiment_024_report.py

One chart alone (rollouts or one-unusual-child):

    python documentation/website/scripts/generate_experiment_024_report.py rollouts
"""

from __future__ import annotations

import argparse
import json

from generate_experiment_022_report import ASSETS, INK, MUTED, ROOT, SERIES, plt, read_json, save
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

SCRIPT = "experiments/exp026_tree_search_on_generated_trees.py"
RUN = ROOT / "experiments/output/generated_trees/exp026_tree_search_on_generated_trees"
REPORT = ROOT / "documentation/website/content/experiments/experiment-024-tree-search-on-generated-trees.md"
SNAPSHOT = ROOT / "documentation/website/data/experiments/experiment-024-tree-search-on-generated-trees.json"
ROLLOUTS_CHART = "024-rollouts.png"
ONE_UNUSUAL_CHILD_CHART = "024-one-unusual-child.png"

MAIN_TREES = ("LikeCifar", "LuckUpAndDown", "ThreeCloseActions", "GoodActionWithTerribleChildren")
TREES_OF_CHILD_RULES = (*MAIN_TREES, "ActionWithExcellentChildren")
OTHER_TREES = ("ActionWithExcellentChildren", "FewRootActions", "ManyRootActions", "MuchWorseChildren", "EquallyGoodChildren", "TwiceTheLuck",
               "HalfTheLuck")
TODAY, MORE_ROOT_ACTIONS, SHORT_PATIENCE, PROPOSED, CHILDREN_IGNORED = range(5)  # the rows of the part `steps`
TODAY_COLOR, SETTINGS_COLOR, PROPOSED_COLOR = SERIES[1], SERIES[2], SERIES[0]


# ---------------------------------------------------------------- data

def snapshot_of_run() -> dict:
    """All parts of the finished run in one dictionary; the stored snapshot when the run is not here."""
    if not RUN.is_dir():
        return read_json(SNAPSHOT)
    progress = read_json(RUN / "progress.json")
    if progress["status"] != "complete":
        raise SystemExit(f"The run is not finished: {progress['done']} of {progress['total']} parts, "
                         f"updated {progress['updated_at']}. Run {SCRIPT} again, it skips the finished parts.")
    parts = {path.stem: read_json(path) for path in sorted(RUN.glob("*.json")) if path.stem != "progress"}
    return {"script": SCRIPT, "results": RUN.relative_to(ROOT).as_posix(), "finished": progress["updated_at"], **parts}


def at(part: dict, row: int, measure: str, rollouts: int) -> float:
    return part["setups"][row][measure][part["rollouts"].index(rollouts)]


def average_loss_against_today(data: dict, part: str, row: int) -> float:
    """Points given up by one row of *part*, divided by today's, mean of the four trees and the budgets."""
    ratios = []
    for tree in MAIN_TREES:
        rows = data[f"{part}_{tree}"]["setups"]
        ratios += [own / today for own, today in zip(rows[row]["points_lost"], rows[TODAY]["points_lost"])]
    return sum(ratios) / len(ratios)


# ---------------------------------------------------------------- charts

def chart_rollouts(data: dict) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.5))
    lines = ((TODAY, "today", TODAY_COLOR, "-"), (MORE_ROOT_ACTIONS, "only explore weight 300", SETTINGS_COLOR, "--"),
             (PROPOSED, "proposed", PROPOSED_COLOR, "-"))
    for axis, tree in zip(axes, MAIN_TREES):
        part = data[f"steps_{tree}"]
        for row, label, color, style in lines:
            lost, error = part["setups"][row]["points_lost"], part["setups"][row]["points_lost_error"]
            axis.plot(part["rollouts"], lost, style, color=color, lw=2, marker="o", ms=4.5, label=label)
            axis.fill_between(part["rollouts"], [a - 2 * b for a, b in zip(lost, error)],
                              [a + 2 * b for a, b in zip(lost, error)], color=color, alpha=.15, lw=0)
            print(tree, label, dict(zip(part["rollouts"], lost)))
        axis.set_xscale("log")
        axis.xaxis.set_major_locator(FixedLocator([16, 30, 70, 200, 400]))
        axis.xaxis.set_minor_locator(NullLocator())
        axis.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
        axis.set_ylim(bottom=0)
        axis.grid(True, axis="y")
        axis.set_title(part["title"], fontsize=9.5, loc="left", color=INK)
        axis.set_xlabel("Rollouts")
    axes[0].set_ylabel("Given up by the choice (points)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.09))
    fig.tight_layout()
    save(fig, ROLLOUTS_CHART)


def chart_one_unusual_child(data: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.4), sharey=True)
    for axis, (name, example) in zip(axes, data["one_unusual_child"]["examples"].items()):
        children = example["children"]
        positions = range(len(children) + 1)
        for rule, color in (("Old rule", TODAY_COLOR), ("New rule", PROPOSED_COLOR)):
            scores = example["score_after_each_child"][rule]
            axis.plot(positions, scores, "-o", color=color, lw=2, ms=5, label=rule.lower())
            print(name, rule, scores)
        axis.plot(positions[1:], children, "x", color=MUTED, ms=6, mew=1.6, label="score of the child")
        axis.set_xticks(positions, ["own score", *(f"child {n}\n{score:.2f}" for n, score in enumerate(children, 1))])
        axis.set_title(f"One {name} child", fontsize=9.5, loc="left", color=INK)
        axis.grid(True, axis="y")
    axes[0].set_ylabel("Score of the action")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(.5, -.08))
    fig.tight_layout()
    save(fig, ONE_UNUSUAL_CHILD_CHART)


CHARTS = {"rollouts": (chart_rollouts, ROLLOUTS_CHART), "one-unusual-child": (chart_one_unusual_child, ONE_UNUSUAL_CHILD_CHART)}


# ---------------------------------------------------------------- tables

def table(header: list[str], rows: list[list[str]], text_columns: int = 1) -> str:
    alignment = ["---"] * text_columns + ["---:"] * (len(header) - text_columns)
    return "\n".join("| " + " | ".join(row) + " |" for row in (header, alignment, *rows))


def facts_table(data: dict) -> str:
    recorded, generated = data["recorded"]["facts_recorded"], data["recorded"]["facts_generated"]
    rows = (("Root actions scored", "root_actions_scored", "{:.1f}"),
            ("Spread of the root scores (standard deviation)", "spread_of_root_scores", "{:.3f}"),
            ("Best minus second best root score", "best_minus_second", "{:.3f}"),
            ("Best minus middle root score", "best_minus_middle", "{:.3f}"),
            ("Child minus its parent, mean", "child_minus_parent", "{:+.3f}"),
            ("Child minus its parent, spread", "spread_of_child_minus_parent", "{:.3f}"),
            ("Children that score below their parent", "share_of_children_below_parent", "{:.0%}"))
    return table(["One simulation, on average", "Recorded", "Generated"],
                 [[name, form.format(recorded[key]), form.format(generated[key])] for name, key, form in rows])


def rollouts_table(data: dict, tree: str) -> str:
    part = data[f"steps_{tree}"]
    rows = [[name, *(f"{share:.0%}" for share in part["setups"][row]["share_right"])]
            for name, row in (("Today", TODAY), ("Only explore weight 300", MORE_ROOT_ACTIONS), ("Proposed", PROPOSED),
                              ("Proposed, children ignored", CHILDREN_IGNORED))]
    return table(["Rollouts", *map(str, part["rollouts"])], rows)


def root_actions_table(data: dict) -> str:
    runs = data["recorded"]["root_actions"]
    rows = []
    for seed, searches in runs.items():
        rows.append([f"Seed {seed}: possible root actions", *(str(search["root_actions"]) for search in searches)])
        rows.append([f"Seed {seed}: scored", *(str(search["root_actions_scored"]) for search in searches)])
    generations = [str(search["generation"]) for search in next(iter(runs.values()))]
    return table(["Simulation after generation", *generations], rows)


def explore_table(data: dict) -> str:
    rows = []
    first = data[f"explore_{MAIN_TREES[0]}"]
    for row, setup in enumerate(first["setups"]):
        rows.append([setup["name"], f"{at(first, row, 'root_actions_scored', 30):.0f} of 35",
                     *(f"{at(data[f'explore_{tree}'], row, 'points_lost', 30):.2f}" for tree in MAIN_TREES)])
    return table(["Explore weight", "Root actions scored", *(data[f"explore_{tree}"]["title"] for tree in MAIN_TREES)], rows)


def child_rules_table(data: dict) -> str:
    rows = []
    for row, setup in enumerate(data[f"child_rules_{MAIN_TREES[0]}"]["setups"]):
        cells = []
        for tree in TREES_OF_CHILD_RULES:
            part = data[f"child_rules_{tree}"]
            cells.append(" → ".join(f"{at(part, row, 'points_lost', rollouts):.2f}" for rollouts in (30, 105, 400)))
        rows.append([setup["name"], *cells])
    return table(["Rule for the scores below", *(data[f"child_rules_{tree}"]["title"] for tree in TREES_OF_CHILD_RULES)], rows)


def other_trees_table(data: dict) -> str:
    rows = []
    for tree in (*MAIN_TREES, *OTHER_TREES):
        part = data[f"other_trees_{tree}"]
        rows.append([part["title"], *(f"{at(part, row, 'points_lost', rollouts):.2f}" for rollouts in (30, 105, 400) for row in (0, 1))])
    return table(["Tree", "30: today", "30: proposed", "105: today", "105: proposed", "400: today", "400: proposed"], rows)


def prediction_table(data: dict) -> str:
    recorded, generated = data["recorded"]["prediction_recorded"], data["recorded"]["prediction_generated"]
    spread = data["recorded"]["prediction_generated_spread"]
    return table(["The action is scored by", "Recorded simulations", "Generated simulations"],
                 [[name, f"{recorded[name]:.2f}", f"{generated[name]:.2f} ± {spread[name]:.2f}"] for name in recorded])


# ---------------------------------------------------------------- report

def check_claims(data: dict) -> None:
    """Stop when a sentence of the report is not true for the results."""
    for tree in (*MAIN_TREES, *OTHER_TREES):
        for part_name, proposed_row in ((f"other_trees_{tree}", 1), *([(f"steps_{tree}", PROPOSED)] if tree in MAIN_TREES else [])):
            part = data[part_name]
            lost, error = (part["setups"][proposed_row][key] for key in ("points_lost", "points_lost_error"))
            lost_today, error_today = (part["setups"][TODAY][key] for key in ("points_lost", "points_lost_error"))
            if tree == "ActionWithExcellentChildren":  # the exception the report names
                assert at(part, 1, "points_lost", 105) > at(part, 0, "points_lost", 105)
                assert at(part, 1, "points_lost", 400) < at(part, 0, "points_lost", 400)
                continue
            for number in range(len(lost)):  # never worse than today by more than chance
                assert lost[number] <= lost_today[number] + (error[number] ** 2 + error_today[number] ** 2) ** .5, (tree, number)
            for number in range(len(lost) - 1):  # more rollouts are never clearly worse
                allowed_rise = max(.04, 2 * (error[number] + error[number + 1]))
                assert lost[number + 1] <= lost[number] + allowed_rise, (tree, number)
    bad = data["steps_GoodActionWithTerribleChildren"]
    assert at(bad, MORE_ROOT_ACTIONS, "points_lost", 400) > 1.5 * at(bad, MORE_ROOT_ACTIONS, "points_lost", 50)
    cifar = data["steps_LikeCifar"]
    assert at(cifar, PROPOSED, "points_lost", 30) < at(cifar, TODAY, "points_lost", 200)
    for tree in MAIN_TREES:
        part = data[f"child_rules_{tree}"]
        row_of = {setup["name"]: row for row, setup in enumerate(part["setups"])}
        for rollouts in (30, 105, 400):
            direct = at(part, row_of["Old rule, weight 0.25"], "points_lost", rollouts)
            by_parent = at(part, row_of["Old rule, parent by parent, weight 0.25"], "points_lost", rollouts)
            assert abs(direct - by_parent) < .15, (tree, rollouts, direct, by_parent)
            if tree == "GoodActionWithTerribleChildren" and rollouts > 30:
                for name in ("Old rule, weight 0.25", "Old rule, parent by parent, weight 0.25",
                             "New rule without a limit, weight 0.25"):
                    assert at(part, row_of[name], "points_lost", rollouts) > at(part, row_of[name], "points_lost", 30), name
    recorded = data["recorded"]["prediction_recorded"]
    assert max(recorded, key=recorded.get) == "Own score only"
    searches = [search for run in data["recorded"]["root_actions"].values() for search in run]
    assert all(search["rollouts"] == min(30, search["root_actions"]) for search in searches)
    from_30_to_200 = cifar["setups"][PROPOSED]["points_lost"][1:6]
    assert max(from_30_to_200) - min(from_30_to_200) < .04 and at(cifar, PROPOSED, "points_lost", 400) < min(from_30_to_200)
    finalists, proposed = finalist_losses(data)
    assert proposed < min(finalists) + .02


def finalist_losses(data: dict) -> tuple[list[float], float]:
    """Points given up by every finalist and by the proposed one, as a share of today's."""
    setups = data["finalists_LikeCifar"]["setups"]
    proposed_settings = data["steps_LikeCifar"]["setups"][PROPOSED]["settings"]
    losses = [average_loss_against_today(data, "finalists", row) for row in range(1, len(setups))]
    proposed_row = next(row for row, setup in enumerate(setups) if setup["settings"] == proposed_settings)
    return losses, losses[proposed_row - 1]


def report(data: dict) -> str:
    steps = {tree: data[f"steps_{tree}"] for tree in MAIN_TREES}
    cifar, close, bad = steps["LikeCifar"], steps["ThreeCloseActions"], steps["GoodActionWithTerribleChildren"]
    searches = [search for run in data["recorded"]["root_actions"].values() for search in run]
    most_possible = max(search["root_actions"] for search in searches)
    scored_share = sum(search["root_actions_scored"] for search in searches) / sum(search["root_actions"] for search in searches)
    mean_scored = sum(search["root_actions_scored"] for search in searches) / len(searches)
    chance = data["two_runs"]
    recorded = data["recorded"]["prediction_recorded"]
    generated = data["recorded"]["prediction_generated"]
    only_others = "Only its other children"
    random_setups = range(2, len(data["tuning_LikeCifar"]["setups"]))
    proposed_average = average_loss_against_today(data, "tuning", 1)
    better_than_today = sum(average_loss_against_today(data, "tuning", row) < 1 for row in random_setups) / len(random_setups)
    finalists, _proposed = finalist_losses(data)
    better_than_proposed = sum(average_loss_against_today(data, "tuning", row) < proposed_average for row in random_setups)
    excellent = data["child_rules_ActionWithExcellentChildren"]
    rule_row = {setup["name"]: row for row, setup in enumerate(excellent["setups"])}
    hidden = data["other_trees_ActionWithExcellentChildren"]
    good_limited, good_free = (at(excellent, rule_row[name], "share_right", 400)
                               for name in ("New rule, good children limited too, weight 0.25", "New rule, weight 0.25"))
    return f"""# Experiment 024: why more rollouts did not help the Boltzmann tree search

## Context

A simulation that gets more rollouts should find better actions. In Experiment 022 it was the other way round: with 1.5 and 2 rollouts per root action the runs ended worse. This experiment looks for the reason. It runs the real search on **generated trees**, where the true quality of every action is known, so each choice can be checked and a simulation takes milliseconds instead of minutes.

> [!NOTE] **No network was trained here.** The results show how well the search finds the best action when the scores mean something. Whether the proposed settings also end in better networks still has to be tested in real runs.

## Setup

Only two steps of the search are replaced: the list of possible actions and the training of a candidate. Every candidate has a true quality. Its measured score is that quality plus luck. The choice of a simulation is judged by what it **gives up**: the quality of the best root action minus the quality of the chosen one, in points of accuracy (0.01 is one point).

| Tree | What it tests |
| --- | --- |
| Like CIFAR-10 | Many root actions are almost equally good, a few are much worse. A child mostly scores a little lower than its parent. Luck mostly pulls a score down. |
| Like CIFAR-10, luck up and down | The same, but luck can also push a score up. |
| Three close actions | Three root actions at 0.59, 0.60 and 0.61, all others between 0 and 0.3. One of the three has better children than usual, the other two have worse ones. Only the children tell which one is right. |
| Good action, some terrible children | One root action is 3 points better than the next ones, but every fifth of its children is terrible (30 points lower). |
| Ordinary action, some excellent children | One root action is not among the three best by itself, but every fifth of its children is 10 points better. The simulation should find it, because the next one can take such a child. Used in Tables 7 and 8. |

> [!CAPTION] Table 1. The trees. Each has 35 root actions, and every candidate has 35 possible children.

The trees called "like CIFAR-10" were built to look like the 18 simulations recorded in Experiment 023:

{facts_table(data)}

> [!CAPTION] Table 2. Recorded: the 18 simulations of Experiment 023 (CIFAR-10). Generated: simulations with 28 rollouts and today's settings on trees like CIFAR-10. Scores are accuracies, 0.010 is one point.

"Today" means the final settings of Experiment 022 with the rule for children the library had then (the old rule). Every number below is the mean over {cifar['trees']:,} new trees, {data['other_trees_LikeCifar']['trees']:,} in Table 8.

## Is there an error in the code?

| Suspicion | What the code did | Is it the problem? |
| --- | --- | --- |
| The final choice is drawn with the probabilities | No. Probabilities only decide where the next rollout goes. The final choice is the root action with the highest score; this is true in all 18 recorded simulations. | No |
| A score from level 4 goes straight into the root action | Yes. Every new score changes all candidates above it directly: the parent with weight 0.5, the next with 0.25, the root action with 0.125. It is not handed on from parent to parent. | No: both ways choose about equally well (Table 7) |
| Children can destroy the score of a good root action | Yes. Every new child moves its parent halfway to the child's score. After three children the action's own measurement counts only 12.5%. | **Yes** |
| A setting is wrong | Yes. With explore weight 3 most root actions are never scored. | **Yes, the largest part** |

> [!CAPTION] Table 3. The four suspicions, checked in the code and on the trees.

## Do more rollouts help?

![What the choice gives up with 16 to 400 rollouts on the four trees](/assets/experiments/{ROLLOUTS_CHART})

> [!CAPTION] Figure 1. What the chosen root action gives up against the best one, in points of accuracy; lower is better. Each panel is one kind of tree with its own scale. Orange: today's settings. Green dashed: today's settings with explore weight 300 and level influence 0. Blue: the proposed settings with the new rule for children. The bands are two standard errors. Rollouts on a log scale.

**Answer: with today's settings they help, but slowly.** With them the search on trees like CIFAR-10 still gives up more after 200 rollouts ({at(cifar, TODAY, 'points_lost', 200):.2f} points) than the proposed one after 30 ({at(cifar, PROPOSED, 'points_lost', 30):.2f}). When every root action is scored first but the children still count as today (green), more rollouts make the choice worse on the trees with terrible children: from {at(bad, MORE_ROOT_ACTIONS, 'points_lost', 50):.2f} points at 50 rollouts to {at(bad, MORE_ROOT_ACTIONS, 'points_lost', 400):.2f} at 400. With the proposed search more rollouts help on three of the four trees. On trees like CIFAR-10 there is almost nothing left to gain after 30 rollouts: the choice gives up {min(cifar['setups'][PROPOSED]['points_lost'][1:6]):.2f} to {max(cifar['setups'][PROPOSED]['points_lost'][1:6]):.2f} points between 30 and 200 rollouts, and {at(cifar, PROPOSED, 'points_lost', 400):.2f} at 400.

{rollouts_table(data, 'ThreeCloseActions')}

> [!CAPTION] Table 4. Three close actions: how often the search chose the right one of the three. "Children ignored" can only guess among them. With 30 rollouts all are about equal, because not even every root action is scored yet.

## Why is the best action often missed?

**Because it was never scored.** With explore weight 3 the search soon goes back to the actions it already knows and scores what is below them. The recorded CIFAR-10 networks allowed up to {most_possible} root actions, and a simulation scored about {mean_scored:.0f}: {scored_share:.0%} of them.

{root_actions_table(data)}

> [!CAPTION] Table 5. The two recorded runs of Experiment 023. Possible root actions: counted by applying the recorded actions to the starting network again. Scored: root actions that got at least one rollout.

{explore_table(data)}

> [!CAPTION] Table 6. Only the explore weight changes; all other settings as today, level influence 0. 30 rollouts. Points given up, lower is better.

**Answer: scoring every root action once is worth more than looking deeper.** A high explore weight does this: new actions are tried first, and the search goes below the best ones when the root actions are used up. Level influence goes to 0 with it. It reads the score as an accuracy and tries fewer new actions the better the network is, so it makes the search narrowest in the late generations, where the most actions are possible.

## How much should a child count?

![Score of one action after each of its six children](/assets/experiments/{ONE_UNUSUAL_CHILD_CHART})

> [!CAPTION] Figure 2. An action with the own score 0.60 and six children, scored one after another. Five are normal; the fourth is terrible (0.30, left) or excellent (0.90, right). Orange: the old rule with weight 0.5. Blue: the new rule with weight 0.25 and limit 3. Gray crosses: the scores of the children.

With the old rule one terrible child pulls the action from 0.59 to 0.44, and two good children later it is still at 0.56. Such an action loses against one that was looked at only once. The last simulation of Experiment 022 (Table 4 there) shows it: the action with the best own score, 0.784, had 5 visits and was pulled down to 0.759. The simulation chose an action with 2 visits and the own score 0.776 instead.

The new rule keeps the idea that children count, in three steps:

1. **Compare with a normal child.** Most children score a little lower than their parent. Only the surprise counts: how much better or worse a child is than a normal child of this simulation.
2. **Limit bad surprises.** One bad child counts at most three typical differences of this simulation (bad child limit). A good child counts fully, because it shows that the action leads to something good.
3. **Count.** The own score counts 1 and each child 0.25 (child score weight), so the order does not matter and the own score is never washed out by the newest child.

{child_rules_table(data)}

> [!CAPTION] Table 7. Points given up after 30 → 105 → 400 rollouts, with the proposed settings and different rules for children. "Parent by parent": as the old rule, but a new score changes its parent, the changed parent changes its own parent, and so on. "Without a limit": the new rule without step 2. "Good children limited too": step 2 for both directions.

**Answer: children should count a little, and one bad child must not count too much.** Ignoring them is fine on trees like CIFAR-10, but it cannot solve the three close actions. Every rule without a limit gets worse with more rollouts on the trees with terrible children.

**Good children should not be limited.** Limiting them too changes nothing on the first four trees. On the last one it hides the action the simulation should find: after 400 rollouts it is chosen in {good_limited:.0%} of the trees, and in {good_free:.0%} when good children count fully.

**The search also has to stay with good actions.** Today the chance of an action halves with every visit after the third, so the search leaves the best actions before it can be sure about them. With a full chance for 8 visits and a factor of 0.8 after that, the choice among the three close actions gives up {at(close, PROPOSED, 'points_lost', 105):.2f} instead of {at(close, SHORT_PATIENCE, 'points_lost', 105):.2f} points at 105 rollouts. On the other trees this changes little.

## Does it hold on other trees?

{other_trees_table(data)}

> [!CAPTION] Table 8. Points given up after 30, 105 and 400 rollouts, today and proposed. The last six kinds of trees are "like CIFAR-10, luck up and down" with one property changed.

**Answer: yes, on ten of the eleven kinds it is better or equal with every number of rollouts.** The exception is the ordinary action with excellent children. There today's search chooses the right action more often with up to 200 rollouts ({at(hidden, 0, 'share_right', 105):.0%} against {at(hidden, 1, 'share_right', 105):.0%} with 105), because it looks below the actions sooner. Only with 400 the proposed one is ahead ({at(hidden, 1, 'share_right', 400):.0%} against {at(hidden, 0, 'share_right', 400):.0%}). With few rollouts a search cannot score every root action and look deep as well.

The exact values matter little. Of {len(random_setups)} random combinations tried on separate trees, {better_than_today:.0%} were better than today's. The proposed ones gave up {proposed_average:.0%} of what today's give up there; {better_than_proposed or 'none'} of the random ones did better. Of 16 combinations close to the proposed one, {sum(loss < min(finalists) + .03 for loss in finalists)} were within 3 percentage points of the best, the proposed one among them.

## Do the recorded simulations agree?

For every recorded root action with two or more children, one child was hidden. Then the action was scored without it, and this score was compared with the hidden child.

{prediction_table(data)}

> [!CAPTION] Table 9. Correlation between the score of a root action and the score of its hidden child, inside one simulation; higher is better. Recorded: the 18 simulations of Experiment 023. Generated: the same check on groups of 18 generated simulations, mean ± standard deviation of the groups.

**Answer: yes, and they say that children should count even less.** An action's own score predicts a hidden child as well as on the generated trees ({recorded['Own score only']:.2f} and {generated['Own score only']:.2f}). Its other children say almost nothing ({recorded[only_others]:.2f} instead of {generated[only_others]:.2f}), and the old rule is worse than the own score alone. This is why the proposed weight is 0.25, although 0.5 finds an action with excellent children more often (Table 7). With 18 simulations this is a hint, not proof.

## Why did more rollouts look worse in Experiment 022?

**Chance is enough to explain it.** On trees like CIFAR-10, today's search gains only {chance['mean_points_gained'][2]:.2f} points when it goes from 16 to 30 rollouts, and a single simulation chooses a worse action with 30 than with 16 in {chance['one_run_is_worse'][2]:.0%} of the cases. The mean of two runs, as in Experiment 022, is worse in {chance['two_runs_are_worse'][2]:.0%}. There the first simulation of seed 2 did what it should: with more rollouts it found an action with a better own score (0.445 instead of 0.440). That action led to a smaller network and a worse run.

So there is a second problem that no setting of the search can solve: **the score after 10 epochs hardly tells which action leads to a good network.** In Experiment 022 two first actions with almost the same score (0.440 and 0.447) led to runs that ended at 0.804 and 0.685 on average. The search can only be as good as this score.

## Summary

- **No error in the final choice.** It takes the highest score. Two other things are wrong: most root actions are never scored, and a single child counts too much.
- **Explore weight 3 is the largest problem.** With 300 and the same 30 rollouts the search gives up {at(cifar, MORE_ROOT_ACTIONS, 'points_lost', 30):.2f} instead of {at(cifar, TODAY, 'points_lost', 30):.2f} points on trees like CIFAR-10.
- **The old rule for children makes more rollouts harmful** when every root action is scored and some children are terrible. Passing scores from parent to parent does not change that; a limit on each bad child does. Good children count best without a limit.
- **With both changed, more rollouts do what they should** where there is something left to find. With 400 rollouts the search finds the good action in {at(bad, PROPOSED, 'share_right', 400):.0%} instead of {at(bad, TODAY, 'share_right', 400):.0%} of the trees with terrible children, and the right one of the three close actions in {at(close, PROPOSED, 'share_right', 105):.0%} already with 105 (today {at(close, TODAY, 'share_right', 105):.0%}).
- **Scoring every root action first has a price:** an ordinary action that leads to a few excellent children is found later.
- **The first rollouts count most.** On trees like CIFAR-10 almost all of the gain comes from scoring every root action once; more rollouts bring little there. With one rollout per root action nothing is left for the children, so the rule for children only matters with 2 or 3 rollouts per root action.

| Setting | Today | Proposed |
| --- | ---: | ---: |
| Explore weight | 3 | 300 |
| Level influence | 2 | 0 |
| Child score weight | 0.5 | 0.25 |
| Temperature | 0.2 | 0.12 |
| Visits before the chance falls, and the factor | 3, 0.5 | 8, 0.8 |
| Rollouts per root action | 1 | 1 when the children say little, as on CIFAR-10; 2 to 3 to look deeper |
| Most rollouts of one simulation | 30 | 100 |
| Rule for children | old rule | new rule |
| Bad child limit | – | 3 |

> [!CAPTION] Table 10. The proposed settings. The limit of 30 rollouts has to go up because the networks allowed up to {most_possible} root actions. The new rule replaced the old one in the library; all other rows are settings to pass to the search.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("chart", nargs="?", choices=sorted(CHARTS), help="draw only this chart")
    chosen = parser.parse_args().chart
    data = snapshot_of_run()
    check_claims(data)
    for name, (draw, file_name) in CHARTS.items():
        if chosen in (None, name):
            draw(data)
            print(f"wrote {(ASSETS / file_name).relative_to(ROOT)}")
    if chosen is None:
        REPORT.write_text(report(data), encoding="utf-8")
        SNAPSHOT.write_text(json.dumps(data, indent=1), encoding="utf-8")
        print(f"wrote {REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
