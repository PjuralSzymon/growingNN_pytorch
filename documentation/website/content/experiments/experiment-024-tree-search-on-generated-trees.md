# Experiment 024: why more rollouts did not help the Boltzmann tree search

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

| One simulation, on average | Recorded | Generated |
| --- | ---: | ---: |
| Root actions scored | 9.9 | 9.7 |
| Spread of the root scores (standard deviation) | 0.025 | 0.026 |
| Best minus second best root score | 0.006 | 0.007 |
| Best minus middle root score | 0.026 | 0.026 |
| Child minus its parent, mean | -0.014 | -0.013 |
| Child minus its parent, spread | 0.030 | 0.032 |
| Children that score below their parent | 64% | 63% |

> [!CAPTION] Table 2. Recorded: the 18 simulations of Experiment 023 (CIFAR-10). Generated: simulations with 28 rollouts and today's settings on trees like CIFAR-10. Scores are accuracies, 0.010 is one point.

"Today" means the final settings of Experiment 022 with the rule for children the library had then (the old rule). Every number below is the mean over 2,000 new trees, 1,000 in Table 8.

## Is there an error in the code?

| Suspicion | What the code did | Is it the problem? |
| --- | --- | --- |
| The final choice is drawn with the probabilities | No. Probabilities only decide where the next rollout goes. The final choice is the root action with the highest score; this is true in all 18 recorded simulations. | No |
| A score from level 4 goes straight into the root action | Yes. Every new score changes all candidates above it directly: the parent with weight 0.5, the next with 0.25, the root action with 0.125. It is not handed on from parent to parent. | No: both ways choose about equally well (Table 7) |
| Children can destroy the score of a good root action | Yes. Every new child moves its parent halfway to the child's score. After three children the action's own measurement counts only 12.5%. | **Yes** |
| A setting is wrong | Yes. With explore weight 3 most root actions are never scored. | **Yes, the largest part** |

> [!CAPTION] Table 3. The four suspicions, checked in the code and on the trees.

## Do more rollouts help?

![What the choice gives up with 16 to 400 rollouts on the four trees](/assets/experiments/024-rollouts.png)

> [!CAPTION] Figure 1. What the chosen root action gives up against the best one, in points of accuracy; lower is better. Each panel is one kind of tree with its own scale. Orange: today's settings. Green dashed: today's settings with explore weight 300 and level influence 0. Blue: the proposed settings with the new rule for children. The bands are two standard errors. Rollouts on a log scale.

**Answer: with today's settings they help, but slowly.** With them the search on trees like CIFAR-10 still gives up more after 200 rollouts (0.37 points) than the proposed one after 30 (0.26). When every root action is scored first but the children still count as today (green), more rollouts make the choice worse on the trees with terrible children: from 1.00 points at 50 rollouts to 2.25 at 400. With the proposed search more rollouts help on three of the four trees. On trees like CIFAR-10 there is almost nothing left to gain after 30 rollouts: the choice gives up 0.26 to 0.29 points between 30 and 200 rollouts, and 0.22 at 400.

| Rollouts | 16 | 30 | 50 | 70 | 105 | 200 | 400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Today | 27% | 44% | 60% | 73% | 93% | 97% | 98% |
| Only explore weight 300 | 30% | 43% | 84% | 95% | 97% | 98% | 98% |
| Proposed | 29% | 42% | 77% | 97% | 100% | 100% | 100% |
| Proposed, children ignored | 29% | 34% | 33% | 33% | 33% | 33% | 33% |

> [!CAPTION] Table 4. Three close actions: how often the search chose the right one of the three. "Children ignored" can only guess among them. With 30 rollouts all are about equal, because not even every root action is scored yet.

## Why is the best action often missed?

**Because it was never scored.** With explore weight 3 the search soon goes back to the actions it already knows and scores what is below them. The recorded CIFAR-10 networks allowed up to 75 root actions, and a simulation scored about 10: 24% of them.

| Simulation after generation | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Seed 10: possible root actions | 16 | 29 | 37 | 34 | 43 | 43 | 53 | 62 | 75 |
| Seed 10: scored | 9 | 13 | 9 | 10 | 10 | 9 | 11 | 11 | 8 |
| Seed 20: possible root actions | 16 | 22 | 30 | 39 | 33 | 41 | 49 | 49 | 58 |
| Seed 20: scored | 7 | 9 | 13 | 9 | 10 | 11 | 10 | 9 | 10 |

> [!CAPTION] Table 5. The two recorded runs of Experiment 023. Possible root actions: counted by applying the recorded actions to the starting network again. Scored: root actions that got at least one rollout.

| Explore weight | Root actions scored | Like CIFAR-10 | Like CIFAR-10, luck up and down | Three close actions | Good action, some terrible children |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 8 of 35 | 0.59 | 0.67 | 18.10 | 4.54 |
| 3 | 12 of 35 | 0.54 | 0.64 | 12.76 | 3.69 |
| 10 | 17 of 35 | 0.43 | 0.62 | 7.26 | 2.76 |
| 30 | 22 of 35 | 0.33 | 0.60 | 4.01 | 2.05 |
| 100 | 27 of 35 | 0.30 | 0.56 | 3.07 | 1.44 |
| 300 | 29 of 35 | 0.27 | 0.55 | 3.29 | 1.17 |

> [!CAPTION] Table 6. Only the explore weight changes; all other settings as today, level influence 0. 30 rollouts. Points given up, lower is better.

**Answer: scoring every root action once is worth more than looking deeper.** A high explore weight does this: new actions are tried first, and the search goes below the best ones when the root actions are used up. Level influence goes to 0 with it. It reads the score as an accuracy and tries fewer new actions the better the network is, so it makes the search narrowest in the late generations, where the most actions are possible.

## How much should a child count?

![Score of one action after each of its six children](/assets/experiments/024-one-unusual-child.png)

> [!CAPTION] Figure 2. An action with the own score 0.60 and six children, scored one after another. Five are normal; the fourth is terrible (0.30, left) or excellent (0.90, right). Orange: the old rule with weight 0.5. Blue: the new rule with weight 0.25 and limit 3. Gray crosses: the scores of the children.

With the old rule one terrible child pulls the action from 0.59 to 0.44, and two good children later it is still at 0.56. Such an action loses against one that was looked at only once. The last simulation of Experiment 022 (Table 4 there) shows it: the action with the best own score, 0.784, had 5 visits and was pulled down to 0.759. The simulation chose an action with 2 visits and the own score 0.776 instead.

The new rule keeps the idea that children count, in three steps:

1. **Compare with a normal child.** Most children score a little lower than their parent. Only the surprise counts: how much better or worse a child is than a normal child of this simulation.
2. **Limit bad surprises.** One bad child counts at most three typical differences of this simulation (bad child limit). A good child counts fully, because it shows that the action leads to something good.
3. **Count.** The own score counts 1 and each child 0.25 (child score weight), so the order does not matter and the own score is never washed out by the newest child.

| Rule for the scores below | Like CIFAR-10 | Like CIFAR-10, luck up and down | Three close actions | Good action, some terrible children | Ordinary action, some excellent children |
| --- | ---: | ---: | ---: | ---: | ---: |
| Children ignored | 0.26 → 0.24 → 0.24 | 0.55 → 0.54 → 0.54 | 3.79 → 3.53 → 3.53 | 1.15 → 0.68 → 0.68 | 9.44 → 9.45 → 9.45 |
| Old rule, weight 0.25 | 0.26 → 0.33 → 0.28 | 0.55 → 0.46 → 0.32 | 3.05 → 0.01 → 0.01 | 1.18 → 2.11 → 2.58 | 9.39 → 7.95 → 5.28 |
| Old rule, weight 0.5 | 0.27 → 0.35 → 0.36 | 0.55 → 0.47 → 0.41 | 2.70 → 0.09 → 0.14 | 1.19 → 2.28 → 2.48 | 9.35 → 7.65 → 6.67 |
| Old rule, parent by parent, weight 0.25 | 0.26 → 0.33 → 0.28 | 0.55 → 0.46 → 0.31 | 3.05 → 0.01 → 0.01 | 1.18 → 2.10 → 2.51 | 9.39 → 7.94 → 5.22 |
| Old rule, parent by parent, weight 0.5 | 0.27 → 0.35 → 0.36 | 0.55 → 0.47 → 0.42 | 2.70 → 0.11 → 0.15 | 1.19 → 2.28 → 2.56 | 9.35 → 7.62 → 6.62 |
| New rule without a limit, weight 0.25 | 0.26 → 0.29 → 0.23 | 0.55 → 0.44 → 0.27 | 3.35 → 0.00 → 0.00 | 1.15 → 1.89 → 2.40 | 9.44 → 8.39 → 4.99 |
| New rule without a limit, weight 0.5 | 0.26 → 0.30 → 0.24 | 0.55 → 0.43 → 0.25 | 3.21 → 0.00 → 0.00 | 1.16 → 2.17 → 2.59 | 9.41 → 7.67 → 4.33 |
| New rule, good children limited too, weight 0.25 | 0.26 → 0.29 → 0.22 | 0.55 → 0.45 → 0.28 | 3.43 → 0.01 → 0.00 | 1.15 → 0.46 → 0.23 | 9.44 → 8.70 → 6.89 |
| New rule, good children limited too, weight 0.5 | 0.26 → 0.30 → 0.23 | 0.55 → 0.44 → 0.25 | 3.31 → 0.00 → 0.00 | 1.16 → 0.52 → 0.22 | 9.43 → 8.37 → 6.23 |
| New rule, weight 0.25 | 0.26 → 0.29 → 0.22 | 0.55 → 0.45 → 0.28 | 3.36 → 0.01 → 0.00 | 1.15 → 0.45 → 0.21 | 9.44 → 8.37 → 5.17 |
| New rule, weight 0.5 | 0.26 → 0.30 → 0.23 | 0.55 → 0.43 → 0.26 | 3.22 → 0.00 → 0.00 | 1.16 → 0.51 → 0.22 | 9.41 → 7.66 → 4.31 |

> [!CAPTION] Table 7. Points given up after 30 → 105 → 400 rollouts, with the proposed settings and different rules for children. "Parent by parent": as the old rule, but a new score changes its parent, the changed parent changes its own parent, and so on. "Without a limit": the new rule without step 2. "Good children limited too": step 2 for both directions.

**Answer: children should count a little, and one bad child must not count too much.** Ignoring them is fine on trees like CIFAR-10, but it cannot solve the three close actions. Every rule without a limit gets worse with more rollouts on the trees with terrible children.

**Good children should not be limited.** Limiting them too changes nothing on the first four trees. On the last one it hides the action the simulation should find: after 400 rollouts it is chosen in 28% of the trees, and in 46% when good children count fully.

**The search also has to stay with good actions.** Today the chance of an action halves with every visit after the third, so the search leaves the best actions before it can be sure about them. With a full chance for 8 visits and a factor of 0.8 after that, the choice among the three close actions gives up 0.01 instead of 0.19 points at 105 rollouts. On the other trees this changes little.

## Does it hold on other trees?

| Tree | 30: today | 30: proposed | 105: today | 105: proposed | 400: today | 400: proposed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Like CIFAR-10 | 0.55 | 0.28 | 0.41 | 0.30 | 0.35 | 0.23 |
| Like CIFAR-10, luck up and down | 0.65 | 0.56 | 0.52 | 0.46 | 0.41 | 0.27 |
| Three close actions | 7.61 | 3.63 | 0.37 | 0.00 | 0.11 | 0.00 |
| Good action, some terrible children | 3.67 | 1.15 | 2.12 | 0.45 | 1.72 | 0.21 |
| Ordinary action, some excellent children | 8.87 | 9.48 | 7.82 | 8.41 | 5.97 | 5.09 |
| Only 15 root actions | 0.58 | 0.51 | 0.42 | 0.31 | 0.44 | 0.18 |
| 300 root actions | 0.70 | 0.65 | 0.57 | 0.54 | 0.47 | 0.48 |
| Children much worse (-0.05) | 0.90 | 0.56 | 0.88 | 0.46 | 0.50 | 0.27 |
| Children as good as the parent | 0.61 | 0.56 | 0.47 | 0.46 | 0.40 | 0.27 |
| Twice the luck | 0.93 | 0.86 | 0.75 | 0.69 | 0.60 | 0.44 |
| Half the luck | 0.47 | 0.32 | 0.36 | 0.26 | 0.31 | 0.19 |

> [!CAPTION] Table 8. Points given up after 30, 105 and 400 rollouts, today and proposed. The last six kinds of trees are "like CIFAR-10, luck up and down" with one property changed.

**Answer: yes, on ten of the eleven kinds it is better or equal with every number of rollouts.** The exception is the ordinary action with excellent children. There today's search chooses the right action more often with up to 200 rollouts (21% against 14% with 105), because it looks below the actions sooner. Only with 400 the proposed one is ahead (47% against 39%). With few rollouts a search cannot score every root action and look deep as well.

The exact values matter little. Of 150 random combinations tried on separate trees, 48% were better than today's. The proposed ones gave up 42% of what today's give up there; none of the random ones did better. Of 16 combinations close to the proposed one, 13 were within 3 percentage points of the best, the proposed one among them.

## Do the recorded simulations agree?

For every recorded root action with two or more children, one child was hidden. Then the action was scored without it, and this score was compared with the hidden child.

| The action is scored by | Recorded simulations | Generated simulations |
| --- | ---: | ---: |
| Own score only | 0.41 | 0.41 ± 0.10 |
| Old rule, weight 0.5 | 0.22 | 0.41 ± 0.11 |
| Old rule, weight 0.25 | 0.34 | 0.44 ± 0.10 |
| New rule, weight 0.25 | 0.38 | 0.46 ± 0.10 |
| Only its other children | 0.02 | 0.33 ± 0.12 |

> [!CAPTION] Table 9. Correlation between the score of a root action and the score of its hidden child, inside one simulation; higher is better. Recorded: the 18 simulations of Experiment 023. Generated: the same check on groups of 18 generated simulations, mean ± standard deviation of the groups.

**Answer: yes, and they say that children should count even less.** An action's own score predicts a hidden child as well as on the generated trees (0.41 and 0.41). Its other children say almost nothing (0.02 instead of 0.33), and the old rule is worse than the own score alone. This is why the proposed weight is 0.25, although 0.5 finds an action with excellent children more often (Table 7). With 18 simulations this is a hint, not proof.

## Why did more rollouts look worse in Experiment 022?

**Chance is enough to explain it.** On trees like CIFAR-10, today's search gains only 0.10 points when it goes from 16 to 30 rollouts, and a single simulation chooses a worse action with 30 than with 16 in 30% of the cases. The mean of two runs, as in Experiment 022, is worse in 39%. There the first simulation of seed 2 did what it should: with more rollouts it found an action with a better own score (0.445 instead of 0.440). That action led to a smaller network and a worse run.

So there is a second problem that no setting of the search can solve: **the score after 10 epochs hardly tells which action leads to a good network.** In Experiment 022 two first actions with almost the same score (0.440 and 0.447) led to runs that ended at 0.804 and 0.685 on average. The search can only be as good as this score.

## Summary

- **No error in the final choice.** It takes the highest score. Two other things are wrong: most root actions are never scored, and a single child counts too much.
- **Explore weight 3 is the largest problem.** With 300 and the same 30 rollouts the search gives up 0.27 instead of 0.56 points on trees like CIFAR-10.
- **The old rule for children makes more rollouts harmful** when every root action is scored and some children are terrible. Passing scores from parent to parent does not change that; a limit on each bad child does. Good children count best without a limit.
- **With both changed, more rollouts do what they should** where there is something left to find. With 400 rollouts the search finds the good action in 93% instead of 50% of the trees with terrible children, and the right one of the three close actions in 100% already with 105 (today 93%).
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

> [!CAPTION] Table 10. The proposed settings. The limit of 30 rollouts has to go up because the networks allowed up to 75 root actions. The new rule replaced the old one in the library; all other rows are settings to pass to the search.
