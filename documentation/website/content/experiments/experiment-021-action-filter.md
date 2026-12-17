# Experiment 021: which action filter cuts the search the most without losing quality

## Context

After every generation the search trains every action the network allows, to pick one. The list of actions grows with the network, and the search time grows with it. A **filter** shortens the list before the search, with what earlier searches measured. This experiment checks which of the library's four filters cuts the most actions without making the grown model worse.

> [!NOTE] The result: no filter becomes the default. `ActionBudgetFilter` cuts 86% of the actions and kept the quality on TinyStories, but one of its four runs there ended clearly worse, and it failed the one CIFAR-10 run that finished. The two place ban filters cut 37% and 39% with no measurable loss. All filters stay off by default.

## Setup

The experiment tests four filters in three ways. The two place ban filters are compared with a full search from the same saved CIFAR-10 models. Then all four filters, in 80 settings, watch the searches of runs without a filter and say what they would have kept. Last, the filter that cut the most is switched on in whole runs: four seeds on a small TinyStories language model and one seed on CIFAR-10.

| Filter | What it does |
| --- | --- |
| `ActionBudgetFilter` | keeps at most a fixed number of actions (64): half are the places that scored best before, the rest are spread over the other places |
| `PlaceBanWithinTypeFilter` | inside each action type, the places that scored worst sit out the next searches |
| `PlaceBanFilter` | the places that scored worst over all action types sit out the next searches |
| `ActionTypeBanFilter` | the action types that scored worst sit out the next searches |

> [!CAPTION] Table 1. The four filters. A place is one action type at one position in the network.

Two numbers describe a filter. **Actions cut** is the share of the allowed actions it did not pass to the search. **Quality lost** is how much worse the grown model ends than with a search of every action, from the same start.

Why these designs and not simply whole runs with and without a filter: that was tried first, and whole runs differ too much from seed to seed. Over 48 MNIST seeds `PlaceBanWithinTypeFilter` changed test accuracy by −4.1 points, with a 95% interval from −10.0 to +1.6. So the ban filters are judged from the same saved models, and the whole runs on TinyStories are judged by a limit set before them.

| Setting | Paired check, CIFAR-10 | Whole runs, TinyStories | Whole runs, CIFAR-10 |
| --- | --- | --- | --- |
| Start | residual network, saved before each of 9 searches of 3 runs without a filter | language model of 2 blocks at width 8 (17,368 parameters, 279 actions) | the network of the CIFAR-10 growth regression (904 parameters) |
| Training | one generation of 20 epochs after each chosen action | 8 generations of 10 epochs, AdamW at 0.003 | 10 generations of 20 epochs |
| Search | Monte Carlo 2, 30 seconds per searched action | trains every action it is given once: 2 epochs on 8,000 windows, scored by validation loss | trains every action it is given once: 5 epochs on 10% of the training images |
| Compared | no filter, the two place ban filters | no filter, one random action, `ActionBudgetFilter` (64 actions) | no filter, one random action, `ActionBudgetFilter` (16 actions) |
| Seeds | 27 saved models | 4 | 1 of 3 planned |

> [!CAPTION] Table 2. The three tests. "One random action" applies an allowed action picked at random after each generation, with no search and no filter. On CIFAR-10 the budget is 16 because its lists are short. Everything ran on a CPU, in 60 hours of training.

## Do the place ban filters cost accuracy?

**What we check: from the same saved model, does a search with a place ban filter choose an action that trains as well as the choice of a full search?**

| Filter | Actions cut | Search time saved | Accuracy lost, points (95% interval) |
| --- | ---: | ---: | ---: |
| `PlaceBanWithinTypeFilter()` | 37% | 37% | +0.21 (−0.23 to +0.79) |
| `PlaceBanFilter()` | 39% | 39% | +0.05 (−0.61 to +0.73) |
| worst 40% of the actions by their own last score (removed) | 37% | 34% | +0.55 (−0.18 to +1.43) |

> [!CAPTION] Table 3. CIFAR-10, 27 saved models, one search per filter from each. "Accuracy lost" is the validation accuracy of the full search's choice minus the filter's choice after one generation of training (positive: the filter is worse), with a 95% interval.

**Answer: no measurable loss.** Both place ban filters cut more than a third of the actions and of the search time, and their accuracy loss is inside the noise: both intervals contain zero. The interval still leaves room for a loss of up to 0.8 points. A third filter, which cut the actions with the worst last score of their own, lost the most and was removed from the library.

## How long do the action lists get?

**What we check: how many actions does a language model allow as it gets deeper, and how many does each filter pass on?**

![Action lists](/assets/experiments/021-lists.png)

> [!CAPTION] Figure 1. Actions passed to the fifth search (log scale) by the depth of the language model, width 8, each filter with the library's settings. Black: all actions, without a filter.

**Answer: very long, and only the budget filter stops the growth.** A language model of 2 blocks allows 279 actions, one of 12 blocks 8,149. The ban filters leave out a share of the list, so what they pass on still grows with the network. The budget filter always passes 64.

## Which filter loses the least for its cut?

**What we check: on the same searches, how much of the search's gain does each filter setting lose, and how many actions does it cut?**

In the TinyStories runs without a filter, 80 settings of the four filters watched all 28 searches. A full search scores every action, so every setting is graded on the same searches. The **lost share** is 0 when the filter kept the best action and 1 when the best action it kept is no better than a typical one.

![Watched settings](/assets/experiments/021-watching.png)

> [!CAPTION] Figure 2. TinyStories, 28 searches of 4 runs without a filter: one filled dot per watched setting, colored by filter. X: actions cut. Y: lost share of the search's gain. Hollow dots: what a cut of the same size loses when it ignores the scores. Low and to the right is best.

| Filter | Settings | Actions cut | Lost share | Lost by a cut of the same size that ignores scores |
| --- | --- | ---: | ---: | ---: |
| `ActionBudgetFilter` | `max_actions=64, best_scored_share=0.5` (library) | 84% | 0.017 | 0.247 |
| `ActionBudgetFilter` | `max_actions=16, best_scored_share=0` (cuts the most) | 96% | 0.234 | 0.485 |
| `PlaceBanWithinTypeFilter` | `ban_fraction=0.5, ban_searches=3, max_banned_fraction=0.6` (library) | 40% | 0.015 | 0.061 |
| `PlaceBanWithinTypeFilter` | `ban_fraction=0.75, ban_searches=5, max_banned_fraction=0.9` (cuts the most) | 57% | 0.034 | 0.159 |
| `PlaceBanFilter` | `ban_fraction=0.4, ban_searches=3, max_banned_fraction=0.6` (library) | 40% | 0.000 | 0.068 |
| `PlaceBanFilter` | `ban_fraction=0.75, ban_searches=5, max_banned_fraction=0.9` (cuts the most) | 59% | 0.046 | 0.178 |
| `ActionTypeBanFilter` | `ban_fraction=0.5, ban_searches=1` (library) | 40% | 0.029 | 0.082 |
| `ActionTypeBanFilter` | `ban_fraction=0.75, ban_searches=3` (cuts the most) | 74% | 0.083 | 0.358 |

> [!CAPTION] Table 4. The same searches as Figure 2: each filter with the library's settings and with its setting that cut the most.

**Answer: the budget filter.** With 64 actions it cut 84% of the actions and lost 0.017 of the gain, where a cut of the same size that ignores the scores loses 0.247. The place ban filters lose as little, but no setting of them cut more than 59%. `ActionTypeBanFilter` lost more than the place filters at the same cut, and it left whole kinds of actions out of a search.

**What goes on:** `ActionBudgetFilter` with 64 actions goes on to whole runs. The place ban filters were not run there, because they could not win on the size of the cut; the judgement of their quality is the paired check above. `ActionTypeBanFilter` is dropped.

## Does the budget filter keep the quality in whole TinyStories runs?

**What we check: with the filter switched on, do runs end as well as runs with a full search of the same seed?**

![TinyStories runs](/assets/experiments/021-real-runs.png)

> [!CAPTION] Figure 3. TinyStories, 4 seeds of each: full search (black), one random action (gray) and the budget filter (blue). Top: next-token loss, training (bold, mean of the seeds) and validation (dotted, every seed). Bottom: parameters of every seed. Gray vertical lines are generation boundaries (10 epochs per generation); a search follows each one.

| Filter | Seed | Validation loss: no filter | With the filter | Lost | Parameters: no filter | With the filter | Actions searched | Hours: no filter | With the filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ActionBudget(max_actions=64, best_scored_share=0.5)` | 1 | 3.1334 | 3.3351 | +0.2016 | 41,506 | 28,144 | 448 of 4,075 | 12.1 | 1.8 |
| `ActionBudget(max_actions=64, best_scored_share=0.5)` | 2 | 3.1603 | 3.1408 | −0.0196 | 39,994 | 40,466 | 448 of 2,510 | 7.3 | 2.0 |
| `ActionBudget(max_actions=64, best_scored_share=0.5)` | 3 | 3.1386 | 3.1231 | −0.0156 | 40,936 | 42,150 | 448 of 2,310 | 7.8 | 2.0 |
| `ActionBudget(max_actions=64, best_scored_share=0.5)` | 4 | 3.1338 | 3.1314 | −0.0025 | 40,936 | 41,506 | 448 of 3,653 | 10.0 | 2.0 |
| **`ActionBudget(max_actions=64, best_scored_share=0.5)`** | **seeds: 4** | | | **+0.0410** | | | **86% cut** | **9.3** | **2.0** |

> [!CAPTION] Table 5. Every run with the budget filter next to the run without a filter of the same seed. Validation loss is the mean of a run's last 3 epochs; "Lost" is positive when the filtered run ended worse.

**Answer: yes on average, but not on every seed.** First the limit. With a full search the runs ended at validation loss 3.1416; with one random action per generation in place of the search, at 3.6143. So the search is worth 0.4728, and a filter keeps the quality when it loses at most a tenth of that, 0.0473. The budget filter lost 0.0410 on average while searching 14% of the actions, and a run took 2.0 hours in place of 9.3. When a filtered run ended, the run without a filter of the same seed was still 0.1385 behind it.

Seed 1 is the exception: it lost 0.2016. The two runs parted after generation 1: the search without a filter applied `AddNeurons steps.1.out_proj -> 1.5` (39,018 parameters), the filtered search applied `ResidualBlockAction duplicate -> add_3` (26,448 parameters). The filtered run never caught up. The run files do not show whether the filter left that action out or the search scored it lower. On the other 3 seeds the filter cost nothing. Smaller budgets (32 and 16 actions) were planned and not run: the time did not cover them.

## Does it hold on CIFAR-10?

**What we check: does the budget filter also keep the quality on the CIFAR-10 growth run?**

![CIFAR-10 runs](/assets/experiments/021-cifar10-runs.png)

> [!CAPTION] Figure 4. CIFAR-10, seed 1: full search (black), one random action (gray) and the budget filter with 16 actions (blue). Top: accuracy, training (bold) and validation (dotted). Bottom: parameters (log scale). Gray vertical lines are generation boundaries (20 epochs per generation).

| Searched with | Seed | Validation accuracy | Parameters | Actions searched | Hours | Actions it applied |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| no filter (full search) | 1 | 72.5% | 38,672 | 325 of 325 | 8.0 | 4 × `WidenConv`, 3 × `AddSeqConvLayer`, 1 × `ResidualBlockAction`, 1 × `AddResConvLayer` |
| `ActionBudget(max_actions=16, best_scored_share=0.5)` | 1 | 59.0% | 6,664 | 143 of 430 | 2.5 | 5 × `AddSeqConvLayer`, 3 × `AddResConvLayer`, 1 × `WidenConv` |
| one random action (no search) | 1 | 80.5% | 358,960 | 9 of 280 | 11.4 | 4 × `AddSeqConvLayer`, 3 × `WidenConv`, 1 × `AddSeqLinearLayer`, 1 × `AddResConvLayer` |

> [!CAPTION] Table 6. The three CIFAR-10 runs. Validation accuracy is the mean of a run's last 3 epochs.

**Answer: no on the one seed that ran, but the evidence is weak.** With the filter the run ended 13.5 points lower (59.0% against 72.5%), which is over the 2 points the check allows. The filtered run stayed small: it chose more channels for a layer never, the full search 3 times, and it ended with 6,664 parameters against 38,672. Two things make this weak. It is one seed of the three planned. And on this seed one random action per generation ended at 80.5% with 358,960 parameters, 8.0 points above the full search: accuracy followed the size of the network, and the full search was not a good reference here. The filter's single choices were not the problem: watching the searches of the run without a filter, it kept the best action in 6 of the 8 searches it cut and lost 0.042 of the gain. The loss came from the path the filtered run took after its first different choice.

## Summary

![Cut and quality lost of every filter](/assets/experiments/021-summary.png)

> [!CAPTION] Figure 5. One row per filter that was switched on in real searches. Left: the share of the actions it cut. Right: the quality it lost against a full search, in the unit of its test; right of zero the filter is worse. For whole runs, dots are seeds, the colored line is their mean, the dashed line is the limit and the shaded zone is what the test allows. For the place ban filters, the dot is the mean over 27 saved models with its 95% interval.

| Filter | Tested on | Actions cut | Search time saved | Quality lost | Quality kept? |
| --- | --- | ---: | ---: | --- | --- |
| `ActionBudget(max_actions=64, best_scored_share=0.5)` | TinyStories, whole runs, 4 of 4 seeds | **86%** | 82% | +0.0410 validation loss (over the limit on 1 of 4 seeds) | yes |
| `ActionBudget(max_actions=16, best_scored_share=0.5)` | CIFAR-10, whole runs, 1 of 3 seeds | **67%** | 77% | +13.49 points of validation accuracy | no (seeds missing) |
| `PlaceBan()` | CIFAR-10, 27 paired searches | **39%** | 39% | +0.05 points of validation accuracy (−0.61 to +0.73) | yes |
| `PlaceBanWithinType()` | CIFAR-10, 27 paired searches | **37%** | 37% | +0.21 points of validation accuracy (−0.23 to +0.79) | yes |

> [!CAPTION] Table 7. Every filter that was switched on in real searches, by how much it cut. On TinyStories the quality is kept when the mean loss is at most 0.0473; in the paired check, when the 95% interval contains zero; on CIFAR-10, unless the run is more than 2 points worse.

**No filter becomes the default.** `ActionBudgetFilter` is the only filter that changes what a search costs: 86% fewer actions and a run of 2.0 hours in place of 9.3. It kept the quality on TinyStories on average, but its risk is one missed action early in a run, which cost one of four seeds 0.20 validation loss. It failed the one CIFAR-10 run, where the full search was itself beaten by random growth, so that failure says little.

The place ban filters are the safe choice for someone who wants a filter today: 37% to 39% fewer actions with no measurable loss. They were judged by a different test than the budget filter (one generation after each choice, not a whole run), so the two results do not compare directly.

Still open, because the time ran out: CIFAR-10 seeds 2 and 3, a larger language model, and smaller budgets.
