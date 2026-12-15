# MCTS prescore: how values are normalized

Design proposal for the new search `MCTS_2_PRESCORE`. Nothing here is implemented yet.
It belongs to the task note [MCTS_Prescore_analysis.md](MCTS_Prescore_analysis.md).

## Short version

- Every score the search uses is turned into a **relative score**: how far the action is above a typical
  action of the same search, counted in spreads of that search. 0 is a typical action, +1 is one spread better.
- The memory between searches stores only relative scores, so searches of different generations can be averaged.
- The prescore is a prediction of the relative score an action will get. So a prescore and a measured score
  are in the same unit and can compete.
- Everything else keeps raw scores, as Monte Carlo 2 does: the final choice, the finalists, the board.

## The problem

When the tree picks the next child, three kinds of numbers meet:

| Number | Example (network near 40% accuracy) |
| --- | --- |
| Measured score of a visited child | 0.40 to 0.42 |
| Prescore of an unvisited child, first idea (`0.1 × type mean + 0.1 × layer mean + noise`) | about 0.10 |
| Exploration term `ucb_c × ln(N) / n` | about 1 and more |

With raw numbers they do not fit together:

1. **The first measured action wins forever.** It has 0.40, every unvisited action has about 0.10. The search
   measures it again, then expands it and goes down its subtree. No second root action is ever measured.
2. **The opposite fails too.** If the prescore is made larger than the measured scores, every unvisited action
   wins, all actions are measured once, and nothing is saved.
3. **The exploration term is far larger than the differences between scores** (0.02 or less), so it decides alone.
4. **Raw scores of different searches do not compare.** A mean over earlier searches then mostly says when an
   action was measured, not how good it is.

Point 4 in numbers, from the runs without a filter of `exp023_action_filter_default.py`:

| Runs | Change of the median score from one search to the next | Best minus median inside a search | Best minus median, first and last search |
| --- | ---: | ---: | --- |
| MNIST, 8 runs | 0.035 | 0.125 | 0.055 → 0.201 |
| TinyStories, 4 runs | 0.0048 | 0.0004 | 0.00175 → 0.00012 |
| CIFAR-10, 1 run | 0.045 | 0.034 | between 0.014 and 0.051 |

So both the level and the spread of the scores change during a run, and differently on every task. One
measurement is also noisy: in Experiment 013 (CIFAR-10) the same action scored three times with other training
seeds differed by 3 to 5 points, about as much as the best action differs from a typical one.

## The relative score

```
relative score = (score − level) / spread          cut to the range −3 … +3
```

- **level**: the median score of the measured actions it is compared with (the measured children of one node).
- **spread**: how far these scores lie apart: `max(1.4826 × MAD, (best − level) / 3)`.
  MAD is the median distance from the level. The first part is a spread that ignores outliers. The second part
  keeps the best action inside +3 when most actions score almost the same.
- When all scores are equal, every relative score is 0.

How to read it:

| Relative score | Meaning |
| ---: | --- |
| 0 | a typical action of this search; also what an action with no history gets |
| +1 | one spread better (better than about 84% of the actions when the scores are bell-shaped) |
| +2 | better than about 98% |
| −3 | failed, for example a deletion that broke the network |

Why this form: the level removes the drift between searches, the spread removes the change of scale, and the cut
keeps one failed action from spoiling a mean.

## Where it is used

| When | What is turned into a relative score | Level and spread come from |
| --- | --- | --- |
| 1. End of a search | the mean value of every measured root action, for the memory | all measured root actions of that search |
| 2. Building the tree | nothing new: the prescore is built from the memory, which is already relative | the memory |
| 3. Picking a child | the mean value of every measured child of the node | the measured children of that node so far |

### 1. End of a search: what goes into the memory

- For every measured root action: the relative score of its mean value. This is the same value Monte Carlo 2
  hands to an action filter today.
- It is stored under the action's type, under the layers it names, and under its place (the type at these layers).
  The memory keeps means over searches. No history means 0.
- Raw scores are never stored. The spread of the search in raw units is stored once, for the parameter term below.
- How old entries fade and how names of deleted layers are removed is a separate question (the memory design).

### 2. Building the tree: the prescore

```
prescore = prescore_weight_action_type × T
         + prescore_weight_layer       × L
         + prescore_weight_place       × P
         + prescore_weight_parameters  × parameter term
         + prescore_noise × random(−1, 1)
```

- `T`, `L`, `P` are the remembered mean relative scores of the action's type, its layers and its place.
- **The weights now have a plain meaning:** how much of a remembered advantage we expect to repeat. 0.1 means 10%.
  The old filter replays measured that a place repeats its score with a correlation of 0.40 and that types
  carry almost no signal, so the place weight is the one that should be large. The right weights are the slopes
  of a regression on recorded searches (open question 5).
- **Parameter term:** the exact change of the score that the parameter count causes, divided by the remembered
  spread. The score's parameter part is `weight_countW × 1 / (1 + 1e-6 × parameters) / (sum of the weights)`;
  the term is this part for the network after the action minus this part for the current network. It is
  negative for an action that adds parameters. With `weight_countW ≤ 0` the real score ignores size, and the
  term is 0. With weight 1 the prescore charges exactly what the real score will charge. To avoid counting it
  twice, the memory stores relative scores without their parameter part. It needs the parameter count of every
  root action, so every action is applied to a copy once; this cost must be measured.
- **Noise:** on a scale from −3 to +3, 0.01 only breaks ties. Actions with the same prescore stay in the random
  order that cycles through the action types, as in Monte Carlo 2.
- **First search:** there is no memory, every prescore is 0, and the order is Monte Carlo 2's own random order.

### 3. Picking a child

- **Warm-up.** The first `prescore_warmup_actions` children of a node are measured in prescore order, with no
  competition. Level and spread need several measured actions before they mean anything.
- **After the warm-up** every child gets one number, with the formula of Monte Carlo 2:

```
V               = (v × prescore + n × relative score of its mean value) / (v + n)
selection value = V + ucb_c × ln(N) / (v + n)
```

  `n` is the child's visits, `N` the parent's visits, `v` is `prescore_virtual_measurements`: the prescore counts
  like `v` earlier measurements. An unvisited child has `n = 0`, so its value is its prescore plus the
  exploration term. It is not infinite any more. With `v = 0` the rule is Monte Carlo 2's rule again.
- Level and spread are computed again from the node's measured children each time a child is picked.

**What `ucb_c` means now.** With one virtual measurement, a new action is picked before a once-measured one,
unless the measured one's `V` is higher than the new action's prescore by more than `ucb_c × ln(N) / 2`. `V` of
a once-measured action is the mean of its prescore and its relative score, so this gap is rarely above 1.5.

| `ucb_c` | Gap needed after 8 rollouts | After 25 | After 50 | What the search does |
| ---: | ---: | ---: | ---: | --- |
| 2 (library default) | 2.08 | 3.22 | 3.91 | almost never measures twice: close to "the best K actions by prescore, once each" |
| 1 | 1.04 | 1.61 | 1.96 | measures twice only a clear leader (near +3), mostly right after the warm-up |
| 0.5 | 0.52 | 0.80 | 0.98 | measures the leaders again and starts to go deeper |

So `ucb_c` is the knob between a wide and a deep search, and it means the same on every task.

## Example with numbers

The network is near 40% accuracy, the list has 300 actions, the budget is 50 rollouts, `ucb_c` is 1.

After the warm-up of 8 actions:

| Action | Prescore | Measured score | Relative score |
| --- | ---: | ---: | ---: |
| A | +1.2 | 41.4% | +1.21 |
| B | +1.0 | 40.6% | −0.94 |
| C | +0.9 | 41.9% | +2.56 |
| D | +0.8 | 40.9% | −0.13 |
| E | +0.8 | 41.1% | +0.40 |
| F | +0.7 | 40.3% | −1.75 |
| G | +0.7 | 41.0% | +0.13 |
| H | +0.6 | 40.8% | −0.40 |

Level 40.95%, spread 0.37 points. The best unvisited action, I, has prescore +0.6.

| Rollout | C | A | I (not measured yet) | Picked |
| --- | ---: | ---: | ---: | --- |
| 9 | (0.9 + 2.56) / 2 + 1.04 = 2.77 | (1.2 + 1.21) / 2 + 1.04 = 2.25 | 0.6 + 2.08 = 2.68 | C, measured a second time |
| 10, after C scored 41.5% (mean 41.7%, relative +2.02) | (0.9 + 2 × 2.02) / 3 + 0.73 = 2.38 | 1.21 + 1.10 = 2.31 | 0.6 + 2.20 = 2.80 | I, a new action |

The search confirms the leader once and then goes on to new actions. With raw numbers, A (0.414) would beat every
prescore (about 0.10) in every rollout.

## What stays as in Monte Carlo 2

- A node keeps its raw value and its visit count. The relative score is computed only when a child is picked and
  when the memory is written.
- The final choice, the finalists on the whole validation set, the board and the rollout itself use raw scores.
- Without memory (first search) the search is Monte Carlo 2 with a cap on the rollouts.

## Parameters

| Name | Start value | Meaning |
| --- | ---: | --- |
| `prescore_weight_action_type` | 0.1 | share of the type's remembered relative score that is expected to repeat |
| `prescore_weight_layer` | 0.1 | the same for the layers the action names |
| `prescore_weight_place` | 0.4 | the same for the type at these layers (not in the task note; from the measured 0.40) |
| `prescore_weight_parameters` | 1.0 | 1: exactly the size pressure of the real score; 0: ignore size |
| `prescore_noise` | 0.01 | tie-break, in relative-score units |
| `prescore_virtual_measurements` | 1 | how many real measurements the prescore counts as |
| `prescore_warmup_actions` | 8 | children of a node measured before competition starts |
| `prescore_relative_score_limit` | 3 | the cut of the relative score |
| `ucb_c` (exists) | 2 | 2 is wide; 0.5 and lower re-measure and go deeper |

## Other ways considered

| Way | Why not |
| --- | --- |
| Rank inside the search, as `ActionBudgetFilter` uses | Needs many measured actions before it means anything: the first measured child is always "the middle". It also forgets how far ahead the best action is. The relative score is the same idea with the distances kept. |
| Smallest to largest mapped to 0–1 (MuZero does this in its tree) | One failed action stretches the range and pushes all normal actions together. |
| Share of the gain, `(score − median) / (best − median)`, the unit of the Experiment 020 report | The best action is always exactly 1, so the tree cannot see whether it is far ahead or barely ahead. It is kept as the lower limit of the spread. |
| Advantage over "no action": score the unchanged network once per search and subtract it | The level is known before any action is measured and does not depend on which actions were picked. It costs one training per search, and we do not know whether typical actions lie near it. Open question 3. |

## Open questions

These need recorded searches with the score of every action. The exp023 logs do not have them.

1. **Which spread is stable?** Compare the spread above with the spread of the better half only and with the
   gain. The right one makes the relative scores of one place agree best between two searches.
2. **How long must the warm-up be?** 8 is a guess.
3. **Is the median of the measured actions a good level?** The measured actions are picked by prescore, so their
   median is above the median of all actions. The alternative is the "no action" measurement.
4. **Deeper nodes.** Monte Carlo 2 adds the raw values of deeper nodes to a child's mean, and deeper nodes were
   trained longer. Relative scores do not change this. It matters only when the tree goes deep.
5. **The weights.** Fit them as regression slopes of the next search's relative score on `T`, `L` and `P`. If
   all slopes are near 0, the memory predicts nothing and the idea should stop there.
6. **Grow and shrink actions on one layer** may point in opposite directions: where deleting hurts, adding may
   help. The layer mean may need one value per direction.
7. **What to log.** Per search: level, spread, and for every measured action its prescore and its relative
   score. Their correlation is the direct test of whether the prescore predicts anything.
