---
title: "Experiment 28: filtering the root actions of Monte Carlo 2"
---

## Purpose

Every search of Monte Carlo 2 (MC2) measures every root action the network allows. The list grows with the
network, and the search time grows with it. This branch adds a filter, `GroupBanFilter`, that leaves out the
action groups that scored worst in the last searches.

The experiment asks one question: **does the filter make the search faster without making the grown model
worse?** It is split into three parts:

1. Does the filter hide the best action from the search?
2. Does the action it picks lead to lower training, validation or test accuracy?
3. How does it change the search: actions searched, time, and visits per action?

## Result

On the same 27 searches (3 seeds × 9 saved states of CIFAR-10 runs), both settings of `GroupBanFilter`:

- searched **37–39% fewer root actions** (563 and 543 of 897) and cut **37–39% of the search time** (332 and
  319 minutes against 524);
- chose actions that trained to the **same accuracy as the no-filter choice**: the mean change is between
  −0.4 and −0.05 points on training, validation and test accuracy, and every 95% interval contains zero;
- gave each searched action as many visits as without a filter (3.8–4.0).

So the filter makes MC2 searches about a third faster at no measurable cost in accuracy. Any loss it may cause
is smaller than about 0.8 points of validation accuracy after one generation (the low end of the intervals).
A third filter tried in the same run, a recent-score cut, lowered training accuracy (−0.8 points, interval
below zero), and its code was removed.

## The filter

`GroupBanFilter` is in `growingnn/simulation/sim_action_filters/group_ban.py`. It is set with
`RunningConfig(sim_action_filter=GroupBanFilter())`, and MC2 calls it before and after every search.

After each search, the root actions are put into groups, and each group gets the mean score of its actions.

- **Group:** the action type plus the place in the network it acts on, for example
  `AddSeqConvLayer conv1 linear` (`action_group` in `growingnn/simulation/sim_action_filters/base.py`).
- **Ban:** the worst `floor(0.5 × n)` of the `n` scored groups sit out the next **3 searches**.
- **Ranking (default):** a group is ranked only against the other groups of the same action type, so every
  type is in every search. With `rank_within=None` all groups are ranked in one list.
- **Limit:** at most 60% of a type's groups are banned at once; a type with nothing left comes back whole.
- **New places:** groups that appear after the network changed have no score yet and are always searched.

Every ban runs out, and nothing is random.

## Setup

**Paired design.** Full growth runs differ a lot from seed to seed, and earlier two-seed comparisons could not
separate the filter from that noise. Here every comparison starts from the same saved model:

- **Phase A, reference runs:** MC2 without a filter, seeds 1–3. Before each of the 9 searches the model is
  saved, and after it the root actions, their scores and the chosen action.
- **Phase B, paired searches:** at every saved state, one search per arm with the same random seed. Before its
  search, a filter replays the reference run's earlier searches and sees only the scores of what it kept, so it
  filters as it would have on that path.
- **Phase C, one-generation check:** every distinct chosen action of a state is applied to the saved model and
  trained for one generation (20 epochs) with the same training seed.

| Arm | Filter |
| --- | --- |
| No filter | none; a second search from the same state |
| Group ban, within type (default) | `GroupBanFilter()` |
| Group ban, one ranking | `GroupBanFilter(ban_fraction=0.4, rank_within=None)` |
| Recent score 40% (removed) | each action's last search score, worst 40% of the whole list cut |

| Fixed setting | Value |
| --- | --- |
| Dataset, starter | CIFAR-10, residual stem starter |
| Training | 10 generations × 20 epochs, cosine learning rate, cutout |
| Search | MC2, CCS 10% simulation set, growth actions only, 5 scoring epochs (mean of last 2) |
| Search budget | 30 s per searched action, 300 s to 20 min |
| Device | CPU only, 8 threads |
| Units | 3 reference runs, 108 searches, 27 checks (54.6 hours) |

Because the budget is set per searched action, a filtered search gets less time, not more visits per action.

- Run script: `experiments/train_cifar10_exp028_filter_paired.py`
- Result data: `experiments/output/train_cifar10/runs/exp028_filter_paired/v1_cpu/` (`summary.json` and one
  file per unit)
- Charts and data snapshot: `documentation/website/scripts/generate_experiment_028_charts.py`, writing
  `documentation/website/data/experiments/experiment-028-action-filter.json`

## How the filter changes the search

![Actions searched, search time and visits per action for each arm](/assets/experiments/028-search.png)

*All 27 searches of each arm. Left: root actions searched, as a share of the actions generated. Middle: total
search time in minutes. Right: mean number of visits per searched action. The recent-score arm (pale red) was
removed after this run.*

| Arm | Actions searched | Search time | Time saved | Rollouts | Visits per action |
| --- | ---: | ---: | ---: | ---: | ---: |
| No filter | 897 of 897 | 524 min | — | 3,037 | 3.8 |
| Group ban, within type | 563 (63%) | 332 min | 37% | 2,146 | 4.0 |
| Group ban, one ranking | 543 (61%) | 319 min | 39% | 1,955 | 3.8 |
| Recent score 40% (removed) | 564 (63%) | 344 min | 34% | 2,057 | 4.0 |

![Actions searched and search time at each saved state](/assets/experiments/028-states.png)

*Mean of the 3 seeds at each of the 9 saved states. Left: root actions searched (the no-filter line is also the
number generated). Right: search time in minutes.*

The cut grows as the network grows: from none in the first search (no history yet) to about half of the 44
actions in the last ones. In the last search the no-filter search took 47 minutes on average, more than the
20-minute limit, because on the CPU each action still needs its minimum rollouts; the filtered searches took 25.

## Does the filter hide the best action?

| Arm | Reference choice cut | Same choice as the reference run | Choice trained best of the arms |
| --- | ---: | ---: | ---: |
| No filter | 0 of 27 | 3 of 27 | 11 of 27 |
| Group ban, within type | 7 of 27 | 2 of 27 | 13 of 27 |
| Group ban, one ranking | 9 of 27 | 1 of 27 | 12 of 27 |
| Recent score 40% (removed) | 8 of 27 | 3 of 27 | 8 of 27 |

"Choice trained best" counts the states where an arm's choice had the highest validation accuracy (mean of the
last 2 epochs) among the four arms and the reference run's choice (9 of 27 for the reference choice); ties count
for each arm that shared that action.

The filters left out the action the reference run chose in 26–33% of states. But that choice is not a fixed
"best action": a second search without a filter, from the same state, picked the same action in only 3 of 27
states. MC2's choice is mostly a noisy draw among several good actions, so leaving one of them out costs little.
The filters' choices trained best about as often as the no-filter choices.

## Does it cost accuracy?

![Accuracy change of each filter's choice against the no-filter choice](/assets/experiments/028-accuracy.png)

*Each filter's chosen action minus the no-filter repeat's chosen action, trained for one generation from the
same saved model with the same seed; mean over 27 states with a bootstrap 95% interval. Training accuracy is
the last epoch; validation is the mean of the last 2 epochs; test is after the last epoch. Dotted line: −0.5
points.*

| Arm (change against no filter, points) | Training | Validation (last 2 epochs) | Test |
| --- | --- | --- | --- |
| Group ban, within type | −0.42 (−0.91 to +0.04) | −0.21 (−0.79 to +0.23) | −0.14 (−0.81 to +0.51) |
| Group ban, one ranking | −0.21 (−0.68 to +0.27) | −0.05 (−0.73 to +0.61) | −0.06 (−0.75 to +0.60) |
| Recent score 40% (removed) | **−0.78 (−1.58 to −0.11)** | −0.55 (−1.43 to +0.18) | −0.54 (−1.45 to +0.26) |

For scale: the no-filter repeat itself differs from the reference run's choice by +0.39 points of validation
accuracy (−0.43 to +1.31). Repeating the same search moves the result as much as the group-ban filters do.

- Both group-ban settings are within the noise on every measure.
- The recent-score filter is the only one with a clear drop (training accuracy), so it was removed.
- The experiment set a strict target before the run: the 95% interval of the validation change should stay
  above −0.5 points. With 27 states neither group-ban setting reaches it (low ends −0.79 and −0.73), so a drop
  of up to about 0.8 points cannot be ruled out. The means are close to zero.

## How we got here

The filter took ten experiments (019–028). The scripts of 019–027 were removed from the branch once this
experiment replaced them; they are in commits `ba31b07` and `ad477ef`, and their run output stays in
`experiments/output/`.

| Step | Filter tried | Data | What we learned |
| --- | --- | --- | --- |
| Replays of recorded searches | type ban, champion rules, many group definitions | 6–10 recorded runs | Action types carry almost no signal. A place repeats its score (correlation 0.40 with the next search). Group by place. |
| 019 | type ban (worst 50% of types, 1 search) | MNIST, 3 seeds | 26% fewer actions; seed spread (30 points) far larger than the effect |
| 020 | type ban | CIFAR-10, 2 seeds (GPU) | 35% fewer actions; 82.4% / 72.9% against 76.1% / 75.6%; one search was left with 9 actions |
| 021, 022 | places, one ranking (worst 40%, 3 searches) | CIFAR-10 1 seed; MNIST 16 seeds | 41–42% fewer actions, 79.7% on CIFAR-10; but in replay a whole type was out of 65% of searches |
| 023, 025, 026 | places ranked inside each type (today's default) | MNIST, 48 paired seeds | 29% fewer actions, 16% less search time (p = 0.04); test −4.1 points (−10.0 to +1.6), all from runs that never added a conv layer (−0.65 points when both did) |
| 024 | today's default | CIFAR-10, 2 seeds (CPU) | 38% fewer actions; 81.6% / 73.6%: one seed better, one worse |
| Replay analyses | stronger settings, a fixed target size, grading by type and layer means | the 024 runs; 192 recorded runs | Stronger settings cut at most about 50%. Grading by mean scores was no better than a random cut. |
| 027 | recent score, at most 20 actions | CIFAR-10, 2 seeds (CPU) | 47% fewer actions, but test 69.7% / 68.2% and small models (22k parameters): the cap cut too much late in the run |
| Layer-mean grade (replay) | grade each action by the mean score of its layers | recorded runs | Spearman 0.13 with the search score: too weak to cut by |
| 028 | default, one ranking, recent score 40% | this page | Group ban: a third faster, same accuracy. Recent score: lower training accuracy |

Two lessons shaped this experiment:

- **Full growth runs cannot judge a filter with a few seeds.** Whether a run ever adds a conv layer decides its
  final accuracy, and that depends on noisy search scores, with or without a filter. Seeds and blocks of 16
  seeds disagreed by up to 13 points.
- **Comparing from the same saved model removes that noise.** The paired design measured differences of a few
  tenths of a point, which full runs could not.

## Limitations

- The accuracy check trains one generation after each choice, not a whole run. It shows that a choice is as
  good at that step; effects that only appear several generations later are not measured.
- 27 states from 3 seeds. A loss smaller than about 0.8 points cannot be ruled out.
- The reference runs ended at 66–70% test accuracy, lower than the earlier no-filter GPU runs of the same recipe
  (about 76%, Experiment 020). The reason was not checked; on the CPU a search completes fewer rollouts in the
  same time. The filter was tested on these states, not on better-trained ones.
- CIFAR-10 only. On MNIST the earlier 48-seed study found the same speed-up and no significant loss.
- The no-filter searches overran the 20-minute limit in the last state on the CPU, so the time saved there
  depends on the device.

## Conclusion

- **Keep `GroupBanFilter` for MC2.** It cuts the search time by about a third with no measurable accuracy cost.
- **The default (ranking inside each type) and one ranking (`ban_fraction=0.4, rank_within=None`) performed the
  same here.** One ranking was slightly better on every measure but within the noise; on MNIST it often took a
  whole action type out of a search. The default stays.
- **Do not grade actions by their own recent scores.** It was the only filter with a clear accuracy drop.

## Next experiments

- Run the paired check with more seeds, or on better-trained states (on the GPU), to narrow the interval below
  −0.5 points.
- Follow the paired states for two or three generations instead of one, to see whether a different choice
  matters later.
- Keep a group's score and ban when a layer insert renames its place; today such groups count as new and are
  always searched.
