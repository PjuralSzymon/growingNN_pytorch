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
- Charts of the earlier experiments (019–026): `documentation/website/scripts/generate_experiment_028_history_charts.py`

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

The filter took ten experiments (019–028). This section reports each of the earlier ones from its recorded run
results. Their scripts were removed from the branch once Experiment 028 replaced them; they are in commits
`ba31b07` and `ad477ef`, and their run output stays in `experiments/output/`.

| Experiment | Filter tested | Data | Main result |
| --- | --- | --- | --- |
| 019 | type ban | MNIST, 3 seeds | 26% fewer actions; seed spread far larger than the effect |
| 020 | type ban | CIFAR-10, 2 seeds (GPU) | 35% fewer actions; one seed better, one worse; a search with only 9 actions |
| 021 | place ban, one ranking | CIFAR-10, 1 seed (GPU) | 41% fewer actions, 79.7% test accuracy; seed 2 not run |
| 022 | type ban, place ban with one ranking | MNIST, 16 seeds | both lose 6–7 points to no filter, from a few failed runs |
| 023 | place ban inside each type (today's default) | MNIST, same 16 seeds | lowest of the four arms: 76.5% against 87.3% |
| 024 | today's default | CIFAR-10, 2 seeds (CPU) | 38% fewer actions; one seed better, one worse |
| 025, 026 | today's default | MNIST, 32 more seeds | the blocks disagree; over 48 seeds −4.1 points (−10.0 to +1.6), 16% less search time |
| 027 | recent score, at most 20 actions | CIFAR-10, 2 seeds (CPU) | 47% fewer actions, but small models and 68–70% test accuracy |
| 028 | default, one ranking, recent score 40% | this page | group ban: a third faster, same accuracy |

**Before the first run, replays.** Filter ideas were first replayed on recorded MC2 searches without a filter
(6–10 recorded runs), to see what each rule would have cut. Two facts came out: action types carry almost no
signal (each type wins about in proportion to how many actions it has), but a place repeats its score (the mean
score of a type at one place correlates 0.40 with its score in the next search). So groups moved from types to
places after Experiment 020.

**Recipes.** All MNIST runs start from `Medium1Conv2LinearMnistNet(channels=4, hidden_linear_size=16)` and train
10 generations × 2 epochs (Experiment 019: 5 × 2) on the CPU, with a 30-second MC2 search (3 scoring epochs, a
1,000-example simulation set). All CIFAR-10 runs use the recipe of Experiment 028 (residual stem starter, 10
generations × 20 epochs, 30 s per searched action, 300 s to 20 min). Each seed runs once per arm, so only the
filter differs. Test accuracy is after the last generation.

All charts in this section, and the data snapshot
`documentation/website/data/experiments/experiment-028-action-filter-history.json`, come from
`documentation/website/scripts/generate_experiment_028_history_charts.py`.

### Experiment 019: type ban on MNIST

**Question:** does banning the worst action types make the search faster without hurting the run?
**Filter:** after each search, the worst 50% of action types (by mean score) sit out the next search.
**Data:** `experiments/output/train_mnist/runs/exp019_group_ban_filter/v1`.

![Experiment 019: test accuracy of every run and actions searched per search](/assets/experiments/028-history-exp019.png)

*Left: test accuracy after the last generation, one point per seed; the black line is the arm mean; dotted line:
60%. Right: root actions searched in each of the 4 searches, mean of 3 runs.*

| Arm | Test accuracy, seeds 0, 1, 2 | Mean | Actions cut | Mean search time |
| --- | --- | ---: | ---: | ---: |
| No filter | 63.2%, 83.8%, 51.7% | 66.2% | 0% | 185 s |
| Type ban | 46.1%, 87.2%, 56.9% | 63.4% | 26% | 150 s |

The type ban searched 19% faster. In search 2 it searched only 7 actions on average, against 20 without a filter,
because half of the types were out at once. The seed spread (over 30 points) was far larger than the difference between the arms, so 3 seeds
could not judge accuracy.

### Experiment 020: type ban on CIFAR-10

**Question:** does the type ban hold on long CIFAR-10 runs? **Filter:** as in 019. **Data:**
`experiments/output/train_cifar10/runs/exp020_group_ban_filter/v1` (GPU). These no-filter and type-ban runs are
reused as the baselines of Experiments 021 and 024.

![Experiment 020: validation accuracy per epoch and actions searched per search](/assets/experiments/028-history-exp020.png)

*One row per seed. Left: validation accuracy at every training epoch. Right: root actions searched in each of the
9 searches.*

| Seed | Arm | Test accuracy | Parameters | Actions generated | Actions searched | Search time |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | No filter | 76.1% | 229,104 | 222 | 222 | 7,473 s |
| 1 | Type ban | 82.4% | 409,056 | 195 | 144 | 4,615 s |
| 2 | No filter | 75.6% | 24,472 | 235 | 235 | 7,018 s |
| 2 | Type ban | 72.9% | 15,240 | 465 | 288 | 7,148 s |

The type ban cut 35% of the actions and 19% of the search time. On seed 1 it was 6.3 points better, on seed 2 it
was 2.6 points worse. The training curves split only after the network grew differently (seed 1 from about epoch
90). In search 4 of seed 2 the type ban searched only 9 actions, because whole types were out: a ban by type can
hide every action of a kind at once.

### Experiment 021: place ban with one ranking on CIFAR-10

**Question:** do groups by place (type plus the layers it acts on) cut more safely than groups by type?
**Filter:** all places ranked in one list; the worst 40% sit out 3 searches, at most 60% banned at once.
**Data:** `experiments/output/train_cifar10/runs/exp021_place_ban_filter/v1` (GPU).

![Experiment 021: validation accuracy per epoch and actions searched per search](/assets/experiments/028-history-exp021.png)

*As in Experiment 020, with the place ban added (seed 1 only).*

| Seed | Arm | Test accuracy | Parameters | Actions generated | Actions searched | Search time |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | No filter | 76.1% | 229,104 | 222 | 222 | 7,473 s |
| 1 | Type ban | 82.4% | 409,056 | 195 | 144 | 4,615 s |
| 1 | Place ban, one ranking | 79.7% | 75,360 | 317 | 186 | 5,841 s |

The place ban cut 41% of the actions and 22% of the search time against no filter, and ended 3.5 points higher
with a third of the parameters. The run was stopped before seed 2, when another job started on the shared GPU, so
this is one seed.

### Experiment 022: three arms on 16 MNIST seeds

**Question:** with many seeds, do the type ban and the place ban keep accuracy? **Data:**
`experiments/output/train_mnist/runs/exp022_place_ban_many_seeds/v1`, seeds 0–15.

![Experiment 022: test accuracy of every run and actions searched per search](/assets/experiments/028-history-exp022.png)

*Left: test accuracy after generation 10, one point per seed; the black line is the arm mean; dotted line: 60%.
Right: root actions searched in each of the 9 searches, mean of 16 runs.*

| Arm (MNIST seeds 0–15) | Mean test accuracy | Runs under 60% | Actions cut | Mean search time | Mean parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| No filter | 87.3% | 1 | 0% | 606 s | 3,738 |
| Type ban | 80.5% | 3 | 29% | 520 s | 6,128 |
| Place ban, one ranking | 81.7% | 3 | 42% | 441 s | 3,903 |

Both filters searched faster, and the place ban cut the most. Both lost 6–7 points of mean accuracy, and the loss
came from a few runs far under 60%; the other runs ended between 75% and 96%. In replay, the one ranking
often put every place of one type among the worst, so a whole type was out of 65% of the searches.

### Experiment 023: place ban inside each type

**Question:** does ranking places only inside their own type, so every type stays in every search, keep the
speed and lose less? This is today's default `GroupBanFilter()`. **Data:**
`experiments/output/train_mnist/runs/exp023_within_type_ban/v1`, the same seeds 0–15; the other three arms are
the Experiment 022 runs.

![Experiment 023: four arms on MNIST seeds 0-15](/assets/experiments/028-history-exp023.png)

*As in Experiment 022, with the place ban inside each type added (blue).*

| Arm (MNIST seeds 0–15) | Mean test accuracy | Runs under 60% | Actions cut | Mean search time | Mean parameters |
| --- | ---: | ---: | ---: | ---: | ---: |
| No filter | 87.3% | 1 | 0% | 606 s | 3,738 |
| Type ban | 80.5% | 3 | 29% | 520 s | 6,128 |
| Place ban, one ranking | 81.7% | 3 | 42% | 441 s | 3,903 |
| Place ban inside each type | 76.5% | 5 | 24% | 528 s | 4,246 |

On these 16 seeds the new filter was the lowest, with 5 runs under 60%, although its cut was the gentlest
(24%). Experiments 025 and 026 ran more seeds to check whether this was real.

### Experiment 024: the default on CIFAR-10

**Question:** how does the default do on the CIFAR-10 recipe and seeds of Experiment 020? **Data:**
`experiments/output/train_cifar10/runs/exp024_within_type_ban/v2_cpu`. The first try on the GPU (`v1`) was
stopped when another program started on the GPU; the filter arm was rerun on the CPU, and the no-filter and
type-ban arms are the Experiment 020 GPU runs.

![Experiment 024: validation accuracy per epoch and actions searched per search](/assets/experiments/028-history-exp024.png)

*One row per seed. Left: validation accuracy at every training epoch. Right: root actions searched in each
search. The filter ran on the CPU, the other arms on the GPU.*

| Seed | Arm | Test accuracy | Parameters | Actions generated | Actions searched | Cut |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | No filter (GPU) | 76.1% | 229,104 | 222 | 222 | 0% |
| 1 | Type ban (GPU) | 82.4% | 409,056 | 195 | 144 | 26% |
| 1 | **Place ban inside each type (CPU)** | **81.6%** | 302,336 | 324 | 206 | 36% |
| 2 | No filter (GPU) | 75.6% | 24,472 | 235 | 235 | 0% |
| 2 | Type ban (GPU) | 72.9% | 15,240 | 465 | 288 | 38% |
| 2 | **Place ban inside each type (CPU)** | **73.6%** | 18,480 | 423 | 258 | 39% |

The filter cut 38% of the actions over both seeds and averaged 77.6% against 75.8% without a filter: one seed
5.5 points better, one 2.0 points worse, the same pattern as the type ban. On seed 1 the filter run grew a larger
network and generated more actions (324 against 222) but still searched fewer. Its search time is not compared,
because it ran on the CPU; there a search also completes fewer rollouts (seed 1: 310 against 408), so its scores
are noisier. Full runs on 2 seeds could not say whether the filter costs accuracy, which led to the paired design
of Experiment 028.

### Experiments 025 and 026: 32 more MNIST seeds

**Question:** was the loss of Experiment 023 real? The default and no filter ran again on two new blocks of 16
seeds. **Data:** `experiments/output/train_mnist/runs/exp025_within_type_more_seeds/v1` (seeds 16–31) and
`experiments/output/train_mnist/runs/exp026_within_type_third_block/v1` (seeds 32–47).

![Experiment 025: MNIST seeds 16-31](/assets/experiments/028-history-exp025.png)

*Experiment 025, seeds 16–31. Left: test accuracy, one point per seed; dotted line: 60%. Right: root actions
searched per search, mean of 16 runs.*

![Experiment 026: MNIST seeds 32-47](/assets/experiments/028-history-exp026.png)

*Experiment 026, seeds 32–47, as above.*

| Block | No filter | Filter | Filter − no filter | Runs under 60% (no filter / filter) | Actions cut | Search time (no filter / filter) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 023, seeds 0–15 | 87.3% | 76.5% | −10.8 | 1 / 5 | 24% | 606 s / 528 s |
| 025, seeds 16–31 | 86.4% | 88.7% | +2.2 | 1 / 0 | 24% | 748 s / 506 s |
| 026, seeds 32–47 | 85.3% | 81.6% | −3.7 | 2 / 3 | 23% | 682 s / 672 s |

The three blocks of 16 seeds disagree by 13 points, so one block cannot rank filters. Pooled over the 48 paired
seeds:

![The 48 paired MNIST seeds: test accuracy by block and actions per search](/assets/experiments/028-history-mnist48.png)

*Left: test accuracy of every run, by block of 16 seeds and pooled; the black line and the number above it are the
group mean; dotted line: 60%. Right: root actions in each search, mean of 48 runs. Grey: searched without a
filter. Blue dotted: generated in the filter runs. Blue solid: searched in the filter runs.*

| Measure (mean per run, 48 seeds) | No filter | Filter | Filter − no filter (95% interval) | p |
| --- | ---: | ---: | ---: | ---: |
| Root actions searched | 299 | 213 | −86 (−113 to −60) | < 0.001 |
| Search time | 679 s | 569 s | −110 s (−204 to +8) | 0.04 |
| Run time | 945 s | 847 s | −98 s (−206 to +44) | 0.14 |
| Parameters after the run | 4,431 | 6,526 | +2,095 (+20 to +4,649) | 0.08 |
| Test accuracy | 86.3% | 82.3% | −4.1 points (−10.0 to +1.6) | 0.18 |
| Median test accuracy | 91.2% | 90.5% | | |
| Runs under 60% | 4 of 48 | 8 of 48 | | |
| Test accuracy, 37 seeds where both added a conv layer | | | −0.65 points (−2.0 to +0.7) | 0.36 |

Intervals are bootstrap intervals over the seed pairs; p-values are sign-flip tests of the paired difference.

The cut grows with the run, from 9% in search 2 to 31% in search 9. A run's final accuracy depends mostly on
one event: whether the search ever picks an action that adds a conv layer (`AddResConvLayer` or
`AddSeqConvLayer`). Every run under 60% never added one, in both arms (4 without the filter, 8 with it). Where
both runs added one, the difference was −0.65 points. Whether a run adds a conv layer depends on noisy search
scores, with or without a filter, so full runs would need many more than 48 seeds to measure a small effect.

### What these experiments taught

- **Group by place, not by type.** A type ban can take a whole kind of action out of a search (9 actions left in
  Experiment 020); places repeat their scores and keep the search steady.
- **Rank places inside each type.** One ranking over all places still took whole types out of most searches.
- **Full growth runs cannot judge a filter with a few seeds.** Blocks of 16 seeds disagreed by 13 points, and
  48 seeds left an interval from −10 to +1.6 points. This is why Experiment 028 compares the searches from the
  same saved model instead.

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
