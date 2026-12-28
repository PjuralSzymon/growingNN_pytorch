# Experiment 023: the Boltzmann search, from the tree search to the default search

After every generation growingnn picks one growth action with a search; this report follows the way from the Boltzmann tree search to the simpler Boltzmann search, now the default search, and shows how well it grows a CIFAR-10 network so far.

> [!WARNING] **Core change without an experiment that shows it is better.** `gnn.train_generations` now uses the Boltzmann search unless the user names another search; before, it used Monte Carlo 2. Evidence so far: whole trainings on one task (CIFAR-10), each setting on one to three seeds, and seed 1 is the only seed on which the chosen settings and Monte Carlo 2 both ran. If it is merged, a change to how growingnn grows networks reaches the main branch without proof that it helps. Needed: Experiment 035 (Part 3: the default settings on seeds 1, 2 and 3 next to Monte Carlo 2), and a run on a second task.

> [!NOTE] Experiments and reports are numbered separately. Experiments 024 to 034 in this report ran on the branch `work/filtering-prescore`, which also has their scripts. Its Experiments 024 and 025 are not those of reports 021 and 020, which have the same numbers.

## Setup

Every whole training in this report is the CIFAR-10 growth regression (`tests/regression/training/cifar10_growth_regression.py`); only the search changes.

| Fixed in every training | Value |
| --- | --- |
| Data | CIFAR-10: 45,000 training images (random crop, flip, cutout), 5,000 validation images, the 10,000 test images for reporting only |
| Start | a small residual network with 904 parameters |
| Training | 10 generations of 30 epochs; SGD with momentum 0.9, weight decay 0.0001, label smoothing 0.1, gradient clipping at 1 |
| Learning rate | from 0.1 to 0.001 on a cosine over 450 epochs, so it ends at 0.026 after the 300 epochs of a run |
| Actions | growth only (no shrinking, no dropout) |
| Simulation set | CCS, 10% of the training images, drawn from the images without augmentation |
| Score of an action | the action is applied to a copy of the network, which trains 10 epochs on the simulation set; its accuracy as the mean of the last 2 epochs |
| Result of a run | the validation accuracy as the mean of the last 10 epochs, because it changes by several points from one epoch to the next |

> [!CAPTION] Table 1. The CIFAR-10 growth regression.

**The reference is Monte Carlo 2** on the same regression (report 017): every search lasts 25 minutes and measures every possible action at least once. Its runs on seeds 1 and 2 ended at **80.5%** (307,928 parameters) and **80.2%** (271,792 parameters). Its seed 3 was stopped and has no result.

Experiments 029 and 032 do not train whole runs. They first measure what the possible actions of real networks are worth, and then replay many searches on these measurements: a search that "measures" an action gets one of the recorded scores. The **gain** of a search is the value of the action it chose minus the mean value of all actions, that is, what it gains over a random action, in accuracy points.

## Part 1: the Boltzmann tree search

The tree search trains only a part of the possible actions, and it also looks further ahead: it tries a second action on top of a first one. It was not worth it: looking ahead did not help to choose, and the networks it grew were not better than those of Monte Carlo 2.

### How the tree search works

An action on the current network is a **root action**. A further action on top of it is its **child**. A **candidate** is either of them. Every **rollout** trains and scores exactly one new candidate.

![Steps of the tree search and one rollout in the tree](/assets/experiments/023-tree-search-blocks.png)

> [!CAPTION] Figure 1. The Boltzmann tree search. Top: its steps; the blue one trains a network. Bottom: a made-up example of one rollout. It draws a root action that is scored already, goes down, draws a new child and scores it.

```text
Algorithm: one Boltzmann tree search
Input:  the current network
        rollouts             # 1 to 2 x root actions, at most 30 to 100
        temperature          # high: almost an even draw
                             # low: almost always the best candidate
        explore_weight       # all candidates not scored yet count
                             # together like this many scored ones
        child_score_weight   # 0: scores below an action are ignored
                             # 1: they replace its score
Output: the root action with the highest score S

Main:
1:  repeat rollouts times
2:      node <- the current network;  path <- empty
3:      repeat                    # go down while c is already scored
4:          c <- DrawCandidate(node)
5:          if c is not scored yet then
6:              S(c) <- ScoreCandidate(c)
7:              leave this loop
8:          add c to path;  node <- c
9:      for each action a in path             # every action above c
10:         w <- child_score_weight ^ (levels between a and c)
11:         S(a) <- (1 - w) * S(a) + w * S(c)
12: remember how each action type and layer scored, for the
    prescores of the next search
13: return the root action with the highest S

function DrawCandidate(node):
    mean_S <- mean S of the scored candidates of node
    every scored candidate c:
        P(c) ∝ exp((S(c) - mean_S) / temperature)
    all candidates not scored yet, together:
        P ∝ explore_weight,
        shared among them by exp(prescore / temperature)
    return a candidate drawn with these chances
    # "∝": the chance is this number divided by the sum of
    # these numbers over all candidates of node

function ScoreCandidate(c):
    copy the current network, apply the actions of path and then c
    train the copy for 10 epochs on the simulation set
    return its accuracy           # every candidate is scored once
```

- **Prescore:** it is higher for actions whose type and layers scored well in the previous search.
- **Left out above:** after three visits every further one halves the chance of a candidate, and where scores are already high, new candidates count less.
- **Lines 9 to 11** are the rule for children of Experiment 024. Experiments 025 to 027 tried other rules.

### Which settings are best? (Experiment 024)

**Answer: no setting could be shown to be best, because the seed changed a run more than any setting.** Eight settings were changed one after another on seeds 1 and 2. Two runs that differ only in the seed ended 8 points apart on average, and up to 26.

![First action and final accuracy of the tree search runs](/assets/experiments/023-tree-search-first-action.png)

> [!CAPTION] Figure 2. The 31 finished runs of Experiment 024 (of 34 planned), grouped by the action their first search chose. On the right: the score of this action in the first search (mean of the runs).

**The first action went with the result, but its score did not show it** (Figure 2). Widening conv1 to 32 channels scored 0.440 and its runs ended at 80.4% on average; a new layer with BatchNorm between conv1 and block_conv scored 0.447 and its runs ended at 68.5%. All 11 runs that widened conv1 to 32 channels are runs of seed 1, so the action and the seed cannot be told apart here.

### Do the children help? (Experiments 025, 026 and 027)

**Answer: no.** A child mostly scored lower than the action before it (64% of 304 cases). Three attempts to make the children useful did not help:

| Attempt | Result |
| --- | --- |
| Only better children count (Experiment 025, seeds 10 and 20) | The runs ended at 73.5% and 63.1%. The rule was dropped. |
| Generated trees (Experiment 026, 2,000 per setting) | No network was trained. It led to a new rule: one bad child can lower a score only a little. |
| Whole trainings with that rule (Experiment 027, seed 1 only) | Children counted: 68.6% with the new settings from Experiment 026, 80.6% with the best settings of Experiment 024. Children ignored: 81.2%. One seed cannot decide it. |

> [!CAPTION] Table 2. Three attempts to make the children useful. Validation accuracy at the end of a run.

### What is an action really worth? (Experiments 028 and 029)

Experiment 028 trained all 140 possible actions of six networks for a whole generation: the validation accuracy after it is the value of an action. It also scored each action four times, as a search does. Experiment 029 replayed searches on these scores.

![Replayed searches](/assets/experiments/023-replays.png)

> [!CAPTION] Figure 3. Gain over a random action, in accuracy points, of searches replayed on measured actions; the mean over the six networks. a) Experiment 029: the tree search with the best settings of Experiment 024 (gray) and with those proposed after Experiment 026 (brown), and the Boltzmann search of Part 2 at temperature 0.005 (blue), for 0.75 to 3 trainings per possible action; the bands are 95% intervals over the networks. b) Experiment 032: the Boltzmann search for 1 to 7 rollouts per possible action at four temperatures, with each action scored 20 times in advance; the black square is the setting of Experiment 031.

**Answer: one short score says little, the children say nothing more, and measuring the good actions again is what helps.**

- **One score is mostly noise.** Its rank correlation with the value of the action was 0.27, that of the mean of four scores 0.42.
- **The children add nothing.** Once the mean own score of an action was known, its children added 0.01 to the correlation.
- **Without the tree the search chooses better** (Figure 3a). At one training per possible action the tree search gained 0.58 points (settings of Experiment 024) and 0.90 (after Experiment 026), the search without the tree 1.75. At three trainings it was 0.53 and 0.72 against 2.80.

### Is it better than Monte Carlo 2? (Experiments 024 and 027)

**Answer: no. On the same seeds it ended lower on average, and its result was much less certain.**

| | Seed 1 | Seed 2 |
| --- | ---: | ---: |
| Monte Carlo 2 (report 017) | 79.1% | 79.4% |
| Tree search, mean of all runs of Experiment 024 | 77.0% | 73.2% |
| Its lowest and highest run | 61.7% to 83.3% | 57.0% to 81.8% |
| Its runs above Monte Carlo 2 | 8 of 16 | 3 of 15 |

> [!CAPTION] Table 3. Validation accuracy as the mean of the last 3 epochs, the only one kept for Experiment 024. With the last 10 epochs, as in the rest of this report, Monte Carlo 2 is at 80.5% and 80.2%.

Experiment 027 then trained three versions on seed 1 (Figure 4): the best settings of Experiment 024 again; the last version of the tree search, with the settings from Experiment 026 and more than twice as many trainings per search; and the last version with the scores of the children ignored.

![Training of the last tree searches next to Monte Carlo 2](/assets/experiments/023-tree-search-training.png)

> [!CAPTION] Figure 4. The three finished runs of Experiment 027 (brown) next to Monte Carlo 2 on the same seed (orange). Top: validation accuracy of every epoch (dotted) and its mean over the last 10 epochs (solid), which ends at the number on the right. Middle: training accuracy. Bottom: parameters in thousands. Gray lines: generation boundaries (30 epochs each); one action is applied at each. The runs on seed 2 were stopped early.

- **The last version ended 12 points below Monte Carlo 2.** It stayed small, with 19,488 parameters at the end.
- **The two others only reached its level,** with three to four times as many parameters. The first one was ahead for most of the training, but not at the end.
- **The best settings of Experiment 024 did not keep their lead.** There they beat Monte Carlo 2 on both seeds (83.3% and 80.8%), but as the best of 16 combinations. Trained again on seed 1 (Figure 4, left) they ended level with it.
- **It was cheaper:** a search of Experiment 024 took about 3 minutes, one of Monte Carlo 2 takes 25. But more rollouts did not make it better.

So the tree was dropped. The search without it became the Boltzmann search.

## Part 2: the Boltzmann search

The Boltzmann search is the tree search without the tree: it uses its rollouts to measure the good actions again. With enough measurements it grew the best CIFAR-10 network so far (85.2% against 80.5% for Monte Carlo 2 on the same seed). But a run depends mostly on its first action, the searches take long once the network is large, and the evidence is one to three seeds per setting.

### How the Boltzmann search works

![Steps of the Boltzmann search and what it knows at the end](/assets/experiments/023-boltzmann-search-blocks.png)

> [!CAPTION] Figure 5. The Boltzmann search. Top: its steps; the blue one trains a network. Compared with Figure 1, the question "scored already?" and the way down the tree are gone. Bottom: a made-up example of the scores at the end of a search.

```text
Algorithm: one Boltzmann search
Input:  the current network, and the settings of Table 4
Output: the action with the best mean score

Main:
1:  actions <- all actions possible on the current network,
               each with a prescore
2:  rollouts <- rollouts_per_action * number of actions,
                at most max_rollouts
3:  first_seed <- a random number
4:  repeat rollouts times
5:      a <- DrawAction(actions)
6:      n <- the number of scores a has so far
7:      add MeasureAction(a, first_seed + n) to the scores of a
8:  remember how each action type and layer scored, for the
    prescores of the next search
9:  return the action with the highest mean score among those
    measured more than once

function DrawAction(actions):
    mean(a) <- mean of the scores of a
    average <- mean of mean(a) over all measured actions
    every measured action a:
        P(a) ∝ exp((mean(a) - average) / temperature)
               * visit_decay ^ (scores of a beyond visit_patience)
    all actions not measured yet, together:
        P ∝ explore_weight,
        shared among them by exp(prescore / temperature)
    return an action drawn with these chances

function MeasureAction(a, seed):
    copy the current network and apply a
    train the copy for scoring_epochs on the simulation set,
    with this seed
    return its accuracy           # 0 when the training failed
```

Because of line 7, the first measurement of every action uses the same training seed, the second one the next seed, and so on. So the actions are compared under the same conditions.

| Setting | Default | What it does |
| --- | --- | --- |
| `rollouts_per_action` | 7 | a search measures 7 times as often as there are possible actions |
| `max_rollouts` | 1,000 | at most this many measurements per search (the searches of this report needed at most 540, with 10 rollouts per action) |
| `temperature` | 0.0025 | low: almost always the best action is drawn; high: almost an even draw |
| `visit_patience`, `visit_decay` | 3, 0.5 | every measurement of an action after its third halves its chance, so the search moves on, but there is no limit |
| `explore_weight` | 30 | all actions not measured yet count together like 30 measured actions of average score |
| `prescore_weight` | 0.004 | how much the previous search counts: actions whose type and layers ranked high there are drawn first |
| `scoring_epochs` | 10 | an action trains 10 epochs on the simulation set before it is scored |

> [!CAPTION] Table 4. The settings of `gnn.BoltzmannSearch`. The defaults are the settings of the best run so far.

### Which settings are better than Monte Carlo 2? (Experiments 030, 031 and 033)

These experiments trained the same regression and changed how much a search measures: the rollouts per action, the scoring epochs of each and the temperature.

![Every run by setting and by size](/assets/experiments/023-settings.png)

> [!CAPTION] Figure 6. Every finished run of the Boltzmann search: validation accuracy as the mean of the last 10 epochs. a) By setting, from the least measuring to the most; T is the temperature. b) By the size of the network at the end. The colors are the same three groups of settings in both. Orange: Monte Carlo 2. Circle: the first action widened a convolution to 32 channels; triangle: it was a small action.

**Answer: the settings that measure every action enough.**

- **At least 7 rollouts with 10 scoring epochs: never below Monte Carlo 2.** The four runs ended 0.1 to 4.7 points above it. All four are on seed 1.
- **4 rollouts: a matter of luck.** Two runs ended at 82%, the two others at 70% and 71%. Even seed 1 went both ways.
- **1 rollout, or only 5 scoring epochs: 9 to 10 points below.**

| Rollouts | Scoring epochs | T | Seed | Validation | Against Monte Carlo 2 | Parameters | Hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **7** (defaults) | **10** | **0.0025** | 1 | **85.2%** | **+4.7** | 1,008,448 | 6.7 |
| 7 | 10 | 0.00125 | 1 | 82.2% | +1.7 | 620,928 | 6.9 |
| 10 | 10 | 0.0025 | 1 | 81.8% | +1.2 | 178,464 | 8.4 |
| 7 | 10 | 0.005 | 1 | 80.6% | +0.1 | 541,184 | 6.5 |
| 4 | 10 | 0.005 | 3 | 82.3% | no run | 356,480 | 3.3 |
| 4 | 10 | 0.005 | 1 | 82.1% | +1.6 | 483,200 | 3.5 |
| 4 | 10 | 0.005 | 2 | 71.1% | -9.1 | 75,424 | 2.2 |
| 4 | 10 | 0.0025 | 1 | 69.5% | -11.0 | 38,824 | 1.4 |
| 7 | 5 | 0.0025 | 1 | 71.3% | -9.2 | 90,016 | 1.6 |
| 1 | 10 | 0.005 | 1 | 70.7% | -9.8 | 75,536 | 0.6 |

> [!CAPTION] Table 5. The runs of Figure 6, in its three groups. "Against Monte Carlo 2" is the difference in points on the same seed; a Monte Carlo 2 run took about 5 hours. The three runs with 4 rollouts at temperature 0.005 measured no action more than four times. Two runs were stopped and are not shown: 1 rollout on seed 2, and 7 rollouts with 20 scoring epochs, which was at 74.9% after 7 generations (the defaults: 75.8%).

**The replays of Experiment 032 agree** (Figure 3b): from one to seven rollouts per action the gain rose from 1.06 to 1.86 points at temperature 0.0025. Measuring an action at most four times gained less than no limit, so `visit_patience` and `visit_decay` replaced the limit.

The rest of this part follows the first group. Its best run gives the defaults.

### How do the better settings train? (Experiment 033)

![Training of the better settings](/assets/experiments/023-training.png)

> [!CAPTION] Figure 7. The four runs with at least 7 rollouts and 10 scoring epochs (blue) next to Monte Carlo 2 on the same seed (orange). Top: validation accuracy of every epoch (dotted) and its mean over the last 10 epochs (solid), which ends at the number on the right. Middle: training accuracy. Bottom: parameters in thousands. Gray lines: generation boundaries (30 epochs each); one action is applied at each.

**Answer: they are ahead of Monte Carlo 2 early, and only the best one keeps a clear lead.**

- **Ahead from generation 2 on:** the defaults in every epoch, the three others in 89% to 98% of them. Their first action already made the network more than ten times larger.
- **The lead shrinks at the end,** when the Monte Carlo 2 network has grown too. Only the run with the defaults ends clearly above it.
- **Training accuracy tells another story:** Monte Carlo 2 ends above two of the four runs there. What counts is the validation accuracy.

### Why do the others stay behind?

**Answer: mostly because of their first action** (Figure 6). All six runs that first widened a convolution to 32 channels ended at 80.6% to 85.2%. All four that began with a small action ended at 69.5% to 71.3%, with at most 90,016 parameters. After a good start the final size says little: networks of 178,464 to 620,928 parameters all ended between 80.6% and 82.3%.

Monte Carlo 2 began with a small action too, but it grew quickly after its third search. Why the Boltzmann search does not recover in the same way is not measured yet.

**Why does a search miss the widening?** Because it scores almost the same as a small layer: 0.445 against 0.442, over five first searches of Experiment 033. A single score varies by 0.013, so only many measurements can show the difference. The scoring epochs matter too: with 5 the widening was 0.9 points behind the best small layer, with 20 the two were equal.

Whether 7 rollouts also find it on seed 2 is open. With 4 rollouts a small layer was 1.3 points ahead there. Experiment 035 will show it.

### How do the two searches choose?

Figure 8 puts every search of two whole runs on seed 1 next to each other: the last version of the tree search (Experiment 027) and the Boltzmann search with the default settings (Experiment 033). Both scored every possible action at least once. The tree search with the best settings of Experiment 024 ended higher (80.6%, Figure 4), but it tried only a part of the actions. The runs grew different networks, so compare the patterns, not single rows.

![Every search of a tree search run and of a Boltzmann search run](/assets/experiments/023-both-searches.png)

> [!CAPTION] Figure 8. Every search of a) the tree search and b) the Boltzmann search. Every dot is one possible action, at the distance of its score to the chosen action (green); further right is better. The larger a dot, the more rollouts went to the action, on the same scale in both charts. a) Every action is scored once; a brown one also has children, further actions tried on top of it, which change its score a little. b) The score is the mean of all measurements; a gray action was measured only once, so the search could not choose it. "4 more": actions further left than the chart. The height of a dot inside its row has no meaning.

**Answer: the tree search decides by one score per action. The Boltzmann search measures the good actions again and decides by their mean.**

- **The tree search spreads its rollouts evenly.** The best third of the actions got 30% to 39% of them; an even share would be 33%. In the Boltzmann search the best third got 45% to 75%.
- **The winner of a tree search has a single score.** Half of the rollouts go to children, and in six of the nine searches the chosen action had no child either. In seven searches it was less than one point ahead of the second, while one score varies by 1.3 points. The winners of the Boltzmann search had 11 to 21 scores.
- **The tree search also had fewer rollouts,** 2 per action against 7. But more of them would not measure an action again: once every action has its score, all further rollouts go to children.
- **The best actions are still close together.** The winner of a Boltzmann search was only 0.04 to 0.68 points ahead, and in five of the nine searches another action was still ahead at some point after the tenth measurement. After generation 8, 33 of the 44 other actions were within one point.
- **The shared training seeds help to compare.** The n-th measurement of every action uses the same seed, and that explains 41% to 72% of the spread of one score.
- **The price is time:** the Boltzmann searches took 5.9 of the 6.7 hours of the run, from 4 minutes after generation 0 to 137 minutes after generation 8, when the network had a million parameters. The tree searches took 2.9 hours, on much smaller networks.

## Part 3: the regression with the default settings (Experiment 035)

Experiment 035 trains the regression with the default settings (Table 4) on seeds 1, 2 and 3 and compares it with Monte Carlo 2 on seeds 1 and 2. It is the experiment the warning at the top asks for. Seed 2 matters most: both earlier Boltzmann searches on it began with a small layer.

It runs on the code of the main branch with the Boltzmann search added. The growth actions are the same as on `work/filtering-prescore`, where Experiment 033 ran; the tree search and the action filters of that branch are left out, and Experiment 033 did not use them. Script: `experiments/exp035_boltzmann_search_regression.py`, about 7 hours per seed.

<!-- Experiment 035: written by documentation/website/scripts/generate_experiment_023_report.py -->
Pending: Experiment 035 has not trained a seed yet. Its results will be here, next to Monte Carlo 2 on seeds 1 and 2.
<!-- end of Experiment 035 -->

## Summary

- **The tree search was not better than Monte Carlo 2.** On the same seeds 20 of its 31 runs ended lower, and its last version ended 12 points lower. The children said nothing about an action that its own score did not.
- **The Boltzmann search drops the tree** and measures good actions again. On replayed searches it gained 1.75 points over a random action, the tree search 0.58 to 0.90 with the same number of trainings.
- **It has to measure enough.** With at least 7 rollouts per action and 10 scoring epochs no run ended below Monte Carlo 2. With 4 rollouts it was luck, with less the runs ended 9 to 10 points lower.
- **The defaults are the best run so far:** 7 rollouts, temperature 0.0025 and 10 scoring epochs gave 85.2% against 80.5% for Monte Carlo 2. It is one run on one seed.
- **The first action decides most of a run:** 80.6% to 85.2% when it widened the network, 69.5% to 71.3% when it was a small one. The searches that measured enough always chose widening, but only on seed 1.
- **The price is time:** on a network of a million parameters one search took over two hours.
- **Still missing:** Experiment 035 on three seeds, a second task, and the reason why a run that starts small stays small.
