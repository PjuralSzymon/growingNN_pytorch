# Experiment 025: the Boltzmann search, from the tree search to the default search

After every generation growingnn picks one growth action with a search; this report follows the way from the Boltzmann tree search to the simpler Boltzmann search, now the default search, and shows how well it grows a CIFAR-10 network so far.

> [!WARNING] **Core change without an experiment that shows it is better.** `gnn.train_generations` now uses the Boltzmann search unless the user names another search; before, it used Monte Carlo 2. Evidence so far: whole trainings on one task (CIFAR-10), each setting on one to three seeds, and seed 1 is the only seed on which the chosen settings and Monte Carlo 2 both ran. If it is merged, a change to how growingnn grows networks reaches the main branch without proof that it helps. Needed: Experiment 035 (Part 3: the default settings on seeds 1, 2 and 3 next to Monte Carlo 2), and a run on a second task.

> [!NOTE] Experiments 024 to 034 ran on the branch `work/filtering-prescore`, where their scripts, run folders and the earlier reports 022, 023 and 024 are. This report keeps their results. Experiments and reports are numbered separately: this is report 025, while Experiment 025 is one of the tree search tests in Part 1. That branch also changed other parts of growingnn (action filters for Monte Carlo 2, a fix that keeps the two copies of a doubled neuron apart, a fix for grouped convolutions in the width groups, a fix of BatchNorm names, a switch for the architecture PDFs); this branch has none of them. Experiment 035 therefore runs the Boltzmann search on the code of the main branch.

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

The tree search measured only a part of the possible actions, chosen by their scores, and also tried further actions after an action (its children), whose scores changed the score of the action. On CIFAR-10 its runs were, on average, a little better than older Monte Carlo 2 runs with a third of the measurements. But no setting could be shown to be better than another, the first search decided much of a run by luck, and the children did not help to choose. The checks are below.

| Part of the tree search | What it does |
| --- | --- |
| Rollouts | a fixed number of measurements per search (1 to 2 per possible action, at most 30 to 100), instead of a time budget |
| Draw | a measured action is measured again, or tried with a child, with a chance that grows as exp(score / temperature) |
| New actions | all actions not measured yet together get a share (the explore weight); among them, those of action types and layers that did well in the previous search first (the prescore) |
| Children | a further action after an action is measured too; its score raises or lowers the score of the action before it |
| Choice | the action with the best score after all rollouts |

> [!CAPTION] Table 2. How the Boltzmann tree search works.

### Which settings are best? (Experiment 024, report 022)

Eight settings were changed one after another on seeds 1 and 2: 31 of 34 planned runs finished. **Answer: no setting could be shown to be best, because the seed changed a run more than any setting.** Two runs that differ only in the seed ended 0.08 apart on average, and up to 0.26 apart. Only the temperature was changed (from 0.035 to 0.2). The final settings ended at 0.833 and 0.808 (accuracy as the mean of the last 3 epochs), but the other 23 runs at the same temperature ended at 0.748 on average.

Much of a run was decided by its first search. The 11 runs whose first action widened the first convolution to 32 channels ended at 0.804 on average; the 3 runs that started with a small new convolution layer ended at 0.685, although the two actions had almost the same score in the first search (0.440 and 0.447). The parameters after three actions correlated 0.86 with the final accuracy. All 31 runs ended at 0.754 on average, four older Monte Carlo 2 runs at 0.739; the tree search measured about 27 candidates per search, Monte Carlo 2 about 83.

### Do the children help? (Experiments 025, 026 and 027; reports 023 and 024)

**Answer: no.** In report 022 a child scored lower than the action before it in 64% of 304 cases, by 0.019 on average, and the children changed the choice in 12 of 18 searches. Three attempts to make them useful:

- **Only better children count (report 023).** Two runs on seeds 10 and 20 ended at 0.735 and 0.631. Replaying the old rule on the same scores gave the same first action, so the small start was not caused by the new rule. The rule was dropped.
- **Generated trees (report 024).** Replays on 2,000 generated trees per setting, built like the 18 recorded searches: on the recorded searches, the own score of an action predicted the score of a child not used for it with a correlation of 0.41, its other children with 0.02. The report proposed a child rule with a limit for bad children and a much higher explore weight.
- **Whole trainings with that rule (Experiment 027, seed 1 only, stopped after three runs).** With the children counted the run ended at 0.686 (19,488 parameters), with the children ignored at 0.812 (931,688 parameters), with the settings of report 022 at 0.806 (1,200,480 parameters). One seed proves nothing, but the children did not help here either.

### What is an action really worth? (Experiments 028 and 029)

Experiment 028 measured the real value of every possible action on six networks: three tree search runs after their generations 1 and 4, 140 actions in all. The value of an action is the validation accuracy after a whole generation of training with it. Each action was also scored four times with different training seeds, as a search scores it, and eight of its children were scored. Experiment 029 replayed searches on these measurements.

![Replayed searches](/assets/experiments/025-replays.png)

> [!CAPTION] Figure 1. Gain over a random action, in accuracy points, of searches replayed on measured actions; the mean over the six networks. a) Experiment 029: the tree search with the settings of report 022 (gray) and with those proposed in report 024 (brown), and the Boltzmann search of Part 2 at temperature 0.005 (blue), for 0.75 to 3 trainings per possible action; the bands are 95% intervals over the networks. b) Experiment 032: the Boltzmann search for 1 to 7 rollouts per possible action at four temperatures, with each action scored 20 times in advance; the black square is the setting of Experiment 031.

**Answer: one short score says little, the children say nothing more, and measuring the good actions again is what helps.**

- **One short score is mostly noise.** The rank correlation of one score with the value of the action was 0.27. The scores of one action under two training seeds differed by 0.026 on average, more than the actions differed from each other (0.016). The mean of four scores correlated 0.42 with the value.
- **The children add nothing.** The mean score of the children correlated 0.25 with the value of the action, but once one own score of the action was known, only 0.06 more, and once the mean own score was known, 0.01.
- **So a search without children, that measures good actions again, chooses better** (Figure 1a). At one training per possible action the tree search gained 0.58 points (settings of report 022) and 0.90 points (proposed settings); the same budget without the tree gained 1.75 points. At three trainings per action the tree search gained 0.53 and 0.72 points, the search without the tree 2.80. The tree search did not get better with more trainings.

This search without the tree became the Boltzmann search.

## Part 2: the Boltzmann search

The Boltzmann search is the tree search without the tree: it lists the possible actions once, measures them, and measures the good ones again with new training seeds, so it compares means of several scores. With enough measurements it grew the best CIFAR-10 network so far (85.2% against 80.5% for Monte Carlo 2 on the same seed). But a run depends mostly on its first action, the searches take long once the network is large, and the evidence is one to three seeds per setting. The checks are below.

| Setting | Default | What it does |
| --- | --- | --- |
| `rollouts_per_action` | 7 | a search measures 7 times as often as there are possible actions |
| `max_rollouts` | 1,000 | at most this many measurements per search (the searches of this report needed at most 540, with 10 rollouts per action) |
| `temperature` | 0.0025 | a measured action is drawn with a weight exp((its mean score - the mean of all measured actions) / temperature) |
| `visit_patience`, `visit_decay` | 3, 0.5 | every measurement of an action after its third halves its weight, so the search moves on, but there is no limit |
| `explore_weight` | 30 | all actions not measured yet count together like 30 measured actions of average score |
| `prescore_weight` | 0.004 | among the actions not measured yet, those whose type and layers ranked high in the previous search are drawn first |
| `scoring_epochs` | 10 | an action trains 10 epochs on the simulation set before it is scored |
| Seeds | | the first measurement of every action uses the same training seed, the second one the next seed, and so on |
| Choice | | the best mean score among the actions measured more than once |

> [!CAPTION] Table 3. How the Boltzmann search works (`gnn.BoltzmannSearch`), with its defaults: the settings of the best run so far.

### How many measurements does it need? (Experiments 030, 031 and 032)

**Answer: more than one per action; more help slowly, at least up to seven, and a lower temperature helps.** With one rollout per possible action and temperature 0.005 (Experiment 030), seed 1 ended at 70.7% with 75,536 parameters, 10 points below Monte Carlo 2. With four rollouts per action and every action measured at most four times (Experiment 031), seeds 1, 2 and 3 ended at 82.1%, 71.1% and 82.3%, with 483,200, 75,424 and 356,480 parameters.

The replays of Experiment 032 (Figure 1b) then measured how much more rollouts give. The gain rose from 1.16 points at one rollout per action to 1.71 at seven (temperature 0.005), and from 1.06 to 1.86 at temperature 0.0025. Seven rollouts at temperature 0.0025 gained 0.34 points more than four rollouts at temperature 0.005 (95% interval 0.02 to 0.68). Measuring an action at most four times, as Experiment 031 did, gained only 1.29 points, so the limit was replaced by `visit_patience` and `visit_decay`.

### Which settings are best in whole trainings? (Experiment 033, seed 1)

Experiment 033 trained the regression on seed 1 with 7 rollouts per action, temperature 0.0025 and 10 scoring epochs, and then changed one of these at a time. Six of its seven runs are finished; the run with 20 scoring epochs has trained 150 of its 300 epochs.

![Training of every setting](/assets/experiments/025-training.png)

> [!CAPTION] Figure 2. Every run of Experiment 033 (blue) next to Monte Carlo 2 on the same seed (orange). Top of each panel: training accuracy (bold) and validation accuracy (thin dotted); the number at the end of a line is the validation accuracy as the mean of the last 10 epochs. Bottom: parameters in thousands. Gray lines: generation boundaries (30 epochs each); one action is applied at each.

| Setting (seed 1) | Validation, last 10 epochs | Parameters | Hours | Of them searching |
| --- | ---: | ---: | ---: | ---: |
| Monte Carlo 2 (report 017) | 80.5% | 307,928 | about 5 | |
| **7 rollouts, T 0.0025, 10 scoring epochs (the defaults)** | **85.2%** | **1,008,448** | 6.7 | 5.9 |
| 4 rollouts | 69.5% | 38,824 | 1.4 | 1.1 |
| 10 rollouts | 81.8% | 178,464 | 8.4 | 7.8 |
| temperature 0.00125 | 82.2% | 620,928 | 6.9 | 6.3 |
| temperature 0.005 | 80.6% | 541,184 | 6.5 | 5.6 |
| 5 scoring epochs | 71.3% | 90,016 | 1.6 | 1.3 |
| 20 scoring epochs, still running | 72.6% after 150 epochs | 38,464 | | |

> [!CAPTION] Table 4. The runs of Experiment 033. Each row after the defaults changes only the setting it names. The test accuracy of the run with the defaults was 85.7%.

**Answer: the defaults gave the best run, and every finished change of one setting ended lower, but one seed per setting does not prove that they are best.** The four finished runs with at least 7 rollouts and 10 scoring epochs ended at 80.6% to 85.2%, none below Monte Carlo 2 on the same seed (80.5%). The runs with 4 rollouts and with 5 scoring epochs ended about 10 points lower. The next part shows where they were lost: in their first search.

### What decides a run?

![Size and accuracy](/assets/experiments/025-size-and-accuracy.png)

> [!CAPTION] Figure 3. Every finished run of this report, numbered from the smallest network to the largest: parameters at the end (thousands) against validation accuracy as the mean of the last 10 epochs. Blue: the Boltzmann search, orange: Monte Carlo 2. Circle: the first action widened a convolution to 32 channels (10,528 parameters after it); triangle: the first action was a small one (1,504 to 2,960 parameters after it).

**Answer: for the Boltzmann search, mostly the first action.** The six finished runs whose first action widened a convolution to 32 channels ended at 80.6% to 85.2%. The four that began with a small layer ended at 69.5% to 71.3%, with at most 90,016 parameters. Among the runs that widened first, the final size says little: networks of 178,464 to 620,928 parameters all ended between 80.6% and 82.3%, and only the one with a million parameters reached 85.2%. Monte Carlo 2 began with a small action on both seeds too, but grew quickly after its third search (seed 1: from 6,408 to 49,368 parameters in one action, then to 307,928). Why the Boltzmann search does not recover from a small start in the same way is not measured yet.

![First searches](/assets/experiments/025-first-search.png)

> [!CAPTION] Figure 4. The first search of every Boltzmann search run: how far the mean score of the best widening to 32 channels was ahead of the best small action, in accuracy points, among the actions measured more than once. Blue: the search chose widening; gray: it chose a small action. On the right: where the run ended (validation accuracy as the mean of the last 10 epochs). Seed 2 of Experiment 030 was stopped after eight generations; its first search measured widening only once.

**Does the search find the better first action? More often when it measures enough** (Figure 4). With 7 or 10 rollouts per action and 10 or 20 scoring epochs it chose widening in 5 of 5 runs, with 1 or 4 rollouts in 2 of 6. But the five runs are all on seed 1, so this can still be a property of that seed.

- **The lead is small and one score is noisy.** Five first searches of Experiment 033 measured the same actions with 10 scoring epochs. Taken together, widening scored 0.445 (62 and 58 scores for the two convolutions) and the best small layer 0.442 (55 scores). One score of an action varies by 0.013 (standard deviation), four times as much as this lead.
- **Five scoring epochs are too few.** Widening was 0.9 points behind the best small layer there. A likely reason is that the new channels need more epochs before they help.
- **Twenty scoring epochs did not make the choice clearer:** the two were practically equal (0.4538 and 0.4535), at twice the cost per measurement.
- **Seed 2 is the open question.** With 4 rollouts (Experiment 031) a small layer was 1.3 points ahead there, and the run ended at 71.1%. Experiment 035 will show whether 7 rollouts choose differently.

### What does a search see?

![Measurements of every search](/assets/experiments/025-measurements.png)

> [!CAPTION] Figure 5. Every search of the 7-rollout run of Experiment 033: the mean score of every action after each of its measurements (1st, 2nd, ...), as the search saw it. Blue: the chosen action, with each of its scores as dots; green: the action with the second best mean at the end (among those measured more than once); gray: every other action, a dot when it was measured only once. The record keeps the order of each action's own measurements, not the order across actions.

**Answer: a few actions close together at the top, which the search can rarely tell apart.** The first two or three measurements of an action move its mean a lot; after eight to ten the order at the top rarely changes. In four of the nine searches (after generations 1, 2, 5 and 8) the chosen action beat the second one by only 0.0004 to 0.0014. The lines move up and down together: the n-th measurement of every action uses the same training seed, and that shared seed explains 41% to 72% of the spread of one score. The searches took 4 minutes after generation 0 and 137 minutes after generation 8, when the network had a million parameters: 5.9 of the 6.7 hours of the run.

## Part 3: the regression with the default settings (Experiment 035)

Experiment 035 trains the regression with the Boltzmann search and its defaults (Table 3) on seeds 1, 2 and 3 and compares it with Monte Carlo 2 on seeds 1 and 2. It is the experiment the warning at the top asks for. Seed 2 matters most: both earlier Boltzmann searches on it, with 1 and 4 rollouts per action, began with a small layer. One seed takes about 7 hours on one GPU. Script: `experiments/exp035_boltzmann_search_regression.py`; results: `experiments/output/train_cifar10/runs/exp035_boltzmann_search_regression`.

<!-- Experiment 035: written by documentation/website/scripts/generate_experiment_025_report.py -->
Pending: Experiment 035 has not trained a seed yet. Its results will be here, next to Monte Carlo 2 on seeds 1 and 2.
<!-- end of Experiment 035 -->

## Summary

- **The tree search:** its settings could not be told apart from the luck of the seed, and its children did not help to choose: on measured actions they said nothing that the action's own score did not, and the one whole training without them did better.
- **The Boltzmann search** drops the tree and measures good actions again with new seeds. On replayed searches it gained 1.75 points over a random action where the tree search gained 0.58 to 0.90, with the same number of trainings. More rollouts help slowly; temperature 0.0025 was best.
- **Whole trainings:** with 7 rollouts per action, temperature 0.0025 and 10 scoring epochs it grew the best CIFAR-10 network so far, 85.2% against 80.5% for Monte Carlo 2 on the same seed. Every finished change of one of these settings ended lower. Every setting ran on one to three seeds.
- **The first action decides most of a run:** 80.6% to 85.2% when it widened the network, 69.5% to 71.3% when it added a small layer. With at least 7 rollouts and 10 scoring epochs the search chose widening every time, but only on seed 1; with 5 scoring epochs or fewer rollouts it often did not.
- **Cost:** the search has no time budget; with 7 rollouts per action a search on a network of a million parameters took over two hours.
- **The defaults are the settings of the best run.** Still missing: Experiment 035 on three seeds next to Monte Carlo 2, a second task (the temperature is set for accuracies; scores of a language model differ much less), and why a run of the Boltzmann search that starts small stays small.
