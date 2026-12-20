# Experiment 023: does it help when only the best score below an action counts?

## Context

After every generation growingnn runs a simulation that scores possible actions and chooses one. It also scores further actions on top of an action it already scored. Until now every such score below an action moved the score of that action, up or down. Experiment 022 showed the problem: most scores below are lower, so the actions the simulation looked at most lost the most. This experiment tries another rule: **an action keeps its own score, and only a better score below it raises it.**

> [!NOTE] **This is a first look and does not decide which rule is better.** The new rule ran on seeds 10 and 20, the old rule on seeds 1 and 2. No seed has both, and runs that differ only in the seed end 0.08 apart on average.

## Setup

An example: an action scores 0.60, then three actions on top of it score 0.56, 0.62 and 0.58.

| Rule | Start | After 0.56 | After 0.62 | After 0.58 |
| --- | ---: | ---: | ---: | ---: |
| Old: every score below moves it halfway | 0.60 | 0.58 | 0.60 | 0.59 |
| New: only a better score below moves it halfway | 0.60 | 0.60 | 0.61 | 0.61 |

> [!CAPTION] Table 1. The score of one action under both rules. A score two levels below moves it a quarter of the way, three levels below an eighth.

Everything else is the same as in the final settings of Experiment 022: the same start network with 904 parameters, CIFAR-10, 10 generations of 30 epochs, and 9 simulations per run. The new runs are compared with two groups of old runs:

- **the 2 old runs with the same settings** (seeds 1 and 2);
- **the 23 other old runs at the same temperature**, each with one other setting changed. They show what the old rule gives on a normal day.

The old runs used another machine and slightly older code. The only other code change that could matter is how doubling a layer sets its new weights; in the new runs 1 of 503 scored candidates doubled a layer, and it was not chosen.

## How did the runs end?

![Accuracy and parameters per epoch of the two new runs, with the level the old runs ended at](/assets/experiments/023-training.png)

> [!CAPTION] Figure 1. The two runs with the new rule. Top: training accuracy (bold) and validation accuracy (thin dotted) after every epoch. Bottom: parameters on a log scale. Dashed dark blue lines: where the two old runs with the same settings ended (validation accuracy on top, parameters below); their values per epoch were not available. Vertical gray lines are generation boundaries (30 epochs per generation); one action is applied at each.

| Rule | Seed | Parameters after 3 actions | Parameters at the end | Training accuracy | Validation accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| New: best score below | 10 | 5,320 | 36,025 | 0.750 | **0.735** |
| New: best score below | 20 | 2,704 | 13,296 | 0.678 | **0.631** |
| Old: every score below | 1 | 38,240 | 802,624 | 0.874 | **0.833** |
| Old: every score below | 2 | 19,808 | 327,040 | 0.918 | **0.808** |

> [!CAPTION] Table 2. The new runs and the old runs with the same settings. Accuracies are the mean of the last 3 epochs.

**Answer: clearly lower, 0.683 on average instead of 0.821.** The networks are also much smaller: 36,025 and 13,296 parameters, where the old runs had 802,624 and 327,040. The new runs are not better on the training images either (0.750 and 0.678). So they did not overfit. The likely reason is the size: the networks were too small to learn more.

### Is 0.82 a fair number to compare with?

**Answer: no, part of it is luck.** Those two runs were picked because they were the best of 15 combinations of settings. The 23 other old runs at this temperature ended at 0.748 on average, from 0.570 to 0.827. Against this normal level the new runs are 0.065 lower, about half of the difference in Table 2. And the old rule gives such results too: of all 156 ways to take one old run of seed 1 and one of seed 2 at this temperature, 15 have a mean as low as the new pair.

## Does the new rule do what it was made for?

| Visits of a root action | Root actions | Change with the new rule | Change with the old rule (recalculated) |
| ---: | ---: | ---: | ---: |
| 1 | 39 | 0.000 | 0.000 |
| 2 | 45 | +0.004 | -0.006 |
| 3 | 34 | +0.005 | -0.011 |
| 4 | 33 | +0.007 | -0.013 |
| 5 or more | 27 | +0.007 | -0.010 |

> [!CAPTION] Table 3. The root actions (single actions on the current network) of the 18 new simulations, by visits: 1 for the action itself plus 1 for every candidate scored below it. Change: the score at the end of the simulation minus the own score, on average. The last column recalculates the old rule from the same recorded scores.

**Answer: yes.** A closer look no longer pushes an action down. The simulation chose the action with the best score of its own in 15 of 18 cases; with the old rule and the same settings it was 6 of 18. The scores below are still mostly lower (64% of them), and now they are ignored. A small push in the other direction is left: an action with more visits has more chances to find a better score below it.

## Did the new rule choose worse actions?

For every one of the 18 recorded simulations we calculated which action the old rule would have chosen from the same scores. As a check, the new rule calculated the same way gives back every recorded score.

| Seed | Simulation after generation | The new rule chose | Network grows | The old rule would choose | Network grows |
| ---: | ---: | --- | ---: | --- | ---: |
| 10 | 1 | New conv layer between block_conv and block_conv_block_0 + BatchNorm, ReLU | ×1.40 | New conv layer between conv1 and block_conv + BatchNorm, ReLU | ×1.40 |
| 10 | 2 | Widen block_conv to 16 channels | ×2.54 | Widen conv1 to 16 channels | ×2.54 |
| 10 | 5 | New linear layer between block_conv and linear2 | ×1.04 | Widen block_conv to 64 channels | ×3.51 |
| 10 | 6 | New conv layer between conv1 and block_conv + BatchNorm, ReLU | ×1.36 | Widen block_conv to a 5×5 kernel | ×1.64 |
| 10 | 7 | New linear layer between conv1 and seq_linear_0 | ×1.03 | New conv layer between block_conv and seq_conv_0 | ×1.27 |
| 20 | 4 | New conv layer between conv1 and seq_conv_0 | ×1.50 | New conv layer between seq_conv_1 and block_conv + BatchNorm, ReLU | ×1.13 |
| 20 | 5 | New conv layer between seq_conv_1 and block_conv + BatchNorm, ReLU | ×1.09 | Widen block_conv to 32 channels | ×1.73 |
| 20 | 8 | New conv layer between conv1 and res_conv__0 + BatchNorm, ReLU | ×1.21 | Widen seq_conv_0 to a 5×5 kernel | ×1.19 |

> [!CAPTION] Table 4. The 8 of 18 simulations where the two rules choose different actions. Network grows: parameters after the action divided by the parameters before it. Every row is calculated alone, from the network and the scores of the new run. A real run with the old rule would go its own way after its first different choice, and could score other candidates.

**Answer: not at the start, which decides most of a run. Later perhaps.**

- **The first action is the same with both rules, on both seeds.** On seed 20 the first 4 actions are the same. On seed 10 the second and third differ, but both choices add equally many parameters. So the small start does not come from the new rule. After 3 actions the networks had 5,320 and 2,704 parameters, where the old runs had 38,240 and 19,808.
- **Later the new rule may have cost something.** Over all 8 differences the old rule's action makes the larger network 4 times, the smaller one 2 times and an equal one 2 times. On seed 10 the new rule twice chose a linear layer that adds almost nothing (×1.04 and ×1.03) where the old rule would have grown the network ×3.51 and ×1.27. Whether those actions would have ended better was not tested.

## Why did the networks stay small?

| Seed | Action in the first simulation | Score at the end | Behind the chosen one by | Parameters after it | Old runs that started with it | Their mean accuracy |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 10 | Duplicate the residual block | 0.471 | chosen | 1,496 | 7 | 0.764 |
| 10 | Widen conv1 to 32 channels | 0.465 | 6 images | 10,528 | 11 | 0.804 |
| 10 | Widen block_conv to 32 channels | 0.462 | 10 images | 10,528 | 1 | 0.786 |
| 20 | New conv layer between block_conv and linear2 + BatchNorm, ReLU | 0.492 | chosen | 1,504 | 1 | 0.617 |
| 20 | Widen block_conv to 32 channels | 0.487 | 6 images | 10,528 | 1 | 0.786 |
| 20 | Widen conv1 to 32 channels | 0.481 | 12 images | 10,528 | 11 | 0.804 |

> [!CAPTION] Table 5. The first simulation of both new runs: the chosen action and the two actions that widen a layer to 32 channels. Behind the chosen one by: the difference of the two scores, counted in validation images; a candidate is scored on 1,120 of them. Last two columns: all 31 runs of Experiment 022 whose first simulation chose this action, and their mean validation accuracy at the end of the run.

**Answer: the first simulation saw the wide actions and they lost by a few images.** The score is the accuracy after 10 short epochs, and at that point a small and a wide network look almost the same. After 300 epochs they do not: the 11 old runs that started with "Widen conv1 to 32 channels" ended at 0.804 on average. All 11 were runs of seed 1 (16 runs), so much of the old result came from the seed, whose first simulation happened to prefer the wide action.

![Parameters at the end of the run against validation accuracy, all runs of both rules](/assets/experiments/023-size-and-accuracy.png)

> [!CAPTION] Figure 2. Every run as one point: parameters at the end (log scale) and validation accuracy (mean of the last 3 epochs). Gray and dark blue: the 31 runs of Experiment 022 with the old rule. Orange and green: the two runs with the new rule.

**For their size and their start, the new runs are normal.** In the old runs the accuracy follows the size closely (correlation 0.86 with the logarithm of the parameters), and the new runs lie on the same band. Seed 10 (0.735) is even above all 9 old runs below 60,000 parameters, which reached 0.709 at most. The old runs that started like seed 10 ended between 0.692 and 0.808; the one that started like seed 20 ended at 0.617, and seed 20 at 0.631.

## Summary

- **Before:** the old rule lowered the score of the actions the simulation looked at most. With the best settings it reached 0.833 and 0.808, but its normal level is about 0.75.
- **Now:** the new rule fixes that and takes the action with the best score of its own in 15 of 18 simulations. The two runs ended at 0.735 and 0.631.
- **What happened:** both runs started with a small action, the networks stayed small, and small networks end low. From the same scores the old rule chooses the same first action on both seeds, so the new rule did not cause the weak start. About half of the gap is there because we compare with the best old pair and not with a normal one.
- **What this shows about the simulation:** the score after 10 epochs hardly separates a small action from a wide one, and that choice decides much of the run. Choosing the best score more exactly does not help while the score itself misses this.
- **The new rule was dropped.** Nothing here shows that it grows better networks, so it was removed from the library, and the old rule is the only one. It was not shown to be worse either: that would need both rules on the same seeds.
