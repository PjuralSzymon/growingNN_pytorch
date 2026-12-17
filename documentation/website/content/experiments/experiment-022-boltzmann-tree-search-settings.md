# Experiment 022: settings of the Boltzmann tree search on CIFAR-10

## Context

After every generation growingnn runs a simulation that chooses one action to change the network. The Boltzmann tree search is a new way to run this simulation. It does not score every possible action. It scores a limited number of candidates, each of them once, and uses what the previous simulation learned to decide which ones to try first. Nobody knew good values for its settings. This experiment checks eight of them on CIFAR-10, one after another, and looks at what happens inside the simulation.

> [!NOTE] **Every combination of settings ran on two seeds.** Two runs with the same settings and different seeds differ by 0.08 in validation accuracy on average, and by up to 0.26. A difference between two values that is smaller than that says little.

## How the Boltzmann tree search works

One simulation builds a tree. Its root is the current network. The first level holds single actions on it, the **root actions**; the second level holds a second action on top of one of them, and so on. Each **rollout** walks down this tree from the root and ends by scoring exactly one new candidate.

```text
Algorithm: one simulation of the Boltzmann tree search
Input:  the current network
        rollouts              # the budget: rollouts per root action x number of root actions, at most 30
        temperature           # high: almost an even draw, low: almost always the best candidate
        explore_weight        # all not yet scored candidates of one place count like this many scored ones
        child_score_weight    # 0: scores below an action are ignored, 1: they replace its score
Output: the root action with the highest score S

Main:
1:  repeat rollouts times
2:      node <- the current network;  path <- empty
3:      repeat                                   # go down while the drawn candidate is already scored
4:          c <- DrawCandidate(node)
5:          if c is not scored yet then
6:              S(c) <- ScoreCandidate(c)
7:              leave this loop
8:          add c to path;  node <- c
9:      for each action a in path                # every action above the new candidate c
10:         w <- child_score_weight ^ (number of levels between a and c)
11:         S(a) <- (1 - w) * S(a) + w * S(c)
12: remember how each action type and layer scored, for the prescores of the next simulation
13: return the root action with the highest S

function DrawCandidate(node):
    the candidates of node are the actions possible on it; each not scored one has a prescore
    mean_S <- mean S of the scored candidates of node
    every scored candidate c:          P(c) ∝ exp((S(c) - mean_S) / temperature)
    all not scored ones together:      P    ∝ explore_weight,
                                       shared among them by exp(prescore / temperature)
    return a candidate drawn with these chances
    # "∝": the chance is this number divided by the sum of these numbers over all candidates of node.

function ScoreCandidate(c):
    copy the current network and apply the actions of path and the action of c
    train the copy for 10 epochs on the simulation set (10% of the training images)
    return its accuracy                          # the own score of c; every candidate is scored once
```

Details the pseudocode leaves out:

- **Visits.** A candidate has 1 visit when it is scored and gets 1 more for every candidate scored below it later. The current network has as many visits as the simulation has rollouts. After 3 visits, every further visit halves the chance of a candidate in DrawCandidate, so rollouts do not return to the same candidate again and again.
- **Level influence.** The not yet scored candidates of a place count explore_weight × (2 × (1 − mean_S))^level_influence: explore_weight when the mean score of the place is 0.5, less when the scores there are already high. Level influence 0 turns this off.
- **Prescore.** The prescore of an action is higher when its action type and its layers scored well in the previous simulation; the settings "Prescore: action type" and "Prescore: layer" weigh these two parts. The first simulation of a run has no previous one, so there all prescores are equal.
- **Nothing left to draw.** When nothing below a candidate can be scored any more, it is closed and the rollout starts again from the root, so every rollout still scores one new candidate.

## Setup

Every run grows the same small network (904 parameters at the start) on CIFAR-10 for 10 generations of 30 epochs. After each generation but the last, a simulation chooses one action, so a run has 9 simulations. Data, starting network, training and scoring are those of the CIFAR-10 growth regression; only the search algorithm is different.

The settings were checked in the order of Table 1. All values of one setting ran on seeds 1 and 2 while the other settings kept their current values. The value with the highest mean validation accuracy was kept for the next checks. The validation accuracy of a run is the mean of its last 3 epochs. The settings after the last check are called the **final settings**.

| Setting | What it does | Values checked | Start value |
| --- | --- | --- | ---: |
| Temperature | how strongly a candidate with a higher score (or prescore) is preferred in a draw; low: almost always the best one, high: close to an even draw | 0.015, 0.035, 0.08, 0.2 | 0.035 |
| Child score weight | how far the score of an action moves towards a new score measured below it; 0: not at all, 1: it is replaced | 0, 0.25, 0.5 | 0.5 |
| Explore weight | how many scored candidates all not yet scored candidates of one place count as together in a draw; high: more new candidates, fewer returns to scored ones | 1, 3, 10 | 3 |
| Level influence | how much fewer new candidates are tried when the scores are already high; 0: the scores do not matter for this | 0, 2 | 2 |
| Rollouts per root action | the budget of one simulation: this many rollouts for every root action (every action the current network allows), but at most 30 rollouts | 1, 1.5, 2 | 1 |
| Prescore: action type | how much a not yet scored candidate gains when its action type scored well in the previous simulation | 0, 0.1, 0.2 | 0.1 |
| Prescore: layer | the same for the layers the action names | 0, 0.1, 0.2 | 0.1 |
| Prescore: random | a random share in the prescore, so that simulations do not repeat each other | 0, 0.1, 0.2 | 0 |

> [!CAPTION] Table 1. The eight checked settings, in the order they were checked. Start value: the value every setting had before its check.

Not checked or not finished:

- **Limit of rollouts:** every run allowed at most 30 rollouts per simulation.
- **Prescore for parameters:** 0 in every run. It only helps when the score also counts parameters, which it does not here.
- **Prescore: random** is not decided. 31 of the 34 planned runs finished before the time limit of the server, and only one of the four runs of this check is among them.

## Which value of each setting was best?

![Validation accuracy of every checked value](/assets/experiments/022-settings.png)

> [!CAPTION] Figure 1. One panel per setting, in the order they were checked. Each dot is one run: its validation accuracy (mean of the last 3 epochs), blue for seed 1 and orange for seed 2. The black line is the mean of the two seeds. "start" under a value marks the start value. The gray band marks the best value, which was kept for the next checks. From the second panel on, the gray band is always the same two runs.

**Answer: only the temperature changed, from 0.035 to 0.2. In every other check the start value was the best.** The final settings reached 0.833 and 0.808, a mean of 0.821. No other combination came closer than 0.017 to that mean. This is the best combination measured, not proof that each single value is the best one: from the second check on, every check was won by the same two runs, so if they were lucky every start value wins without being better. The 23 other runs at temperature 0.2 have a mean of 0.748, close to the 0.739 of the 6 runs at lower temperatures.

- **Temperature.** The three lower temperatures gave one good and one weak seed each; 0.2 gave two good ones. It is the highest value that was checked, so the best temperature may be higher still.
- **Child score weight.** Ignoring the scores below an action (0) was 0.083 worse; 0.25 was in between.
- **Explore weight.** Both other values were clearly worse, by 0.13 and 0.11.
- **Level influence** and **Prescore: layer** changed little: within 0.030 of the final mean on every value.
- **More rollouts made the runs worse, which should not happen.** With 1.5 and 2 rollouts per root action the runs ended 0.12 and 0.07 lower. The difference comes from seed 2. On seed 1 all three budgets chose the same first action, "Widen conv1 to 32 channels", had networks of about the same size after 3 actions (38,240, 39,584 and 38,368 parameters) and ended at 0.833, 0.827 and 0.804. On seed 2, with 1.5 and 2 the first simulation chose "New conv layer between conv1 and block_conv" (own score 0.445, the best of that simulation) instead of "Duplicate the residual block" (0.440). After 3 actions these networks had 2,528 and 3,568 parameters instead of 19,808, and they ended at 0.570 and 0.692. So the larger simulation found the action with the better own score, and that action led to a worse run. Because of the limit of 30, the three values differ mostly in the first simulations (16, 24 and 30 rollouts in the first one).
- **Prescore: action type.** Without it (0) the runs ended 0.08 lower.
- **Prescore: random.** The one finished run, with a random share of 0.1, ended at 0.617 on seed 1, the lowest accuracy of all runs of that seed.

## How did the runs train?

![Training accuracy, validation accuracy and parameters per epoch of every run](/assets/experiments/022-training.png)

> [!CAPTION] Figure 2. All 31 runs. Top: training accuracy after every epoch. Middle: validation accuracy. Bottom: parameters of the network on a log scale. Dark blue: the two runs with the final settings (seed 1 solid, seed 2 dashed). Gray: all other runs. Dotted line: the best of the four earlier Monte Carlo 2 runs of the same regression (Experiment 017, seed 3), its validation accuracy after the last epoch; those runs used older code and another machine. Vertical gray lines are generation boundaries (30 epochs per generation); a simulation applies one action at each boundary.

**Answer: the runs with the final settings are among the best from the middle of the run on, in training and in validation accuracy, and end near the best Monte Carlo 2 run.** They end at a training accuracy of 0.874 and 0.918; over all runs it goes from 0.589 to 0.920. The training accuracy is much smoother than the validation accuracy and shows the same order of the runs.

The runs part early. The bottom panel shows that some simulations chose actions that add many parameters in the first generations, and those runs end higher: the size of the network after only 3 actions already follows the final accuracy closely (correlation 0.86 with the logarithm of the parameters).

| Action chosen by the first simulation | Runs | Its own score | Parameters after 3 actions | Validation accuracy: mean | Lowest | Highest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Widen block_conv to a 5×5 kernel | 1 | 0.426 | 52,608 | 0.818 | 0.818 | 0.818 |
| Widen conv1 to 32 channels | 11 | 0.440 | 37,577 | 0.804 | 0.763 | 0.833 |
| Widen block_conv to 32 channels | 1 | 0.433 | 29,056 | 0.786 | 0.786 | 0.786 |
| Duplicate the residual block | 7 | 0.440 | 12,397 | 0.764 | 0.692 | 0.808 |
| New residual conv layer from conv1 to block_conv | 2 | 0.441 | 39,552 | 0.735 | 0.688 | 0.783 |
| Widen block_conv to 16 channels | 2 | 0.433 | 7,624 | 0.717 | 0.679 | 0.755 |
| New conv layer between conv1 and block_conv + BatchNorm, ReLU | 3 | 0.447 | 7,067 | 0.685 | 0.639 | 0.746 |
| Widen conv1 to 16 channels | 1 | 0.422 | 7,632 | 0.657 | 0.657 | 0.657 |
| New conv layer between conv1 and block_conv | 2 | 0.445 | 3,048 | 0.631 | 0.570 | 0.692 |
| New conv layer between block_conv and linear2 + BatchNorm, ReLU | 1 | 0.438 | 2,672 | 0.617 | 0.617 | 0.617 |

> [!CAPTION] Table 2. All 31 runs, grouped by the action their first simulation chose. Its own score: the own score of that action in the first simulation (mean over the runs of the row). Parameters after 3 actions: mean over the runs of the row. Validation accuracy: mean of the last 3 epochs of each run.

**The first simulation decides much of the run.** The 11 runs whose first simulation chose "Widen conv1 to 32 channels" ended at 0.804 on average; the 3 runs that chose "New conv layer between conv1 and block_conv + BatchNorm, ReLU" ended at 0.685. The own scores of these two first actions are almost equal (0.440 and 0.447), so the own score does not tell which first action leads to the better run. Part of what Figure 1 shows is which of these nearly equal first actions a combination of settings happened to choose.

## What happens inside a simulation?

This part looks at the 18 simulations of the two runs with the final settings.

![One simulation of the final settings with every scored candidate](/assets/experiments/022-search-tree.png)

> [!CAPTION] Figure 3. The simulation after generation 3 of the final settings, seed 1. Every row is one scored candidate, drawn below the candidate it was tried on top of; candidates of one parent are in the order they were scored. Blue: root actions (level 1). Green: a second action (level 2). Yellow: a third action (level 3). The number in a circle is the candidate's visits: 1 for itself plus 1 for every candidate scored below it; on the current network it is the number of rollouts. Own score: the accuracy measured for the candidate. Score at the end: after the scores below it were mixed in; gray when it did not change. Blue band: the action the simulation chose.

How to read it: the simulation had 22 rollouts. 5 of them scored a root action. The other 17 went back into one of these 5 and scored something below it. The root action with the best own score was "Widen block_conv to 128 channels" (0.611). It was visited 5 times, the candidates below it scored lower, and its score fell to 0.578. The simulation chose "Widen conv1 to 64 channels", which had 3 visits and ended at 0.585.

![The shape of all nine simulations of one run](/assets/experiments/022-search-trees.png)

> [!CAPTION] Figure 4. All nine simulations of the final settings, seed 1, as trees without names. The square on top is the current network. Each circle is one scored candidate, colored by its level; a larger circle has more visits. The dark ring marks the action the simulation chose.

| Simulation after generation | Rollouts | Scored on level 1 | Scored on level 2 | Scored on level 3 or deeper | Deepest level | Most visits of one root action |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 16.0 | 8.0 | 8.0 | 0.0 | 2 | 5 |
| 1 | 22.5 | 8.5 | 11.0 | 3.0 | 3 | 5 |
| 2 | 26.5 | 11.0 | 12.5 | 3.0 | 4 | 5 |
| 3 | 25.5 | 7.0 | 14.5 | 4.0 | 3 | 5 |
| 4 | 27.0 | 9.0 | 14.0 | 4.0 | 3 | 5 |
| 5 | 26.5 | 8.0 | 12.0 | 6.5 | 4 | 6 |
| 6 | 26.5 | 9.5 | 13.0 | 4.0 | 4 | 5 |
| 7 | 30.0 | 8.0 | 13.0 | 9.0 | 4 | 7 |
| 8 | 30.0 | 9.5 | 13.5 | 7.0 | 4 | 7 |

> [!CAPTION] Table 3. The simulations of the final settings, mean of the two seeds. Scored on a level: how many candidates of that level a simulation scored; the three columns sum to the rollouts. Deepest level and most visits: the highest value of the two seeds.

**Answer: a simulation scores about 9 root actions and spends the rest of its rollouts below them.** With the final settings a simulation has 26 rollouts on average: 34% score a root action, 48% a second action and 18% a third or fourth one. No simulation stayed on level 1: 16 of the 18 reached level 3 and 5 reached level 4.

- **Many root actions are never scored.** In the 11 simulations below the limit of 30 rollouts, a simulation scored 39% of the root actions the network allowed.
- **The simulation returns to what it scored.** 23% of the scored root actions were never visited again. The others were visited up to 7 times; most stop at 4 or 5, because after 3 visits every visit halves the chance of a candidate.

### Which candidate does the next rollout draw?

![Chance of every candidate at the root at the end of the simulation of Figure 3](/assets/experiments/022-draw-probabilities.png)

> [!CAPTION] Figure 5. The root of the simulation of Figure 3, at its end: the chance of each scored root action, and of any new one, to be drawn by one more rollout. Dark blue: with the final temperature. Gray: the same scores and visits with the start temperature. Computed from the recorded scores and visits with the choice rule of the search algorithm.

**Answer: with the final temperature the draw is almost even among the scored candidates, and the visits decide more than the scores.** In Figure 5 the scores of the 5 root actions differ by up to 0.036. The one with 3 visits has a chance of 24%. The 3 with 5 visits have 5% to 6% each, because every visit after the third halved their chance. A new root action is drawn with 49%.

- **What the temperature does:** a candidate that scores 0.02 above the average is 1.11 times as likely as an average one at temperature 0.2, and 1.77 times at the start temperature 0.035. With the start temperature the same simulation would draw a new root action with 45% instead of 49%.
- **The temperature also sets how much the prescore counts.** With the prescore weights 0.1 and 0.1, the best possible prescore is 0.2 above the worst. At temperature 0.2 that makes a new candidate 2.7 times as likely; at 0.035 it was about 300 times. So the change of the temperature also turned the memory of the previous simulation from a strong rule into a weak hint.

### Do the settings change the shape of the tree?

![On which level the rollouts score their candidate](/assets/experiments/022-rollout-levels.png)

> [!CAPTION] Figure 6. Each bar is one combination of settings: the final settings on top, below it the combinations that differ in the named setting. The bar splits all rollouts of its 18 simulations by the level of the candidate they scored. Right: how many root actions a simulation scored on average.

**Answer: yes, and in the expected direction.** Explore weight 10 scores 14 root actions per simulation and almost never goes to level 3. Explore weight 1 scores only 7 and goes deepest. Level influence 0 tries more new candidates when the scores are high, so its trees are wider and flatter. The temperature changes the shape little.

## Do the scores below an action change the final choice?

The simulation takes the root action with the highest score at the end. This score is the own score of the action, mixed with the scores of the candidates scored below it. So the simulation may take another action than the one with the best own score.

| Simulation after generation | Rollouts | Best own score: action | Visits | Own score → at the end | Chosen: action | Visits | Own score → at the end |
| ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| 0 | 16 | Widen conv1 to 32 channels | 2 | 0.440 → 0.456 | the same action | – | – |
| 1 | 16 | New conv layer between conv1 and block_conv + BatchNorm, ReLU | 1 | 0.553 → 0.553 | New conv layer between conv1 and block_conv | 5 | 0.532 → 0.554 |
| 2 | 24 | BatchNorm2d after seq_conv_0 | 3 | 0.590 → 0.567 | Widen seq_conv_0 to 64 channels | 3 | 0.582 → 0.583 |
| 3 | 22 | Widen block_conv to 128 channels | 5 | 0.611 → 0.578 | Widen conv1 to 64 channels | 3 | 0.603 → 0.585 |
| 4 | 24 | BatchNorm2d after seq_conv_0 | 1 | 0.625 → 0.625 | the same action | – | – |
| 5 | 23 | Widen block_conv to a 5×5 kernel | 1 | 0.648 → 0.648 | the same action | – | – |
| 6 | 23 | Widen conv1 to 128 channels | 2 | 0.678 → 0.667 | Duplicate the residual block | 1 | 0.668 → 0.668 |
| 7 | 30 | Widen seq_conv_0_block_0 to 128 channels | 5 | 0.747 → 0.704 | New conv layer between block_conv_block_0 and linear2 + BatchNorm, ReLU | 5 | 0.732 → 0.733 |
| 8 | 30 | Widen conv1 to a 5×5 kernel | 5 | 0.784 → 0.759 | Widen seq_conv_0 to 256 channels | 2 | 0.776 → 0.777 |

> [!CAPTION] Table 4. The nine simulations of Figure 4 (final settings, seed 1). For each: the root action with the best own score and the action the simulation chose, with their visits and their score before and after the scores below them were mixed in. "the same action": the simulation chose the action with the best own score.

**Answer: yes, in 6 of the 9 simulations of Table 4, and mostly because the action with the best own score lost score.** In 5 of these 6 simulations the candidates below the action with the best own score scored lower, its score fell by 0.027 on average, and it ended below the chosen action. In the other 1 the chosen action gained from the candidates below it. The action that fell was not always the one with the most visits: on this seed the two had 3.5 and 3.2 visits on average.

| Child score weight | Simulations | The chosen action had the best own score | The scores below changed the choice | Own score given up |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 18 | 18 | 0 | 0.000 |
| 0.25 | 18 | 11 | 7 | 0.003 |
| 0.5 | 18 | 6 | 12 | 0.007 |

> [!CAPTION] Table 5. Each row: all simulations of the two runs with that child score weight (9 simulations per run). Third column: simulations that chose the root action with the best own score. Fourth column: simulations where another root action had the best own score, so the scores below changed the choice. Last column: how much lower the own score of the chosen action was than the best own score, on average.

With the final settings the scores below changed the choice in 12 of 18 simulations. With child score weight 0 the scores below are ignored and the simulation always takes the best own score. With the final weight of 0.5 it mostly takes another action, whose own score is 0.007 lower on average.

| Visits of a root action | Root actions | Its score at the end minus its own score |
| ---: | ---: | ---: |
| 1 | 36 | +0.000 |
| 2 | 35 | -0.004 |
| 3 | 25 | -0.014 |
| 4 | 31 | -0.027 |
| 5 | 26 | -0.021 |
| 6 or more | 4 | -0.055 |

> [!CAPTION] Table 6. The root actions of the 18 simulations of the final settings, grouped by their visits. Last column: how much the scores below changed the score of the action, on average.

**Why: a candidate below an action mostly scores lower than the action itself.** It is the action plus one more action, scored after the same 10 epochs. It scored lower than its parent in 64% of the 304 cases, by 0.019 on average. So every visit lowers the score of a root action: one visited 4 or more times lost 0.027 or more of its score, while the best own score of a simulation is only 0.007 above the second best. In the 12 simulations of both seeds where the choice changed, the action with the best own score had 4.2 visits and lost 0.033; the chosen action had 2.7 visits.

This is the opposite of what a tree search should do: looking more closely at a good action should make it more certain, not push it down. The runs with child score weight 0.5 still ended higher than those with 0 (Figure 1), but that is one pair of runs per value, within the spread between seeds. So it is not shown whether mixing in the scores below helps or hurts; it is shown that the final choice depends on how often an action happened to be visited.

## How long does a simulation take?

| Simulation after generation | Rollouts | Seconds per simulation | Seconds per rollout |
| ---: | ---: | ---: | ---: |
| 0 | 17.4 | 103 | 5.9 |
| 1 | 22.0 | 136 | 6.2 |
| 2 | 25.6 | 163 | 6.4 |
| 3 | 28.3 | 181 | 6.4 |
| 4 | 28.5 | 189 | 6.6 |
| 5 | 28.9 | 197 | 6.8 |
| 6 | 29.5 | 211 | 7.2 |
| 7 | 29.6 | 217 | 7.3 |
| 8 | 29.5 | 234 | 8.0 |

> [!CAPTION] Table 7. Mean over all 31 runs. One rollout builds one candidate network and scores it (10 epochs of training on the simulation set).

**Answer: about 3 minutes, and the time is set by the number of rollouts, not by a time limit.** A simulation stops when its rollouts are used. One rollout takes 6.8 seconds on average, so a simulation with 27 rollouts takes about 3 minutes. The shortest simulation took 1.5 minutes and the longest 7.6.

- **A rollout gets slower as the network grows,** from 5.9 to 8.0 seconds, because scoring trains a larger network.
- **Simulating is 60% of the time of a run.** A run takes 46 minutes: 27 minutes in its 9 simulations and the rest in the 300 epochs of normal training.
- How the time of a rollout splits between building the candidate and training it was not recorded.

## How does it compare with Monte Carlo 2?

Monte Carlo 2 is the search algorithm growingnn used before. It scores every root action at least once and many of them several times.

| Search algorithm | Complete training runs | Candidates scored per simulation | Minutes per simulation | Lowest accuracy | Mean accuracy | Highest accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Monte Carlo 2, earlier runs | 4 | 83 (20 to 175) | 34 (26 to 52) | 0.623 | 0.739 | 0.816 |
| Boltzmann tree search, all 31 runs | 31 | 27 | 3.0 | 0.547 | 0.754 | 0.832 |
| Boltzmann tree search, final settings | 2 | 26 | 2.9 | 0.797 | 0.815 | 0.832 |

> [!CAPTION] Table 8. A complete training run is one training of 10 generations with its 9 simulations. Candidates scored per simulation: for the Boltzmann tree search the rollouts; for Monte Carlo 2 its measurements, as the mean over its runs and, in brackets, the lowest and highest run. Accuracy: validation accuracy after the last epoch. The four Monte Carlo 2 runs are earlier runs of the same regression, with older code and on another machine.

**Answer: the same accuracy level with about a third of the scorings.** A simulation of the Boltzmann tree search scores 27 candidates; a simulation of Monte Carlo 2 scored 83 on average. All 31 Boltzmann tree search runs together, good and weak settings, have a mean accuracy of 0.754; the four Monte Carlo 2 runs have 0.739. The final settings ended above the best Monte Carlo 2 run on one seed and below it on the other.

The number of scorings can be compared. The minutes cannot be compared directly, because the Monte Carlo 2 runs used another machine and older code. This is a comparison of levels, not yet a controlled one in the same code.

## Summary

- **Final settings:** temperature 0.2 instead of 0.035; every other setting stays at its start value (child score weight 0.5, explore weight 3, level influence 2, one rollout per root action, prescore weights 0.1 and 0.1, no random share). They reached 0.833 and 0.808.
- **How sure:** it is the best combination measured on both seeds. Single values are not shown to be best: the same two runs win every check, and seeds differ by 0.08 on average.
- **More rollouts made the runs worse.** On seed 2 the larger simulations chose a first action with a slightly better own score, which led to a much smaller network and a worse run.
- **The first simulation decides much of the run,** while the own scores of the competing first actions are almost equal.
- **Inside a simulation:** about 26 rollouts score 9 root actions (39% of those the network allows), the rest goes two to four levels deep.
- **Temperature 0.2 makes the draw almost even.** Visits and the explore weight decide where a rollout goes, more than the scores and the prescore.
- **The scores below an action changed the final choice in 12 of 18 simulations,** because a candidate below an action mostly scores lower: the actions explored most lose the most.
- **Cost:** about 3 minutes per simulation, set by the rollouts. About a third of the scorings of Monte Carlo 2 at the same accuracy level.
- **Open:** the limit of 30 rollouts, the prescore for parameters and the random share were not checked or not decided.
