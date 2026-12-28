# Experiment 027: five searches on the same task, and what decides how well a network grows

After every generation growingnn picks one growth action with a search. Until now this was Monte Carlo 2, which learned CIFAR-10 in Experiment 013. Three experiments compare it with the Boltzmann search of report 023, in its default form and with three changes.

**Which search grows the best networks, and what does it cost?**

> [!NOTE] Experiments and reports are numbered separately. This report covers Experiments 035, 037 and 045. How the Boltzmann search works is explained in report 023. The library has only Growing now: Default was its setting when these experiments ran, and Maximum and Longer were removed after them.

## Setup

A search tries the possible actions on copies of the network. One **measurement**, or rollout, applies an action to a copy, trains it for some **scoring epochs** and takes its accuracy as the **score**. The searches differ only in how they use the measurements:

| Search | What it does | Scoring epochs | Runs on CIFAR-10 | Runs on CIFAR-100 |
| --- | --- | --- | --- | --- |
| **Monte Carlo 2** | measures every action twice, then tries further actions on top of it until 25 minutes are over; the best four are measured twice more and one of them wins | 10 | 5 (Exp. 037) | 3 (Exp. 037) |
| **Default** | Boltzmann search: 7 measurements per possible action, most of them on the good actions; the best mean score wins | 10 | 12 (4 in Exp. 035, 5 in 037, 3 in 045) | 3 (Exp. 037) |
| **Maximum** | as Default, but the action with the best single score wins | 10 | 5 (Exp. 037) | |
| **Longer** | as Default, but a search trains longer and longer: a quarter of its measurements each with 5, 10, 15 and 20 epochs, so 25% more training | 5 to 20 | 5 (Exp. 037) | |
| **Growing** | as Default, but the scoring grows from 3 to 17 epochs in 15 steps, with the same training in total | 3 to 17 | 3 (Exp. 045) | |

> [!CAPTION] Table 1. The five searches. All 36 runs finished.

Everything else is the same CIFAR-10 growth regression in every run:

| Fixed in every run | Value |
| --- | --- |
| Data | 45,000 training images, 5,000 validation images, 10,000 test images for reporting only |
| Start | a small residual network with 904 parameters (1,624 on CIFAR-100, which has 100 classes) |
| Training | 10 generations of 30 epochs, one growth action after each of the first nine |
| Simulation set | 10% of the training images (4,500 of 45,000) |
| Result of a run | validation accuracy as the mean of the last 10 epochs, because single epochs jump by several points |

> [!CAPTION] Table 2. The fixed settings. Experiment 037 ran on NVIDIA H100 and Experiment 045 on H200 GPUs; Experiment 035 did not record its GPU.

## Which search grows the best networks?

![Validation and training accuracy of all 36 runs](/assets/experiments/027-all-runs.png)

> [!CAPTION] Figure 1. The final accuracy of all 36 runs, one column per search. One dot is one full run with one seed; its value is the mean of the last 10 epochs. Top: validation. Bottom: training, measured on the randomly changed training images. The marker shows the experiment. Filled: the first action widened a convolution to 32 channels; open: it was a smaller action. Lines: mean of the column.

**Answer: Growing and Monte Carlo 2 are the best on average, and almost level.** Growing is ahead by 0.6 points on validation, Monte Carlo 2 by 0.3 on test. Such small differences can be chance, because the runs of one search differ by several points.

| CIFAR-10, mean of the runs | Runs | Validation | Test | Training | Hours of search |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Growing** | 3 | **78.6%** | 78.5% | 83.4% | **1.0** |
| Monte Carlo 2 | 5 | 78.0% | **78.8%** | 82.8% | 3.8 |
| Default | 12 | 77.7% | 77.4% | 82.5% | 1.2 |
| Maximum | 5 | 76.4% | 76.2% | 81.7% | 1.5 |
| Longer | 5 | 72.3% | 73.2% | 75.0% | 1.8 |

> [!CAPTION] Table 3. The five searches on CIFAR-10. On CIFAR-100 Monte Carlo 2 and Default are level too: 50.1% and 51.0% validation.

Training and validation accuracy put the searches in the same order, so overfitting does not hide a better one.

![Training of all CIFAR-10 runs](/assets/experiments/027-training.png)

> [!CAPTION] Figure 2. All 30 CIFAR-10 runs, one column per search; thin: single runs, bold: their mean. Top: validation accuracy as the mean of the last 10 epochs. Middle: training accuracy of every epoch. Bottom: parameters in thousands. Gray lines: generation boundaries (30 epochs each); one action is applied at each.

Every search has runs that rise quickly and runs that stay low from generation 2 on. The low runs are those whose networks stay small (bottom row).

## What does each search cost?

![What the searches of each run cost](/assets/experiments/027-cost.png)

> [!CAPTION] Figure 3. The cost of the searches in all 30 CIFAR-10 runs; one dot is one run, with the nine searches of that run added up. a) How many networks the searches trained. b) The epochs of all these trainings. c) The time of the searches. d) Accuracy against that time: the diamond is the mean of a search, the dots are its single runs. Best is the upper left corner: high accuracy, little time. The colors are the same in all four panels; markers and lines of a) to c) as in Figure 1.

**Answer: Growing and Default cost the least, Monte Carlo 2 by far the most.** For the accuracy it reaches, Growing is clearly the better choice than Monte Carlo 2: about the same result with a third of the scoring epochs (18,213 against 57,188 per run). Its time is even lower than a third, because it ran on a faster GPU.

- **Monte Carlo 2 trains many more networks,** 5,719 per run against about 1,800 for Growing and Default. Only 14% of them test the actions it has to choose from; the others try further actions on top.
- **Growing and Default cost the same.** Both do 7 rollouts per possible action with 10 epochs on average, so their rollouts differ only because the networks offered different numbers of actions.

## How much does a single run say?

**Answer: very little.** The Default search was the baseline in all three experiments, so it was trained 12 times, on 5 different seeds.

| Seed | Exp. 035 | Exp. 037 | Exp. 045 |
| --- | ---: | ---: | ---: |
| 1 | 77.6% | 79.7% | 79.6% |
| 2 | 73.2% | 80.1% | 76.3% |
| 3 | 79.3% | 80.5% | 80.6% |
| 4 | 78.7% | **67.6%** | |
| 5 | | 78.6% | |
| Mean | 77.2% | 77.3% | 78.8% |

> [!CAPTION] Table 4. Validation accuracy of the same search with the same settings in three experiments.

**The same seed does not give the same result:** seed 4 ended at 78.7% once and at 67.6% once. So one run, or one seed, cannot decide between two searches.

## Are longer trainings more exact?

Longer and Growing train longer towards the end of a search, to decide better between the best actions. This helps only if a longer training gives a more exact score.

**Answer: only up to about 10 epochs.** The same action gets another score each time it is measured. With 3 to 5 epochs these scores differ by 2.9 points, with about 10 epochs by 2.4, and after that they do not get closer.

![How much repeated scores of one action differ, by scoring epochs](/assets/experiments/027-noise.png)

> [!CAPTION] Figure 4. How much the scores of one action differ when it is measured again (standard deviation), for short and long trainings in the Growing search. Smaller is more exact. Dashed line: how far the best two actions of a search are apart on average (Default).

The best two actions are only 0.3 points apart. So even long trainings are far too inexact to decide with one measurement, and measuring an action more often helps more than training it longer.

## Can short and long trainings be compared?

In Longer and Growing, the actions of one search are scored after trainings of different lengths. These scores cannot be compared directly: an action trained for 17 epochs usually gets a higher score than the same action trained for 3, only because it trained longer.

So the search corrects for the length. From all its scores it estimates the **score increase**: how many points an average action gains when it trains for 17 epochs instead of 3. Then it adds the missing points to the scores of the shorter trainings. For example, with an estimated increase of 2 points, a score of 50% after 3 epochs counts as 52%.

**Answer: not reliably, because the estimated increase is often wrong.**

![Estimated score increase from 3 to 17 scoring epochs in every Growing search](/assets/experiments/027-estimated-increase.png)

> [!CAPTION] Figure 5. The score increase from 3 to 17 scoring epochs, as estimated by each of the 27 searches of Growing (one bar per search). Gray: positive, as expected. Red: negative, so the search lowered the scores of its shortest trainings instead of raising them.

The estimates range from -4.8 to +7.6 points, and 9 of 27 are negative. The best two actions of a search are only 0.3 points apart, so such an error can decide which action wins.

The cause is the order of the measurements. A search measures one action several times in a row and then moves on to others, while the scoring epochs grow. So some actions get mostly short trainings and others mostly long ones, and the estimate cannot separate the effect of the length from the quality of the action.

## What makes one run better than another?

**Answer: the size its network reaches, whatever search was used.** Every doubling of the network comes with 3.4 more points. Longer looks weak mostly because its networks stayed small.

![Accuracy against size of all CIFAR-10 runs](/assets/experiments/027-size.png)

> [!CAPTION] Figure 6. The 30 CIFAR-10 runs: final validation accuracy against final size. Black: fitted curve.

## How good are the actions that a search chooses?

Our 36 runs cannot answer this: they show what the chosen action brought, but not what the others would have brought. So this section uses older measurements (Experiments 028 and 032) of three networks from the same task, each after generation 1 and after generation 4:

1. **What is every action really worth?** Up to 24 possible actions were each applied to a copy of the network, and every copy was trained for a whole generation. The accuracy after it is the value of the action.
2. **Which action does a search choose?** The same actions also have 20 recorded short scores. Every Boltzmann search ran on these scores, without seeing the values. Then the value of the action it chose was looked up. A search draws its actions partly at random, so this was repeated 2,000 times.

This gives six tests. To average them, every choice is put on a scale: 0% is what choosing at random would bring, 100% is what the best action brings. For example, when a random action brings 52% accuracy, the best one 62% and the choice of the search 55%, the search is at 30%.

![The choices of the four Boltzmann searches in six tests, and how close they come to the best action on average](/assets/experiments/027-values.png)

> [!CAPTION] Figure 7. a) One row per test: a network at one moment of its growth. Gray dots: what each tested action is worth, compared with the mean of all of them (black line). Green: the best action. Diamonds: what the choices of each search are worth, as the mean of 2,000 repeats; they are drawn above and below the row only so that they do not cover each other. b) The same choices on the scale from random (0%) to the best action (100%), as the mean of the six tests.

**Answer: better than choosing at random, but far from the best.** On average the searches reach 23% to 36% of the gain that the best action has over a random one.

**This is no ranking of the four searches.** The results of one search differ much more from test to test than the four means do, and for trainings of more than 10 epochs only 4 scores per action were recorded. Monte Carlo 2 could not be tested in this way.

In all six tests the best action was the same kind: giving a convolution more channels, mostly so many that the network became 3 to 13 times bigger. The searches often miss it, probably because a short training on 10% of the images is not enough for a big change to pay off.

## How does Growing compare with Monte Carlo 2, seed by seed?

Experiment 013 is where Monte Carlo 2 first learned CIFAR-10 from the same small network. Its runs are shown next to the Monte Carlo 2 of today (Experiment 037) and Growing.

![Training histories and search time of Monte Carlo 2 and Growing for seeds 1, 2 and 3](/assets/experiments/027-seed-by-seed.png)

> [!CAPTION] Figure 8. One row per seed. Left: training accuracy of every epoch. Middle: validation accuracy, as the mean of the last 10 epochs. Right: the hours that all searches of the run took. Thin black lines: Monte Carlo 2 in Experiment 013, which had only seeds 1 and 2; seed 2 crashed after 150 epochs. Gray vertical lines: generation boundaries (30 epochs each); one action is applied at each.

**Answer: Growing ended higher on two of three seeds, and needed less than a third of the time on all three.** It reached 78.8%, 75.0% and 81.9% validation, Monte Carlo 2 75.2%, 82.3% and 69.9%. No search wins on every seed, so three seeds do not decide which one is more accurate. The time does not depend on luck in this way: 0.7 to 1.1 hours against 3.8.

**Compared with Experiment 013, the accuracy is the same and the time much shorter.** Its complete run ended at 79.6% after 7.8 hours of search, with 485,504 parameters; Growing has 113,456 on average. Not all of this time is saved by the search: Monte Carlo 2 itself went from 7.8 to 3.8 hours, with 32 times more rollouts, thanks to faster code and probably a faster GPU.

## Summary

- **The Boltzmann search with growing scoring epochs (3 to 17) had the best average result, so it is the default search from now on.** It reached slightly more than Monte Carlo 2 (78.6% against 78.0% validation) with a third of the scoring epochs. The lead in accuracy is within chance; the lead in cost is clear.
- **The same search with 10 scoring epochs all the time is also very good and worth trying,** with `gnn.BoltzmannSearch(scoring_epochs=(10, 10))`. On the same three seeds it ended level with Growing (78.8% against 78.6%) at the same cost, and in simulated searches it found the best action more often. It is the better choice when a network has only very few possible actions.
- **Longer trainings are not more exact** than 10 epochs, and short and long ones are hard to compare. So the scoring epochs are not where the next gain is.
- **The same seed does not repeat:** the same settings ended between 67.6% and 80.6%. Comparisons need many runs.
- **The searches choose better than chance, but far from the best.** In a separate test on older networks, the four Boltzmann searches reached 23% to 36% of the gain that the best action has over a random one, because they often miss the large widenings that help most. A score that recognises them is the most promising next step.
- **Since Experiment 013** the accuracy stayed the same, the searches became about 8 times faster, and the networks 4 times smaller.
