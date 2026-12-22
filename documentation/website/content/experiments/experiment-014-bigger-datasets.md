# Experiment 014: Monte Carlo 2 on bigger datasets

## Context

This experiment checks whether Monte Carlo 2, developed on CIFAR-10 in Experiment 013, also grows useful networks on CIFAR-100 and Tiny ImageNet, and whether it does better than random growth.

> [!NOTE] **Every number in this report comes from one run with seed 1.** There is one run per dataset and part, so nothing is a mean over seeds.

## Setup

Every run starts from a tiny network with BatchNorm and one residual block, and Monte Carlo 2 applies one growth action after each generation. Part 1 grows a network on each dataset. Part 2 grows them again, after a few changes that came from Part 1, next to a control run that grows by random actions.

| Setting | Part 1 | Part 2 |
| --- | --- | --- |
| Datasets | CIFAR-10 (10 classes, 32×32), CIFAR-100 (100 classes, 32×32), Tiny ImageNet (200 classes, 64×64) | the same |
| Runs per dataset | Monte Carlo 2 | Monte Carlo 2, and a random-growth control from the same starter and seed: a random action type, then a random action of that type |
| Starter | 8 channels: 0.9, 1.6 and 2.4 thousand parameters (CIFAR-10, CIFAR-100, Tiny ImageNet) | the same on CIFAR; Tiny ImageNet 32 channels, 16.6 thousand parameters |
| Training | 10 generations × 30 epochs; Tiny ImageNet 10 × 15; learning rate on a cosine to almost zero | 10 × 30 on every dataset; the same learning rate |
| Actions | growth only, after generations 0 to 8 (9 searches) | after generations 0 to 7: after that the learning rate is almost zero |
| Scoring a candidate | trained 10 epochs on a CCS simulation set of 10% of the training images, scored by validation accuracy (mean of the last 2 epochs); Tiny ImageNet 5 epochs on a stratified set of 5% | 10 epochs on 10% on every dataset (Tiny ImageNet still stratified) |
| Search time | 60 s per candidate, at most 25 minutes a search | 75 s per candidate, at most 45 minutes |
| Which candidate is applied | the one with the best mean score in the search | the 4 with the best mean score are each trained 2 more times, with new seeds, and scored on the whole validation set; the one with the best sum of these 2 scores is applied |

> [!CAPTION] Table 1. Settings of the two parts. Part 2 changes only what Part 1 showed to be weak: no baseline, near-equal best candidates (Figure 4), late candidates measured once, a last action at almost zero learning rate, and a Tiny ImageNet network that stayed too small. Seed 2 was planned for Part 2, but the runs were stopped after seed 1 (6 runs, about 45 hours) to free the GPU.

## Part 1: does the network keep learning while it grows?

**What we check: does accuracy rise through the generations on every dataset?**

![CIFAR-10 training history](/assets/experiments/014-history-cifar10.png)

> [!CAPTION] Figure 1. CIFAR-10, seed 1: training and validation accuracy per epoch, with test accuracy after each generation (top), and parameters in thousands (bottom). Gray lines are generation boundaries (30 epochs).

![CIFAR-100 training history](/assets/experiments/014-history-cifar100.png)

> [!CAPTION] Figure 2. CIFAR-100, seed 1: the same measures as Figure 1 (30 epochs per generation).

![Tiny ImageNet training history](/assets/experiments/014-history-tiny_imagenet.png)

> [!CAPTION] Figure 3. Tiny ImageNet, seed 1: the same measures as Figure 1 (15 epochs per generation).

**Answer: yes, on all three datasets.**
- **CIFAR-10** rose from 43.6% to 82.7% test accuracy.
- **CIFAR-100** rose from 13.7% to 57.9% and overfits: training ends 13.5 pp above validation.
- **Tiny ImageNet** rose only from 7.1% to 30.7%. Training and validation are equal, so the network was too small.

On every dataset the largest rise came after the first widening (+9 to +12 pp training).

**Was the search sure of its choices?**

![Lead of the best candidate, number of candidates and share measured only once](/assets/experiments/014-search.png)

> [!CAPTION] Figure 4. For every search of Part 1: how far the best candidate's score (its validation accuracy on the simulation set) is above the second best, in percentage points, with a dashed line at 1 pp (top left); the number of candidates (top right); the share of candidates measured only once (bottom left); and the mean number of measurements per candidate, with a dashed line at 1 (bottom right). A candidate is one action applied to the current network.

Mostly not. In 25 of 27 searches the best candidate led by less than 1 pp. As the network grew, the number of candidates rose to as many as 72, while a search had about the same time, so the mean number of measurements per candidate fell from 4 to 9 in the first search to 1.0 to 1.7 in the last; in the last two searches on CIFAR, 90 to 100% of the candidates were measured only once. An earlier Tiny ImageNet attempt with the same seed was interrupted, and it chose differently: it widened one generation earlier and reached 34.1% validation by generation 7, against 28.6% in the finished run. Because the search runs on a time budget, even the same seed does not repeat exactly.

## Part 2: is the search better than random growth?

**What we check: does Monte Carlo 2 end above random growth on every dataset?**

![Final test accuracy and test accuracy per generation](/assets/experiments/014-v2-results.png)

> [!CAPTION] Figure 5. Part 2, seed 1. Left: final test accuracy and parameters of each run; the bold number is the Monte Carlo 2 lead. Right: test accuracy after each generation (solid CIFAR-10, dashed CIFAR-100, dash-dot Tiny ImageNet; blue Monte Carlo 2, gray random growth).

| Dataset | Monte Carlo 2 | Random growth | Lead | Parameters, Monte Carlo 2 / random (thousands) |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-10 | **79.8%** | 71.9% | +7.9 pp | 121.6 / 11.2 |
| CIFAR-100 | **47.9%** | 28.0% | **+19.9 pp** | 116.2 / 11.9 |
| Tiny ImageNet | **42.6%** | 39.9% | +2.7 pp | 390.0 / 176.9 |

> [!CAPTION] Table 2. Final test accuracy after the last generation, seed 1, one run per cell. Training and validation stay within 3.7 pp in all six runs.

**Answer: yes, on all three datasets, but much of the lead is size.** Random growth applied the same order of action types on every dataset. On CIFAR it stayed at about 11 thousand parameters, ten times smaller than the network the search grew. On Tiny ImageNet the starter was already wide, both networks grew large, and the gap is only 2.7 pp.

Part 2 ended below Part 1 on CIFAR-10 (79.8% against 82.7%) and on CIFAR-100 (47.9% against 57.9%). The CIFAR-100 drop comes from a single decision after generation 4: Part 1 widened to 128 channels, and Part 2 added a residual convolution instead. Tiny ImageNet gained 11.9 pp, mostly because of the wider starter.

## Summary

- **Growth works beyond CIFAR-10.** Accuracy rose through the generations on all three datasets, most after the first widening.
- **The search beats random growth, but mostly by size.** In Part 2 it ended 2.7 to 19.9 pp above random growth, with networks up to ten times larger.
- **The Part 2 changes did not help on CIFAR.** CIFAR-10 ended 2.9 pp and CIFAR-100 10.0 pp below Part 1; Tiny ImageNet gained 11.9 pp, mostly from its wider starter.
- **The search cannot tell its best candidates apart.** The best led by less than 1 pp in 25 of 27 searches, and late candidates were measured once.
