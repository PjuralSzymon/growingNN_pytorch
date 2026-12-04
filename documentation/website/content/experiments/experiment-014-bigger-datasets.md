# Experiment 014: Monte Carlo 2 on bigger datasets

## Context

This experiment checks whether Monte Carlo 2, developed on CIFAR-10 in Experiment 013, also grows useful networks on CIFAR-100 and Tiny ImageNet, and whether it does better than random growth.

> [!NOTE] **Every number in this report comes from a single run with seed 1.** There is one run per dataset and version, so nothing is a mean over seeds, and differences of a few percentage points may be chance. Experiment 016 repeats CIFAR-100 with three seeds and shows a spread of 5–6 pp between seeds.

## Part 1: setup

The experiment has two versions. Version 1 grew a network on each dataset. Version 2 fixed the weak points found in version 1 and added a random-growth control. Each network starts tiny, with BatchNorm and one residual block, and one action is applied after each generation.

| Setting | CIFAR-10 | CIFAR-100 | Tiny ImageNet |
| --- | --- | --- | --- |
| Classes, image size | 10, 32×32 | 100, 32×32 | 200, 64×64 |
| Starter, version 1 (thousands of parameters) | 0.9 | 1.6 | 2.4 |
| Schedule, version 1 | 10 generations × 30 epochs | 10 × 30 | 10 × 15 |
| Scoring, version 1 | 10 epochs, CCS set, 10% of the training set | the same | 5 epochs, stratified set, 5% of the training set |
| Seed | 1 | 1 | 1 |

> [!CAPTION] Table 1. Version 1 setup. The same on every dataset: an 8-channel starter, growth actions only, 60 s of search per candidate, a score that is the mean of the last 2 scoring epochs, and a learning rate falling along a cosine to almost zero.

| Change in version 2 | Why |
| --- | --- |
| Random-growth control: the same starter and seed, with a random action type and then a random action of that type | Version 1 had no baseline |
| The 4 best candidates are measured again (2 new training seeds) on the whole validation set | In 25 of 27 searches the best candidate led by less than 1 pp |
| 75 s per candidate, searches of up to 45 minutes | Late candidates were measured only once |
| Last action after generation 7, not 8 | The last action came when the learning rate was almost zero |
| Tiny ImageNet: 32-channel starter, 10 × 30 epochs, scored like CIFAR | Version 1 stayed too small and underfit |

> [!CAPTION] Table 2. What changed in version 2. Seed 2 was planned, but the run was stopped after seed 1 (6 runs, about 45 hours) to free the GPU.

## Part 2: version 1, does the network keep learning while it grows?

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

> [!CAPTION] Figure 4. For every search: the lead of the best candidate over the second (left; the dashed line is 1 pp), the number of candidates (middle) and the share of candidates measured only once (right).

Mostly not. In 25 of 27 searches the best candidate led by less than 1 pp. As the network grew, the number of candidates rose to as many as 72, and the late ones were measured only once. An earlier Tiny ImageNet attempt with the same seed was interrupted, and it chose differently: it widened one generation earlier and reached 34.1% validation by generation 7, against 28.6% in the finished run. Because the search runs on a time budget, even the same seed does not repeat exactly.

## Part 3: version 2, is the search better than random growth?

**What we check: does Monte Carlo 2 end above random growth on every dataset?**

![Monte Carlo 2 against random growth, training history](/assets/experiments/014-v2-history.png)

> [!CAPTION] Figure 5. Version 2, seed 1: training (bold solid) and validation (thin dotted) accuracy per epoch, with test accuracy after each generation (dots), on top; parameters in thousands (log scale) below. Blue is Monte Carlo 2, gray is random growth. Gray vertical lines are generation boundaries (30 epochs).

| Dataset | Monte Carlo 2 | Random growth | Lead | Parameters, Monte Carlo 2 / random (thousands) |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-10 | **79.8%** | 71.9% | +7.9 pp | 121.6 / 11.2 |
| CIFAR-100 | **47.9%** | 28.0% | **+19.9 pp** | 116.2 / 11.9 |
| Tiny ImageNet | **42.6%** | 39.9% | +2.7 pp | 390.0 / 176.9 |

> [!CAPTION] Table 3. Final test accuracy after the last generation, seed 1, one run per cell. Training and validation stay within 3.7 pp in all six runs.

**Answer: yes, on all three datasets, but much of the lead is size.** Random growth applied the same order of action types on every dataset. On CIFAR it stayed at about 11 thousand parameters, ten times smaller than the network the search grew. On Tiny ImageNet the starter was already wide, both networks grew large, and the gap is only 2.7 pp.

Version 2 was worse than version 1 on CIFAR-10 (79.8% against 82.7%) and on CIFAR-100 (47.9% against 57.9%). The CIFAR-100 drop comes from a single decision after generation 4: version 1 widened to 128 channels, and version 2 added a residual convolution instead. Tiny ImageNet gained 11.9 pp, mostly because of the wider starter.

## Summary

![Final test accuracy and test accuracy per generation](/assets/experiments/014-v2-results.png)

> [!CAPTION] Final figure. Version 2, seed 1. Left: final test accuracy and parameters of each run; the bold number is the Monte Carlo 2 lead. Right: test accuracy after each generation (solid CIFAR-10, dashed CIFAR-100, dash-dot Tiny ImageNet; blue Monte Carlo 2, gray random growth).

**The main result (one seed): the same search grew a working network on all three datasets and ended above random growth on each, by 2.7 to 19.9 pp.**

| Dataset | Version 1 | Version 2, Monte Carlo 2 | Version 2, random growth |
| --- | ---: | ---: | ---: |
| CIFAR-10 | **82.7%** | 79.8% | 71.9% |
| CIFAR-100 | **57.9%** | 47.9% | 28.0% |
| Tiny ImageNet | 30.7% | **42.6%** | 39.9% |

> [!CAPTION] Table 4. Final test accuracy, seed 1, one run per cell.

- **Growth works beyond CIFAR-10.** Accuracy rose through the generations on every dataset.
- **Width decides most of the result.** The first widening gave the largest rise, and the search's lead over random growth comes largely from bigger networks.
- **The search is unsure of its choices.** Leads were below 1 pp, and measuring the top candidates again in version 2 did not prevent a worse choice on CIFAR-100.

**Room for improvement:** there is only one seed per dataset and version, so none of these differences comes with a seed spread. Random growth also stayed much smaller, so the comparison does not separate good choices from more parameters. Next: run more seeds, and compare against random growth at a matched size.

**Data:** runs in `experiments/output/train_cifar10/runs/exp014_bigger_datasets` (`v1`; `v1_crashed` for the interrupted attempt; `v2/mc2` and `v2/random` for version 2). Script: `experiments/train_cifar10_exp014_bigger_datasets.py` (version 2). Charts: `documentation/website/scripts/generate_experiment_014_charts.py` and `generate_experiment_014_v2_charts.py`. Version 2 snapshot: `documentation/website/data/experiments/experiment-014-v2-random-control.json`.
