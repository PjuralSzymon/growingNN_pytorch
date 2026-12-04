# Experiment 014: Monte Carlo 2 on bigger datasets

## Context

This experiment checks whether Monte Carlo 2, developed on CIFAR-10 in Experiment 013, also grows useful networks on CIFAR-100 and Tiny ImageNet.

## Part 1: does the network keep learning while it grows?

We ran the same search on three datasets, one after another, each from a tiny network with BatchNorm and one residual block. CIFAR-10 is the reference; the other two have more classes, and Tiny ImageNet also has larger images. The results are shown below.

**What we check: does accuracy rise through the generations on every dataset, and where does it stop?**

| Setting | CIFAR-10 | CIFAR-100 | Tiny ImageNet |
| --- | --- | --- | --- |
| Classes, image size | 10, 32×32 | 100, 32×32 | 200, 64×64 |
| Starter (thousands of parameters) | 0.9 | 1.6 | 2.4 |
| First-convolution stride | 1 | 1 | 2 |
| Schedule | 10 generations × 30 epochs | 10 generations × 30 epochs | 10 generations × 15 epochs |
| Scoring | 10 epochs, CCS 10% set | 10 epochs, CCS 10% set | 5 epochs, stratified 5% set |
| Seed | 1 | 1 | 1 |

> [!CAPTION] Table 1. What differs between the datasets. The same everywhere: an 8-channel starter, growth actions only, 60 s of search per candidate within 5–25 minutes (a search goes past the limit if some candidate has not been measured yet), score as the mean of the last 2 scoring epochs, and a learning rate that falls along a cosine to almost zero.

### CIFAR-10

![CIFAR-10 training history](/assets/experiments/014-history-cifar10.png)

> [!CAPTION] Figure 1. CIFAR-10: training and validation accuracy per epoch, test accuracy after each generation (top) and parameters in thousands (bottom). Gray lines are generation boundaries (30 epochs).

**Answer: yes, 43.6% → 82.7% test with 133.7 thousand parameters.** Training and validation stay together (83.5% and 82.2% at the end).

### CIFAR-100

![CIFAR-100 training history](/assets/experiments/014-history-cifar100.png)

> [!CAPTION] Figure 2. CIFAR-100: the same measures as Figure 1. Gray lines are generation boundaries (30 epochs).

**Answer: yes, 13.7% → 57.9% test with 746.0 thousand parameters.** From generation 6 on, training pulls away from validation; it ends 13.5 pp above it, so this is the only run that clearly overfits.

### Tiny ImageNet

![Tiny ImageNet training history](/assets/experiments/014-history-tiny_imagenet.png)

> [!CAPTION] Figure 3. Tiny ImageNet: the same measures as Figure 1. Gray lines are generation boundaries (15 epochs).

**Answer: yes, 7.1% → 30.7% test with 155.8 thousand parameters, but it stays too small.** Training (30.7%) and validation (30.5%) are equal, so the network underfits. It was almost flat until the first widening, after generation 2.

## Part 2: which actions did the search choose?

After each generation the search applies one action. Every action was followed by higher accuracy; the gains became small at the end, on every dataset.

**What we check: which selected actions were followed by the largest gains?**

![Accuracy change after every selected action](/assets/experiments/014-actions.png)

> [!CAPTION] Figure 4. Each selected action, the parameters it added (thousands) and the change in training and validation accuracy from the end of that generation to the end of the next one. The change also includes ordinary continued training.

**Answer: the first widening was followed by the largest training gain on every dataset (+12.0, +10.7 and +9.2 pp).** On CIFAR-100, widening to 128 channels and then adding 128-channel convolutions gave a second rise (+9.1 pp validation after the first of them). Tiny ImageNet spent its first two actions on changes of about 0.6 thousand parameters each. The last action was followed by only +0.3 to +0.7 pp validation, when the learning rate was already almost zero.

| Action | What it does | CIFAR-10 | CIFAR-100 | Tiny ImageNet |
| --- | --- | ---: | ---: | ---: |
| Widen | Gives a convolution more channels | 3 | 2 | 2 |
| Seq. conv | Inserts a convolution between two layers | 3 | 6 | 1 |
| Res. conv | Adds a convolution in a parallel branch | 2 | 1 | 3 |
| Seq. linear, add neurons | Adds or enlarges a linear layer | 0 | 0 | 2 |
| Duplicate block | Copies a residual block | 1 | 0 | 1 |

> [!CAPTION] Table 2. How often each action was selected (9 searches per dataset).

## Part 3: how sure was the search?

The search scores every candidate by a short training and applies the one with the best score. A clear lead means a safe choice; a lead close to zero means that noise may decide.

**What we check: does the best candidate win clearly, and is every candidate measured more than once?**

![Lead of the best candidate, number of candidates and share measured only once](/assets/experiments/014-search.png)

> [!CAPTION] Figure 5. For every search: the lead of the best candidate over the second one (left; the dashed line is 1 pp), the number of candidates (middle) and the share of candidates measured only once (right).

**Answer: mostly not. The lead is below 1 pp in 25 of 27 searches.** The scores come from 1,000–1,120 validation images, so such a lead is small. The number of candidates grows from 14 to as many as 72 while the time stays limited: in the last CIFAR-10 and CIFAR-100 search every candidate was measured only once.

## Part 4: do early choices matter?

An earlier attempt with the same settings and seed was stopped by a blue screen in generation 7. It can still be compared with the finished run, because the search is limited by time and therefore does not repeat exactly.

**What we check: how different can two runs of the same setup become?**

![Two Tiny ImageNet attempts](/assets/experiments/014-tiny-two-attempts.png)

> [!CAPTION] Figure 6. Tiny ImageNet: validation accuracy (top) and parameters in thousands (bottom) of the finished run and the interrupted run. Gray lines are generation boundaries (15 epochs).

**Answer: very different. The interrupted run reached 34.1% validation early in generation 7, against 28.6% at the end of that generation in the finished run.** It widened one generation earlier (after generation 1), and by then had 256.0 thousand parameters against 58.5 thousand. Two runs cannot separate the effect of size from chance.

## Part 5: version 2, is the search better than random growth?

Version 1 could not show that the search matters: a network that grows by random actions might do as well. Version 2 adds that control and fixes the weak points found above. Every dataset is grown twice from the same starter and seed: once by Monte Carlo 2, once by an action picked at random (a random action type, then a random action of that type). Both runs apply 8 actions, after generations 0–7.

| Change in version 2 | Why |
| --- | --- |
| Random-growth control for every dataset | Version 1 had no baseline |
| The 4 best candidates are measured again (2 new training seeds) on the whole validation set | The best candidate led by less than 1 pp in 25 of 27 searches |
| Search time up to 45 minutes (75 s per candidate) instead of 25 | Late candidates were measured only once |
| Last action after generation 7, not 8 | The last action came when the learning rate was almost zero |
| Tiny ImageNet: 32-channel starter, 10 × 30 epochs, scored like CIFAR (10 epochs on 10%) | Version 1 stayed too small and underfit |

> [!CAPTION] Table 4. What changed from version 1. Everything else is as in Table 1. The plan had seeds 1 and 2; the run was stopped after the 6 seed-1 trainings (about 45 hours) to free the GPU for Experiment 015.

**What we check: does Monte Carlo 2 end above random growth on every dataset?**

![Monte Carlo 2 against random growth, training history](/assets/experiments/014-v2-history.png)

> [!CAPTION] Figure 7. Version 2, seed 1: training (bold solid) and validation (thin dotted) accuracy per epoch with test accuracy after each generation (dots) on top, parameters in thousands (log scale) below. Blue is Monte Carlo 2, gray random growth. Gray vertical lines are generation boundaries (30 epochs).

![Final test accuracy and test accuracy per generation](/assets/experiments/014-v2-results.png)

> [!CAPTION] Figure 8. Left: final test accuracy and parameters of each run; the bold number is the Monte Carlo 2 lead. Right: test accuracy after every generation (solid CIFAR-10, dashed CIFAR-100, dash-dot Tiny ImageNet; blue Monte Carlo 2, gray random growth).

**Answer: yes, on all three datasets, by 2.7 to 19.9 pp.**

| Dataset | Monte Carlo 2 | Random growth | Lead | Parameters, Monte Carlo 2 / random (thousands) |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-10 | **79.8%** | 71.9% | +7.9 pp | 121.6 / 11.2 |
| CIFAR-100 | **47.9%** | 28.0% | **+19.9 pp** | 116.2 / 11.9 |
| Tiny ImageNet | **42.6%** | 39.9% | +2.7 pp | 390.0 / 176.9 |

> [!CAPTION] Table 5. Final test accuracy after the last generation, seed 1. Training and validation stay within 3.7 pp of each other in all six runs, so none of them overfits.

The lead comes mostly from size. Random growth picked the same order of action types on every dataset (small convolutions, BatchNorm, a block duplicate, then a widening to only 16 channels on the CIFAR sets), so on CIFAR it stayed at about 11 thousand parameters, ten times smaller than the searched network. On CIFAR-100 the search widened to 32 channels right after generation 0 and was ahead from generation 1 on. On Tiny ImageNet the 32-channel starter is already wide, random growth reached 177 thousand parameters, and the gap shrinks to 2.7 pp.

| Run | Actions after generations 0–7 |
| --- | --- |
| Monte Carlo 2, CIFAR-10 | res. conv, res. conv, widen 32, seq. conv, seq. conv, seq. conv, seq. conv, widen 128 |
| Monte Carlo 2, CIFAR-100 | widen 32, seq. conv, seq. conv, seq. linear, res. conv, res. conv, seq. conv, widen 128 |
| Monte Carlo 2, Tiny ImageNet | seq. conv, seq. conv, duplicate block, res. conv, widen 128, seq. linear, seq. conv, seq. conv |
| Random, all three datasets | seq. conv, BatchNorm, duplicate block, widen (16 on CIFAR, 64 on Tiny ImageNet), seq. linear, seq. conv, seq. linear, res. conv |

> [!CAPTION] Table 6. The actions each run applied, in order.

Version 2 did not improve on version 1 for the CIFAR sets: CIFAR-10 79.8% against 82.7%, CIFAR-100 47.9% against 57.9%. The CIFAR-100 drop comes from a single decision after generation 4, where version 1 widened to 128 channels and version 2 added a residual convolution; Experiment 015 replays that decision. Tiny ImageNet gained 11.9 pp (42.6% against 30.7%), mostly from the wider starter.

## Summary

![Test accuracy and parameters on the three datasets](/assets/experiments/014-summary.png)

> [!CAPTION] Final figure. Test accuracy after each generation (left; the legend gives the final value) and parameters in thousands (right), seed 1.

**The main result: the same search grew a working network on all three datasets, starting from 0.9–2.4 thousand parameters.**

| Dataset | Test, first → last generation | Final training / validation | Parameters (thousands) | Time |
| --- | ---: | ---: | ---: | ---: |
| CIFAR-10 | 43.6% → **82.7%** | 83.5% / 82.2% | 133.7 | 4.5 h |
| CIFAR-100 | 13.7% → **57.9%** | 71.5% / 58.0% | 746.0 | 6.1 h |
| Tiny ImageNet | 7.1% → **30.7%** | 30.7% / 30.5% | 155.8 | 6.4 h |

> [!CAPTION] Table 3. Final results, one seed per dataset. Test accuracy is from the last generation, not the best one.

- **CIFAR-10 is the best result for its size.** It ends at 82.7%; Monte Carlo 2 in Experiment 013 Phase 18 had 80.0% after 300 epochs with 485 thousand parameters. Phase 18 used a 450-epoch schedule, so part of the gain may come from the learning rate.
- **CIFAR-100 learned well once it became wide.** Experiment 009 averaged 62.8% with 1.8–3.9 million parameters, from a different starter and schedule.
- **Tiny ImageNet needs width early.** The first widening nearly doubled its test accuracy (9.1% → 17.5%).

- **The search beats random growth (version 2).** Monte Carlo 2 ended 7.9, 19.9 and 2.7 pp above random growth from the same starter, but it also grew networks 2–10 times larger, so part of the lead is size.

**Room for improvement:** there is one seed per dataset in each version, and random growth stayed much smaller, so the comparison does not separate good choices from more parameters. Version 2 measured the closest candidates again and still chose worse than version 1 on CIFAR-100; Experiment 015 shows why. Next: compare with random growth at a matched size, and run the planned second seed.

**Data:** runs in `experiments/output/train_cifar10/runs/exp014_bigger_datasets` (`v1`, `v1_crashed` for the interrupted attempt, `v2/mc2` and `v2/random` for version 2), script `experiments/train_cifar10_exp014_bigger_datasets.py` (version 2), charts `documentation/website/scripts/generate_experiment_014_charts.py` and `generate_experiment_014_v2_charts.py`, version 2 snapshot `documentation/website/data/experiments/experiment-014-v2-random-control.json`.
