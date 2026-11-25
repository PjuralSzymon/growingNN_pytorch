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

**Room for improvement:** there is one seed per dataset and no random-growth or no-growth control, so this does not show that the search beats random growth. Candidate scores are close, late candidates are measured once, and the last actions come when the learning rate is almost zero. Next: start Tiny ImageNet with 32 channels, measure the closest candidates again on a larger validation set, and compare with random growth at a similar size on at least two seeds.

**Data:** runs in `experiments/output/train_cifar10/runs/exp014_bigger_datasets` (`v1`, and `v1_crashed` for the interrupted attempt), script `experiments/train_cifar10_exp014_bigger_datasets.py`, charts `documentation/website/scripts/generate_experiment_014_charts.py`.
