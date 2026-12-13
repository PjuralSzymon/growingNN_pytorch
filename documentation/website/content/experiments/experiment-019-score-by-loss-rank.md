# Experiment 019: scoring candidates by the rank of their loss

## Introduction

The search used to score a candidate by its validation accuracy (or by 1 / (loss + 1)) after training it on the simulation set. Both have a fixed scale: late in training all good candidates get almost the same number (a loss of 3.551 gives 0.21973, a loss of 3.553 gives 0.21964), while Monte Carlo 2 adds an exploration bonus that is far larger, so the score has almost no say in which candidate is measured again.

The **loss rank** score was tried as a fix: a candidate is scored by the place of its validation loss among the candidates the search compares, 1 for the lowest loss, 0 for the highest and the others spread evenly between them. A search compares only candidates grown from the same network, so only their order would matter. It was added as the default score, `gnn.Score(loss_rank=1.0)`, in commit `3558cfe` on branch `work/adding-score-by-rank`. With it, Monte Carlo 2 also scored every candidate again among its siblings after each measurement, and ranked the finalists among each other for each seed.

**Research question:** do networks grow as well with the loss-rank score as with the previous scores?

**Answer: no.** In both tests the loss-rank score grew smaller networks that ended worse, so it was dropped; growingnn keeps the previous scores (branch `work/generalization`). The CIFAR-10 growth regression, the check every branch must pass before it is merged, showed it first:

| Test | Previous score | Loss rank |
| --- | --- | --- |
| CIFAR-10 growth regression, validation accuracy | 81.2% and 81.5% (seeds 1, 2) | 72.0% (seed 1) |
| CIFAR-10 growth regression, parameters | 308k and 272k | 73k |
| TinyStories (Experiment 021 stage 3, convolution start), validation loss | 3.366 | 3.574 |
| TinyStories, parameters | 28k | 19k |

> [!CAPTION] Table A. The two tests after their last generation; the previous score is validation accuracy for CIFAR-10 and 1 / (loss + 1) for TinyStories. Details below.

## Setup

Two tests, each run with the previous score and with loss rank. First, the CIFAR-10 growth regression script, `tests/regression/training/cifar10_growth_regression.py`, unchanged except for the score:

| Setting | Value |
| --- | --- |
| Data | CIFAR-10: 45,000 training images (random crop, flip, cutout), 5,000 validation, the 10,000 test images for reporting only |
| Start | a residual network with 904 parameters |
| Training | 10 generations of 30 epochs, SGD with momentum 0.9, cosine learning rate from 0.1 to 0.001 over 450 epochs |
| Search | Monte Carlo 2, 25 minutes per search, each candidate trained 10 epochs on a CCS simulation set (10% of the training images), no rollout |
| Score (tested) | before: `Score(accuracy=1.0, loss_rank=0.0)`; now: `Score(loss_rank=1.0)`; both average the last 2 scoring epochs |

> [!CAPTION] Table 0. Settings of both runs; only the score differs.

Results scored by accuracy: `experiments/output/train_cifar10/runs/exp019_export_regression/regression_after_widening_fix` (the runs after the conv widening fix in Experiment 017). Results scored by loss rank: `experiments/output/train_cifar10/runs/exp022_score_by_loss_rank/regression_loss_rank`, with the code it ran in `code_version.txt`.

## Results

### CIFAR-10 growth regression

The regression script was run with loss rank once (seed 1) and compared with its last two runs scored by accuracy, made after the conv widening fix of Experiment 017 on the same code apart from the score.

![CIFAR-10 growth scored by accuracy and by loss rank](/assets/experiments/019-cifar10-loss-rank.png)

> [!CAPTION] Figure 1. CIFAR-10 growth with the regression script, candidates scored by validation accuracy (blue) and by loss rank (orange); one line per seed. Top: training accuracy (bold) and validation accuracy (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (30 epochs per generation).

| Score | Seed | Generations | Validation | Test | Parameters | Channel widenings chosen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| scored by accuracy | 1 | 10 of 10 | 81.2% | 81.9% | 308k | 2 |
| scored by accuracy | 2 | 10 of 10 | 81.5% | 82.1% | 272k | 2 |
| scored by loss rank | 1 | 10 of 10 | 72.0% | 72.1% | 73k | 3 |

> [!CAPTION] Table 1. Each run of Figure 1, after its last epoch so far. "Channel widenings chosen" counts the searches that chose more channels for a convolution (known only for finished seeds).

Scored by loss rank, the run reached 72.0% validation after 10 generations; scored by accuracy the same script reached 81.2% and 81.5%. Up to generation 3 both grew alike (at epoch 60 loss rank was even ahead). From generation 4 on, loss rank chose only small actions and the network stayed four times smaller; the large channel widenings ranked in the middle or at the bottom of their searches. The two accuracy seeds differ by 0.3 points, the loss-rank seed is 9 points below them.

| Generation | scored by accuracy, seed 1 | scored by accuracy, seed 2 | scored by loss rank, seed 1 |
| ---: | ---: | ---: | ---: |
| 0 | 43.3%, 1k | 44.6%, 1k | 41.9%, 1k |
| 1 | 42.5%, 2k | 52.6%, 3k | 53.7%, 2k |
| 2 | 53.7%, 4k | 55.3%, 5k | 53.9%, 4k |
| 3 | 58.0%, 6k | 59.9%, 21k | 58.7%, 8k |
| 4 | 65.9%, 49k | 66.2%, 58k | 60.4%, 10k |
| 5 | 67.8%, 66k | 72.6%, 95k | 64.8%, 14k |
| 6 | 72.7%, 103k | 73.7%, 132k | 66.2%, 45k |
| 7 | 72.5%, 177k | 77.3%, 198k | 63.1%, 55k |
| 8 | 77.0%, 242k | 80.6%, 235k | 69.8%, 64k |
| 9 | 81.2%, 308k | 81.5%, 272k | 72.0%, 73k |

> [!CAPTION] Table 1b. Validation accuracy and parameters at the end of each generation of the regression runs (the network after the action chosen at the end of the generation before).

### TinyStories: Experiment 021 stage 3

Stage 3 of Experiment 021 grows a small language model (8k parameters, width 4) on TinyStories for 10 generations of 10 epochs, with AdamW at learning rate 0.01, and a Monte Carlo search of 5 minutes after each generation. Its runs were done once with the previous score, `Score(loss=1.0)` (1 / (loss + 1)), and once with `Score(loss_rank=1.0)`. Script: `experiments/exp021_tinystories_growth_settings.py`; results: `experiments/output/llm/runs/exp021_tinystories_growth_settings` (loss rank in `loss_rank_runs/`, the stopped attention run in `stopped_runs/`).

![TinyStories growth with the previous score and with loss rank](/assets/experiments/019-tinystories-loss-rank.png)

> [!CAPTION] Figure 2. Experiment 021 stage 3, previous score (blue) and loss rank (orange), seed 1. Top: training loss (bold) and validation loss (dotted). Bottom: parameters. Gray lines are generation boundaries (10 epochs per generation). Where the runs grew alike the orange line covers the blue one.

| Start | Score | Epochs | Validation loss | Parameters |
| --- | --- | ---: | ---: | ---: |
| convolution start | previous score | 100 of 100 | 3.366 | 28k |
| convolution start | loss rank | 100 of 100 | 3.574 | 19k |
| attention start | previous score | 100 of 100 | 3.563 | 22k |
| attention start | loss rank | 60 of 100 | 3.600 | 21k |

> [!CAPTION] Table 2. Each run of Figure 2 after its last epoch.

The loss falls only after a widening (Add Neurons, ×1.5 width). With the previous score the convolution start was widened three times, at generations 1 to 3; with loss rank twice, and from generation 3 on it chose actions of 20 to 165 parameters among 182 to 548 candidates, each measured about once. That one widening is the whole difference: 3.57 against 3.37.

### The searches: every action from the root

The figures below show, for each generation of the run scored by loss rank (seed 1), every action the search tried from the current network. The rank spreads these actions evenly from 0 to 1 whatever their losses, so its distribution is the same in every search (mean 0.5); what changes is the losses behind it. The board saves only the mean loss of each action, not each measurement, so the spread of one action's measurements is not shown.

#### Generation 0

![Root actions of the search after generation 0](/assets/experiments/019-root-actions-gen0.png)

> [!CAPTION] Figure 3. Search after generation 0 (904 parameters before it): 16 actions from the root, 138 measurements in 27 minutes. Each dot is one action at its mean validation loss on the simulation set; the dot area is the number of times it was measured. Next to it: its loss rank among the other actions (1 lowest loss, 0 highest), and for the four finalists their ranks when measured again on the whole validation set, once per seed. In brackets on the left: the parameters the action adds.

Loss from 1.763 to 1.890; the best two differ by 0.010.

#### Generation 1

![Root actions of the search after generation 1](/assets/experiments/019-root-actions-gen1.png)

> [!CAPTION] Figure 4. Search after generation 1 (1,504 parameters before it): 22 actions from the root, 127 measurements in 27 minutes. Each dot is one action at its mean validation loss on the simulation set; the dot area is the number of times it was measured. Next to it: its loss rank among the other actions (1 lowest loss, 0 highest), and for the four finalists their ranks when measured again on the whole validation set, once per seed. In brackets on the left: the parameters the action adds.

Loss from 1.619 to 1.897; the best two differ by 0.010.

#### Generation 2

![Root actions of the search after generation 2](/assets/experiments/019-root-actions-gen2.png)

> [!CAPTION] Figure 5. Search after generation 2 (4,056 parameters before it): 20 actions from the root, 117 measurements in 27 minutes. Each dot is one action at its mean validation loss on the simulation set; the dot area is the number of times it was measured. Next to it: its loss rank among the other actions (1 lowest loss, 0 highest), and for the four finalists their ranks when measured again on the whole validation set, once per seed. In brackets on the left: the parameters the action adds.

Loss from 1.573 to 1.749; the best two differ by 0.013.

#### Generation 3

![Root actions of the search after generation 3](/assets/experiments/019-root-actions-gen3.png)

> [!CAPTION] Figure 6. Search after generation 3 (7,824 parameters before it): 20 actions from the root, 106 measurements in 27 minutes. Each dot is one action at its mean validation loss on the simulation set; the dot area is the number of times it was measured. Next to it: its loss rank among the other actions (1 lowest loss, 0 highest), and for the four finalists their ranks when measured again on the whole validation set, once per seed. In brackets on the left: the parameters the action adds.

Loss from 1.506 to 1.786; the best two differ by 0.011.

#### Generation 4

![Root actions of the search after generation 4](/assets/experiments/019-root-actions-gen4.png)

> [!CAPTION] Figure 7. Search after generation 4 (10,144 parameters before it): 28 actions from the root, 101 measurements in 27 minutes. Each dot is one action at its mean validation loss on the simulation set; the dot area is the number of times it was measured. Next to it: its loss rank among the other actions (1 lowest loss, 0 highest), and for the four finalists their ranks when measured again on the whole validation set, once per seed. In brackets on the left: the parameters the action adds.

Loss from 1.436 to 1.612; the best two differ by 0.009.

#### Generation 5

![Root actions of the search after generation 5](/assets/experiments/019-root-actions-gen5.png)

> [!CAPTION] Figure 8. Search after generation 5 (14,240 parameters before it): 28 actions from the root, 100 measurements in 27 minutes. Each dot is one action at its mean validation loss on the simulation set; the dot area is the number of times it was measured. Next to it: its loss rank among the other actions (1 lowest loss, 0 highest), and for the four finalists their ranks when measured again on the whole validation set, once per seed. In brackets on the left: the parameters the action adds.

Loss from 1.437 to 1.626; the best two differ by 0.007.

#### Generation 6

![Root actions of the search after generation 6](/assets/experiments/019-root-actions-gen6.png)

> [!CAPTION] Figure 9. Search after generation 6 (45,472 parameters before it): 31 actions from the root, 83 measurements in 28 minutes. Each dot is one action at its mean validation loss on the simulation set; the dot area is the number of times it was measured. Next to it: its loss rank among the other actions (1 lowest loss, 0 highest), and for the four finalists their ranks when measured again on the whole validation set, once per seed. In brackets on the left: the parameters the action adds.

Loss from 1.404 to 1.692; the best two differ by 0.015.

#### Generation 7

![Root actions of the search after generation 7](/assets/experiments/019-root-actions-gen7.png)

> [!CAPTION] Figure 10. Search after generation 7 (54,720 parameters before it): 40 actions from the root, 77 measurements in 28 minutes. Each dot is one action at its mean validation loss on the simulation set; the dot area is the number of times it was measured. Next to it: its loss rank among the other actions (1 lowest loss, 0 highest), and for the four finalists their ranks when measured again on the whole validation set, once per seed. In brackets on the left: the parameters the action adds.

Loss from 1.413 to 1.756; the best two differ by 0.034.

#### Generation 8

![Root actions of the search after generation 8](/assets/experiments/019-root-actions-gen8.png)

> [!CAPTION] Figure 11. Search after generation 8 (63,968 parameters before it): 50 actions from the root, 73 measurements in 28 minutes. Each dot is one action at its mean validation loss on the simulation set; the dot area is the number of times it was measured. Next to it: its loss rank among the other actions (1 lowest loss, 0 highest), and for the four finalists their ranks when measured again on the whole validation set, once per seed. In brackets on the left: the parameters the action adds.

Loss from 1.371 to 2.303; the best two differ by 0.011.

## Limitations

- One seed with the loss-rank score in each test; the CIFAR-10 gap (9 points) is much larger than the gap between the two accuracy seeds (0.3 points), the TinyStories gap rests on one seed of each.
- The attention-start run with loss rank was stopped at epoch 60; until then it grew like the run with the previous score.
- The search budget is wall-clock time, so a slower or busier GPU measures fewer candidates per search.
- Why the rank grows smaller networks is not tested. A likely cause: the rank keeps the order of the losses but drops the size of the gaps, so a large action that is clearly better ranks no higher than a small one that is a little better; late in a run, with many candidates measured once each, the noisy order of near-equal small actions decides.

## Conclusions and next steps

- The loss-rank score is worse than the previous scores: CIFAR-10 ended 9 points lower with a network four times smaller, and the TinyStories convolution start ended at a loss 0.2 higher, one widening fewer.
- It is dropped. growingnn goes back to the previous scores (accuracy for CIFAR-10, 1 / (loss + 1) for TinyStories), the code of branch `work/generalization`, which reached 81.2% and 81.5% on the regression.
- The problem it was meant to solve stays: late in a run good candidates get almost the same score, and a search of many candidates measures each about once. A fix should keep the size of the gaps (for example a loss scaled by the spread of the losses in the search) and be checked with this regression before it becomes the default.
