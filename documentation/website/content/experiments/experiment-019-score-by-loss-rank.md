# Experiment 019: scoring candidates by the rank of their loss

## Context

The search scores each candidate after a short training, by its validation accuracy or by 1 / (loss + 1). Late in a run all good candidates get almost the same number: a loss of 3.551 gives 0.21973, a loss of 3.553 gives 0.21964. Monte Carlo 2 adds an exploration bonus that is far larger, so the score has almost no say in which candidate is measured again. The **loss rank** score was the idea to fix that: score a candidate only by the place of its loss among the candidates it is compared with. This experiment checks whether networks grow as well with it.

> [!NOTE] The result is negative: with the loss rank both test runs grew smaller networks that ended worse. The loss rank is not in growingnn; its code stays on the branch `work/adding-score-by-rank` (commit `3558cfe`), unmerged, as a reference.

## Setup

The experiment runs two growth tests twice, once with the previous score and once with the loss rank; nothing else changes. The first is the CIFAR-10 growth regression, the check every branch must pass before it is merged. The second is stage 3 of the TinyStories experiment of Experiment 018, a small language model that grows from 8k parameters. The loss rank ran with one seed in each test.

How the loss rank scores a search:

```text
For the candidates grown from the same network:
  1. sort them by their validation loss on the simulation set
  2. the lowest loss gets 1, the highest 0, the others are spread evenly between them
  3. after every new measurement, rank all siblings again
Finalists: rank the four finalists among each other again for each seed of their final measurement.
```

So the score always runs from 0 to 1 within a search, however close the losses are: only their order counts.

| Setting | CIFAR-10 growth regression | TinyStories, Experiment 018 stage 3 |
| --- | --- | --- |
| Data | CIFAR-10: 45,000 training images (random crop, flip, cutout), 5,000 validation, the 10,000 test images for reporting only | TinyStories |
| Start | a residual network with 904 parameters | a language model of 8k parameters, width 4 (a convolution start and an attention start) |
| Training | 10 generations of 30 epochs, SGD with momentum 0.9, cosine learning rate from 0.1 to 0.001 over 450 epochs | 10 generations of 10 epochs, AdamW at learning rate 0.01 |
| Search | Monte Carlo 2, 25 minutes per search, each candidate trained 10 epochs on a CCS simulation set (10% of the training images), no rollout | Monte Carlo 2, 5 minutes per search |
| Previous score | `Score(accuracy=1.0)`: validation accuracy | `Score(loss=1.0)`: 1 / (loss + 1) |
| Tested score | `Score(loss_rank=1.0)` | `Score(loss_rank=1.0)` |
| Seeds | previous score: 1 and 2; loss rank: 1 | 1 for each score |

> [!CAPTION] Table 1. Settings of the two tests; within a test only the score differs. Scripts: `tests/regression/training/cifar10_growth_regression.py` and `experiments/exp021_tinystories_growth_settings.py`. Results: `experiments/output/train_cifar10/runs/exp019_export_regression/regression_after_widening_fix` (previous score, the runs after the conv widening fix of Experiment 017), `experiments/output/train_cifar10/runs/exp022_score_by_loss_rank/regression_loss_rank` (loss rank, with the code it ran in `code_version.txt`) and `experiments/output/llm/runs/exp021_tinystories_growth_settings` (loss rank in `loss_rank_runs/`, the stopped attention run in `stopped_runs/`).

## Does CIFAR-10 grow as well with the loss rank?

**What we check: does the regression reach the same validation accuracy and network size with the loss rank as with accuracy?**

![CIFAR-10 growth scored by accuracy and by loss rank](/assets/experiments/019-cifar10-loss-rank.png)

> [!CAPTION] Figure 1. CIFAR-10 growth with the regression script, candidates scored by validation accuracy (blue) and by loss rank (orange); one line per seed. Top: training accuracy (bold) and validation accuracy (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (30 epochs per generation).

| Score | Seed | Generations | Validation | Test | Parameters | Channel widenings chosen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| scored by accuracy | 1 | 10 of 10 | 81.2% | 81.9% | 308k | 2 |
| scored by accuracy | 2 | 10 of 10 | 81.5% | 82.1% | 272k | 2 |
| scored by loss rank | 1 | 10 of 10 | 72.0% | 72.1% | 73k | 3 |

> [!CAPTION] Table 2. Each run of Figure 1 after its last epoch. "Channel widenings chosen" counts the searches that chose more channels for a convolution.

**Answer: no.** Up to generation 3 both scores grew alike; at epoch 60 the loss rank was even ahead. From generation 4 on, the runs scored by accuracy grew to 272k and 308k parameters, while the loss-rank run stayed four times smaller and ended at 72.0% validation, 9 points below. The two accuracy seeds differ by only 0.3 points.

## Does TinyStories grow as well with the loss rank?

**What we check: does the small language model reach the same validation loss with the loss rank?**

![TinyStories growth with the previous score and with loss rank](/assets/experiments/019-tinystories-loss-rank.png)

> [!CAPTION] Figure 2. Experiment 018 stage 3, previous score (blue) and loss rank (orange), seed 1. Top: training loss (bold) and validation loss (dotted). Bottom: parameters. Gray lines are generation boundaries (10 epochs per generation). Where the runs grew alike the orange line covers the blue one.

| Start | Score | Epochs | Validation loss | Parameters |
| --- | --- | ---: | ---: | ---: |
| convolution start | previous score | 100 of 100 | 3.366 | 28k |
| convolution start | loss rank | 100 of 100 | 3.574 | 19k |
| attention start | previous score | 100 of 100 | 3.563 | 22k |
| attention start | loss rank | 60 of 100 | 3.600 | 21k |

> [!CAPTION] Table 3. Each run of Figure 2 after its last epoch. The attention start with the loss rank was stopped at epoch 60; until then it grew like the run with the previous score.

**Answer: no.** The loss falls only after a widening (Add Neurons, ×1.5 width). With the previous score the convolution start was widened three times, at generations 1 to 3; with the loss rank twice, and from generation 3 on it chose actions of 20 to 165 parameters among 182 to 548 candidates, each measured about once. That one widening is the whole difference: 3.574 against 3.366.

## Why did the loss rank grow smaller networks?

**What we check: where did the large actions rank in the searches of the CIFAR-10 run scored by loss rank?**

| Generation | Candidates | Measurements | Action chosen (rank) | Largest channel widening: its ranks |
| ---: | ---: | ---: | --- | --- |
| 0 | 16 | 138 | Add Seq Conv block_conv linear2 (+0.6k), 1.00 | +10k: 0.47, 0.40 |
| 1 | 22 | 127 | Widen Conv conv1 channels 16 (+2.6k), 0.95 | +11k: 0.81, 0.71 |
| 2 | 20 | 117 | Widen Conv seq_conv_0 channels 32 (+3.8k), 0.95 | +40k: 0.58, 0.47 |
| 3 | 20 | 106 | Add Res Conv conv1 block_conv (+2.3k), 1.00 | +50k: 0.79, 0.53 |
| 4 | 28 | 101 | Widen Conv res_conv__0 kernel 5x5 (+4.1k), 0.96 | +84k: 0.74, 0.52, 0.15 |
| 5 | 28 | 100 | Widen Conv block_conv channels 32 (+31.2k), 0.96 | +146k: 0.63, 0.41, 0.37 |
| 6 | 31 | 83 | Add Res Conv conv1 res_conv__0 (+9.2k), 1.00 | +553k: 0.43, 0.37, 0.30 |
| 7 | 40 | 77 | Add Res Conv conv1 seq_conv_0 (+9.2k), 0.95 | +691k: 0.26, 0.15, 0.08, 0.05 |
| 8 | 50 | 73 | Add Seq Conv conv1 res_conv__1 (+9.3k), 0.98 | +719k: 0.65, 0.33, 0.27, 0.22 |

> [!CAPTION] Table 4. Every search of the CIFAR-10 run scored by loss rank (seed 1). "Largest channel widening": the parameters added by the largest channel widening the search measured, and the ranks of every candidate of that size (several layers can be widened by the same amount).

![Every action of the search after generation 7](/assets/experiments/019-root-actions-gen7.png)

> [!CAPTION] Figure 3. The search after generation 7 of the CIFAR-10 run scored by loss rank (54,720 parameters before it): 40 actions from the current network, 77 measurements in 28 minutes. Each dot is one action at its mean validation loss on the simulation set; the dot area is the number of times it was measured. Next to it: its rank (1 lowest loss, 0 highest) and, for the four finalists, their ranks when measured again on the whole validation set, once per seed. In brackets on the left: the parameters the action adds.

**Answer:** the rank did what it was made for: in every search the candidates are spread from 0 to 1, even where the best two losses differ by about 0.01. But the largest channel widening of a search never ranked first (at best 0.81), and late in the run it ranked in the lower half (after generation 7 the four widenings of +691k got 0.26 to 0.05), each measured only once or twice. The actions chosen added 0.6k to 31k parameters. A likely cause, not tested here: the rank keeps the order of the losses but drops the size of the gaps, so a large action that is clearly better ranks no higher than a small one that is a little better, and with many candidates measured once each, the noisy order of near-equal small actions decides.

## Summary

| Test | Previous score | Loss rank |
| --- | --- | --- |
| CIFAR-10 growth regression, validation accuracy | 81.2% and 81.5% (seeds 1, 2) | 72.0% (seed 1) |
| CIFAR-10 growth regression, parameters | 308k and 272k | 73k |
| TinyStories (Experiment 021 stage 3, convolution start), validation loss | 3.366 | 3.574 |
| TinyStories, parameters | 28k | 19k |

> [!CAPTION] Table 5. Both tests after their last generation; the previous score is validation accuracy for CIFAR-10 and 1 / (loss + 1) for TinyStories.

The loss rank solved the problem it was made for, near-equal scores, but the networks grew worse: CIFAR-10 ended 9 points lower with a network four times smaller, and TinyStories at a loss 0.2 higher, one widening fewer. Each test has only one loss-rank seed, but the CIFAR-10 gap is 30 times the gap between the two accuracy seeds. The regression caught the drop before the change was merged, so growingnn keeps the previous scores.

The problem itself stays: late in a run good candidates get almost the same score, and a search of many candidates measures each about once. A fix should keep the size of the gaps between losses, not only their order, and must pass the same regression.
