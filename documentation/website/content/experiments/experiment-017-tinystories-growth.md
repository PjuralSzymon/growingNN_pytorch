# Experiment 017: growing a small language model on TinyStories

## Context

Experiment 016 showed that growingnn can read and change pretrained language models, but that their search has thousands of candidates. This experiment grows a language model small enough to search and train within a day, and checks that image classifiers still grow as well as before the changes that made growingnn work on any network.

## Setup

The experiment has two parts. Part 1 grows a small language model on TinyStories from two starts, one seed each. Part 2 runs the CIFAR-10 growth regression, the check every branch must pass before it is merged, on the code after the generalization, and compares it with the same setup on the code before it.

| Setting | Part 1: TinyStories | Part 2: CIFAR-10 |
| --- | --- | --- |
| Data | all of TinyStories, byte-level BPE with 1,024 tokens, windows of 256 tokens, 100,000 windows per epoch; the validation stories split in half into validation and test | CIFAR-10: 45,000 training images (random crop, flip, cutout), 5,000 validation, the 10,000 test images for reporting only |
| Start | a tiny LFM2-like language model: an embedding, one block with a gated short convolution and a SwiGLU feed-forward, an RMSNorm and an output layer; width 64 or width 8 | a residual network with 904 parameters |
| Training | generations of 30 epochs (10 for width 64, 20 for width 8), SGD with momentum 0.9, cosine learning rate from 0.3 to 0.003 | 10 generations of 30 epochs, SGD with momentum 0.9, cosine learning rate from 0.1 to 0.001 over 450 epochs |
| Search | Monte Carlo 2, 20 minutes, each candidate scored by its validation loss after 2 epochs on 20,000 windows of random stories | Monte Carlo 2 with growth actions only, each candidate trained 10 epochs on a CCS simulation set (10% of the training images); old code: 60 s per candidate within 5 to 25 minutes (Experiment 014 Part 2: 75 s within 5 to 45 minutes, with the finalist step), new code: 25 minutes |
| Runs | 1 seed for each start | old code: the three runs of this setup that reached 10 generations (Experiment 013 Phase 18, Experiment 014 Parts 1 and 2, seed 1 each); new code: seeds 1 and 2 |

> [!CAPTION] Table 1. Settings of both parts.

## Part 1: does a small language model learn while it grows?

**What we check: does the loss keep falling while the search grows the model, from a medium and from a very small start?**

![Small language model growing on TinyStories](/assets/experiments/017-tinystories-growth.png)

> [!CAPTION] Figure 1. One column per start. Top: next-token loss; middle: share of tokens predicted right; both for training (bold) and validation (dotted), and test (black diamond, measured once at the end). Bottom: parameters. Gray lines are generation boundaries (30 epochs per generation); an action follows each one.

| Start | Generations | Parameters | Validation loss | Test loss | Test tokens right | Actions |
| --- | --- | --- | --- | --- | --- | --- |
| width 64 | 10 of 10 | 107k → 388k | 2.679 → 2.515 | 2.512 | 42.0% | 9 |
| width 8, every width can grow | 20 of 20 | 17k → 79k | 3.706 → 2.778 | 2.774 | 38.8% | 19 |

> [!CAPTION] Table 2. Each start, one seed: values at the start and at the end.

**Answer: yes.** The width-64 start grew from 107k to 388k parameters with 9 growth actions (residual linear layers and more neurons in the feed-forward), and its loss fell in every generation, to a test loss of 2.51 (perplexity 12.3). The width-8 start grew from 17k to 79k parameters with 19 actions (14 of them more neurons, the rest new linear layers), and its loss also fell in every generation, to a test loss of 2.77 (perplexity 16.0). The gains got small at the end: its last five generations lowered the validation loss by 0.041, the five before by 0.183. With 5 times fewer parameters it stays behind the width-64 start.

## Part 2: do image classifiers still grow as well?

**What we check: does the regression script on the new code reach the accuracy and size of the old code?**

![CIFAR-10 before and after the generalization](/assets/experiments/017-cifar10-regression-fix.png)

> [!CAPTION] Figure 2. CIFAR-10 growth with Monte Carlo 2 before the generalization (black) and after it (green); one line per seed. Top: training accuracy (bold) and validation accuracy (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (30 epochs per generation).

| Code | Run | Validation | Test | Parameters |
| --- | --- | ---: | ---: | ---: |
| before the generalization | Experiment 013 Phase 18, seed 1 | 80.9% | — | 486k |
| before the generalization | Experiment 014 Part 1, seed 1 | 82.2% | 82.7% | 134k |
| before the generalization | Experiment 014 Part 2, seed 1 | 79.6% | 79.8% | 122k |
| after the generalization | regression script, seed 1 | 81.2% | 81.9% | 308k |
| after the generalization | regression script, seed 2 | 81.5% | 82.1% | 272k |

> [!CAPTION] Table 3. Each run of Figure 2 after its last epoch.

**Answer: yes.** After the generalization both seeds grew to 308k and 272k parameters and reached 81.2% and 81.5% validation (81.9% and 82.1% test), within the range of the old code's three runs (80.9%, 82.2% and 79.6% validation).

## Summary

- **On a small language model, growth works:** ten generations of growth lowered the loss steadily while the model grew 3.6 times.
- **The width-8 start grew 4.7 times in 20 generations** and kept improving, but slowly at the end; it did not catch up with the larger start.
- **Image classifiers still grow as well:** on CIFAR-10 the code after the generalization reaches 81.2% and 81.5% validation, against 80.9%, 82.2% and 79.6% on the code before it.

Each start has one seed and each version of the code two or three runs, so how often a run stays small is not known.
