# Experiment 017: growing a small language model on TinyStories

## Introduction

Experiment 016 showed that growingnn can read and change pretrained language models, but that their search has thousands of candidates. This experiment starts from a language model small enough to search and train within a day, grows it on TinyStories, and checks on CIFAR-10 that image classifiers still grow as well as before the changes that made growingnn work on any network.

## Part 1: growing a small language model on TinyStories

A language model with the parts of a modern one (LFM2: an embedding, one block with a gated short convolution and a SwiGLU feed-forward, an RMSNorm, an output layer) at a tiny size. It trains on all of TinyStories with 30 epochs per generation, and Monte Carlo 2 picks one growth action after every generation. The script uses only `import growingnn as gnn`.

![Small language model growing on TinyStories](/assets/experiments/017-tinystories-growth.png)

> [!CAPTION] Figure 1. One column per start. Top: next-token loss; middle: share of tokens predicted right; both for training (bold) and validation (dotted), and test (black diamond, measured once at the end). Bottom: parameters. Gray lines are generation boundaries (30 epochs per generation); an action follows each one.

| Start | Generations | Parameters | Validation loss | Test loss | Test tokens right | Actions |
| --- | --- | --- | --- | --- | --- | --- |
| width 64 | 10 of 10 | 107k → 388k | 2.679 → 2.515 | 2.512 | 42.0% | 9 |
| width 8, every width can grow | 20 of 20 | 17k → 79k | 3.706 → 2.778 | 2.774 | 38.8% | 19 |

> [!CAPTION] Table 1. Each start, one seed: values at the start and now.

The width-64 start grew from 107k to 388k parameters with 9 growth actions (residual linear layers and more neurons in the feed-forward), and its loss fell in every generation, to a test loss of 2.51 (perplexity 12.3). The width-8 start grew from 17k to 79k parameters with 19 actions (14 of them more neurons, the rest new linear layers), and its loss also fell in every generation, to a test loss of 2.77 (perplexity 16.0). The gains got small at the end: its last five generations lowered the validation loss by 0.041, the five before by 0.183. With 5 times fewer parameters it stays behind the width-64 start.

## Part 2: do image classifiers still grow as well?

The new code reruns the CIFAR-10 setup that first learned well (Experiment 013 Phase 18: Monte Carlo 2, a 904-parameter starter, 10 generations of 30 epochs), and is compared with that experiment's run of the old code. Seeds 2 and 3 were trained by a script that uses only `import growingnn as gnn`.

![CIFAR-10, old code against new code](/assets/experiments/017-cifar10-regression.png)

> [!CAPTION] Figure 2. CIFAR-10 growth with Monte Carlo 2, old code (black) against the new code (colors). Top: training accuracy (bold) and validation accuracy (dotted). Bottom: parameters. Gray lines are generation boundaries (30 epochs per generation).

| Run | Validation after 10 generations | Test | Parameters |
| --- | ---: | ---: | ---: |
| old code, seed 1 | 80.9% | — | 486k |
| new code, seed 1 | 70.7% | 71.2% | 124k |
| new code, seed 2 | 62.3% | 62.4% | 13k |
| new code, seed 3 | 81.6% | 82.5% | 447k |

> [!CAPTION] Table 2. Validation accuracy after 10 generations, test accuracy and size of each run.

The best new seed reached 81.6% validation, as high as the old run (80.9%). Another new seed stayed small (13k parameters) and ended at 62.3%. The new code can reach the old result; seeds vary a lot.

growingnn changed a lot after these runs (the general convolution action, the public API and the fixes from the code review), so this check has to be run again on the final code. It is now a regression script, `tests/regression/training/cifar10_growth_regression.py`, to run before every branch is merged.

## Conclusions

- On a small language model, growth works: ten generations of growth lowered the loss steadily while the model grew 3.6 times.
- The width-8 start grew 4.7 times in 20 generations and kept improving, but slowly at the end, and it did not catch up with the larger start.
- On CIFAR-10 the new code reaches the old code's best result, with a large variation between seeds.
