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

| Run | Validation after 10 generations | Test | Parameters |
| --- | ---: | ---: | ---: |
| old code, seed 1 | 80.9% | — | 486k |
| new code, seed 1 | 70.7% | 71.2% | 124k |
| new code, seed 2 | 62.3% | 62.4% | 13k |
| new code, seed 3 | 81.6% | 82.5% | 447k |

> [!CAPTION] Table 2. Validation accuracy after 10 generations, test accuracy and size of each run.

The best new seed reached 81.6% validation, as high as the old run (80.9%). Another new seed stayed small (13k parameters) and ended at 62.3%. The new code can reach the old result; seeds vary a lot.

growingnn changed a lot after these runs (the general convolution action, the public API and the fixes from the code review), so the check was run again on the final code. It is now a regression script, `tests/regression/training/cifar10_growth_regression.py`, to run before every branch is merged.

### The check on the final code: a regression and its fix

The regression script ran on the code after the review, and again after one fix. Figure 2 puts both next to the old code.

![CIFAR-10 before the generalization, after the review and after the widening fix](/assets/experiments/017-cifar10-regression-fix.png)

> [!CAPTION] Figure 2. CIFAR-10 growth with Monte Carlo 2 on three versions of the code: before the generalization (black), after the code review (orange) and after the conv widening fix (green); one line per seed. Top: training accuracy (bold) and validation accuracy (dotted). Bottom: parameters on a log scale. Gray lines are generation boundaries (30 epochs per generation).

| Code | Seed | Validation after 10 generations | Test | Parameters | Channel widenings chosen |
| --- | ---: | ---: | ---: | ---: | ---: |
| before the generalization | 1 | 80.9% | — | 486k | — |
| after the code review | 1 | 64.1% | 64.0% | 6k | 0 |
| after the code review | 2 | 59.6% | 60.1% | 6k | 0 |
| after the conv widening fix | 1 | 81.2% | 81.9% | 308k | 2 |
| after the conv widening fix | 2 | 81.5% | 82.1% | 272k | 2 |

> [!CAPTION] Table 3. Each finished run of Figure 2. "Channel widenings chosen" counts the searches that chose more channels for a convolution; the old run has no action list in this format.

**The regression.** After the review both seeds stayed tiny (6k and 6k parameters) and ended at 64.1% and 59.6% validation, far below the old run (80.9%). In all 18 searches of these runs no channel widening was chosen. Only widening adds many parameters (two or four times the channels); a new conv layer adds about 600.

**The cause.** A commit from the review changed how `WidenConv` sets the weights of new channels: it used the quasi-identity of the linear layers, where the old code kept the old weights. With BatchNorm after the convolution this changes the network's output in evaluation mode. In a probe the accuracy right after a widening fell from 27.1% to 12.4% (the old code: no change). Every widening candidate started its scoring from a broken network, scored 1 to 3 points below the new layers, and lost every search. The unit tests did not catch it, because in training mode the output stays the same.

**The fix.** Channel widening keeps the old weights again, gives the new channels the default initialization and sets the weights that read them to zero, so the output right after the action is unchanged in both modes. After the fix both seeds grew to 308k and 272k parameters and reached 81.2% and 81.5% validation (81.9% and 82.1% test), as high as the old run. Seed 3 of the run after the fix was stopped after 4 of 10 generations to free the GPU and is not shown.

Result data: `experiments/output/train_cifar10/runs/exp019_export_regression/regression_after_review` and `regression_after_widening_fix`. The analysis of the searches, the probes and the fix is in `documentation/notes/Reports/cifar10-regression-action-analysis.md`.

### Limitations

- One seed of the old code and two finished seeds for each later version. Before the review the seeds ended between 62.3% and 81.6%, so two seeds do not show how often a run after the fix still stays small.
- The search budgets differ: the old run and the first new seed searched 60 seconds per candidate, the regression script searches 25 minutes of wall clock per generation.
- The probe numbers of the cause come from a short CPU run, not from the regression runs.

## Conclusions

- On a small language model, growth works: ten generations of growth lowered the loss steadily while the model grew 3.6 times.
- The width-8 start grew 4.7 times in 20 generations and kept improving, but slowly at the end, and it did not catch up with the larger start.
- On CIFAR-10 the final code with the widening fix reaches the old code's result on both seeds (81.2% and 81.5% against 80.9% validation).
- The regression script found a bug the unit tests had missed: conv widening broke the network's output in evaluation mode, the searches stopped choosing it, and the runs ended at 64.1% and 59.6%.
