# Experiment 018: one action type at a time, before and after

## Purpose

1. Does the new `LowRankFactorize` work: can it shrink an already trained network without losing much accuracy, and does it do better than `DelNeurons`?
2. What did the factor finder change for each action it sizes (`AddNeurons`, `WidenConv`, `DelNeurons`: one size per layer instead of the earlier fixed ratios)?

Method: train a network, then let the search use only one kind of action and follow the training history. Arms of the same seed start from the same trained network.

## Setup

Script: `experiments/train_cifar10_exp018_action_sizing.py`. Run data: `experiments/output/train_cifar10/runs/exp018_action_sizing/` (`shrink/units/`, `grow/units/`, `summary.json`). Snapshot: `documentation/website/data/experiments/experiment-018-action-sizing.json`.

| | |
| --- | --- |
| Dataset | CIFAR-10: 45,000 training images (crops and flips), 5,000 held-out validation images used for every decision and comparison, the 10,000 test images only reported |
| Training | SGD, momentum 0.9, weight decay 0.0005, batch 128, learning rate 0.01 |
| Search | `montecarlo_alg_2`, accuracy only, 60 s budget, every root candidate scored, 8 epochs on 2000 images per score; the arm's candidates only, also in rollouts |
| Old sizes | `AddNeurons` ×1.1/×1.5/×2.0, `WidenConv` ×2/×4, `DelNeurons` keep 10/50/90%, one candidate per layer and ratio |
| New sizes | one candidate per layer, sized by the factor finder (ranges in `growingnn/core/config.py`) |
| Seeds | [1, 2, 3] |

## Question 1: can LowRankFactorize shrink a trained network?

The Experiment 011 `top05` architecture (grown by the Experiment 009 search) with fresh weights, trained with a constant learning rate of 0.01 until it classified 80% of 10,000 clean training images correctly. Every arm of a seed continues from that network: 9 generations of 5 epochs (cosine learning rate), and after each generation but the last the search applies one action of the arm's kind.

| Seed | Epochs | 80% clean training accuracy | Validation (%) | Test (%) | Parameters |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 27 | epoch 27 | 76.72 | 76.00 | 656,730 |
| 2 | 32 | epoch 32 | 77.74 | 77.44 | 656,730 |
| 3 | 29 | epoch 29 | 76.62 | 76.55 | 656,730 |

![Shrinking: training history](/assets/experiments/018-shrink-history.png)

> [!CAPTION] Figure 1. Mean validation accuracy (top) and parameters (bottom) after pretraining, per arm. A generation has 5 epochs; the gray lines are the generation ends, where the search applies an action.

![Accuracy against parameters](/assets/experiments/018-shrink-accuracy-vs-parameters.png)

> [!CAPTION] Figure 2. Validation accuracy against parameters: the pretrained network (first point) and the end of each generation, mean over seeds. A curve further left at the same height keeps the accuracy with fewer parameters.

| Arm | Runs | Final validation (%) | Final test (%) | Final parameters | Parameter change (%) | Accuracy change at an action (pp) | Candidates per search | Actions chosen |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| no action | 3 | 81.20 [79.48, 82.92] | 81.34 [80.17, 82.51] | 656,730 [656,730, 656,730] | +0.0 [+0.0, +0.0] | — | — | — |
| LowRankFactorize | 3 | 61.31 [53.53, 69.10] | 60.62 [54.12, 67.13] | 34,342 [25,383, 43,301] | -94.8 [-96.1, -93.4] | -15.48 [-17.20, -13.77] | 2.5 [2.3, 2.6] | LowRankFactorize 24 |
| DelNeurons new | 3 | 75.49 [72.16, 78.82] | 75.79 [73.69, 77.89] | 125,348 [116,520, 134,177] | -80.9 [-82.3, -79.6] | -10.01 [-13.15, -6.87] | 1.0 [1.0, 1.0] | DelNeurons 24 |
| DelNeurons old | 3 | 76.02 [74.40, 77.64] | 76.25 [73.58, 78.92] | 201,260 [42,350, 360,170] | -69.4 [-93.6, -45.2] | -6.41 [-10.97, -1.85] | 2.8 [2.4, 3.1] | DelNeurons 24 |

> [!CAPTION] Table 1. Mean over seeds with the 95% confidence interval. Test accuracy is only reported; comparisons use validation.

| Comparison | Pairs | Final validation (pp) | Final test (pp) | Parameter change (pp of start) | Search time per run (s) |
| --- | ---: | --- | --- | --- | --- |
| lowrank - del_new | 3 | -14.18 [-20.43, -7.93] | -15.17 [-19.79, -10.54] | -13.9 [-16.2, -11.5] | -228 [-1234, +779] |
| lowrank - del_old | 3 | -14.71 [-21.88, -7.53] | -15.63 [-20.77, -10.48] | -25.4 [-49.0, -1.9] | -143 [-1020, +733] |
| del_new - del_old | 3 | -0.53 [-2.29, +1.24] | -0.46 [-1.69, +0.77] | -11.6 [-37.1, +14.0] | +85 [-146, +316] |
| lowrank - none | 3 | -19.89 [-26.09, -13.68] | -20.72 [-26.06, -15.38] | -94.8 [-96.1, -93.4] | +701 [+350, +1051] |
| del_new - none | 3 | -5.71 [-8.93, -2.48] | -5.55 [-6.65, -4.46] | -80.9 [-82.3, -79.6] | +928 [-230, +2087] |
| del_old - none | 3 | -5.18 [-7.39, -2.97] | -5.09 [-7.17, -3.02] | -69.4 [-93.6, -45.2] | +844 [-130, +1817] |

> [!CAPTION] Table 2. Differences on the same seed (same pretrained network).

| Seed | After generation | Action | Parameters | Validation before → right after → end of next generation (%) |
| ---: | ---: | --- | --- | --- |
| 1 | 0 | ( Low Rank Factorize Action: ['linear', 64] ) | 656,730 → 429,786 | 75.82 → 75.66 → 75.72 |
| 1 | 1 | ( Low Rank Factorize Action: ['linear', 32] ) | 429,786 → 229,914 | 75.72 → 73.26 → 76.50 |
| 1 | 2 | ( Low Rank Factorize Action: ['conv2', 16] ) | 229,914 → 221,802 | 76.50 → 73.44 → 76.04 |
| 1 | 3 | ( Low Rank Factorize Action: ['conv1', 6] ) | 221,802 → 219,486 | 76.04 → 39.38 → 73.62 |
| 1 | 4 | ( Low Rank Factorize Action: ['conv2', 9] ) | 219,486 → 211,884 | 73.62 → 53.28 → 75.18 |
| 1 | 5 | ( Low Rank Factorize Action: ['linear', 12] ) | 211,884 → 86,964 | 75.18 → 61.48 → 71.44 |
| 1 | 6 | ( Low Rank Factorize Action: ['linear', 3] ) | 86,964 → 30,750 | 71.44 → 34.28 → 55.14 |
| 1 | 7 | ( Low Rank Factorize Action: ['linear2', 4] ) | 30,750 → 30,178 | 55.14 → 47.66 → 57.80 |
| 2 | 0 | ( Low Rank Factorize Action: ['linear', 65] ) | 656,730 → 436,032 | 76.74 → 76.16 → 75.44 |
| 2 | 1 | ( Low Rank Factorize Action: ['linear', 33] ) | 436,032 → 236,160 | 75.44 → 72.14 → 77.44 |
| 2 | 2 | ( Low Rank Factorize Action: ['conv2', 16] ) | 236,160 → 228,048 | 77.44 → 72.94 → 76.08 |
| 2 | 3 | ( Low Rank Factorize Action: ['conv2', 9] ) | 228,048 → 220,446 | 76.08 → 41.72 → 75.96 |
| 2 | 4 | ( Low Rank Factorize Action: ['conv1', 6] ) | 220,446 → 218,130 | 75.96 → 48.94 → 75.46 |
| 2 | 5 | ( Low Rank Factorize Action: ['linear', 13] ) | 218,130 → 93,210 | 75.46 → 60.26 → 71.50 |
| 2 | 6 | ( Low Rank Factorize Action: ['linear', 4] ) | 93,210 → 36,996 | 71.50 → 37.22 → 61.74 |
| 2 | 7 | ( Low Rank Factorize Action: ['linear2', 4] ) | 36,996 → 36,424 | 61.74 → 50.76 → 62.32 |
| 3 | 0 | ( Low Rank Factorize Action: ['linear', 65] ) | 656,730 → 436,032 | 75.08 → 74.60 → 78.36 |
| 3 | 1 | ( Low Rank Factorize Action: ['linear', 33] ) | 436,032 → 236,160 | 78.36 → 74.86 → 76.94 |
| 3 | 2 | ( Low Rank Factorize Action: ['conv2', 16] ) | 236,160 → 228,048 | 76.94 → 74.12 → 77.20 |
| 3 | 3 | ( Low Rank Factorize Action: ['conv1', 6] ) | 228,048 → 225,732 | 77.20 → 34.92 → 74.42 |
| 3 | 4 | ( Low Rank Factorize Action: ['conv2', 9] ) | 225,732 → 218,130 | 74.42 → 50.50 → 75.08 |
| 3 | 5 | ( Low Rank Factorize Action: ['linear', 13] ) | 218,130 → 93,210 | 75.08 → 60.44 → 70.86 |
| 3 | 6 | ( Low Rank Factorize Action: ['linear', 4] ) | 93,210 → 36,996 | 70.86 → 44.66 → 62.66 |
| 3 | 7 | ( Low Rank Factorize Action: ['linear2', 4] ) | 36,996 → 36,424 | 62.66 → 56.14 → 63.82 |

> [!CAPTION] Table 3. Every LowRankFactorize step: the parameters it removed, the accuracy right after it, and what one more generation of training won back.

## Question 2: what did the new sizing change for each action?

`AddNeurons`, `WidenConv` and `DelNeurons` now offer one size per layer from the factor finder (new) instead of the earlier fixed ratios (old); their weight initialization did not change. `DelNeurons` is compared in the shrink part above.

`MinimalCifarNet` (16 channels, 32 hidden neurons) trained for 10 epochs, then 7 generations of 10 epochs with one action of the arm's kind after each generation but the last.

| Seed | Epochs | — | Validation (%) | Test (%) | Parameters |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 10 | — | 45.74 | 46.31 | 3,600 |
| 2 | 10 | — | 40.84 | 42.24 | 3,600 |
| 3 | 10 | — | 42.76 | 43.20 | 3,600 |

![Growing: training history](/assets/experiments/018-grow-history.png)

> [!CAPTION] Figure 3. Mean validation accuracy (top) and parameters (bottom) per arm, old against new sizing, with no action as the reference. A generation has 10 epochs; the gray lines are the generation ends.

| Arm | Runs | Final validation (%) | Final test (%) | Final parameters | Parameter change (%) | Accuracy change at an action (pp) | Candidates per search | Actions chosen |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| no action | 3 | 58.14 [56.97, 59.31] | 58.46 [57.41, 59.52] | 3,600 [3,600, 3,600] | +0.0 [+0.0, +0.0] | — | — | — |
| AddNeurons old | 3 | 55.30 [53.33, 57.27] | 55.74 [54.55, 56.94] | 9,180 [6,502, 11,858] | +155.0 [+80.6, +229.4] | -0.06 [-0.64, +0.53] | 3.0 [3.0, 3.0] | AddNeurons 18 |
| AddNeurons new | 3 | 55.57 [53.23, 57.92] | 56.18 [53.58, 58.78] | 6,417 [6,073, 6,761] | +78.3 [+68.7, +87.8] | -0.80 [-1.13, -0.47] | 1.0 [1.0, 1.0] | AddNeurons 18 |
| WidenConv old | 3 | 59.87 [58.58, 61.17] | 60.61 [59.18, 62.04] | 505,824 [77,865, 933,783] | +13950.7 [+2062.9, +25838.4] | -0.00 [-0.01, +0.00] | 2.6 [1.5, 3.6] | WidenConv 16, no candidate 2 |
| WidenConv new | 3 | 59.21 [56.05, 62.38] | 59.92 [55.86, 63.99] | 470,224 [420,131, 520,317] | +12961.8 [+11570.3, +14353.2] | +0.00 [+0.00, +0.00] | 1.3 [0.9, 1.7] | WidenConv 15, no candidate 3 |

> [!CAPTION] Table 4. Mean over seeds with the 95% confidence interval.

| Comparison | Pairs | Final validation (pp) | Final test (pp) | Parameter change (pp of start) | Search time per run (s) |
| --- | ---: | --- | --- | --- | --- |
| add_new - add_old | 3 | +0.27 [-1.60, +2.14] | +0.44 [-1.31, +2.18] | -76.8 [-159.9, +6.4] | +11 [-5, +26] |
| widen_new - widen_old | 3 | -0.66 [-5.12, +3.80] | -0.69 [-5.64, +4.27] | -988.9 [-11786.8, +9809.0] | -60 [-131, +10] |
| add_new - none | 3 | -2.57 [-5.57, +0.44] | -2.28 [-5.27, +0.71] | +78.3 [+68.7, +87.8] | +459 [+443, +475] |
| add_old - none | 3 | -2.84 [-4.61, -1.07] | -2.72 [-3.97, -1.47] | +155.0 [+80.6, +229.4] | +448 [+439, +457] |
| widen_new - none | 3 | +1.07 [-2.18, +4.33] | +1.46 [-2.04, +4.96] | +12961.8 [+11570.3, +14353.2] | +322 [+303, +340] |
| widen_old - none | 3 | +1.73 [-0.02, +3.49] | +2.15 [+0.69, +3.60] | +13950.7 [+2062.9, +25838.4] | +382 [+303, +461] |

> [!CAPTION] Table 5. Differences on the same seed (same pretrained network).

## Before and after

![New minus old per action](/assets/experiments/018-before-after.png)

> [!CAPTION] Figure 4. New sizing minus old sizing on the same seed, per action: final validation accuracy, parameter change, accuracy change at each action, candidates per search and search time.

## Limitations

- One dataset and one start network per part; three seeds.
- Every round applies one action of the arm's kind (accuracy-only score); the experiment does not show how often the full search would choose these actions among all others.
- The pretrained shrink network is still improving at 80% training accuracy; the no-action arm is the reference for that.

## Conclusions

**LowRankFactorize works on the large linear layer and fails on small layers and very low ranks.**

- The first two steps on every seed factorized `linear` (rank 64–65, then 32–33): 656,730 → 229,914–236,160
  parameters (−65%). One generation later validation was 76.50, 77.44 and 76.94%, at or above the value
  before the first step (75.82, 76.74, 75.08%; Table 3).
- The steps on `conv1` (rank 6) and `conv2` (rank 9) removed only 2,300–8,100 parameters each but dropped
  validation to 34.9–53.3% right after the action. The next generation won most of it back (73.6–76.0%).
- The last steps cost the most: `linear` at rank 3–4 took validation from 70.9–71.5% to 55.1–62.7% after
  another generation, and `linear2` at rank 4 did not recover it. Final: 61.31% [53.53, 69.10] with 34,342
  parameters, 14.18 pp [7.93, 20.43] below DelNeurons new on the same seeds (Tables 1, 2).
- At a similar size the two shrink actions are close: after four LowRankFactorize steps (211,884–218,130
  parameters) the mean was 75.24%, against 76.02% for DelNeurons old at 201,260 (Figure 2). The large final
  gap comes from how far LowRankFactorize went, not from its first, large cuts.
- Every round had to apply an action and the score ignores size, so no arm could stop. The low final
  accuracy is partly the design of this experiment, not only the action.

**New sizing against the earlier fixed ratios: no clear difference in accuracy, fewer candidates per search.**

- DelNeurons: −0.53 pp [−2.29, +1.24] final validation; it removed 11.6 pp more of the start network
  (interval [−37.1, +14.0] includes zero) and dropped accuracy more at each action (−10.01 against −6.41 pp).
- AddNeurons: +0.27 pp [−1.60, +2.14]; it grew the network by 78% instead of 155%. Both versions ended below
  no action (new −2.57 pp [−5.57, +0.44], old −2.84 pp [−4.61, −1.07]). The new sizing changed accuracy at
  the action by −0.80 pp [−1.13, −0.47]; the old one by −0.06 pp.
- WidenConv: −0.66 pp [−5.12, +3.80]; both versions grew the network about 130–140 times for +1.07 and
  +1.73 pp over no action, intervals touching or including zero. Accuracy at the action did not change
  (function preserving).
- The new sizing lists one candidate per layer: 1.0 per search for DelNeurons and AddNeurons against 2.8 and
  3.0, so each candidate gets more of the 60 s budget.

**Next experiments**

- Shrink with the size in the score (`weight_countW` > 0) or with "no action" allowed, so the search can stop
  when a cut costs too much; compare LowRankFactorize and DelNeurons at matched parameter counts.
- A lower limit on LowRankFactorize ranks for small convolutions and the classifier, where the steps here
  removed few parameters for large drops.
- More seeds for old against new sizing: three seeds leave every old-new interval wider than the difference.
