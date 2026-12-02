# Experiment 020: LowRankFactorize — how to split a layer, and how much

## Purpose

`LowRankFactorize` replaces a layer by two smaller ones (`Linear(in → r) → Linear(r → out)`, or a `k×k` convolution to `r` channels followed by a `1×1` convolution). This experiment checks each choice the action makes, on trained networks:

1. **Which rank-r map**: the truncated SVD of the weights, or a data-aware decomposition that keeps the directions in which the layer's outputs vary?
2. **How much**: which measure on a calibration batch should decide the rank? Until now: the largest cut whose training loss rises by at most 5%.
3. **Training after the cut**: do the cut networks recover, and does the split between the two layers matter?

## Setup

Script: `experiments/train_cifar10_exp020_low_rank_factorize.py`. Run data: `experiments/output/train_cifar10/runs/exp020_low_rank_factorize/` (`units/`, `summary.json`). Snapshot: `documentation/website/data/experiments/experiment-020-low-rank-factorize.json`.

| | |
| --- | --- |
| Networks | `vgg_s1`, `vgg_s2`: four 3×3 convolutions with BatchNorm (32-64-128-128 channels), dense 2048→256→256→10, 20 epochs (SGD with Nesterov momentum, one-cycle learning rate up to 0.1, flips; seeds 1, 2). `vgg_s1` was trained by this run; `vgg_s2` by the exploration script with the same recipe and loaded from `networks/` to save GPU time (`networks/README.txt`). `starter_deep`, `top01`, `top05`: grown networks from Experiment 011 (two convolutions, one large dense layer) |
| Layers | every `Linear` and ungrouped `Conv2d` of each network |
| Calibration | 1000 CIFAR-10 training images (seed 0), as `train_generations` uses; for comparison 1000 held-out images (from the first 5000 test images) |
| Measurement | test accuracy on the last 5000 test images, which nothing else uses; no training unless stated |
| Training after the cut | 3 epochs, SGD with momentum 0.9, weight decay 5e-4, learning rate 0.02 with cosine decay to 0, fresh optimizer; every arm sees the same batches; one seed |

Data-aware decomposition, with `z = W x` the layer's output without bias on the calibration batch and `D` the scale of a following BatchNorm (`|γ| / sqrt(running_var + eps)`, identity without one): keep the top-r eigenvectors `U` of `D · Cov(z) · D`, set `W' = D⁻¹ U Uᵀ D W`, and move the mean of the dropped part into the second layer's bias. Both methods split the product evenly between the two layers.

## 1. Which rank-r map

![Accuracy change at equal rank](/assets/experiments/020-decomposition-at-equal-rank.png)

> [!CAPTION] Figure 1. Test accuracy change when one layer is replaced by its factorization, without training, by the share of the layer's parameters removed. Median over layers; left the convolutions, right the dense layers (including the classifiers).

| Parameters removed from the layer | Layers | SVD: median (pp) | Data-aware: median (pp) | Layers where data-aware is better |
| --- | --- | --- | --- | --- |
| 20% | 26 | -1.20 | -0.11 | 23 of 26 |
| 35% | 26 | -2.19 | -0.37 | 24 of 26 |
| 50% | 26 | -3.91 | -1.54 | 24 of 26 |
| 65% | 26 | -12.42 | -6.07 | 23 of 26 |
| 80% | 26 | -31.50 | -19.92 | 19 of 26 |
| 90% | 26 | -57.59 | -46.26 | 15 of 26 |

> [!CAPTION] Table 1. Test accuracy change at equal rank (same parameter count).

## 2. How much: the rule that picks the rank

![Selection measures against the accuracy cost](/assets/experiments/020-selection-measures.png)

> [!CAPTION] Figure 2. Every trial cut of Question 1 (data-aware), measured on the 1000 training calibration images (x, log scale) against its test accuracy change (y). Left: relative rise of the training loss, the old rule's measure. Right: mean KL divergence from the original predictions.

| Measure on the calibration batch | Training images | Held-out images |
| --- | --- | --- |
| relative loss rise | 0.811 | 0.932 |
| KL from the original predictions | 0.982 | 0.983 |
| share of changed predictions | 0.961 | 0.985 |

> [!CAPTION] Table 2. Rank correlation (Spearman) between the measure and the test accuracy cost, over all 156 data-aware trial cuts.

![Parameters removed against accuracy cost for each rule](/assets/experiments/020-rule-frontier.png)

> [!CAPTION] Figure 3. Each line is one rule over a range of thresholds: for every layer, the largest cut of the sweep (20, 35, 50, 65, 80, 90%) that the measure allows. x: parameters removed per network, summed over its layers (one candidate per layer, so this is what the search could remove, not one action). y: mean test accuracy change of the chosen cuts. Square: the old rule (SVD, loss rise ≤ 5%). Diamond: the new rule (data-aware, KL ≤ 0.005 nats).

| Rule | Layers offered | Convolutions offered | Removed per network | Mean accuracy change | Worst |
| --- | --- | --- | --- | --- | --- |
| SVD, loss rise ≤ 5% (before) | 6 of 26 | 1 of 14 | 12.2% | -0.07 pp | -0.26 pp |
| data-aware, loss rise ≤ 5% | 12 of 26 | 5 of 14 | 23.4% | -0.10 pp | -0.90 pp |
| SVD, KL ≤ 0.005 | 8 of 26 | 4 of 14 | 18.3% | -0.24 pp | -0.42 pp |
| data-aware, KL ≤ 0.005 (now) | 17 of 26 | 11 of 14 | 30.6% | -0.14 pp | -0.46 pp |

> [!CAPTION] Table 3. The rules on the swept cuts (coarser than the action's binary search over ranks). Parameters removed are counted for the data-aware split, which adds a bias where the layer had none. The action's minimum of 1% of the network is not applied here, so tiny layers such as `conv1` are counted.

| Network | Training loss on the calibration batch | Training accuracy | Test accuracy |
| --- | --- | --- | --- |
| `vgg_s1` | 0.015 | 99.7% | 87.78% |
| `vgg_s2` | 0.016 | 99.5% | 88.12% |
| `starter_deep` | 0.562 | 80.6% | 77.84% |
| `top01` | 0.384 | 85.5% | 80.46% |
| `top05` | 0.333 | 87.9% | 83.02% |

> [!CAPTION] Table 4. How well each network fits its training data. A 5% rise of a loss of 0.02 is 0.001 nats.

### The implemented rule on each network

The action code with its defaults (data-aware, KL ≤ 0.005 nats, at least 20% of the layer and 1% of the network) and, for comparison, `DelNeurons` with the same budget and mean compensation. Each candidate is executed alone on the trained network.

| Network | Action | Layer | Rank or neurons kept | Removed from the network | Test accuracy change |
| --- | --- | --- | --- | --- | --- |
| `vgg_s1` | LowRankFactorize | `conv2` | rank 23 of 64 | 1.2% | -0.72 pp |
| `vgg_s1` | LowRankFactorize | `conv3` | rank 54 of 128 | 4.3% | -0.28 pp |
| `vgg_s1` | LowRankFactorize | `conv4` | rank 81 of 128 | 5.2% | -0.40 pp |
| `vgg_s1` | LowRankFactorize | `linear` | rank 78 of 256 | 41.3% | -0.18 pp |
| `vgg_s1` | LowRankFactorize | `linear2` | rank 9 of 256 | 7.3% | -0.12 pp |
| `vgg_s1` | DelNeurons | `linear` | 163 of 256 | 25.7% | -0.48 pp |
| `vgg_s1` | DelNeurons | `linear2` | 149 of 256 | 3.4% | -0.34 pp |
| `vgg_s2` | LowRankFactorize | `conv2` | rank 22 of 64 | 1.3% | -0.90 pp |
| `vgg_s2` | LowRankFactorize | `conv3` | rank 55 of 128 | 4.2% | -0.32 pp |
| `vgg_s2` | LowRankFactorize | `conv4` | rank 85 of 128 | 4.6% | -0.24 pp |
| `vgg_s2` | LowRankFactorize | `linear` | rank 65 of 256 | 44.9% | -0.38 pp |
| `vgg_s2` | LowRankFactorize | `linear2` | rank 9 of 256 | 7.3% | -0.02 pp |
| `vgg_s2` | DelNeurons | `linear` | 161 of 256 | 26.3% | -0.12 pp |
| `vgg_s2` | DelNeurons | `linear2` | 127 of 256 | 4.1% | -0.10 pp |
| `starter_deep` | DelNeurons | `linear` | 43 of 48 | 10.3% | +0.00 pp |
| `top01` | LowRankFactorize | `conv2` | rank 7 of 16 | 1.9% | +0.10 pp |
| `top01` | LowRankFactorize | `linear` | rank 149 of 210 | 24.3% | -0.06 pp |
| `top01` | DelNeurons | `linear` | 197 of 210 | 5.9% | -0.12 pp |
| `top05` | LowRankFactorize | `linear` | rank 76 of 102 | 23.1% | +0.22 pp |
| `top05` | DelNeurons | `linear` | 94 of 102 | 7.5% | -0.06 pp |

> [!CAPTION] Table 5. Candidates generated by the current code, one per layer and action.

| Network | Generation time, LowRankFactorize | DelNeurons |
| --- | --- | --- |
| `vgg_s1` | 5.6 s | 3.5 s |
| `vgg_s2` | 5.5 s | 3.3 s |
| `starter_deep` | 1.0 s | 0.5 s |
| `top01` | 3.6 s | 4.4 s |
| `top05` | 2.3 s | 2.4 s |

> [!CAPTION] Table 6. Time to generate the candidates once (GPU shared with other runs).

## 3. Training after the cut

![Test accuracy while training after the cut](/assets/experiments/020-training-after-the-cut.png)

> [!CAPTION] Figure 4. Test accuracy before training (epoch 0) and after each epoch of training after the change. One seed. The first epoch at learning rate 0.02 lowers every arm, including no change.

| Network, layer | Arm | Parameters | Epoch 0 | Final | Final − no change |
| --- | --- | --- | --- | --- | --- |
| `vgg_s1` `conv4` | no change | 834,090 | 87.78% | 88.22% | +0.00 pp |
| `vgg_s1` `conv4` | SVD, 50% of the layer | 759,594 | 86.60% | 87.58% | -0.64 pp |
| `vgg_s1` `conv4` | data-aware, 50% | 759,722 | 87.30% | 87.58% | -0.64 pp |
| `vgg_s1` `conv4` | data-aware, 50%, unbalanced split | 759,722 | 87.28% | 87.24% | -0.98 pp |
| `vgg_s1` `conv4` | data-aware, 70% | 730,282 | 85.90% | 86.92% | -1.30 pp |
| `vgg_s1` `conv4` | data-aware, 85% | 708,522 | 81.34% | 86.34% | -1.88 pp |
| `top05` `linear` | no change | 656,730 | 83.02% | 82.18% | +0.00 pp |
| `top05` `linear` | SVD, 50% of the layer | 342,342 | 81.56% | 81.36% | -0.82 pp |
| `top05` `linear` | data-aware, 50% | 342,342 | 82.52% | 81.38% | -0.80 pp |
| `top05` `linear` | data-aware, 50%, unbalanced split | 342,342 | 82.52% | 80.06% | -2.12 pp |
| `top05` `linear` | data-aware, 70% | 217,422 | 80.46% | 80.32% | -1.86 pp |
| `top05` `linear` | data-aware, 85% | 123,732 | 76.24% | 78.30% | -3.88 pp |

> [!CAPTION] Table 7. Test accuracy after training. Differences below about 0.3 pp are within what one seed can show.

## Limitations

- Five networks, all CIFAR-10, all trained to the end; the action also runs on half-trained networks during growth, which this experiment does not test.
- The rule comparison (Table 3, Figure 3) uses six swept cuts per layer; the action searches all ranks.
- Training after the cut: one seed, three epochs, one learning rate.
- The thresholds (KL 0.005 nats) were chosen from exploration runs on the same kind of networks before this run; this run confirms them but is not an independent test set of networks.
- A search with `SimulationScore(weight_countW=0.0)` still chooses a shrink only when it raises the short-run score; this experiment says nothing about how often the search picks the action.

## Conclusions

1. **The data-aware decomposition is the better rank-r map for a trained network.** At the same rank it lost
   less test accuracy in 23–24 of 26 layers for cuts up to 65% of the layer (median at 50%: −1.54 pp against
   −3.91 pp for the truncated SVD). The BatchNorm weighting matters little in these networks. The action now
   uses it whenever a calibration batch exists.
2. **The amount rule now uses KL divergence instead of the relative loss rise.** The relative loss rise ranks
   cuts poorly (Spearman 0.81) because it depends on how well the network fits its training data: the two VGG
   networks have a training loss of 0.015, so 5% of it allowed none of their eight convolutions to be
   factorized. KL from the original predictions puts all five networks on one curve (0.98, Figure 2), on
   training and held-out images alike. With the default of 0.005 nats, 17 of 26 layers are offered and 31% of
   each network's parameters can go, at a mean immediate cost of −0.14 pp (worst −0.46 pp). The old rule
   offered 6 layers and 12%. Removing the same share of parameters, the new rule costs less immediate
   accuracy at every level (Figure 3).
3. **Training does not erase the cut.** After three epochs a 50% cut stayed 0.6–0.8 pp below the unchanged
   network, which also kept improving, and larger cuts cost more (70%: 1.3–1.9 pp, 85%: 1.9–3.9 pp). At the
   same rank the data-aware and SVD splits ended equal (difference 0.00 and 0.02 pp). The data-aware split's
   gain is the smaller immediate damage, which is what the rule and a short simulation see. Over longer
   training, what a cut costs depends on how much it removes; the score must decide whether that is worth
   it.
4. **The split between the two layers matters for training.** The balanced split (√S on each side) ended
   0.34 and 1.32 pp above the split that puts all of the scale in one layer, so the action uses it for both
   methods.

Next experiments:

- Run growth with the action on and a score that rewards fewer parameters (`weight_countW > 0`), to see how
  often the search picks it and what it does to the final accuracy-per-parameter.
- Repeat the training-after-the-cut comparison with more seeds and longer training, and on half-trained
  networks during growth.
- Input-side factorization of convolutions with few output and many input channels (`conv2` of the
  Experiment 011 networks), which the output-side form cannot shrink.
