# Low Rank Factorize Action

Issue #27 ("LoRA shrink"). Code: `growingnn/actions/low_rank_factorize.py`, class `LowRankFactorize`, params `[layer name, rank]`. Evidence: Experiment 020 (`documentation/website/content/experiments/experiment-020-low-rank-factorize.md`).

## What it does

Splits one big weight matrix into two smaller ones:

| Before | After |
| --- | --- |
| `Linear(in → out)` | `Linear(in → r, no bias)` → `Linear(r → out)` |
| `Conv2d(Cin → Cout, k×k)` | `Conv2d(Cin → r, k×k, no bias)` (same stride, padding, dilation) → `Conv2d(r → Cout, 1×1)` |

The first layer keeps the original name; the second is inserted after it as `<name>_lowrank` (with a numeric suffix if taken) and takes over all users. Input and output shapes do not change, so no other layer is touched. The bottleneck is an ordinary `Linear`/`Conv2d`, so `AddNeurons`, `DelNeurons` and `WidenConv` can later raise or lower the rank.

## Which rank-r map: truncated SVD

`execute` replaces `W` by its truncated SVD (`W ≈ U_r Σ_r V_rᵀ`, Eckart–Young: the closest rank-r matrix). The bias stays on the second layer. Like every other action, the new weights are computed in `execute`; listing the candidates only names the layer and the rank.

**Balanced split.** The product is split as `first = √Σ_r V_rᵀ`, `second = U_r √Σ_r`. With weight decay this is the split that training settles into (the decay on two factors is then the nuclear norm of the product). In training after the cut, the unbalanced split (all of the scale in one layer) ended 0.34 and 1.32 pp lower.

**Data-aware split, removed 2026-12-01.** From 2026-11-27 the action kept the `r` directions in which the layer's outputs vary on a sample (top-r eigenvectors of the output covariance, weighted by a following BatchNorm's scale), computed while listing and stored in the action. It lost less accuracy right after the cut (median at 50% removed: −1.54 pp against −3.91 pp for SVD, Experiment 020, Table 1), but after three epochs of training both ended equal (0.00 and 0.02 pp apart). It was removed because it was the only action doing weight math at listing time, for every layer at every listing, and it raised an error on a network with non-finite weights.

## Factorizing a factorized layer again

A layer that feeds straight into a second `Linear` (or a 1×1 convolution) with nothing in between is treated as one map `W = B A`, bias `B a + b`. Factorizing it again replaces both layers by a smaller pair, keeping both names, instead of stacking a third layer. Its second layer is not offered on its own.

## Candidates

- Every `call_module` that is `nn.Linear` or `nn.Conv2d` with `groups == 1` and is called once, including the first layer and the classifier (shapes are kept).
- One rank per layer (since 2026-12-01), from the factor finder ([[Action amounts]]): the two new layers keep a share of the layer's parameters in `config.LOW_RANK_KEEP_RANGE` (25% to 75%), lower for a layer whose outputs use less of their width. The range is first cut to what the layer allows (at least rank 1; `valid_keep_range`), so a small layer is not dropped when the share would fall below rank 1. The rank is the largest whose two layers stay within the chosen share. Without data the share is the middle of the range.
- Offered only if it removes at least `config.LOW_RANK_MIN_MODEL_SAVING` (1%) of the network's parameters. This drops candidates such as a `3 → 32` input convolution, which saves a few hundred weights.
- Until 2026-11-30 the rank was the smallest one whose predictions stayed within a KL budget, found by trying cuts on 1,000 images. That made listing the candidates take 1.4–1.8 s per network, so it was replaced by the range (Experiment 020 used the KL rule).
- Flag: `RunningConfig.ACTIONS_ENABLE_LOW_RANK_FACTORIZE` (on by default; part of `update_shrink_actions`).

## What training does after the cut

Three epochs of training after the cut, on `vgg_s1` `conv4` and `top05` `linear` (Experiment 020, one seed): a 50% cut stayed 0.6–0.8 pp below the unchanged network, which also kept improving; 70% cost 1.3–1.9 pp and 85% cost 1.9–3.9 pp. Training does not erase a cut; what it costs depends on how much it removes. At the same rank the data-aware split (removed, see above) and the SVD split ended equal (0.00 and 0.02 pp apart). The unbalanced split (all of the scale in one layer) ended 0.34 and 1.32 pp below the balanced one.

## Caveat for search

With `SimulationScore(weight_countW=0.0)`, which all CIFAR experiments since 007 use, a shrink is chosen only if it raises the short-run score. Expect it to be picked rarely unless parameter count is rewarded or a shrink-only phase is used.

## Not done

- Input-side factorization of a convolution (`1×1` to `r` channels, then `k×k`), which would suit layers with few output and many input channels, such as `conv2` of the Experiment 011 networks.
- Spatially separable factorization (`k×1` then `1×k`).
