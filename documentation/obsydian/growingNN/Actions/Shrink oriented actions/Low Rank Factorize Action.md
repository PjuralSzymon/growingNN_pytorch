# Low Rank Factorize Action

Issue #27 ("LoRA shrink"). Code: `growingnn/actions/low_rank_factorize.py`, class `LowRankFactorize`, params `[layer name, rank]`.

## What it does

Splits one big weight matrix into two smaller ones with a truncated SVD:

| Before | After |
| --- | --- |
| `Linear(in → out)` | `Linear(in → r, no bias)` → `Linear(r → out)` |
| `Conv2d(Cin → Cout, k×k)` | `Conv2d(Cin → r, k×k, no bias)` (same stride, padding, dilation) → `Conv2d(r → Cout, 1×1)` |

`W ≈ U_r Σ_r V_rᵀ`, split evenly: first layer `√Σ_r V_rᵀ`, second layer `U_r √Σ_r`; the bias moves to the second layer. For a convolution `W` is reshaped to `Cout × (Cin·k·k)`.

The first layer keeps the original name; the second is inserted after it as `<name>_lowrank` and takes over all users. Input and output shapes do not change, so no other layer is touched. The bottleneck is an ordinary `Linear`/`Conv2d`, so `AddNeurons`, `DelNeurons` and `WidenConv` can later raise or lower the rank.

## Output change

No rank-r matrix is closer to `W` (Eckart–Young). The relative weight error is `√(Σ_{i>r} σ_i² / Σ σ_i²)`. At full rank the output is unchanged; for a layer whose spectrum is concentrated it changes very little. It is a shrink, so it cannot be exactly function-preserving.

## Candidates

- Every `call_module` that is `nn.Linear` or `nn.Conv2d` with `groups == 1`, including the first layer and the classifier (shapes are kept).
- At most one rank per layer: the smallest rank that keeps the loss on the calibration batch within `config.SHRINK_LOSS_TOLERANCE` (default 5%). See [[Action amounts]]. Without a calibration batch: the smallest rank keeping `config.LOW_RANK_FALLBACK_ENERGY` (99%) of `Σσ²`.
- Offered only if it removes at least `config.LOW_RANK_MIN_PARAM_SAVING` (default 20%) of the layer's parameters: `r·(rows + cols) + bias ≤ 0.8 · params`. This also stops re-decomposing the small layers a split produces.
- Flag: `RunningConfig.ACTIONS_ENABLE_LOW_RANK_FACTORIZE` (on by default; part of `update_shrink_actions`).

## Caveat for search

With `SimulationScore(weight_countW=0.0)`, which all CIFAR experiments since 007 use, a shrink is chosen only if it raises the short-run score. Expect it to be picked rarely unless parameter count is rewarded or a shrink-only phase is used.
