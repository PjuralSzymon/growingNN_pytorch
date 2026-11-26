# Action amounts

Code: `growingnn/actions/utils/amount.py`, used by `growingnn/actions/registry.py`.

Actions that have an amount (how many neurons, which rank, how many channels) compute it when they are generated and offer **one amount per layer**, so the search scores one candidate per (action, layer) instead of one per ratio.

Both rules measure on a **calibration batch**: up to `config.AMOUNT_CALIBRATION_SAMPLES` (1000) samples from `RunningConfig.calibration_loader`, with `RunningConfig.criterion`. `train_generations` sets that loader to the training loader; without it the simulation training loader is used. The batch is cached on the config. Measurements run in evaluation mode and leave the model unchanged.

**Shrink amounts need at least `config.AMOUNT_MIN_CALIBRATION_SAMPLES` (500) samples.** With fewer, the cut fits the batch and not the data, so `DelNeurons` and `LowRankFactorize` use their default amount. Measured on four trained CIFAR-10 networks, 4 draws per size, worst test-accuracy change of a `DelNeurons` action: −3.84 pp at 64 samples, −2.52 pp at 128, −2.08 pp at 256, −1.36 pp at 512, −0.85 pp at 1000. This is why the batch comes from the training data and not from the simulation set, whose default size is 32.

## Shrinking: loss tolerance

`DelNeurons` and `LowRankFactorize` change the output at once, so the amount is measured:

```text
amount = the largest cut with  loss(after cut) ≤ (1 + SHRINK_LOSS_TOLERANCE) · loss(before)
```

found by binary search (`smallest_passing`), assuming a deeper cut never lowers the loss.

| Action | What is cut | Order | Offered only if | How a trial is measured |
| --- | --- | --- | --- | --- |
| `LowRankFactorize` | rank of the weight matrix | smallest singular values first | it removes ≥ `LOW_RANK_MIN_PARAM_SAVING` (20%) of the layer's parameters | the layer is swapped for its factorization in place, then restored; one SVD per layer |
| `DelNeurons` | neurons of a hidden `Linear` | least important first: `Σ |output × ∂loss/∂output|` over the batch | ≥ `DEL_NEURONS_MIN_SAVING` (5%) of the neurons can go | the neurons are removed on a copy of the network |

`DelNeurons` with kept indices (`params[2]`) removes exactly the other neurons (`prune_layer_output`): kept neurons and every layer reading them keep their weights. Without indices it keeps the older behaviour, rescaling the layer to a ratio by blending neighbouring neurons.

## Growing: fullness

`AddNeurons` and `WidenConv` are function-preserving (old weights kept, new units random, zero weights where they are read), so the loss does not change and cannot pick the amount. The factor comes from how full the layer is:

```text
fullness F = effective_rank(layer outputs) / width
pressure P = (‖gradient‖ / ‖weights‖ of this layer) / (mean of that ratio over all layers)

factor = min(GROW_MAX_FACTOR, 1 + max(0, F / GROW_TARGET_FULLNESS − 1) · min(1, P))
```

Defaults: target 0.5, maximum ×2, offered only from ×1.1 (`GROW_MIN_FACTOR`). The effective rank is the exponential of the entropy of the variance spectrum of the layer's outputs, taken after the normalization and activation that follow the layer. Units are neurons for a dense layer and channels for a convolution (every spatial position is an observation). With fewer observations than twice the width there is no estimate and the default factor is used. A layer whose factor leads past a size limit grows up to the limit: the weight matrix limit `MAX_ADD_SEQ_LAYER_WEIGHT_MATRIX_SIZE` for `AddNeurons` (stored as an integer width in `params[2]`), `max_channels` for `WidenConv`.

## Without a calibration batch

When there are no simulation loaders or no criterion (for example a direct call in a test), each action offers one default amount per layer: `AddNeurons` × `DEFAULT_NEURONS_GROW_RATIO`, `WidenConv` × `DEFAULT_WIDEN_CONV_RATIO`, `DelNeurons` × `DEFAULT_NEURONS_SHRINK_RATIO` (blending), `LowRankFactorize` at 99% energy.

## Flags

`ACTIONS_ENABLE_ADD_NEURONS_11/15/20` and `ACTIONS_ENABLE_DEL_NEURONS_01/05/09` used to select ratios. Any one of the three now enables the action with its single measured amount.

## Status of the evidence (2026-11-26)

Checked on four trained CIFAR-10 networks from `exp011_grown_arch_standard_train` (1,000 training images for calibration, the 10,000-image test set for reporting, no retraining after the action):

- `DelNeurons` on the hidden dense layer: 9–16% of the model's parameters removed, test accuracy −0.49 to −0.71 pp.
- `LowRankFactorize`: test accuracy −0.03 to −0.45 pp; up to 38% of the model's parameters removed by one action.
- The grow formula's factors look sensible (over-wide first convolutions get none; an untrained network gets none) but are **not** checked against the accuracy gained after training.
- Generating all actions with measurement took 1.0–5.7 s on these networks, against about 0.1 s without. Generation runs at every search node.
